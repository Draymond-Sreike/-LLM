"""生成 Task 2 独立的受控动力学离线快照。

这里不连接 KF、分配、A*、人工势场、碰撞或完整主循环；页面中的每一帧都来自
``state_dynamics.propagate_truth_state`` 的确定性传播结果。
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from chapter3_trajectory_prototype.body_frame_kinematics import UavBodyState, UsvBodyState
from chapter4_simulation.scenario import ScenarioConfig, build_fixed_scenario
from chapter4_simulation.state_dynamics import (
    GuidanceCommand,
    medium_of,
    propagate_truth_state,
    state_contract_errors,
    truth_state_from_unit_spec,
    world_position,
)


_DT_S = 0.1
_FRAME_COUNT = 61
_BOUNDARY_NOTE = "Task 2 受控动力学验收，不是完整多对多战斗仿真"


def _uav_frame(state: Any, config: ScenarioConfig, title: str, water_u_max: float | None = None) -> dict[str, Any]:
    assert state.uav_state is not None
    body = state.uav_state
    medium = medium_of(state)
    limit_medium = "underwater" if medium == "underwater" else "air"
    limits = config.uav_motion_limits[(state.side, limit_medium)]
    u, _, w = (float(value) for value in body.velocity_b_mps)
    q, r = (float(value) for value in body.omega_b_radps[1:3])
    speed_budget = (u / limits.u_max_mps) ** 2 + (w / limits.w_abs_max_mps) ** 2
    rate_budget = math.hypot(q / limits.q_abs_max_radps, r / limits.r_abs_max_radps)
    return {
        "timeline_s": round(float(state.time_s), 10),
        "position_m": [float(value) for value in world_position(state)],
        "velocity_b_mps": [float(value) for value in body.velocity_b_mps],
        "u_mps": u,
        "w_mps": w,
        "q_radps": q,
        "r_radps": r,
        "medium": medium,
        "speed_budget": float(speed_budget),
        "rate_budget": float(rate_budget),
        "water_u_max_mps": water_u_max,
        "contract_errors": list(state_contract_errors(state, config)),
        "title": title,
    }


def _usv_frame(state: Any, config: ScenarioConfig, title: str) -> dict[str, Any]:
    assert state.usv_state is not None
    body = state.usv_state
    limits = config.usv_motion_limits[state.side]
    u = float(body.u_mps)
    r = float(body.r_radps)
    return {
        "timeline_s": round(float(state.time_s), 10),
        "position_m": [float(value) for value in world_position(state)],
        "velocity_b_mps": [u, 0.0, 0.0],
        "u_mps": u,
        "w_mps": 0.0,
        "q_radps": 0.0,
        "r_radps": r,
        "medium": "surface",
        "speed_budget": float(u / limits.u_max_mps),
        "rate_budget": None,
        "water_u_max_mps": None,
        "contract_errors": list(state_contract_errors(state, config)),
        "title": title,
    }


def _simulate_uav(
    state: Any,
    config: ScenarioConfig,
    command: GuidanceCommand,
    title: str,
    *,
    water_u_max: float | None = None,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for _ in range(_FRAME_COUNT):
        frames.append(_uav_frame(state, config, title, water_u_max))
        state = propagate_truth_state(state, command, config, _DT_S)
        state = dataclasses.replace(state, time_s=round(state.time_s, 10))
    return frames


def _simulate_usv(state: Any, config: ScenarioConfig, command: GuidanceCommand, title: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for _ in range(_FRAME_COUNT):
        frames.append(_usv_frame(state, config, title))
        state = propagate_truth_state(state, command, config, _DT_S)
        state = dataclasses.replace(state, time_s=round(state.time_s, 10))
    return frames


def _scenario_states(config: ScenarioConfig) -> list[dict[str, Any]]:
    uav_unit = next(unit for unit in config.friendly_units if unit.unit_id == "FUAV-G1-SC")
    crossing_state = truth_state_from_unit_spec(uav_unit)
    crossing_body = UavBodyState(
        position_w_m=np.array([350.0, 350.0, 0.5]),
        quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
        velocity_b_mps=np.array([29.0, 0.0, -1.0]),
        omega_b_radps=np.zeros(3),
        acceleration_b_mps2=np.zeros(3),
        angular_acceleration_b_radps2=np.zeros(3),
    )
    crossing_state = dataclasses.replace(crossing_state, uav_state=crossing_body)

    usv_unit = next(unit for unit in config.friendly_units if unit.unit_id == "FUSV-G1-SC")
    usv_state = truth_state_from_unit_spec(usv_unit)
    return [
        {
            "id": "uav_combined_attitude",
            "title": "UAV 同时俯仰＋偏航：共享角速度预算",
            "unit_id": uav_unit.unit_id,
            "platform": "uav",
            "source": "chapter4_simulation.state_dynamics.propagate_truth_state",
            "frames": _simulate_uav(
                truth_state_from_unit_spec(uav_unit),
                config,
                GuidanceCommand((0.0, 1.0, 1.0), 1.0),
                "UAV 同时俯仰＋偏航",
            ),
            "water_u_max_mps": config.uav_motion_limits[("friendly", "underwater")].u_max_mps,
        },
        {
            "id": "uav_cross_medium_damping",
            "title": "UAV 穿越 z=0：平方阻尼连续减速",
            "unit_id": uav_unit.unit_id,
            "platform": "uav",
            "source": "chapter4_simulation.state_dynamics.propagate_truth_state",
            "frames": _simulate_uav(
                crossing_state,
                config,
                GuidanceCommand((1.0, 0.0, -0.1), 1.0),
                "UAV 穿越 z=0",
                water_u_max=config.uav_motion_limits[("friendly", "underwater")].u_max_mps,
            ),
            "water_u_max_mps": config.uav_motion_limits[("friendly", "underwater")].u_max_mps,
        },
        {
            "id": "usv_surface_turn",
            "title": "USV 水面转向：z=0 且不倒航",
            "unit_id": usv_unit.unit_id,
            "platform": "usv",
            "source": "chapter4_simulation.state_dynamics.propagate_truth_state",
            "frames": _simulate_usv(
                usv_state,
                config,
                GuidanceCommand((1.0, 1.0, 0.0), 1.0),
                "USV 水面转向",
            ),
            "water_u_max_mps": None,
        },
    ]


_HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>第四章 Task 2 受控动力学验收</title>
  <style>
    :root { color-scheme: dark; --bg:#09111f; --panel:#111b2e; --line:#2a3b5b; --text:#e7eefc; --muted:#9fb0ca; --cyan:#35d4d4; --blue:#60a5fa; --green:#5ee28c; --orange:#ffad5c; --yellow:#f7d26a; }
    * { box-sizing:border-box; }
    body { margin:0; background:radial-gradient(circle at 15% 0%,#1b2a4a 0%,var(--bg) 50%); color:var(--text); font:14px/1.45 "Segoe UI","Microsoft YaHei",sans-serif; }
    .app { max-width:1480px; margin:0 auto; padding:18px; }
    header { display:flex; justify-content:space-between; gap:18px; align-items:flex-start; margin-bottom:14px; }
    h1 { margin:0; font-size:22px; font-weight:600; } h2 { margin:0; font-size:14px; font-weight:500; }
    .subtitle,.note,.hint,.muted { color:var(--muted); } .subtitle { margin-top:5px; }
    .badge { display:inline-block; border:1px solid var(--line); border-radius:999px; padding:5px 10px; color:var(--muted); background:#111b2ecc; }
    .layout { display:grid; grid-template-columns:minmax(0,1.7fr) minmax(300px,.8fr); gap:14px; }
    .panel { background:linear-gradient(145deg,#111b2ef5,#0f172af5); border:1px solid var(--line); border-radius:12px; overflow:hidden; box-shadow:0 12px 34px #0003; }
    .panel-head { display:flex; justify-content:space-between; align-items:center; gap:8px; padding:10px 12px; border-bottom:1px solid var(--line); }
    .controls { display:flex; flex-wrap:wrap; gap:6px; align-items:center; } button,select,input { font:inherit; }
    button,select { border:1px solid #3a4c6d; border-radius:7px; padding:5px 9px; color:var(--text); background:#16243d; cursor:pointer; }
    input[type=range] { accent-color:var(--cyan); width:190px; }
    .canvas-wrap { background:#07101d; position:relative; } canvas { display:block; width:100%; height:100%; }
    #scene-3d { height:min(66vh,680px); min-height:430px; cursor:grab; touch-action:none; } #scene-3d.dragging { cursor:grabbing; }
    .hint,.note { padding:8px 12px; border-top:1px solid var(--line); font-size:12px; }
    aside { display:grid; gap:14px; } .mini-canvas { height:235px; }
    .metric-grid { display:grid; grid-template-columns:1fr 1fr; gap:7px; padding:12px; }
    .metric { border:1px solid var(--line); border-radius:8px; padding:8px; background:#07101d99; } .metric label { display:block; color:var(--muted); font-size:11px; } .metric strong { display:block; margin-top:2px; font-size:15px; }
    .ok { color:var(--green); } .warn { color:var(--orange); }
    .scenario-note { padding:10px 12px; color:var(--muted); border-top:1px solid var(--line); font-size:12px; }
    .footer { margin-top:12px; color:var(--muted); font-size:12px; }
    @media (max-width:900px) { header { display:block; } .layout { grid-template-columns:1fr; } #scene-3d { height:58vh; min-height:370px; } }
  </style>
</head>
<body>
<main class="app">
  <header>
    <div><h1>第四章 Task 2 受控动力学验收</h1><div class="subtitle">状态、机体系约束与跨介质连续传播 · 三个确定性受控工况</div></div>
    <div class="badge">Task 2 受控动力学验收，不是完整多对多战斗仿真</div>
  </header>
  <div class="layout">
    <section class="panel">
      <div class="panel-head"><h2>可拖动 3D 主视图（初始斜俯视 2.5D）</h2><div class="controls"><button id="reset-camera" type="button">恢复视角</button></div></div>
      <div class="canvas-wrap"><canvas id="scene-3d" aria-label="Task 2 真实动力学三维视图"></canvas></div>
      <div class="hint">拖动主视图旋转，滚轮缩放；右侧 X-Y 与 X-Z 视图固定。所有视图使用同一真实时间帧。</div>
    </section>
    <aside>
      <section class="panel">
        <div class="panel-head"><h2>工况与时间控制</h2></div>
        <div class="controls" style="padding:10px 12px"><select id="scenario-select" aria-label="选择受控工况"></select><button id="play-pause" type="button">播放</button><input id="timeline" type="range" min="0" max="60" step="1" value="0" aria-label="真实时间帧"><span id="time-label" class="muted">t=0.0 s</span></div>
        <div id="scenario-note" class="scenario-note"></div>
      </section>
      <section class="panel"><div class="panel-head"><h2>实时同步俯视图 X-Y</h2></div><div class="canvas-wrap"><canvas id="view-xy" class="mini-canvas" aria-label="Task 2 X-Y 俯视图"></canvas></div></section>
      <section class="panel"><div class="panel-head"><h2>实时同步侧视图 X-Z</h2></div><div class="canvas-wrap"><canvas id="view-xz" class="mini-canvas" aria-label="Task 2 X-Z 侧视图"></canvas></div></section>
      <section class="panel"><div class="panel-head"><h2>当前真实状态</h2></div><div id="metrics" class="metric-grid"></div></section>
    </aside>
  </div>
  <div class="footer">数据来源：本页嵌入的每个时间帧均由 <code>state_dynamics.propagate_truth_state</code> 真实传播生成；未实现 KF、分配、A*、人工势场、碰撞或完整作战主循环。</div>
</main>
<script id="task2-dynamics-data" type="application/json">__TASK2_DATA__</script>
<script>
(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("task2-dynamics-data").textContent);
  const scene = document.getElementById("scene-3d"), xy = document.getElementById("view-xy"), xz = document.getElementById("view-xz");
  const select = document.getElementById("scenario-select"), playButton = document.getElementById("play-pause"), timeline = document.getElementById("timeline"), timeLabel = document.getElementById("time-label"), metrics = document.getElementById("metrics"), note = document.getElementById("scenario-note");
  const view = { yaw:-0.72, pitch:0.52, zoom:1, dragging:false, index:0, playing:false };
  const defaultView = { yaw:-0.72, pitch:0.52, zoom:1 };
  const colors = { uav:"#35d4d4", usv:"#5ee28c", water:"#2d78a6", grid:"#263854", text:"#dbe7fb", muted:"#8da2c2", air:"#ffad5c", underwater:"#60a5fa" };
  data.scenarios.forEach((item, index) => { const option = document.createElement("option"); option.value = String(index); option.textContent = item.title; select.appendChild(option); });
  function currentScenario() { return data.scenarios[Number(select.value) || 0]; }
  function frame() { return currentScenario().frames[view.index] || currentScenario().frames[0]; }
  function resize(canvas) { const rect=canvas.getBoundingClientRect(), dpr=Math.min(window.devicePixelRatio||1,2), width=Math.max(1,Math.round(rect.width*dpr)), height=Math.max(1,Math.round(rect.height*dpr)); if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;} return {ctx:canvas.getContext("2d"),width,height}; }
  function rgba(hex,a){const v=hex.slice(1);return `rgba(${parseInt(v.slice(0,2),16)},${parseInt(v.slice(2,4),16)},${parseInt(v.slice(4,6),16)},${a})`;}
  function project(p,w,h){const c=[1500,1500,50], x=p[0]-c[0], y=p[1]-c[1], z=p[2]-c[2], cy=Math.cos(view.yaw), sy=Math.sin(view.yaw), x1=cy*x-sy*y, y1=sy*x+cy*y, cp=Math.cos(view.pitch), sp=Math.sin(view.pitch), y2=cp*y1-sp*z, depth=sp*y1+cp*z, scale=Math.min(w,h)*.00023*view.zoom;return {x:w/2+x1*scale,y:h/2-y2*scale,depth};}
  function xyProject(p,w,h){const pad=28,s=Math.min((w-pad*2)/3000,(h-pad*2)/3000);return {x:pad+p[0]*s,y:h-pad-p[1]*s};}
  function xzProject(p,w,h){const pad=28,s=Math.min((w-pad*2)/3000,(h-pad*2)/500);return {x:pad+p[0]*s,y:h-pad-(p[1]+200)*s};}
  function line(ctx,pts,color,width=1,dash=[]){ctx.save();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();if(pts.length){ctx.moveTo(pts[0].x,pts[0].y);pts.slice(1).forEach(p=>ctx.lineTo(p.x,p.y));}ctx.stroke();ctx.restore();}
  function draw3d(){const {ctx,wid,width,height}=(()=>{const x=resize(scene);return {ctx:x.ctx,width:x.width,height:x.height};})();ctx.clearRect(0,0,width,height);ctx.fillStyle="#07101d";ctx.fillRect(0,0,width,height);const grid=[];for(let n=0;n<=3000;n+=500){grid.push([project([n,0,0],width,height),project([n,3000,0],width,height)]);grid.push([project([0,n,0],width,height),project([3000,n,0],width,height)]);}grid.forEach(g=>line(ctx,g,rgba(colors.grid,.8)));const water=[project([0,0,0],width,height),project([3000,0,0],width,height),project([3000,3000,0],width,height),project([0,3000,0],width,height)];ctx.save();ctx.fillStyle=rgba(colors.water,.08);ctx.beginPath();water.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.fill();ctx.restore();const item=currentScenario(), points=item.frames.slice(0,view.index+1).map(f=>project(f.position_m,width,height));line(ctx,points,rgba(item.platform==="usv"?colors.usv:colors.uav,.9),2);const p=project(frame().position_m,width,height);ctx.save();ctx.fillStyle=frame().medium==="underwater"?colors.underwater:item.platform==="usv"?colors.usv:colors.air;ctx.beginPath();ctx.arc(p.x,p.y,7,0,Math.PI*2);ctx.fill();ctx.strokeStyle=colors.text;ctx.stroke();ctx.fillStyle=colors.text;ctx.font="12px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(item.unit_id,p.x+9,p.y-8);ctx.fillStyle=colors.muted;ctx.fillText(`yaw ${(view.yaw*180/Math.PI).toFixed(0)}° / pitch ${(view.pitch*180/Math.PI).toFixed(0)}°`,12,19);ctx.restore();}
  function frameMap(ctx,w,h,top){ctx.strokeStyle=colors.grid;ctx.strokeRect(28,28,w-56,h-56);ctx.fillStyle=colors.muted;ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(top?"x / m":"x / m",w-50,h-9);ctx.fillText(top?"y / m":"z / m",4,34);}
  function drawXY(){const {ctx,width,height}=resize(xy);ctx.clearRect(0,0,width,height);ctx.fillStyle="#07101d";ctx.fillRect(0,0,width,height);frameMap(ctx,width,height,true);for(let n=0;n<=3000;n+=500)line(ctx,[xyProject([n,0],width,height),xyProject([n,3000],width,height)],rgba(colors.grid,.65));for(let n=0;n<=3000;n+=500)line(ctx,[xyProject([0,n],width,height),xyProject([3000,n],width,height)],rgba(colors.grid,.65));const f=currentScenario().frames.slice(0,view.index+1).map(x=>xyProject([x.position_m[0],x.position_m[1]],width,height));line(ctx,f,rgba(currentScenario().platform==="usv"?colors.usv:colors.uav,.9),2);const p=xyProject([frame().position_m[0],frame().position_m[1]],width,height);ctx.fillStyle=frame().medium==="underwater"?colors.underwater:currentScenario().platform==="usv"?colors.usv:colors.air;ctx.beginPath();ctx.arc(p.x,p.y,6,0,Math.PI*2);ctx.fill();}
  function drawXZ(){const {ctx,width,height}=resize(xz);ctx.clearRect(0,0,width,height);ctx.fillStyle="#07101d";ctx.fillRect(0,0,width,height);frameMap(ctx,width,height,false);line(ctx,[xzProject([0,0],width,height),xzProject([3000,0],width,height)],rgba(colors.water,.95),1.5,[4,4]);const f=currentScenario().frames.slice(0,view.index+1).map(x=>xzProject([x.position_m[0],x.position_m[2]],width,height));line(ctx,f,rgba(currentScenario().platform==="usv"?colors.usv:colors.uav,.9),2);const p=xzProject([frame().position_m[0],frame().position_m[2]],width,height);ctx.fillStyle=frame().medium==="underwater"?colors.underwater:currentScenario().platform==="usv"?colors.usv:colors.air;ctx.beginPath();ctx.arc(p.x,p.y,6,0,Math.PI*2);ctx.fill();ctx.fillStyle=colors.muted;ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText("水面 z=0",38,height-38);}
  function updateMetrics(){const item=currentScenario(), f=frame();timeline.max=String(item.frames.length-1);timeline.value=String(view.index);timeLabel.textContent=`t=${Number(f.timeline_s).toFixed(1)} s`;note.textContent=`${item.title} · 数据源：${item.source}`;const budget=f.rate_budget==null?"—":Number(f.rate_budget).toFixed(4);const errors=f.contract_errors.length?f.contract_errors.join("；"):"无";metrics.innerHTML=`<div class="metric"><label>medium</label><strong>${f.medium}</strong></div><div class="metric"><label>u / w (m/s)</label><strong>${Number(f.u_mps).toFixed(3)} / ${Number(f.w_mps).toFixed(3)}</strong></div><div class="metric"><label>q / r (rad/s)</label><strong>${Number(f.q_radps).toFixed(4)} / ${Number(f.r_radps).toFixed(4)}</strong></div><div class="metric"><label>速度预算 rho</label><strong>${Number(f.speed_budget).toFixed(4)}</strong></div><div class="metric"><label>角速度共享预算</label><strong>${budget}</strong></div><div class="metric"><label>合同状态</label><strong class="${errors==="无"?"ok":"warn"}">${errors}</strong></div>`;}
  function draw(){updateMetrics();draw3d();drawXY();drawXZ();}
  function advance(){if(!view.playing)return;view.index=(view.index+1)%currentScenario().frames.length;draw();}
  let timer=null;function setPlaying(value){view.playing=value;playButton.textContent=value?"暂停":"播放";if(timer)clearInterval(timer);if(value)timer=setInterval(advance,100);}
  playButton.addEventListener("click",()=>setPlaying(!view.playing));timeline.addEventListener("input",()=>{view.index=Number(timeline.value);draw();});select.addEventListener("change",()=>{view.index=0;draw();});document.getElementById("reset-camera").addEventListener("click",()=>{Object.assign(view,defaultView);draw();});
  let last=null,start=null;scene.addEventListener("pointerdown",e=>{last={x:e.clientX,y:e.clientY};start={x:e.clientX,y:e.clientY};view.dragging=true;scene.classList.add("dragging");scene.setPointerCapture(e.pointerId);});scene.addEventListener("pointermove",e=>{if(!view.dragging||!last)return;view.yaw+=(e.clientX-last.x)*.009;view.pitch+=(e.clientY-last.y)*.009;last={x:e.clientX,y:e.clientY};draw();});scene.addEventListener("pointerup",()=>{view.dragging=false;last=null;start=null;scene.classList.remove("dragging");});scene.addEventListener("pointercancel",()=>{view.dragging=false;last=null;scene.classList.remove("dragging");});scene.addEventListener("wheel",e=>{e.preventDefault();view.zoom=Math.max(.55,Math.min(2.2,view.zoom*(e.deltaY>0?.91:1.1)));draw();},{passive:false});window.addEventListener("resize",draw);select.value="0";draw();
})();
</script>
</body>
</html>
'''


def build_task2_payload(config: ScenarioConfig | None = None) -> dict[str, Any]:
    active_config = config if config is not None else build_fixed_scenario(20260824)
    scenarios = _scenario_states(active_config)
    return {
        "title": "第四章 Task 2 受控动力学验收",
        "boundary_note": _BOUNDARY_NOTE,
        "source": "chapter4_simulation.state_dynamics.propagate_truth_state",
        "random_seed": active_config.random_seed,
        "map_bounds_m": [list(axis) for axis in active_config.map_bounds_m],
        "water_surface_z_m": active_config.water_surface_z_m,
        "dt_s": _DT_S,
        "scenarios": scenarios,
    }


def build_task2_html(config: ScenarioConfig | None = None) -> str:
    payload = json.dumps(build_task2_payload(config), ensure_ascii=False, separators=(",", ":"))
    return _HTML_TEMPLATE.replace("__TASK2_DATA__", payload)


def write_task2_preview(path: str | Path | None = None, random_seed: int = 20260824) -> Path:
    target = Path(path) if path is not None else Path(__file__).with_name("preview_task2_dynamics.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_task2_html(build_fixed_scenario(random_seed)), encoding="utf-8")
    return target


if __name__ == "__main__":
    print(write_task2_preview())


__all__ = ["build_task2_payload", "build_task2_html", "write_task2_preview"]
