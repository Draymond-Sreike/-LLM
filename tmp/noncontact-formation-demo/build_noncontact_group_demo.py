"""生成单组对移动参考点的非接触三维编队演示。

这是预设轨迹的运动学可视化，用来检查五对象回放、P/Q 显示、三视图和
参数图表。它不包含自主目标选择、攻击、碰撞或摧毁逻辑。
"""

from __future__ import annotations

from bisect import bisect_right
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


DURATION_S = 300.0
DT_S = 0.5
LOOKAHEAD_M = 100.0
MINIMUM_STANDOFF_M = 180.0
OUTPUT_PATH = Path(__file__).resolve().parent / "noncontact_group_vs_moving_reference.html"


def _point3(value: Sequence[float], name: str = "point") -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{name} must contain three values")
    point = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in point):
        raise ValueError(f"{name} must contain finite values")
    return point


def _add(first: Sequence[float], second: Sequence[float]) -> tuple[float, float, float]:
    return tuple(float(first[index]) + float(second[index]) for index in range(3))  # type: ignore[return-value]


def _subtract(first: Sequence[float], second: Sequence[float]) -> tuple[float, float, float]:
    return tuple(float(first[index]) - float(second[index]) for index in range(3))  # type: ignore[return-value]


def _scale(value: Sequence[float], factor: float) -> tuple[float, float, float]:
    return tuple(float(component) * float(factor) for component in value)  # type: ignore[return-value]


def _dot(first: Sequence[float], second: Sequence[float]) -> float:
    return sum(float(first[index]) * float(second[index]) for index in range(3))


def _norm(value: Sequence[float]) -> float:
    return math.sqrt(_dot(value, value))


def _unit(value: Sequence[float], fallback: Sequence[float] = (1.0, 0.0, 0.0)) -> tuple[float, float, float]:
    magnitude = _norm(value)
    if magnitude <= 1e-12:
        return _point3(fallback, "fallback")
    return _scale(value, 1.0 / magnitude)


def distance(first: Sequence[float], second: Sequence[float]) -> float:
    """返回两个三维点的欧氏距离。"""

    return _norm(_subtract(_point3(first, "first"), _point3(second, "second")))


def _reference_position(time_s: float) -> tuple[float, float, float]:
    phase = -0.20 * math.pi + 1.55 * math.pi * float(time_s) / DURATION_S
    return (
        1500.0 + 760.0 * math.cos(phase),
        1500.0 + 610.0 * math.sin(phase),
        35.0 + 105.0 * math.sin(1.75 * phase),
    )


def _reference_velocity(time_s: float) -> tuple[float, float, float]:
    phase = -0.20 * math.pi + 1.55 * math.pi * float(time_s) / DURATION_S
    rate = 1.55 * math.pi / DURATION_S
    return (
        -760.0 * math.sin(phase) * rate,
        610.0 * math.cos(phase) * rate,
        105.0 * 1.75 * math.cos(1.75 * phase) * rate,
    )


def _positions(time_s: float) -> dict[str, tuple[float, float, float]]:
    reference = _reference_position(time_s)
    tangent = _unit(_reference_velocity(time_s))
    horizontal_normal = _unit((-tangent[1], tangent[0], 0.0), fallback=(0.0, 1.0, 0.0))
    leader = _add(reference, _scale(tangent, -220.0))
    return {
        "LEADER": leader,
        "FOLLOW-1": _add(_add(leader, _scale(tangent, -70.0)), _scale(horizontal_normal, 40.0)),
        "FOLLOW-2": _add(_add(leader, _scale(tangent, -70.0)), _scale(horizontal_normal, -40.0)),
        "FOLLOW-3": _add(leader, _scale(tangent, -100.0)),
        "MOVING-REF": reference,
    }


def _velocity(unit_id: str, time_s: float) -> tuple[float, float, float]:
    half_step = 0.05
    before = max(0.0, float(time_s) - half_step)
    after = min(DURATION_S, float(time_s) + half_step)
    if after <= before:
        return (0.0, 0.0, 0.0)
    start = _positions(before)[unit_id]
    end = _positions(after)[unit_id]
    return _scale(_subtract(end, start), 1.0 / (after - before))


def _route_points() -> tuple[tuple[float, float, float], ...]:
    return tuple(_positions(float(second))["LEADER"] for second in range(0, 301, 5))


def _cumulative_lengths(points: Sequence[Sequence[float]]) -> tuple[float, ...]:
    cumulative = [0.0]
    for index in range(len(points) - 1):
        cumulative.append(cumulative[-1] + distance(points[index], points[index + 1]))
    return tuple(cumulative)


def project_and_lookahead(
    position_m: Sequence[float],
    route_points_m: Sequence[Sequence[float]],
    lookahead_m: float = LOOKAHEAD_M,
) -> dict[str, Any]:
    """投影到三维折线，并沿弧长取固定前视点。"""

    position = _point3(position_m, "position_m")
    points = tuple(_point3(point, "route point") for point in route_points_m)
    if len(points) < 2:
        raise ValueError("route_points_m must contain at least two points")
    lookahead = float(lookahead_m)
    if not math.isfinite(lookahead) or lookahead < 0.0:
        raise ValueError("lookahead_m must be a non-negative finite number")
    cumulative = _cumulative_lengths(points)
    best: tuple[float, float, int, tuple[float, float, float]] | None = None
    for index in range(len(points) - 1):
        segment = _subtract(points[index + 1], points[index])
        denominator = _dot(segment, segment)
        fraction = 0.0 if denominator <= 1e-12 else max(
            0.0,
            min(1.0, _dot(_subtract(position, points[index]), segment) / denominator),
        )
        projection = _add(points[index], _scale(segment, fraction))
        progress = cumulative[index] + fraction * math.sqrt(denominator)
        candidate = (distance(position, projection), -progress, index, projection)
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    assert best is not None
    cross_track, negative_progress, segment_index, projection = best
    path_progress = -negative_progress
    target_progress = min(cumulative[-1], path_progress + lookahead)
    target_index = max(0, min(len(points) - 2, bisect_right(cumulative, target_progress) - 1))
    segment_length = cumulative[target_index + 1] - cumulative[target_index]
    fraction = (
        0.0
        if segment_length <= 1e-12
        else (target_progress - cumulative[target_index]) / segment_length
    )
    lookahead_point = _add(
        points[target_index],
        _scale(_subtract(points[target_index + 1], points[target_index]), fraction),
    )
    waypoint_index = min(len(points) - 1, bisect_right(cumulative, path_progress + 1e-9))
    return {
        "projection_point_m": list(projection),
        "lookahead_point_m": list(lookahead_point),
        "cross_track_distance_m": float(cross_track),
        "projection_segment_index": int(segment_index),
        "path_progress_m": float(path_progress),
        "requested_lookahead_m": lookahead,
        "realized_lookahead_m": float(target_progress - path_progress),
        "active_waypoint_index": int(waypoint_index),
        "active_waypoint_m": list(points[waypoint_index]),
    }


def _unit_payload(
    unit_id: str,
    position_m: Sequence[float],
    velocity_mps: Sequence[float],
) -> dict[str, Any]:
    position = _point3(position_m, "position")
    velocity = _point3(velocity_mps, "velocity")
    speed = _norm(velocity)
    horizontal = math.hypot(velocity[0], velocity[1])
    yaw = math.atan2(velocity[1], velocity[0]) if horizontal > 1e-12 else 0.0
    pitch = math.atan2(velocity[2], horizontal) if speed > 1e-12 else 0.0
    roles = {
        "LEADER": ("friendly", "leader", "编队领航机"),
        "FOLLOW-1": ("friendly", "follower", "跟随机 1"),
        "FOLLOW-2": ("friendly", "follower", "跟随机 2"),
        "FOLLOW-3": ("friendly", "follower", "跟随机 3"),
        "MOVING-REF": ("reference", "moving_reference", "移动参考点"),
    }
    side, role, label = roles[unit_id]
    return {
        "unit_id": unit_id,
        "label": label,
        "side": side,
        "role": role,
        "position_m": [float(value) for value in position],
        "velocity_mps": [float(value) for value in velocity],
        "speed_mps": float(speed),
        "yaw_rad": float(yaw),
        "pitch_rad": float(pitch),
        "alive": True,
    }


def build_payload() -> dict[str, Any]:
    route = _route_points()
    frames: list[dict[str, Any]] = []
    guidance_records: list[dict[str, Any]] = []
    frame_count = int(round(DURATION_S / DT_S)) + 1
    leader_reference_distances: list[float] = []
    follower_distances: list[float] = []

    for frame_index in range(frame_count):
        time_s = round(frame_index * DT_S, 10)
        positions = _positions(time_s)
        units = [
            _unit_payload(unit_id, positions[unit_id], _velocity(unit_id, time_s))
            for unit_id in ("LEADER", "FOLLOW-1", "FOLLOW-2", "FOLLOW-3", "MOVING-REF")
        ]
        geometry = project_and_lookahead(positions["LEADER"], route)
        guidance_records.append({
            "time_s": time_s,
            "unit_id": "LEADER",
            "mode": "preset_path_q_lookahead",
            **geometry,
        })
        frames.append({"time_s": time_s, "units": units})
        leader_reference_distances.append(distance(positions["LEADER"], positions["MOVING-REF"]))
        for follower_id in ("FOLLOW-1", "FOLLOW-2", "FOLLOW-3"):
            follower_distances.append(distance(positions["LEADER"], positions[follower_id]))

    return {
        "title": "单组对移动参考点：非接触三维编队演示",
        "duration_s": DURATION_S,
        "dt_s": DT_S,
        "map_bounds_m": [[0.0, 3000.0], [0.0, 3000.0], [-200.0, 300.0]],
        "contract": {
            "mode": "noncontact_reference_tracking",
            "description": "预设轨迹运动学演示；无自主目标选择、攻击、碰撞或摧毁逻辑",
            "minimum_standoff_m": MINIMUM_STANDOFF_M,
            "lookahead_m": LOOKAHEAD_M,
        },
        "route": {
            "owner_id": "LEADER",
            "waypoints_m": [list(point) for point in route],
        },
        "frames": frames,
        "guidance_records": guidance_records,
        "events": [],
        "metrics": {
            "minimum_leader_reference_distance_m": min(leader_reference_distances),
            "maximum_leader_reference_distance_m": max(leader_reference_distances),
            "minimum_follower_distance_m": min(follower_distances),
            "maximum_follower_distance_m": max(follower_distances),
            "frame_count": len(frames),
        },
    }


def _json_for_html(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def render_html(payload: dict[str, Any]) -> str:
    data_json = _json_for_html(payload)
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>单组非接触三维编队演示</title>
  <style>
    :root{color-scheme:dark;--bg:#07101d;--panel:#0d1a2b;--line:#203653;--text:#e5eefb;--muted:#8fa8c8;--cyan:#34d6d1;--blue:#67a8ff;--gold:#facc15;--purple:#c084fc}
    *{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 30% 0,#10243c 0,#07101d 48%,#050a12 100%);color:var(--text);font:14px/1.45 "Segoe UI","Microsoft YaHei",sans-serif}
    main{max-width:1600px;margin:auto;padding:14px}.title-row{display:flex;gap:12px;align-items:end;justify-content:space-between;flex-wrap:wrap;margin-bottom:10px}
    h1{font-size:22px;margin:0}.subtitle{color:var(--muted);max-width:900px}.safe-note{padding:8px 11px;border:1px solid #27506a;background:#0b2533;border-radius:8px;color:#bcebf5}
    .toolbar{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;padding:9px 11px;background:rgba(13,26,43,.92);border:1px solid var(--line);border-radius:10px;margin-bottom:12px}
    button,select,input{accent-color:var(--cyan)}button,select{background:#12243a;color:var(--text);border:1px solid #315070;border-radius:6px;padding:5px 9px}
    #timeline{flex:1 1 320px;min-width:180px}.chip{padding:4px 8px;border-radius:999px;background:#12243a;color:#cfe4ff;font-variant-numeric:tabular-nums}
    .layout{display:grid;grid-template-columns:minmax(0,1.28fr) minmax(360px,.72fr);grid-template-areas:"main chart" "mini mini";gap:12px}
    .panel{background:rgba(13,26,43,.94);border:1px solid var(--line);border-radius:10px;overflow:hidden;min-width:0}.main-panel{grid-area:main}.chart-panel{grid-area:chart}.mini-row{grid-area:mini;display:grid;grid-template-columns:1fr 1fr;gap:12px}
    .panel-head{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:8px 11px;border-bottom:1px solid var(--line)}h2{font-size:14px;margin:0}
    .canvas-wrap{position:relative;background:#07101d}.main-panel .canvas-wrap,.chart-panel .canvas-wrap{height:min(58vh,620px);min-height:390px}.mini-row .canvas-wrap{height:330px}
    canvas{display:block;width:100%;height:100%}.controls{padding:8px 10px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:7px 11px}.controls label{white-space:nowrap}
    .readout{padding:8px 11px;color:var(--muted);border-top:1px solid var(--line);white-space:pre-wrap}.legend{display:flex;flex-wrap:wrap;gap:8px 16px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
    @media(max-width:900px){.layout{grid-template-columns:1fr;grid-template-areas:"main" "mini" "chart"}.mini-row{grid-template-columns:1fr}.main-panel .canvas-wrap,.chart-panel .canvas-wrap{height:440px}.mini-row .canvas-wrap{height:320px}}
  </style>
</head>
<body>
<main>
  <div class="title-row"><div><h1>单组对移动参考点：非接触三维编队演示</h1><div class="subtitle">1 架领航机带 3 架跟随机，沿预设三维路线运动；领航机使用路径投影 P 与固定 100 m 前视点 Q。</div></div><div class="safe-note">运动学演示 · 无自主目标选择、攻击、碰撞或摧毁逻辑</div></div>
  <div class="toolbar">
    <button id="play-pause" type="button">播放</button>
    <label>倍速 <select id="playback-rate"><option value="1">1×</option><option value="4">4×</option><option value="8" selected>8×</option><option value="16">16×</option><option value="32">32×</option><option value="60">60×</option></select></label>
    <input id="timeline" type="range" min="0" max="600" value="0" step="1" aria-label="仿真时间轴">
    <span id="time-label" class="chip">t=0.0 s</span>
    <label>单位 <select id="unit-select"></select></label>
    <label><input id="toggle-waypoint" type="checkbox" checked> 当前航点 W</label>
    <label><input id="toggle-projection" type="checkbox" checked> P 投影点</label>
    <label><input id="toggle-lookahead" type="checkbox" checked> Q 前视点</label>
  </div>
  <div class="layout">
    <section class="panel main-panel"><div class="panel-head"><h2>可拖动 3D 主视图</h2><button id="reset-camera" type="button">恢复视角</button></div><div class="canvas-wrap"><canvas id="scene-3d"></canvas></div><div id="selection-readout" class="readout"></div></section>
    <section class="panel chart-panel"><div class="panel-head"><h2>所选单位运动参数</h2><span class="chip">共享当前帧</span></div><div class="controls"><label><input type="checkbox" data-motion="speed" checked> |V|</label><label><input type="checkbox" data-motion="vx"> Vx</label><label><input type="checkbox" data-motion="vy"> Vy</label><label><input type="checkbox" data-motion="vz"> Vz</label></div><div class="canvas-wrap"><canvas id="motion-chart"></canvas></div><div class="readout">单位：m/s。点击参数可单独显示；竖向虚线表示当前仿真时刻。</div></section>
    <div class="mini-row">
      <section class="panel"><div class="panel-head"><h2>X-Y 俯视图（完整地图）</h2><span class="chip">0–3000 m</span></div><div class="canvas-wrap"><canvas id="view-xy"></canvas></div></section>
      <section class="panel"><div class="panel-head"><h2>X-Z 侧视图</h2><span class="chip">z=-200–300 m</span></div><div class="canvas-wrap"><canvas id="view-xz"></canvas></div></section>
    </div>
  </div>
</main>
<script id="noncontact-demo-data" type="application/json">""" + data_json + """</script>
<script>
(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("noncontact-demo-data").textContent);
  const frames = data.frames || [], guidance = data.guidance_records || [];
  const colors = {"LEADER":"#34d6d1","FOLLOW-1":"#67a8ff","FOLLOW-2":"#8b9dff","FOLLOW-3":"#4dd6a7","MOVING-REF":"#c084fc"};
  const labels = {"LEADER":"编队领航机","FOLLOW-1":"跟随机 1","FOLLOW-2":"跟随机 2","FOLLOW-3":"跟随机 3","MOVING-REF":"移动参考点"};
  const playButton=document.getElementById("play-pause"), rateSelect=document.getElementById("playback-rate"), timeline=document.getElementById("timeline"), timeLabel=document.getElementById("time-label");
  const unitSelect=document.getElementById("unit-select"), readout=document.getElementById("selection-readout");
  const scene3d=document.getElementById("scene-3d"), viewXY=document.getElementById("view-xy"), viewXZ=document.getElementById("view-xz"), chart=document.getElementById("motion-chart");
  const toggles={waypoint:document.getElementById("toggle-waypoint"),projection:document.getElementById("toggle-projection"),lookahead:document.getElementById("toggle-lookahead")};
  let frameIndex=0, playing=false, animationHandle=null, wallAnchor=0, simulationAnchor=0;
  let camera={yaw:-0.78,pitch:0.76,zoom:1.0}, drag=null;
  function currentFrame(){return frames[frameIndex] || frames[0];}
  function selectedId(){return unitSelect.value || "LEADER";}
  function unitById(id,frame=currentFrame()){return (frame.units || []).find(unit => unit.unit_id===id) || null;}
  function resize(canvas){const ratio=Math.max(1,window.devicePixelRatio||1),rect=canvas.getBoundingClientRect(),width=Math.max(1,Math.round(rect.width*ratio)),height=Math.max(1,Math.round(rect.height*ratio));if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}const ctx=canvas.getContext("2d");ctx.setTransform(ratio,0,0,ratio,0,0);return {ctx,width:rect.width,height:rect.height};}
  function projection(canvas,mode){
    const rect=canvas.getBoundingClientRect(),pad=30;
    if(mode==="xy")return point=>({x:pad+point[0]/3000*(rect.width-2*pad),y:rect.height-pad-point[1]/3000*(rect.height-2*pad),depth:0});
    if(mode==="xz")return point=>({x:pad+point[0]/3000*(rect.width-2*pad),y:rect.height-pad-(point[2]+200)/500*(rect.height-2*pad),depth:0});
    const scale=Math.min((rect.width-60)/3300,(rect.height-60)/2300)*camera.zoom,cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),cp=Math.cos(camera.pitch),sp=Math.sin(camera.pitch);
    return point=>{const dx=point[0]-1500,dy=point[1]-1500,dz=point[2]-20,rx=cy*dx-sy*dy,ry=sy*dx+cy*dy;return{x:rect.width/2+rx*scale,y:rect.height/2+(ry*sp-dz*cp)*scale,depth:ry*cp+dz*sp};};
  }
  function line(ctx,points,project,color,width=1,dash=[]){if(points.length<2)return;ctx.save();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();points.forEach((point,index)=>{const p=project(point);if(index===0)ctx.moveTo(p.x,p.y);else ctx.lineTo(p.x,p.y);});ctx.stroke();ctx.restore();}
  function grid(ctx,width,height,project,mode){
    ctx.fillStyle="#07101d";ctx.fillRect(0,0,width,height);ctx.save();ctx.strokeStyle="rgba(72,113,154,.28)";ctx.lineWidth=1;
    if(mode==="xz"){for(let x=0;x<=3000;x+=500)line(ctx,[[x,0,-200],[x,0,300]],project,"rgba(72,113,154,.28)");for(let z=-200;z<=300;z+=100)line(ctx,[[0,0,z],[3000,0,z]],project,"rgba(72,113,154,.28)");line(ctx,[[0,0,0],[3000,0,0]],project,"rgba(57,170,224,.8)",2);}
    else{for(let x=0;x<=3000;x+=500)line(ctx,[[x,0,0],[x,3000,0]],project,"rgba(72,113,154,.28)");for(let y=0;y<=3000;y+=500)line(ctx,[[0,y,0],[3000,y,0]],project,"rgba(72,113,154,.28)");}
    ctx.restore();
  }
  function trail(id){const points=[];for(let index=0;index<=frameIndex;index+=3){const unit=unitById(id,frames[index]);if(unit)points.push(unit.position_m);}return points;}
  function marker(ctx,project,point,color,label,shape="circle"){
    const p=project(point);ctx.save();ctx.fillStyle=color;ctx.strokeStyle="#f6fbff";ctx.lineWidth=1.2;
    if(shape==="diamond"){ctx.beginPath();ctx.moveTo(p.x,p.y-7);ctx.lineTo(p.x+7,p.y);ctx.lineTo(p.x,p.y+7);ctx.lineTo(p.x-7,p.y);ctx.closePath();}
    else if(shape==="square"){ctx.beginPath();ctx.rect(p.x-6,p.y-6,12,12);}
    else{ctx.beginPath();ctx.arc(p.x,p.y,5.5,0,Math.PI*2);}
    ctx.fill();ctx.stroke();ctx.fillStyle="#e5eefb";ctx.font="11px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(label,p.x+9,p.y-8);ctx.restore();
  }
  function drawReferenceMarkers(ctx,project){
    if(selectedId()!=="LEADER")return;const record=guidance[frameIndex];if(!record)return;
    if(toggles.waypoint.checked)marker(ctx,project,record.active_waypoint_m,"#f59e0b","W","square");
    if(toggles.projection.checked){line(ctx,[unitById("LEADER").position_m,record.projection_point_m],project,"#22d3ee",1.5,[4,3]);marker(ctx,project,record.projection_point_m,"#22d3ee","P");}
    if(toggles.lookahead.checked){line(ctx,[unitById("LEADER").position_m,record.lookahead_point_m],project,"#facc15",2);marker(ctx,project,record.lookahead_point_m,"#facc15","Q","diamond");}
  }
  function drawScene(canvas,mode){
    const sized=resize(canvas),ctx=sized.ctx,project=projection(canvas,mode);grid(ctx,sized.width,sized.height,project,mode);
    line(ctx,data.route.waypoints_m,project,"rgba(75,226,168,.72)",2,[7,5]);
    Object.keys(colors).forEach(id=>line(ctx,trail(id),project,colors[id]+"66",1.6));
    drawReferenceMarkers(ctx,project);
    const units=(currentFrame().units||[]).slice().sort((a,b)=>project(a.position_m).depth-project(b.position_m).depth);
    units.forEach(unit=>marker(ctx,project,unit.position_m,colors[unit.unit_id],labels[unit.unit_id],unit.unit_id==="MOVING-REF"?"diamond":"circle"));
  }
  function motionValue(unit,key){if(key==="speed")return unit.speed_mps;const index={vx:0,vy:1,vz:2}[key];return unit.velocity_mps[index];}
  function drawChart(){
    const sized=resize(chart),ctx=sized.ctx,w=sized.width,h=sized.height;ctx.fillStyle="#07101d";ctx.fillRect(0,0,w,h);
    const keys=Array.from(document.querySelectorAll("[data-motion]")).filter(input=>input.checked).map(input=>input.dataset.motion);
    const palette={speed:"#34d6d1",vx:"#67a8ff",vy:"#facc15",vz:"#c084fc"},pad={l:52,r:16,t:30,b:38},values=[];
    keys.forEach(key=>frames.forEach(frame=>{const unit=unitById(selectedId(),frame);if(unit)values.push(motionValue(unit,key));}));
    let min=values.length?Math.min(0,...values):-1,max=values.length?Math.max(0,...values):1;if(!(max>min)){min-=1;max+=1;}const span=max-min,x=t=>pad.l+t/data.duration_s*(w-pad.l-pad.r),y=v=>h-pad.b-(v-min)/span*(h-pad.t-pad.b);
    ctx.strokeStyle="rgba(72,113,154,.35)";ctx.fillStyle="#8fa8c8";ctx.font="10px Segoe UI";for(let i=0;i<=4;i++){const yy=pad.t+i*(h-pad.t-pad.b)/4;ctx.beginPath();ctx.moveTo(pad.l,yy);ctx.lineTo(w-pad.r,yy);ctx.stroke();ctx.fillText((max-i*span/4).toFixed(1),5,yy+3);const xx=pad.l+i*(w-pad.l-pad.r)/4;ctx.beginPath();ctx.moveTo(xx,pad.t);ctx.lineTo(xx,h-pad.b);ctx.stroke();ctx.fillText((i*data.duration_s/4).toFixed(0),xx-8,h-15);}
    keys.forEach((key,keyIndex)=>{ctx.strokeStyle=palette[key];ctx.lineWidth=1.8;ctx.beginPath();frames.forEach((frame,index)=>{const unit=unitById(selectedId(),frame),px=x(frame.time_s),py=y(motionValue(unit,key));if(index===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);});ctx.stroke();ctx.fillStyle=palette[key];ctx.fillText(key==="speed"?"|V|":key.toUpperCase(),pad.l+keyIndex*55,16);});
    const now=x(currentFrame().time_s);ctx.strokeStyle="rgba(229,238,251,.75)";ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(now,pad.t);ctx.lineTo(now,h-pad.b);ctx.stroke();ctx.setLineDash([]);
  }
  function updateReadout(){
    const unit=unitById(selectedId()),record=guidance[frameIndex],position=unit.position_m.map(value=>Number(value).toFixed(1)).join(", "),speed=Number(unit.speed_mps).toFixed(2);
    let extra=selectedId()==="LEADER"&&record?"\\n路径：P 偏差 "+record.cross_track_distance_m.toFixed(2)+" m · P→Q "+record.realized_lookahead_m.toFixed(1)+" m · 当前航点 "+(record.active_waypoint_index+1)+"/"+data.route.waypoints_m.length:"\\n模式：预设松散跟随，无独立 P/Q";
    if(selectedId()==="MOVING-REF")extra="\\n模式：预设移动参考点";
    readout.textContent=labels[selectedId()]+" · 坐标 ("+position+") m · 速度 "+speed+" m/s"+extra;
  }
  function render(){timeline.value=String(frameIndex);timeLabel.textContent="t="+Number(currentFrame().time_s).toFixed(1)+" s";drawScene(scene3d,"3d");drawScene(viewXY,"xy");drawScene(viewXZ,"xz");drawChart();updateReadout();}
  function stop(){playing=false;if(animationHandle!==null)cancelAnimationFrame(animationHandle);animationHandle=null;playButton.textContent="播放";}
  function tick(now){if(!playing)return;const target=simulationAnchor+(now-wallAnchor)/1000*Number(rateSelect.value);while(frameIndex+1<frames.length&&frames[frameIndex+1].time_s<=target+1e-9)frameIndex++;render();if(frameIndex>=frames.length-1){stop();return;}animationHandle=requestAnimationFrame(tick);}
  playButton.addEventListener("click",()=>{if(playing){stop();return;}if(frameIndex>=frames.length-1)frameIndex=0;playing=true;wallAnchor=performance.now();simulationAnchor=currentFrame().time_s;playButton.textContent="暂停";animationHandle=requestAnimationFrame(tick);});
  timeline.addEventListener("input",()=>{stop();frameIndex=Number(timeline.value)||0;render();});rateSelect.addEventListener("change",()=>{if(playing){wallAnchor=performance.now();simulationAnchor=currentFrame().time_s;}});
  Object.values(toggles).forEach(toggle=>toggle.addEventListener("change",render));document.querySelectorAll("[data-motion]").forEach(input=>input.addEventListener("change",drawChart));
  (frames[0].units||[]).forEach(unit=>{const option=document.createElement("option");option.value=unit.unit_id;option.textContent=labels[unit.unit_id];unitSelect.appendChild(option);});unitSelect.value="LEADER";unitSelect.addEventListener("change",render);
  document.getElementById("reset-camera").addEventListener("click",()=>{camera={yaw:-0.78,pitch:0.76,zoom:1.0};render();});
  scene3d.addEventListener("pointerdown",event=>{drag={x:event.clientX,y:event.clientY,yaw:camera.yaw,pitch:camera.pitch};scene3d.setPointerCapture(event.pointerId);});
  scene3d.addEventListener("pointermove",event=>{if(!drag)return;camera.yaw=drag.yaw+(event.clientX-drag.x)*.006;camera.pitch=Math.max(.15,Math.min(1.35,drag.pitch+(event.clientY-drag.y)*.006));render();});
  scene3d.addEventListener("pointerup",()=>{drag=null;});scene3d.addEventListener("pointercancel",()=>{drag=null;});
  scene3d.addEventListener("wheel",event=>{event.preventDefault();camera.zoom=Math.max(.55,Math.min(2.4,camera.zoom*Math.exp(-event.deltaY*.001)));render();},{passive:false});
  window.addEventListener("resize",render);timeline.max=String(Math.max(0,frames.length-1));render();
})();
</script>
</body>
</html>
"""


def write_demo(output_path: Path = OUTPUT_PATH) -> Path:
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html(build_payload()), encoding="utf-8")
    return target


def main() -> int:
    output = write_demo()
    print(json.dumps({"output": str(output), "frames": 601, "duration_s": DURATION_S}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
