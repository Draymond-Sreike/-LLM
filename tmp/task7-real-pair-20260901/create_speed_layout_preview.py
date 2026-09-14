"""Create an independent Task 7 replay page with a friendly-speed chart.

The source replay is treated as an immutable artifact.  This module reads its
embedded replay payload, derives friendly total-speed series, and writes a new
HTML copy with a changed layout and an additional Canvas chart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parent
SOURCE_HTML = (
    EXPERIMENT_ROOT
    / "cross_medium_handoff_runs"
    / "20260910-131312"
    / "chapter4-20260824-fa243f81fd74"
    / "chapter4_replay.html"
)
SOURCE_MANIFEST = SOURCE_HTML.with_name("manifest.json")
SOURCE_CONTROLS = SOURCE_HTML.with_name("cross_medium_controls.json")
REPLAY_PAYLOAD_RE = re.compile(
    r'(<script\b[^>]*\bid=["\']task7-replay-data["\'][^>]*>)(.*?)(</script>)',
    re.IGNORECASE | re.DOTALL,
)


MOTION_PARAMETER_DEFINITIONS = (
    {
        "key": "speed_norm",
        "label": "|V|",
        "unit": "m/s",
        "group": "世界系速度",
        "source": "frame_velocity",
        "kind": "norm",
        "color": "#35d4d4",
        "default_checked": True,
    },
    {
        "key": "world_vx",
        "label": "Vx",
        "unit": "m/s",
        "group": "世界系速度",
        "source": "frame_velocity",
        "component_index": 0,
        "kind": "component",
        "color": "#60a5fa",
        "default_checked": False,
    },
    {
        "key": "world_vy",
        "label": "Vy",
        "unit": "m/s",
        "group": "世界系速度",
        "source": "frame_velocity",
        "component_index": 1,
        "kind": "component",
        "color": "#22c55e",
        "default_checked": False,
    },
    {
        "key": "world_vz",
        "label": "Vz",
        "unit": "m/s",
        "group": "世界系速度",
        "source": "frame_velocity",
        "component_index": 2,
        "kind": "component",
        "color": "#5ee28c",
        "default_checked": False,
    },
    {
        "key": "body_u",
        "label": "u",
        "unit": "m/s",
        "group": "机体系速度",
        "source_field": "body_velocity_after_mps",
        "component_index": 0,
        "kind": "component",
        "color": "#a78bfa",
        "default_checked": False,
    },
    {
        "key": "body_v",
        "label": "v",
        "unit": "m/s",
        "group": "机体系速度",
        "source_field": "body_velocity_after_mps",
        "component_index": 1,
        "kind": "component",
        "color": "#f472b6",
        "default_checked": False,
    },
    {
        "key": "body_w",
        "label": "w",
        "unit": "m/s",
        "group": "机体系速度",
        "source_field": "body_velocity_after_mps",
        "component_index": 2,
        "kind": "component",
        "color": "#facc15",
        "default_checked": False,
    },
    {
        "key": "body_p",
        "label": "p",
        "unit": "rad/s",
        "group": "机体系角速度",
        "source_field": "body_rates_after_radps",
        "component_index": 0,
        "kind": "component",
        "color": "#fb923c",
        "default_checked": False,
    },
    {
        "key": "body_q",
        "label": "q",
        "unit": "rad/s",
        "group": "机体系角速度",
        "source_field": "body_rates_after_radps",
        "component_index": 1,
        "kind": "component",
        "color": "#38bdf8",
        "default_checked": False,
    },
    {
        "key": "body_r",
        "label": "r",
        "unit": "rad/s",
        "group": "机体系角速度",
        "source_field": "body_rates_after_radps",
        "component_index": 2,
        "kind": "component",
        "color": "#4ade80",
        "default_checked": False,
    },
    {
        "key": "linear_acceleration_norm",
        "label": "线加速度 |a|",
        "unit": "m/s²",
        "group": "合成加速度",
        "source_field": "acceleration_after_mps2",
        "kind": "norm",
        "color": "#e879f9",
        "default_checked": False,
    },
    {
        "key": "angular_acceleration_norm",
        "label": "角加速度 |α|",
        "unit": "rad/s²",
        "group": "合成加速度",
        "source_field": "angular_acceleration_after_radps2",
        "kind": "norm",
        "color": "#f87171",
        "default_checked": False,
    },
    {
        "key": "cross_track_distance",
        "label": "横向路径误差",
        "unit": "m",
        "group": "路径跟踪",
        "source_path": ("reference", "cross_track_distance_m"),
        "kind": "scalar",
        "color": "#facc15",
        "default_checked": False,
    },
)


MOTION_PARAMETER_CONTROL_HTML = r'''
          <div id="motion-parameter-controls" class="motion-parameter-controls" role="group" aria-label="运动参数显示选择">
            <div class="motion-controls-head"><strong>勾选要显示的参数</strong><span>默认显示 |V|；线/角加速度为三轴合成模长</span></div>
            <div class="motion-parameter-grid">
              <div class="motion-parameter-group"><span class="motion-parameter-group-title">世界系速度</span><label><input type="checkbox" data-motion-key="speed_norm" checked> |V|</label><label><input type="checkbox" data-motion-key="world_vx"> Vx</label><label><input type="checkbox" data-motion-key="world_vy"> Vy</label><label><input type="checkbox" data-motion-key="world_vz"> Vz</label></div>
              <div class="motion-parameter-group"><span class="motion-parameter-group-title">机体系速度</span><label><input type="checkbox" data-motion-key="body_u"> u</label><label><input type="checkbox" data-motion-key="body_v"> v</label><label><input type="checkbox" data-motion-key="body_w"> w</label></div>
              <div class="motion-parameter-group"><span class="motion-parameter-group-title">机体系角速度</span><label><input type="checkbox" data-motion-key="body_p"> p</label><label><input type="checkbox" data-motion-key="body_q"> q</label><label><input type="checkbox" data-motion-key="body_r"> r</label></div>
              <div class="motion-parameter-group"><span class="motion-parameter-group-title">合成加速度</span><label><input type="checkbox" data-motion-key="linear_acceleration_norm"> 线加速度 |a|</label><label><input type="checkbox" data-motion-key="angular_acceleration_norm"> 角加速度 |α|</label></div>
              <div class="motion-parameter-group"><span class="motion-parameter-group-title">路径跟踪</span><label><input type="checkbox" data-motion-key="cross_track_distance"> 横向路径误差</label></div>
            </div>
          </div>
'''


LOS_Q_GUIDANCE_NOTE_HTML = r'''
        <div class="hint los-q-guidance-note">青色 P 是当前位置在三维 A* 折线上的投影；黄色 Q 前视点（真实控制目标）沿路径向前滚动。参数区可勾选“横向路径误差”查看无人距离 A* 折线的实际偏差。</div>
'''


SPEED_LAYOUT_STYLE = r"""
<style id="speed-layout-style">
  .speed-layout {
    display:grid;
    grid-template-columns:minmax(0,1.28fr) minmax(360px,.82fr);
    grid-template-rows:auto auto;
    grid-template-areas:"scene speed" "mini mini";
    gap:14px;
    align-items:stretch;
    min-height:0;
  }
  .speed-layout > .speed-scene-panel { grid-area:scene; min-width:0; min-height:0; display:flex; flex-direction:column; }
  .speed-layout > .speed-curve-panel { grid-area:speed; min-width:0; min-height:0; display:flex; flex-direction:column; }
  .speed-layout > .speed-mini-row { grid-area:mini; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; min-width:0; min-height:0; }
  .speed-layout .speed-mini-panel { min-width:0; min-height:0; display:flex; flex-direction:column; }
  .speed-layout .speed-scene-panel .canvas-wrap { flex:1 1 auto; height:min(58vh,640px); min-height:360px; }
  .speed-layout .speed-mini-panel .canvas-wrap { flex:1 1 auto; height:clamp(300px,42vh,440px); min-height:300px; }
  .speed-layout #scene-3d { height:100%; min-height:0; }
  .speed-layout #view-xy { width:100%; height:100%; aspect-ratio:auto; }
  .layout.speed-layout > section.speed-scene-panel { display:flex; flex-direction:column; }
  .layout.speed-layout > section.speed-scene-panel .canvas-wrap { flex:1 1 auto; }
  .layout.speed-layout > section.speed-curve-panel { display:flex; flex-direction:column; }
  .layout.speed-layout > div.speed-mini-row > section.speed-mini-panel { display:flex; flex-direction:column; }
  .layout.speed-layout > div.speed-mini-row > section.speed-mini-panel .canvas-wrap { flex:1 1 auto; }
  .speed-layout .mini-canvas { height:100%; min-height:0; }
  .speed-chart-wrap { position:relative; flex:1 1 auto; min-height:0; background:#09111f; }
  #speed-chart { display:block; width:100%; height:100%; min-height:0; }
  .motion-parameter-controls { padding:8px 12px 10px; border-bottom:1px solid var(--line); background:rgba(7,14,27,.42); }
  .motion-controls-head { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 12px; margin-bottom:7px; color:var(--muted); font-size:11px; }
  .motion-controls-head strong { color:var(--text); font-size:12px; }
  .motion-parameter-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:6px 10px; }
  .motion-parameter-group { display:flex; flex-wrap:wrap; align-items:center; gap:5px 9px; min-width:0; }
  .motion-parameter-group-title { flex:0 0 100%; color:var(--muted); font-size:11px; }
  .motion-parameter-group label { display:inline-flex; align-items:center; gap:3px; color:var(--text); font-size:12px; white-space:nowrap; }
  .motion-parameter-group input { margin:0; accent-color:var(--cyan); }
  .motion-parameter-group label.motion-unavailable { color:#64748b; text-decoration:line-through; }
  .speed-curve-note { padding:8px 12px 10px; border-top:1px solid var(--line); color:var(--muted); font-size:12px; }
  .speed-runtime-sink { display:none; }
  @media (max-width:1100px) {
    .speed-layout { grid-template-columns:minmax(0,1.15fr) minmax(320px,.85fr); }
    .motion-parameter-grid { grid-template-columns:repeat(3,minmax(0,1fr)); }
  }
  @media (max-width:900px) {
    .speed-layout { grid-template-columns:1fr; grid-template-rows:auto auto auto; grid-template-areas:"scene" "mini" "speed"; }
    .speed-layout .speed-scene-panel .canvas-wrap { height:58vh; min-height:390px; }
    .speed-layout .speed-mini-panel .canvas-wrap { height:clamp(260px,42vh,380px); min-height:260px; }
    #speed-chart { min-height:0; }
  }
  @media (max-width:560px) {
    .speed-layout > .speed-mini-row { grid-template-columns:1fr; }
    .speed-layout .speed-mini-panel .canvas-wrap { height:320px; min-height:320px; }
    .motion-parameter-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  }
</style>
"""


SPEED_LAYOUT_HTML = r"""
    <div class="layout speed-layout">
      <section class="panel speed-scene-panel">
        <div class="panel-head"><h2>可拖动 3D 主视图</h2><button id="reset-camera" type="button">恢复视角</button></div>
        <div class="canvas-wrap"><canvas id="scene-3d" aria-label="Task 7 可拖动三维动态回放"></canvas></div>
        <div class="hint">3D：拖动旋转、滚轮缩放；播放不会自动改变视角。点击单位仍可读取当前帧信息；左下两张投影视图和右侧曲线共享同一个 <code>currentFrame</code>。</div>
        {OPTIONAL_LOS_Q_GUIDANCE_NOTE}
      </section>
      <section class="panel speed-curve-panel">
        <div class="panel-head"><h2>运动参数—时间曲线</h2><span class="small">共享 currentFrame</span></div>
        {MOTION_PARAMETER_CONTROL_HTML}
        <div class="speed-chart-wrap"><canvas id="speed-chart" aria-label="我方无人机总速度随仿真时间变化的曲线"></canvas></div>
        <div class="speed-curve-note">世界系速度 V 和机体系速度 u/v/w 的单位为 m/s，p/q/r 的单位为 rad/s；线加速度 |a|、角加速度 |α| 是三轴合成模长，横向路径误差单位为 m。缺失或无效记录保留为空，不补零；混合单位同时勾选时仅作趋势显示。</div>
      </section>
      <div class="speed-mini-row">
        <section class="panel speed-mini-panel">
          <div class="panel-head"><h2>同步 X-Y 俯视图</h2><button id="reset-xy-camera" type="button" title="恢复完整地图范围">恢复视角</button></div>
          <div class="canvas-wrap"><canvas id="view-xy" class="mini-canvas" aria-label="Task 7 X-Y 俯视动态回放"></canvas></div>
        </section>
        <section class="panel speed-mini-panel">
          <div class="panel-head"><h2>同步 X-Z 侧视图</h2><span class="small">共享 currentFrame</span></div>
          <div class="canvas-wrap"><canvas id="view-xz" class="mini-canvas" aria-label="Task 7 X-Z 侧视动态回放"></canvas></div>
        </section>
      </div>
    </div>
    <div class="speed-runtime-sink" hidden aria-hidden="true">
      <div id="selection"></div>
      <span id="snapshot-label"></span>
      <span id="termination-label"></span>
      <span id="event-label"></span>
      <span id="route-count"></span>
      <span id="event-count"></span>
      <pre id="route-audit"></pre>
      <pre id="artifact-audit"></pre>
    </div>
"""


SPEED_CHART_JS_TEMPLATE = r"""
    const motionSeries = JSON.parse(document.getElementById("task7-motion-series").textContent);
    const speedChart = document.getElementById("speed-chart");
    const motionControls = Array.from(document.querySelectorAll("[data-motion-key]"));

    function motionPoint(point) {
      if (!point || point.value === null || point.value === undefined) return null;
      const time = Number(point.time_s), value = Number(point.value);
      return Number.isFinite(time) && Number.isFinite(value) ? { time, value } : null;
    }

    function motionDefinition(key) {
      return (Array.isArray(motionSeries.definitions) ? motionSeries.definitions : []).find(definition => definition.key === key) || null;
    }

    function motionAvailable(key) {
      return (Array.isArray(motionSeries.series) ? motionSeries.series : []).some(series => {
        return series.key === key && (Array.isArray(series.points) ? series.points : []).some(point => motionPoint(point));
      });
    }

    function syncMotionControls() {
      motionControls.forEach(input => {
        const available = motionAvailable(input.dataset.motionKey);
        input.disabled = !available;
        const label = input.closest("label");
        if (label) label.classList.toggle("motion-unavailable", !available);
        if (!available) input.checked = false;
      });
    }

    function selectedMotionKeys() {
      return new Set(motionControls.filter(input => input.checked && !input.disabled).map(input => input.dataset.motionKey));
    }

    function formatMotionValue(value, span) {
      const magnitude = Math.abs(span);
      return value.toFixed(magnitude < 1 ? 2 : magnitude < 10 ? 1 : 0);
    }

    function drawSpeedChart() {
      if (!speedChart) return;
      const {ctx, width, height} = resizeCanvas(speedChart);
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#09111f";
      ctx.fillRect(0, 0, width, height);
      const allSeries = Array.isArray(motionSeries.series) ? motionSeries.series : [];
      const selectedKeys = selectedMotionKeys();
      const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)));
      const visiblePoints = visibleSeries.flatMap(series => (Array.isArray(series.points) ? series.points : []).map(motionPoint).filter(Boolean));
      const legendColumns = width >= 420 ? 2 : 1;
      const legendRows = Math.max(1, Math.ceil(visibleSeries.length / legendColumns));
      const padding = {left:62, right:18, top:Math.max(48, 24 + legendRows * 16), bottom:44};
      const plot = {
        left:padding.left,
        top:padding.top,
        right:Math.max(padding.left + 80, width - padding.right),
        bottom:Math.max(padding.top + 80, height - padding.bottom),
      };
      plot.width = plot.right - plot.left;
      plot.height = plot.bottom - plot.top;
      const frames = Array.isArray(data.frames) ? data.frames : [];
      const frameTimes = frames.map(frame => Number(frame.time_s)).filter(Number.isFinite);
      const allTimes = frameTimes.length ? frameTimes : visiblePoints.map(point => point.time);
      let timeMin = allTimes.length ? Math.min(...allTimes) : 0;
      let timeMax = allTimes.length ? Math.max(...allTimes) : 1;
      if (!(timeMax > timeMin)) timeMax = timeMin + 1;
      let valueMin = visiblePoints.length ? Math.min(...visiblePoints.map(point => point.value)) : 0;
      let valueMax = visiblePoints.length ? Math.max(...visiblePoints.map(point => point.value)) : 1;
      if (valueMin > 0) valueMin = 0;
      if (valueMax < 0) valueMax = 0;
      if (!(valueMax > valueMin)) {
        const delta = Math.max(1, Math.abs(valueMax) * .1);
        valueMin -= delta;
        valueMax += delta;
      } else {
        const paddingValue = (valueMax - valueMin) * .08;
        valueMin -= paddingValue;
        valueMax += paddingValue;
      }
      const valueSpan = valueMax - valueMin;
      const xOf = value => plot.left + (value - timeMin) / (timeMax - timeMin) * plot.width;
      const yOf = value => plot.bottom - (value - valueMin) / valueSpan * plot.height;

      ctx.save();
      ctx.strokeStyle = rgba(colors.grid, .72);
      ctx.lineWidth = 1;
      ctx.strokeRect(plot.left, plot.top, plot.width, plot.height);
      ctx.font = "10px Segoe UI,Microsoft YaHei,sans-serif";
      ctx.fillStyle = colors.muted;
      for (let index = 0; index <= 4; index += 1) {
        const fraction = index / 4;
        const y = plot.bottom - fraction * plot.height;
        ctx.strokeStyle = rgba(colors.grid, .48);
        ctx.beginPath(); ctx.moveTo(plot.left, y); ctx.lineTo(plot.right, y); ctx.stroke();
        const value = valueMin + valueSpan * fraction;
        ctx.fillStyle = colors.muted;
        ctx.fillText(formatMotionValue(value, valueSpan), 8, y + 3);
      }
      for (let index = 0; index <= 4; index += 1) {
        const fraction = index / 4;
        const x = plot.left + fraction * plot.width;
        ctx.strokeStyle = rgba(colors.grid, .38);
        ctx.beginPath(); ctx.moveTo(x, plot.top); ctx.lineTo(x, plot.bottom); ctx.stroke();
        ctx.fillStyle = colors.muted;
        ctx.fillText((timeMin + (timeMax - timeMin) * fraction).toFixed(1), x - 12, plot.bottom + 17);
      }
      ctx.fillStyle = colors.muted;
      ctx.fillText("运动参数原始值", 8, 20);
      ctx.fillText("仿真时间 / s", Math.max(plot.left, plot.right - 76), height - 8);

      const visibleUnitIds = new Set(visibleSeries.map(series => String(series.unit_id || "")));
      visibleSeries.forEach((series, seriesIndex) => {
        const definition = motionDefinition(String(series.key)) || {};
        const color = definition.color || "#35d4d4";
        let segment = [];
        const flush = () => {
          if (segment.length >= 2) {
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.moveTo(segment[0].x, segment[0].y);
            segment.slice(1).forEach(point => ctx.lineTo(point.x, point.y));
            ctx.stroke();
          } else if (segment.length === 1) {
            ctx.fillStyle = color;
            ctx.beginPath(); ctx.arc(segment[0].x, segment[0].y, 2.5, 0, Math.PI * 2); ctx.fill();
          }
          segment = [];
        };
        (Array.isArray(series.points) ? series.points : []).forEach(point => {
          const usable = motionPoint(point);
          if (!usable) { flush(); return; }
          segment.push({x:xOf(usable.time), y:yOf(usable.value)});
        });
        flush();
        const legendX = plot.left + (seriesIndex % legendColumns) * Math.max(140, plot.width / legendColumns);
        const legendY = 20 + Math.floor(seriesIndex / legendColumns) * 16;
        ctx.strokeStyle = color; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(legendX, legendY - 3); ctx.lineTo(legendX + 18, legendY - 3); ctx.stroke();
        ctx.fillStyle = colors.text; ctx.font = "10px Segoe UI,Microsoft YaHei,sans-serif";
        const unitPrefix = visibleUnitIds.size > 1 && series.unit_id ? `${series.unit_id} · ` : "";
        ctx.fillText(`${unitPrefix}${series.label || definition.label || series.key || "参数"}`, legendX + 23, legendY);
        const current = motionPoint(series.points && series.points[frameIndex]);
        if (current) {
          ctx.fillStyle = color;
          ctx.beginPath(); ctx.arc(xOf(current.time), yOf(current.value), 4, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = colors.text; ctx.lineWidth = 1;
          ctx.stroke();
        }
      });

      const currentTime = Number(currentFrame()?.time_s);
      if (Number.isFinite(currentTime)) {
        const currentX = xOf(currentTime);
        ctx.strokeStyle = rgba(colors.text, .68); ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(currentX, plot.top); ctx.lineTo(currentX, plot.bottom); ctx.stroke();
        ctx.setLineDash([]);
      }
      if (!visiblePoints.length) {
        ctx.fillStyle = colors.muted;
        ctx.font = "13px Segoe UI,Microsoft YaHei,sans-serif";
        ctx.fillText(selectedKeys.size ? "所选参数暂无可用记录" : "请至少勾选一个参数", plot.left + 18, plot.top + 30);
      }
      ctx.restore();
    }
    motionControls.forEach(input => input.addEventListener("change", drawSpeedChart));
    syncMotionControls();
"""


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _speed_from_velocity(value: Any) -> float | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    components = [_finite_number(component) for component in value[:3]]
    if any(component is None for component in components):
        return None
    return math.sqrt(sum(component * component for component in components if component is not None))


def build_speed_series(payload: dict[str, Any]) -> dict[str, Any]:
    """Build one norm-speed series per friendly unit, preserving missing data."""

    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("replay payload does not contain a frames list")

    friendly_ids: list[str] = []
    frame_units: list[dict[str, dict[str, Any]]] = []
    for frame in frames:
        units = frame.get("units", []) if isinstance(frame, dict) else []
        by_id: dict[str, dict[str, Any]] = {}
        if isinstance(units, list):
            for unit in units:
                if not isinstance(unit, dict) or unit.get("side") != "friendly":
                    continue
                raw_unit_id = unit.get("unit_id")
                if raw_unit_id is None:
                    continue
                unit_id = str(raw_unit_id)
                if unit_id not in friendly_ids:
                    friendly_ids.append(unit_id)
                by_id[unit_id] = unit
        frame_units.append(by_id)

    series: list[dict[str, Any]] = []
    missing_value_count = 0
    available_point_count = 0
    for unit_id in friendly_ids:
        points: list[dict[str, Any]] = []
        for frame, units in zip(frames, frame_units):
            time_s = _finite_number(frame.get("time_s")) if isinstance(frame, dict) else None
            unit = units.get(unit_id)
            speed_mps = _speed_from_velocity(unit.get("velocity_mps")) if unit else None
            if speed_mps is None:
                missing_value_count += 1
            else:
                available_point_count += 1
            points.append({"time_s": time_s, "speed_mps": speed_mps})
        series.append({"unit_id": unit_id, "points": points})

    return {
        "series": series,
        "missing_value_count": missing_value_count,
        "available_point_count": available_point_count,
    }


def _vector_component(value: Any, index: int) -> float | None:
    if not isinstance(value, (list, tuple)) or len(value) <= index:
        return None
    return _finite_number(value[index])


def _vector_norm(value: Any) -> float | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    components = [_vector_component(value, index) for index in range(3)]
    if any(component is None for component in components):
        return None
    return math.sqrt(sum(component * component for component in components if component is not None))


def _motion_value(value: Any, definition: dict[str, Any]) -> float | None:
    if definition["kind"] == "scalar":
        return _finite_number(value)
    if definition["kind"] == "norm":
        return _vector_norm(value)
    return _vector_component(value, int(definition["component_index"]))


def _value_at_path(value: Any, path: tuple[str, ...]) -> Any:
    current = value
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _frame_index_for_time(frame_times: list[float | None], target_time: float) -> int | None:
    candidates = [
        (index, abs(frame_time - target_time))
        for index, frame_time in enumerate(frame_times)
        if frame_time is not None
    ]
    if not candidates:
        return None
    index, distance = min(candidates, key=lambda candidate: candidate[1])
    return index if math.isclose(distance, 0.0, rel_tol=1e-9, abs_tol=1e-7) else None


def _public_motion_definitions() -> list[dict[str, Any]]:
    public_keys = ("key", "label", "unit", "group", "color", "default_checked")
    return [
        {key: definition[key] for key in public_keys}
        for definition in MOTION_PARAMETER_DEFINITIONS
    ]


def build_motion_series(
    payload: dict[str, Any],
    control_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build selectable motion series while preserving control-step alignment and gaps."""

    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("replay payload does not contain a frames list")
    if not isinstance(control_records, list):
        raise ValueError("control records must be a list")

    friendly_ids: list[str] = []
    frame_units: list[dict[str, dict[str, Any]]] = []
    frame_times: list[float | None] = []
    for frame in frames:
        frame_times.append(_finite_number(frame.get("time_s")) if isinstance(frame, dict) else None)
        units = frame.get("units", []) if isinstance(frame, dict) else []
        by_id: dict[str, dict[str, Any]] = {}
        if isinstance(units, list):
            for unit in units:
                if not isinstance(unit, dict) or unit.get("side") != "friendly":
                    continue
                raw_unit_id = unit.get("unit_id")
                if raw_unit_id is None:
                    continue
                unit_id = str(raw_unit_id)
                if unit_id not in friendly_ids:
                    friendly_ids.append(unit_id)
                by_id[unit_id] = unit
        frame_units.append(by_id)

    series: list[dict[str, Any]] = []
    missing_value_count = 0
    available_point_count = 0
    unmatched_control_count = 0

    aligned_controls: dict[str, dict[int, dict[str, Any]]] = {}
    for record in control_records:
        if not isinstance(record, dict) or record.get("unit_id") is None:
            continue
        time_s = _finite_number(record.get("time_s"))
        dt_s = _finite_number(record.get("dt_s"))
        if time_s is None or dt_s is None:
            unmatched_control_count += 1
            continue
        frame_index = _frame_index_for_time(frame_times, time_s + dt_s)
        if frame_index is None:
            unmatched_control_count += 1
            continue
        unit_id = str(record["unit_id"])
        aligned_controls.setdefault(unit_id, {})[frame_index] = record

    for definition in MOTION_PARAMETER_DEFINITIONS:
        for unit_id in friendly_ids:
            if definition.get("source") == "frame_velocity":
                values = [
                    _motion_value(
                        units.get(unit_id, {}).get("velocity_mps"),
                        definition,
                    )
                    for units in frame_units
                ]
            else:
                values = [None] * len(frames)
                for frame_index, record in aligned_controls.get(unit_id, {}).items():
                    source_path = definition.get("source_path")
                    if source_path is not None:
                        source_value = _value_at_path(record, tuple(source_path))
                    else:
                        source_value = record.get(str(definition["source_field"]))
                    values[frame_index] = _motion_value(source_value, definition)

            points = [
                {"time_s": frame_time, "value": value}
                for frame_time, value in zip(frame_times, values)
            ]
            available_point_count += sum(value is not None for value in values)
            missing_value_count += sum(value is None for value in values)
            series.append(
                {
                    "key": definition["key"],
                    "label": definition["label"],
                    "unit": definition["unit"],
                    "group": definition["group"],
                    "unit_id": unit_id,
                    "points": points,
                }
            )

    control_unit_ids: list[str] = []
    for record in control_records:
        if not isinstance(record, dict) or record.get("unit_id") is None:
            continue
        unit_id = str(record["unit_id"])
        if unit_id not in control_unit_ids:
            control_unit_ids.append(unit_id)

    return {
        "definitions": _public_motion_definitions(),
        "series": series,
        "friendly_unit_count": len(friendly_ids),
        "control_record_count": len(control_records),
        "control_unit_ids": control_unit_ids,
        "unmatched_control_count": unmatched_control_count,
        "missing_value_count": missing_value_count,
        "available_point_count": available_point_count,
    }


def load_control_records(path: Path) -> list[dict[str, Any]]:
    """Load the optional same-run control log without inventing absent values."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("control JSON must contain a list")
    return raw


def extract_replay_payload(html: str) -> dict[str, Any]:
    """Extract the original embedded replay JSON without rewriting its text."""

    matches = list(REPLAY_PAYLOAD_RE.finditer(html))
    if len(matches) != 1:
        raise ValueError(f"expected one task7-replay-data script, found {len(matches)}")
    try:
        payload = json.loads(matches[0].group(2))
    except json.JSONDecodeError as exc:
        raise ValueError("task7-replay-data is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("task7-replay-data must be a JSON object")
    return payload


def _payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _versioned_path(path: Path) -> Path:
    if not path.exists():
        return path
    for version in range(2, 10000):
        candidate = path.with_name(f"{path.stem}_v{version}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"could not find an unused version for {path}")


def transform_html(
    source_path: Path,
    output_path: Path | None = None,
    controls_path: Path | None = None,
) -> dict[str, Any]:
    """Write a versioned layout copy and return its audit values."""

    source_path = Path(source_path)
    source_html = source_path.read_text(encoding="utf-8")
    source_payload = extract_replay_payload(source_html)
    control_path = Path(controls_path) if controls_path is not None else source_path.with_name("cross_medium_controls.json")
    control_records = load_control_records(control_path) if control_path.is_file() else []
    motion_series = build_motion_series(source_payload, control_records)
    target = Path(output_path) if output_path is not None else source_path.with_name("chapter4_replay_speed_layout.html")
    target = _versioned_path(target)

    output_html = source_html
    output_html = re.sub(
        r"<title>.*?</title>",
        "<title>Task 7 · 运动参数曲线回放</title>",
        output_html,
        count=1,
        flags=re.DOTALL,
    )
    output_html = re.sub(
        r'(<div class="subtitle">).*?(</div>)',
        r'\1Task 7 独立运动参数曲线回放：左侧三视图，右列按勾选项显示已有运动参数；三视图和曲线共享 <code>currentFrame</code>。\2',
        output_html,
        count=1,
        flags=re.DOTALL,
    )

    layout_start = output_html.find('    <div class="layout">')
    footer_start = output_html.find('    <div class="footer-note">', layout_start)
    if layout_start < 0 or footer_start < 0:
        raise ValueError("source replay layout markers are missing")
    optional_los_note = LOS_Q_GUIDANCE_NOTE_HTML if 'id="los-q-control-records"' in source_html else ""
    layout_html = SPEED_LAYOUT_HTML.replace("{MOTION_PARAMETER_CONTROL_HTML}", MOTION_PARAMETER_CONTROL_HTML)
    layout_html = layout_html.replace("{OPTIONAL_LOS_Q_GUIDANCE_NOTE}", optional_los_note)
    output_html = output_html[:layout_start] + layout_html + output_html[footer_start:]

    motion_json = json.dumps(motion_series, ensure_ascii=False, separators=(",", ":"))
    payload_match = REPLAY_PAYLOAD_RE.search(output_html)
    if payload_match is None:
        raise ValueError("replay payload disappeared while transforming HTML")
    motion_script = f'\n  <script id="task7-motion-series" type="application/json">{motion_json}</script>'
    insertion_point = payload_match.end()
    output_html = output_html[:insertion_point] + motion_script + output_html[insertion_point:]

    if "</head>" not in output_html:
        raise ValueError("source replay head marker is missing")
    output_html = output_html.replace("</head>", SPEED_LAYOUT_STYLE + "\n</head>", 1)

    data_line = '    const data = JSON.parse(document.getElementById("task7-replay-data").textContent);'
    if data_line not in output_html:
        raise ValueError("source replay data initialization is missing")
    output_html = output_html.replace(data_line, data_line + SPEED_CHART_JS_TEMPLATE, 1)

    immediate_visibility = 'function visualAlpha(unit) { return unit.alive ? 1 : 0; }'
    legacy_visibility = 'function visualAlpha(unit) { if(unit.alive)return 1; let alpha=0; collisionEvents().forEach(event=>{const index=Number(event.frame_index);if(event.friendly_id===unit.unit_id && frameIndex>=index && frameIndex<=index+collisionFadeFrames){alpha=Math.max(alpha,1-(frameIndex-index)/collisionFadeFrames);}});return alpha; }'
    if legacy_visibility in output_html:
        output_html = output_html.replace(legacy_visibility, immediate_visibility, 1)
    elif immediate_visibility not in output_html:
        raise ValueError("source replay unit visibility function is missing")

    draw_all = '    function drawAll() { const meshes=buildWorldMeshes();draw3d(meshes);drawXY(meshes);drawXZ(meshes); }'
    draw_all_with_speed = '    function drawAll() { const meshes=buildWorldMeshes();draw3d(meshes);drawXY(meshes);drawXZ(meshes);drawSpeedChart(); }'
    if draw_all not in output_html:
        raise ValueError("source replay drawAll function is missing")
    output_html = output_html.replace(draw_all, draw_all_with_speed, 1)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(output_html, encoding="utf-8")
    return {
        "source_path": str(source_path),
        "output_path": str(target),
        "source_payload_sha256": _payload_sha256(source_payload),
        "control_path": str(control_path),
        "friendly_unit_count": motion_series["friendly_unit_count"],
        "control_record_count": motion_series["control_record_count"],
        "unmatched_control_count": motion_series["unmatched_control_count"],
        "available_point_count": motion_series["available_point_count"],
        "missing_value_count": motion_series["missing_value_count"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a versioned Task 7 friendly-speed replay page")
    parser.add_argument("--source", type=Path, default=SOURCE_HTML)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = transform_html(args.source, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
