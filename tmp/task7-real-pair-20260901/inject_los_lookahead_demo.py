"""为既有 Task 7 回放生成只读 LOS 投影点/前视点教学演示副本。"""

from __future__ import annotations

import argparse
from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parent
GEOMETRY_SCRIPT = MODULE_DIR / "los_lookahead_geometry.js"


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"LOS 前视演示注入点异常: {label} count={count}")
    return text.replace(old, new, 1)


def inject_los_lookahead_demo(source: Path, destination: Path) -> Path:
    """读取原回放并写出独立演示副本；绝不覆盖原文件。"""

    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if source == destination:
        raise ValueError("不得覆盖原始回放，请指定新的演示文件")
    if not source.is_file():
        raise FileNotFoundError(source)
    if not GEOMETRY_SCRIPT.is_file():
        raise FileNotFoundError(GEOMETRY_SCRIPT)

    html = source.read_text(encoding="utf-8")
    if (
        'id="los-lookahead-geometry"' in html
        or 'id="los-point-display-controls"' in html
        or 'id="toggle-los-lookahead"' in html
    ):
        raise RuntimeError("源回放已经包含 LOS 前视演示，拒绝重复注入")

    geometry_js = GEOMETRY_SCRIPT.read_text(encoding="utf-8")
    geometry_script = (
        '  <script id="los-lookahead-geometry">\n'
        + geometry_js
        + "\n  </script>\n"
    )
    html = _replace_once(
        html,
        '<script>\n  (() => {\n    "use strict";',
        geometry_script + '<script>\n  (() => {\n    "use strict";',
        "geometry_script",
    )

    css = """
    #los-lookahead-distance { width:150px; accent-color:#facc15; }
    #los-lookahead-readout { min-width:245px; }
    #los-point-display-controls { display:inline-flex; align-items:center; gap:8px; flex-wrap:wrap; }
    .los-point-toggle { display:inline-flex; align-items:center; gap:4px; color:var(--text); white-space:nowrap; }
    .los-point-toggle input { margin:0; }
    .los-point-toggle.current-waypoint input { accent-color:#c084fc; }
    .los-point-toggle.projection-point input { accent-color:#22d3ee; }
    .los-point-toggle.lookahead-point input { accent-color:#facc15; }
    .los-demo-note { color:#facc15; border-color:rgba(250,204,21,.55); }
"""
    if "</style>" not in html:
        raise RuntimeError("LOS 前视演示注入点异常: styles count=0")
    html = html.replace("</style>", css + "  </style>", 1)

    waypoint_button = '<button id="toggle-waypoints" type="button" aria-pressed="true">隐藏航点</button>'
    controls = (
        '<button id="toggle-waypoints" type="button" aria-pressed="false" hidden>显示航点</button>'
        + '<span id="los-point-display-controls" role="group" aria-label="路径参考点显示选择">'
        + '<label class="los-point-toggle current-waypoint"><input id="toggle-current-waypoint" type="checkbox" checked> 当前航点</label>'
        + '<label class="los-point-toggle projection-point"><input id="toggle-projection-point" type="checkbox" checked> P 投影点</label>'
        + '<label class="los-point-toggle lookahead-point"><input id="toggle-lookahead-point" type="checkbox" checked> Q 前视点</label>'
        + '</span>'
        + '<label for="los-lookahead-distance">前视距离</label>'
        + '<input id="los-lookahead-distance" type="range" min="25" max="250" step="25" value="100" aria-label="LOS 教学演示前视距离，单位米">'
        + '<span id="los-lookahead-readout" class="status-chip">P/Q 读取中</span>'
        + '<span class="status-chip los-demo-note">解释性覆盖层，不改变本次真实轨迹</span>'
    )
    html = _replace_once(html, waypoint_button, controls, "controls")

    legend_anchor = "A* 原始路线／真实轨迹</div>"
    legend = (
        legend_anchor
        + '<div class="legend-row"><i class="swatch square" style="background:#c084fc"></i>当前航点：A* 路线当前正在跟踪的单个航点</div>'
        + '<div class="legend-row"><i class="swatch" style="background:#22d3ee"></i>P：当前位置在 A* 折线上的投影点；青色虚线为横向偏差</div>'
        + '<div class="legend-row"><i class="swatch square" style="background:#facc15;transform:rotate(45deg)"></i>Q：从 P 沿路线向前滚动的前视点；黄色箭头为 LOS 方向</div>'
    )
    html = _replace_once(html, legend_anchor, legend, "legend")

    helper_js = r'''    const currentWaypointToggle = document.getElementById("toggle-current-waypoint");
    const projectionPointToggle = document.getElementById("toggle-projection-point");
    const lookaheadPointToggle = document.getElementById("toggle-lookahead-point");
    const losLookaheadDistance = document.getElementById("los-lookahead-distance");
    const losLookaheadReadout = document.getElementById("los-lookahead-readout");
    function losPointEnabled(toggle) {
      return Boolean(toggle && toggle.checked);
    }
    function losDemoUnitAndRoute() {
      const units = unitList();
      const selected = units.find(unit => unit.unit_id === selectedUnitId && unit.side === "friendly" && routeFor(unit.unit_id));
      const unit = selected || units.find(candidate => candidate.side === "friendly" && routeFor(candidate.unit_id));
      if (!unit) return null;
      const route = routeFor(unit.unit_id);
      const points = routePoints(route);
      if (!route || !Array.isArray(points) || points.length < 2) return null;
      return { unit, route, points };
    }
    function losDemoState() {
      const subject = losDemoUnitAndRoute();
      if (!subject || !Array.isArray(subject.unit.position_m)) return null;
      try {
        const geometry = LosLookaheadGeometry.projectAndLookahead(
          subject.unit.position_m,
          subject.points,
          Number(losLookaheadDistance.value),
        );
        return { ...subject, geometry };
      } catch (error) {
        console.warn("LOS 教学覆盖层跳过当前帧", error);
        return null;
      }
    }
    const drawCurrentWaypoint = (ctx, canvas, mode) => {
      if (!losPointEnabled(currentWaypointToggle)) return;
      const state = losDemoUnitAndRoute();
      if (!state) return;
      const rawIndex = Number(state.route.waypoint_index);
      const currentIndex = Number.isFinite(rawIndex) ? Math.floor(rawIndex) : -1;
      if (currentIndex < 0 || currentIndex >= state.points.length) return;
      const point = projector(canvas, mode)(state.points[currentIndex]);
      if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) return;
      ctx.save();
      const size=6;
      ctx.fillStyle="#c084fc";ctx.strokeStyle="#f3e8ff";ctx.lineWidth=1.4;
      ctx.beginPath();ctx.rect(point.x-size,point.y-size,size*2,size*2);ctx.fill();ctx.stroke();
      ctx.strokeStyle="#c084fc";ctx.lineWidth=1.5;ctx.setLineDash([4,3]);
      ctx.beginPath();ctx.arc(point.x,point.y,11,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
      const labelsToggle=document.getElementById("toggle-labels");
      if (!labelsToggle || labelsToggle.getAttribute("aria-pressed") !== "false") {
        ctx.font="500 11px Segoe UI,Microsoft YaHei,sans-serif";
        ctx.fillStyle="#f3e8ff";ctx.fillText("当前航点",point.x+10,point.y-9);
      }
      ctx.restore();
    };
    function drawLosArrow(ctx, start, end) {
      const dx = end.x - start.x, dy = end.y - start.y, length = Math.hypot(dx, dy);
      if (!Number.isFinite(length) || length < 1) return;
      ctx.save();
      ctx.strokeStyle = "#facc15";
      ctx.fillStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.beginPath();ctx.moveTo(start.x,start.y);ctx.lineTo(end.x,end.y);ctx.stroke();
      const ux=dx/length, uy=dy/length, size=8;
      ctx.beginPath();
      ctx.moveTo(end.x,end.y);
      ctx.lineTo(end.x-ux*size-uy*size*.55,end.y-uy*size+ux*size*.55);
      ctx.lineTo(end.x-ux*size+uy*size*.55,end.y-uy*size-ux*size*.55);
      ctx.closePath();ctx.fill();ctx.restore();
    }
    const drawLosLookahead = (ctx, canvas, mode) => {
      const showProjection = losPointEnabled(projectionPointToggle);
      const showLookahead = losPointEnabled(lookaheadPointToggle);
      if (!showProjection && !showLookahead) {
        if (mode === "3d") losLookaheadReadout.textContent = "P/Q 已隐藏";
        return;
      }
      const state = losDemoState();
      if (!state) {
        if (mode === "3d") losLookaheadReadout.textContent = "当前帧无可用 A* 路线";
        return;
      }
      const project = projector(canvas, mode);
      const actual = project(state.unit.position_m);
      const projection = project(state.geometry.projectionPointM);
      const lookahead = project(state.geometry.lookaheadPointM);
      if (![actual, projection, lookahead].every(point => Number.isFinite(point.x) && Number.isFinite(point.y))) return;
      ctx.save();
      if (showProjection) {
        ctx.strokeStyle = "#22d3ee";ctx.lineWidth = 1.6;ctx.setLineDash([5,4]);
        ctx.beginPath();ctx.moveTo(actual.x,actual.y);ctx.lineTo(projection.x,projection.y);ctx.stroke();
        ctx.setLineDash([]);ctx.fillStyle = "#09111f";ctx.strokeStyle = "#22d3ee";ctx.lineWidth = 2.5;
        ctx.beginPath();ctx.arc(projection.x,projection.y,6,0,Math.PI*2);ctx.fill();ctx.stroke();
      }
      if (showLookahead) {
        drawLosArrow(ctx, actual, lookahead);
        const size=7;ctx.fillStyle="#facc15";ctx.strokeStyle="#fff7bf";ctx.lineWidth=1.2;
        ctx.beginPath();ctx.moveTo(lookahead.x,lookahead.y-size);ctx.lineTo(lookahead.x+size,lookahead.y);ctx.lineTo(lookahead.x,lookahead.y+size);ctx.lineTo(lookahead.x-size,lookahead.y);ctx.closePath();ctx.fill();ctx.stroke();
      }
      if (document.getElementById("toggle-labels").getAttribute("aria-pressed") === "true") {
        ctx.font="500 11px Segoe UI,Microsoft YaHei,sans-serif";
        if (showProjection) { ctx.fillStyle="#d9fbff";ctx.fillText("P 投影点",projection.x+9,projection.y-8); }
        if (showLookahead) { ctx.fillStyle="#fff7bf";ctx.fillText("Q 前视点",lookahead.x+10,lookahead.y+13); }
      }
      ctx.restore();
      if (mode === "3d") {
        const readout=[];
        if (showProjection) readout.push(`P偏差 ${state.geometry.crossTrackDistanceM.toFixed(1)} m`);
        if (showLookahead) readout.push(`P→Q ${state.geometry.realizedLookaheadM.toFixed(0)} m`);
        readout.push(`第 ${state.geometry.projectionSegmentIndex+1} 段`);
        losLookaheadReadout.textContent = readout.join(" · ");
      }
    };
'''
    html = _replace_once(html, "    function history(unitId)", helper_js + "    function history(unitId)", "helpers")
    html = _replace_once(
        html,
        'drawTrailsAndRoutes(ctx,scene3d,"3d");drawEstimates',
        'drawTrailsAndRoutes(ctx,scene3d,"3d");drawLosLookahead(ctx,scene3d,"3d");drawEstimates',
        "draw3d",
    )
    html = _replace_once(
        html,
        'drawTrailsAndRoutes(ctx,canvasXY,"xy");drawEstimates',
        'drawTrailsAndRoutes(ctx,canvasXY,"xy");drawLosLookahead(ctx,canvasXY,"xy");drawEstimates',
        "drawXY",
    )
    html = _replace_once(
        html,
        'drawTrailsAndRoutes(ctx,canvasXZ,"xz");drawEstimates',
        'drawTrailsAndRoutes(ctx,canvasXZ,"xz");drawLosLookahead(ctx,canvasXZ,"xz");drawEstimates',
        "drawXZ",
    )

    waypoint_marker_calls = (
        ('drawWaypointMarkers(ctx,scene3d,"3d")', 'drawCurrentWaypoint(ctx,scene3d,"3d")'),
        ('drawWaypointMarkers(ctx,canvasXY,"xy")', 'drawCurrentWaypoint(ctx,canvasXY,"xy")'),
        ('drawWaypointMarkers(ctx,canvasXZ,"xz")', 'drawCurrentWaypoint(ctx,canvasXZ,"xz")'),
    )
    for old, new in waypoint_marker_calls:
        html = _replace_once(html, old, new, old)

    listeners = r'''    [currentWaypointToggle, projectionPointToggle, lookaheadPointToggle].forEach(toggle => {
      toggle.addEventListener("change", () => drawAll());
    });
    losLookaheadDistance.addEventListener("input", () => drawAll());
'''
    listener_anchors = (
        '    if(waypointToggle)waypointToggle.addEventListener("click",',
        '    waypointToggle.addEventListener("click",',
    )
    matches = [anchor for anchor in listener_anchors if html.count(anchor) == 1]
    if len(matches) != 1:
        raise RuntimeError(f"LOS 前视演示注入点异常: listeners matches={len(matches)}")
    listener_anchor = matches[0]
    html = html.replace(listener_anchor, listeners + listener_anchor, 1)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    output = inject_los_lookahead_demo(args.source, args.destination)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
