"""为单组追击回放接入逐单位 W/P/Q、单位选择和参数图筛选。"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Sequence

from inject_los_lookahead_demo import inject_los_lookahead_demo
from replay_ui_layout import apply_layout


FRIENDLY_IDS = (
    "FUAV-G2-SC",
    "FUAV-G2-ST1",
    "FUAV-G2-ST2",
    "FUAV-G2-ST3",
)


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"单组回放注入点异常: {label} count={count}")
    return text.replace(old, new, 1)


def _records_payload(records: Sequence[dict[str, Any]]) -> str:
    normalized: list[dict[str, Any]] = []
    for record in records:
        reference = dict(record.get("reference", {}))
        normalized.append({
            "time_s": float(record["time_s"]),
            "valid_until_s": float(record["time_s"]) + float(record["dt_s"]),
            "unit_id": str(record["unit_id"]),
            "role_mode": reference.get("role_mode"),
            "planning_mode": reference.get("planning_mode"),
            "primary_striker": bool(reference.get("primary_striker", False)),
            "active_waypoint_m": reference.get("active_waypoint_m"),
            "projection_point_m": reference.get("projection_point_m"),
            "lookahead_point_m": reference.get("lookahead_point_m"),
            "cross_track_distance_m": reference.get("cross_track_distance_m"),
            "projection_segment_index": reference.get("projection_segment_index"),
            "path_progress_m": reference.get("path_progress_m"),
            "requested_lookahead_m": reference.get("requested_lookahead_m"),
            "realized_lookahead_m": reference.get("realized_lookahead_m"),
            "q_controls_guidance": bool(reference.get("q_controls_guidance", False)),
        })
    return json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))


def add_group_controls(
    html_path: Path,
    records: Sequence[dict[str, Any]],
    *,
    filter_motion_chart: bool,
) -> Path:
    """将真实逐单位控制记录写入已注入 LOS 的独立 HTML。"""

    path = Path(html_path)
    html = path.read_text(encoding="utf-8")
    if 'id="group-q-control-records"' in html:
        raise RuntimeError("回放已经包含单组 Q 控制记录")

    payload = _records_payload(records)
    data_script = (
        f'  <script id="group-q-control-records" type="application/json">{payload}</script>\n'
    )
    html = _replace_once(
        html,
        '  <script id="los-lookahead-geometry">',
        data_script + '  <script id="los-lookahead-geometry">',
        "control-records",
    )

    selector = (
        '<label for="unit-select">P/Q 显示单位</label>'
        '<select id="unit-select" aria-label="选择我方无人机">'
        '<option value="FUAV-G2-SC" selected>FUAV-G2-SC · 侦察兵</option>'
        '<option value="FUAV-G2-ST1">FUAV-G2-ST1 · 打击兵</option>'
        '<option value="FUAV-G2-ST2">FUAV-G2-ST2 · 打击兵</option>'
        '<option value="FUAV-G2-ST3">FUAV-G2-ST3 · 打击兵</option>'
        '</select>'
        '<span id="current-guidance-mode" class="status-chip" aria-live="polite">所选单位状态：读取中</span>'
    )
    html = _replace_once(
        html,
        '<span id="los-point-display-controls"',
        selector + '<span id="los-point-display-controls"',
        "unit-selector",
    )
    css = """
    #unit-select { max-width:245px; background:#0d1a2d; color:var(--text); border:1px solid var(--line); border-radius:7px; padding:5px 8px; }
    #current-guidance-mode { color:#8bd5ff; }
"""
    html = _replace_once(html, "</style>", css + "  </style>", "selector-style")
    html = html.replace(
        "解释性覆盖层，不改变本次真实轨迹",
        "Q 已参与真实控制 · 按所选单位显示",
        1,
    )
    html = html.replace(
        "Q：从 P 沿路线向前滚动的前视点；黄色箭头为 LOS 方向",
        "Q：所选独立规划主体从 P 沿路线向前 100 m 的真实制导点",
        1,
    )
    html = html.replace(
        'id="los-lookahead-distance" type="range"',
        'id="los-lookahead-distance" type="range" disabled',
        1,
    )

    pattern = re.compile(
        r"    function losDemoUnitAndRoute\(\) \{.*?\n    \}\n"
        r"    function losDemoState\(\) \{.*?\n    \}\n"
        r"(?=    const drawCurrentWaypoint)",
        re.DOTALL,
    )
    replacement = r'''    const groupUnitSelect = document.getElementById("unit-select");
    const groupGuidanceModeChip = document.getElementById("current-guidance-mode");
    const groupQControlRecords = JSON.parse(document.getElementById("group-q-control-records").textContent);
    const groupRecordsByUnit = new Map();
    groupQControlRecords.forEach(record => {
      const unitId=String(record.unit_id||"");
      if(!groupRecordsByUnit.has(unitId))groupRecordsByUnit.set(unitId,[]);
      groupRecordsByUnit.get(unitId).push(record);
    });
    function groupSelectedFriendlyId() {
      return String((groupUnitSelect&&groupUnitSelect.value)||selectedUnitId||"FUAV-G2-SC");
    }
    function groupControlRecordAtCurrentFrame(unitId=groupSelectedFriendlyId()) {
      const frame=currentFrame(), records=groupRecordsByUnit.get(String(unitId))||[];
      if(!frame||!records.length)return null;
      let low=0,high=records.length-1,answer=-1;
      while(low<=high){const middle=(low+high)>>1;if(Number(records[middle].time_s)<=Number(frame.time_s)+1e-7){answer=middle;low=middle+1;}else{high=middle-1;}}
      if(answer<0)return null;
      const record=records[answer];
      return Number(frame.time_s)>=Number(record.valid_until_s)-1e-7?null:record;
    }
    function losDemoUnitAndRoute() {
      const unitId=groupSelectedFriendlyId();
      const unit=unitList().find(candidate=>candidate.unit_id===unitId&&candidate.side==="friendly");
      if(!unit)return null;
      const route=routeFor(unitId),points=routePoints(route);
      if(!route||!Array.isArray(points)||points.length<2)return null;
      return {unit,route,points};
    }
    function groupLosUnavailableText() {
      const unitId=groupSelectedFriendlyId(),record=groupControlRecordAtCurrentFrame(unitId);
      if(record&&record.role_mode==="follow_scout")return `${unitId}：跟随侦察兵，无独立 P/Q`;
      if(record&&record.role_mode==="scout_standoff")return `${unitId}：交接后定距跟踪，无 A* P/Q`;
      if(record&&record.role_mode==="primary_pursuit")return `${unitId}：近端追击，无 A* P/Q`;
      return `${unitId}：当前帧无可用 A* P/Q`;
    }
    function groupGuidanceModeLabel(record) {
      if(!record)return "当前帧无控制记录";
      const labels={
        astar_q:"A* 路径 · Q 前视制导",
        potential_field:"人工势场近端追击",
        scout_standoff:"侦察兵定距监视",
        follow_scout:"跟随侦察兵",
        primary_pursuit:"主攻打击兵近端追击",
      };
      const roleMode=String(record.role_mode||"");
      if(labels[roleMode])return labels[roleMode];
      if(String(record.planning_mode||"")==="astar")return "A* 路径跟踪";
      if(String(record.planning_mode||"")==="potential_field")return "人工势场追击";
      return "状态未记录";
    }
    function updateGroupGuidanceMode() {
      const unitId=groupSelectedFriendlyId(),record=groupControlRecordAtCurrentFrame(unitId);
      groupGuidanceModeChip.textContent=`${unitId}：${groupGuidanceModeLabel(record)}`;
      groupGuidanceModeChip.dataset.roleMode=String(record&&record.role_mode||"unknown");
      groupGuidanceModeChip.dataset.planningMode=String(record&&record.planning_mode||"unknown");
    }
    function losDemoState() {
      const subject=losDemoUnitAndRoute(),record=groupControlRecordAtCurrentFrame();
      if(!subject||!record||!record.q_controls_guidance||!Array.isArray(record.projection_point_m)||!Array.isArray(record.lookahead_point_m))return null;
      return {...subject,geometry:{
        projectionPointM:record.projection_point_m,
        lookaheadPointM:record.lookahead_point_m,
        crossTrackDistanceM:Number(record.cross_track_distance_m),
        projectionSegmentIndex:Number(record.projection_segment_index),
        pathProgressM:Number(record.path_progress_m),
        requestedLookaheadM:Number(record.requested_lookahead_m),
        realizedLookaheadM:Number(record.realized_lookahead_m),
      }};
    }
'''
    html, count = pattern.subn(replacement, html, count=1)
    if count != 1:
        raise RuntimeError(f"单组回放注入点异常: LOS state count={count}")
    html = _replace_once(
        html,
        'losLookaheadReadout.textContent = "当前帧无可用 A* 路线";',
        "losLookaheadReadout.textContent = groupLosUnavailableText();",
        "unavailable-readout",
    )

    click_anchor = "selectedUnitId=nearest?nearest.unit_id:null;showSelection(nearest);drawAll();"
    click_replacement = (
        "selectedUnitId=nearest?nearest.unit_id:null;"
        "if(nearest&&nearest.side===\"friendly\"&&groupUnitSelect){groupUnitSelect.value=nearest.unit_id;}"
        "showSelection(nearest);updateGroupGuidanceMode();drawAll();"
        "if(typeof drawSpeedChart===\"function\")drawSpeedChart();"
    )
    html = _replace_once(html, click_anchor, click_replacement, "canvas-unit-selection")

    listeners = r'''    function applyGroupUnitSelection() {
      selectedUnitId=groupSelectedFriendlyId();
      showSelection(unitById(selectedUnitId));
      updateGroupGuidanceMode();
      drawAll();
      if(typeof drawSpeedChart==="function")drawSpeedChart();
    }
    groupUnitSelect.addEventListener("change",applyGroupUnitSelection);
    selectedUnitId=groupUnitSelect.value;
'''
    html = _replace_once(
        html,
        '    timeline.addEventListener("input",',
        listeners + '    timeline.addEventListener("input",',
        "unit-selector-listener",
    )
    html = _replace_once(
        html,
        "    function render() { updateAudit();",
        "    function render() { updateGroupGuidanceMode();updateAudit();",
        "selected-unit-mode-render",
    )
    html = _replace_once(
        html,
        "function routeFor(unitId, frame = currentFrame()) {",
        'function routeFor(unitId, frame = currentFrame()) { const groupRecord=typeof groupControlRecordAtCurrentFrame==="function"?groupControlRecordAtCurrentFrame(unitId):null;if(groupRecord&&String(groupRecord.planning_mode||"")==="potential_field")return null;',
        "potential-field-route-visibility",
    )

    if filter_motion_chart:
        html = _replace_once(
            html,
            "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)));",
            "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)) && String(series.unit_id||\"\")===motionSelectedUnitId());",
            "motion-series-unit-filter",
        )
    path.write_text(html, encoding="utf-8")
    return path


_XZ_GEOMETRY_RE = re.compile(
    r"    function xzPlotGeometry\(width,height\) \{[^\n]*\}\n"
    r"    function xzProject\(point,width,height\) \{[^\n]*\}\n"
)

_XY_GEOMETRY_RE = re.compile(
    r"function xyViewBounds\(\) \{.*?\n    \}\n"
    r"    function xyPlotGeometry\(width,height\) \{[^\n]*\}\n"
    r"    function xyProject\(point,width,height\) \{[^\n]*\}\n",
    re.DOTALL,
)

_XY_GEOMETRY = r'''    /* group-xy-geometry-start */
    function xyViewBounds() {
      return {x:mapBounds[0].slice(),y:mapBounds[1].slice()};
    }
    function xyPlotGeometry(width,height) {const base=xyViewBounds(),pad=30,availableWidth=Math.max(width-2*pad,1),availableHeight=Math.max(height-2*pad,1),spanX=base.x[1]-base.x[0],spanY=base.y[1]-base.y[0],baseScale=Math.min(availableWidth/spanX,availableHeight/spanY),viewportWidth=spanX*baseScale,viewportHeight=spanY*baseScale,left=pad+(availableWidth-viewportWidth)/2,top=pad+(availableHeight-viewportHeight)/2,camera=xyViewBounds.camera||(xyViewBounds.camera={zoom:1,dx:0,dy:0}),scale=baseScale*camera.zoom,cx=(base.x[0]+base.x[1])/2+camera.dx,cy=(base.y[0]+base.y[1])/2+camera.dy,bounds={x:[cx-viewportWidth/(2*scale),cx+viewportWidth/(2*scale)],y:[cy-viewportHeight/(2*scale),cy+viewportHeight/(2*scale)]};return {left,right:left+viewportWidth,top,bottom:top+viewportHeight,width:viewportWidth,height:viewportHeight,scale,bounds};}
    function xyProject(point,width,height) {const p=xyPlotGeometry(width,height);return {x:p.left+(point[0]-p.bounds.x[0])*p.scale,y:p.bottom-(point[1]-p.bounds.y[0])*p.scale};}
    /* group-xy-geometry-end */
'''

_GROUP_PROJECTION_LAYOUT_STYLE = r'''<style id="group-projection-layout-style">
  @media (min-width:901px) {
    .speed-layout > .speed-mini-row { grid-template-columns:minmax(360px,2fr) minmax(0,3fr); }
  }
</style>
'''

_XZ_GEOMETRY = r'''    function xzViewBounds() {
      return {x:mapBounds[0].slice(),y:mapBounds[2].slice()};
    }
    function xzPlotGeometry(width,height) {const base=xzViewBounds(),left=36,top=28,w=Math.max(width-48,1),h=Math.max(height-54,1),camera=xzViewBounds.camera||(xzViewBounds.camera={zoom:1,dx:0,dz:0}),scaleX=w/(base.x[1]-base.x[0])*camera.zoom,scaleZ=h/(base.y[1]-base.y[0])*camera.zoom,cx=(base.x[0]+base.x[1])/2+camera.dx,cz=(base.y[0]+base.y[1])/2+camera.dz,bounds={x:[cx-w/(2*scaleX),cx+w/(2*scaleX)],y:[cz-h/(2*scaleZ),cz+h/(2*scaleZ)]};return {left,right:left+w,top,bottom:top+h,width:w,height:h,scaleX,scaleZ,bounds};}
    function xzProject(point,width,height) {const p=xzPlotGeometry(width,height),z=point.length>=3?point[2]:point[1];return {x:p.left+(point[0]-p.bounds.x[0])*p.scaleX,y:p.bottom-(z-p.bounds.y[0])*p.scaleZ};}
'''

_XZ_INTERACTIONS = r'''    /* group-xz-controls-start */
    canvasXZ.style.cursor="grab";canvasXZ.style.touchAction="none";
    canvasXZ.addEventListener("wheel",event=>{
      event.preventDefault();const rect=canvasXZ.getBoundingClientRect(),x=event.clientX-rect.left,z=event.clientY-rect.top,old=xzPlotGeometry(rect.width,rect.height),camera=xzViewBounds.camera;
      const wx=old.bounds.x[0]+(x-old.left)/old.scaleX,wz=old.bounds.y[0]+(old.bottom-z)/old.scaleZ;
      camera.zoom=clamp(camera.zoom*(event.deltaY>0?.9:1.1),.25,8);
      const next=xzPlotGeometry(rect.width,rect.height);camera.dx+=wx-(next.bounds.x[0]+(x-next.left)/next.scaleX);camera.dz+=wz-(next.bounds.y[0]+(next.bottom-z)/next.scaleZ);drawAll();
    },{passive:false});
    let xzDrag=null;
    canvasXZ.addEventListener("pointerdown",event=>{if(event.button!==0)return;event.preventDefault();xzDrag={x:event.clientX,z:event.clientY,id:event.pointerId};canvasXZ.setPointerCapture(event.pointerId);canvasXZ.style.cursor="grabbing";});
    canvasXZ.addEventListener("pointermove",event=>{if(!xzDrag||xzDrag.id!==event.pointerId)return;const rect=canvasXZ.getBoundingClientRect(),plot=xzPlotGeometry(rect.width,rect.height);xzViewBounds.camera.dx-=(event.clientX-xzDrag.x)/plot.scaleX;xzViewBounds.camera.dz+=(event.clientY-xzDrag.z)/plot.scaleZ;xzDrag.x=event.clientX;xzDrag.z=event.clientY;drawAll();});
    const endXZDrag=()=>{xzDrag=null;canvasXZ.style.cursor="grab";};
    canvasXZ.addEventListener("pointerup",endXZDrag);canvasXZ.addEventListener("pointercancel",endXZDrag);canvasXZ.addEventListener("lostpointercapture",endXZDrag);
    const resetXZView=()=>{endXZDrag();xzViewBounds.camera={zoom:1,dx:0,dz:0};drawAll();};
    canvasXZ.addEventListener("dblclick",event=>{event.preventDefault();resetXZView();});
    document.getElementById("reset-xz-camera").addEventListener("click",resetXZView);
    /* group-xz-controls-end */
'''


def enhance_group_display(html_path: Path) -> Path:
    """补齐旧版显示能力，并为 X-Z 增加独立缩放、平移和复位。"""

    path = Path(html_path)
    html = path.read_text(encoding="utf-8")
    payload_before = re.search(
        r'<script id="task7-replay-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if payload_before is None:
        raise RuntimeError("单组回放缺少 task7-replay-data")

    html = apply_layout(html)
    if (
        'id="speed-layout-style"' in html
        and 'id="group-projection-layout-style"' not in html
    ):
        html = _replace_once(
            html,
            "</head>",
            _GROUP_PROJECTION_LAYOUT_STYLE + "</head>",
            "group projection width allocation",
        )
    if "group-xy-geometry-start" not in html:
        html, count = _XY_GEOMETRY_RE.subn(_XY_GEOMETRY, html, count=1)
        if count != 1:
            raise RuntimeError(f"单组回放注入点异常: X-Y geometry count={count}")
    if "function xzViewBounds()" not in html:
        html, count = _XZ_GEOMETRY_RE.subn(_XZ_GEOMETRY, html, count=1)
        if count != 1:
            raise RuntimeError(f"单组回放注入点异常: X-Z geometry count={count}")
        html = _replace_once(
            html,
            'bounds=mode==="xy"?plot.bounds:{x:mapBounds[0],y:mapBounds[2]};',
            "bounds=plot.bounds;",
            "X-Z visible axis bounds",
        )
    if 'id="reset-xz-camera"' not in html:
        html = _replace_once(
            html,
            '<div class="panel-head"><h2>同步 X-Z 侧视图</h2><span class="small">共享 currentFrame</span></div>',
            '<div class="panel-head"><h2>同步 X-Z 侧视图</h2><button id="reset-xz-camera" type="button" title="恢复完整 X-Z 地图范围">恢复视角</button></div>',
            "X-Z reset button",
        )
    if "group-xz-controls-start" not in html:
        html = _replace_once(
            html,
            '    window.addEventListener("resize",render);',
            _XZ_INTERACTIONS + '    window.addEventListener("resize",render);',
            "X-Z interactions",
        )

    payload_after = re.search(
        r'<script id="task7-replay-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if payload_after is None or payload_after.group(1) != payload_before.group(1):
        raise RuntimeError("显示增强不得改写 task7-replay-data")
    path.write_text(html, encoding="utf-8")
    return path


def build_q_replay(
    source_path: Path,
    output_path: Path,
    records: Sequence[dict[str, Any]],
) -> Path:
    injected = inject_los_lookahead_demo(source_path, output_path)
    controlled = add_group_controls(injected, records, filter_motion_chart=False)
    from run_no_cylinder_escape_pair import _postprocess_replay_display

    _postprocess_replay_display(controlled)
    return enhance_group_display(controlled)


def filter_motion_chart_to_selected_unit(html_path: Path) -> Path:
    """让参数图使用自己的敌我单位选择器，不与 P/Q 选择器联动。"""

    path = Path(html_path)
    html = path.read_text(encoding="utf-8")
    if "const visibleSeries = motionVisibleSeries(selectedKeys);" not in html:
        html = _replace_once(
            html,
            "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)));",
            "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)) && String(series.unit_id||\"\")===motionSelectedUnitId());",
            "motion-series-unit-filter",
        )
    path.write_text(html, encoding="utf-8")
    return path


__all__ = [
    "FRIENDLY_IDS",
    "add_group_controls",
    "build_q_replay",
    "enhance_group_display",
    "filter_motion_chart_to_selected_unit",
]
