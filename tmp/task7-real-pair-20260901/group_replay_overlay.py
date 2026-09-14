"""为单组追击回放接入逐单位 W/P/Q、单位选择和参数图筛选。"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Sequence

from inject_los_lookahead_demo import inject_los_lookahead_demo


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
        '<label for="unit-select">参数／P-Q 单位</label>'
        '<select id="unit-select" aria-label="选择我方无人机">'
        '<option value="FUAV-G2-SC" selected>FUAV-G2-SC · 侦察兵</option>'
        '<option value="FUAV-G2-ST1">FUAV-G2-ST1 · 打击兵</option>'
        '<option value="FUAV-G2-ST2">FUAV-G2-ST2 · 打击兵</option>'
        '<option value="FUAV-G2-ST3">FUAV-G2-ST3 · 打击兵</option>'
        '</select>'
    )
    html = _replace_once(
        html,
        '<span id="los-point-display-controls"',
        selector + '<span id="los-point-display-controls"',
        "unit-selector",
    )
    css = """
    #unit-select { max-width:245px; background:#0d1a2d; color:var(--text); border:1px solid var(--line); border-radius:7px; padding:5px 8px; }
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
        "showSelection(nearest);drawAll();"
        "if(typeof drawSpeedChart===\"function\")drawSpeedChart();"
    )
    html = _replace_once(html, click_anchor, click_replacement, "canvas-unit-selection")

    listeners = r'''    function applyGroupUnitSelection() {
      selectedUnitId=groupSelectedFriendlyId();
      showSelection(unitById(selectedUnitId));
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

    if filter_motion_chart:
        html = _replace_once(
            html,
            "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)));",
            "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)) && String(series.unit_id||\"\")===groupSelectedFriendlyId());",
            "motion-series-unit-filter",
        )
    path.write_text(html, encoding="utf-8")
    return path


def build_q_replay(
    source_path: Path,
    output_path: Path,
    records: Sequence[dict[str, Any]],
) -> Path:
    injected = inject_los_lookahead_demo(source_path, output_path)
    return add_group_controls(injected, records, filter_motion_chart=False)


def filter_motion_chart_to_selected_unit(html_path: Path) -> Path:
    """让参数图只绘制下拉框当前选择的我方无人机。"""

    path = Path(html_path)
    html = path.read_text(encoding="utf-8")
    html = _replace_once(
        html,
        "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)));",
        "const visibleSeries = allSeries.filter(series => selectedKeys.has(String(series.key)) && String(series.unit_id||\"\")===groupSelectedFriendlyId());",
        "motion-series-unit-filter",
    )
    path.write_text(html, encoding="utf-8")
    return path


__all__ = [
    "FRIENDLY_IDS",
    "add_group_controls",
    "build_q_replay",
    "filter_motion_chart_to_selected_unit",
]
