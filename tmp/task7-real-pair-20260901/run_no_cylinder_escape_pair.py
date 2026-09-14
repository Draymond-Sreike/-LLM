"""隔离关闭高速运动学圆柱保护的真实一对一运行入口。"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import re
from pathlib import Path
import sys
from typing import Iterator


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import planning
from run_cascade_pair import bounded_pair_safety_scope
from run_no_forward_probe_pair import (
    BASELINE_CONFIG_PATH,
    FORWARD_PROBE_RANGE_M,
    DirectWaypointPairEngine,
    no_forward_probe_scope,
    postprocess_replay_html as _postprocess_no_forward_replay_html,
)
from run_soft_repulsion_50m_pair import (
    SOFT_REPULSION_CUTOFF_M,
    _update_replay_manifest_hashes,
    build_fast_angular_pair_config,
    soft_repulsion_50m_scope,
    write_direct_waypoint_artifacts,
)


HTML_NO_CYLINDER_NOTE = (
    "前方直线 probe 和高速运动学圆柱保护均已关闭；"
    "实体外 50 m 普通软斥力圈与地图边界规则保留。"
)
_NO_FORWARD_HTML_NOTE = "前方直线检查已关闭；高速运动学圆柱保护仍为实体外 200 m。"
REPLAY_DATA_MARKER = '<script id="task7-replay-data" type="application/json">'
REPLAY_DATA_END_MARKER = "</script>"


@contextmanager
def no_cylinder_escape_scope() -> Iterator[dict[str, object]]:
    """仅在本次隔离运行中让高速圆柱保护原样透传输入。"""

    original_cylinder_escape = planning._kinematic_cylinder_escape

    def passthrough_cylinder_escape(
        state: object,
        position: object,
        platform: str,
        obstacles: object,
        config: object,
        force: object,
        fraction: float,
        desired_direction: object,
    ) -> tuple[object, float]:
        del state, position, platform, obstacles, config, desired_direction
        return force, fraction

    planning._kinematic_cylinder_escape = passthrough_cylinder_escape
    try:
        yield {
            "kinematic_cylinder_escape_enabled": False,
            "kinematic_cylinder_escape_rule": "passed force/fraction returned unchanged",
        }
    finally:
        planning._kinematic_cylinder_escape = original_cylinder_escape


def _postprocess_replay_display(html_path: Path) -> dict[str, object]:
    """只在本次新输出中改布局、滚轮行为和 X-Z 投影兼容性。"""

    from replay_mini_display import normalize_mini_display, refine_mini_display
    html = normalize_mini_display(html_path.read_text(encoding="utf-8"))
    marker_start = html.find(REPLAY_DATA_MARKER)
    if marker_start < 0:
        raise ValueError(f"missing {REPLAY_DATA_MARKER!r} in {html_path}")
    data_start = marker_start + len(REPLAY_DATA_MARKER)
    data_end = html.find(REPLAY_DATA_END_MARKER, data_start)
    if data_end < 0:
        raise ValueError(f"missing replay data end marker in {html_path}")

    payload = json.loads(html[data_start:data_end])
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
        raise ValueError("task7-replay-data must contain a frames list")
    semantic_hash_before = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    frames_hash_before = hashlib.sha256(
        json.dumps(payload["frames"], sort_keys=True).encode()
    ).hexdigest()

    layout_css = "    .layout { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); grid-template-rows:calc(var(--replay-plot-height)*.55) calc(var(--replay-plot-height)*.45) auto; grid-template-areas:\"scene scene\" \"xy xz\" \"audit audit\"; gap:14px; align-items:stretch; height:auto; min-height:0; } .layout > section:nth-child(1) { grid-area:scene; } .layout > aside > section:nth-child(1) { grid-area:xy; } .layout > aside > section:nth-child(2) { grid-area:xz; } .layout > aside > section:nth-child(3) { grid-area:audit; } .layout > aside { display:contents; } .layout > section:nth-child(1), .layout > aside > section { min-height:0; display:flex; flex-direction:column; } .layout > section:nth-child(1) .canvas-wrap, .layout > aside > section .canvas-wrap { flex:1 1 auto; min-height:0; }"
    responsive_css = "@media (max-width:900px) { header { display:block; } .badges { justify-content:flex-start; margin-top:10px; } .layout { height:auto; grid-template-columns:1fr; grid-template-rows:auto; grid-template-areas:\"scene\" \"xy\" \"xz\" \"audit\"; } .layout > section:nth-child(1) .canvas-wrap, .layout > aside > section .canvas-wrap { aspect-ratio:16/9; flex:0 0 auto; } }"
    narrow_css = "@media (max-width:520px) { .app { padding:10px; } h1 { font-size:18px; } input[type=range] { min-width:160px; flex:1 1 160px; } .layout { gap:10px; } .layout > section:nth-child(1) .canvas-wrap, .layout > aside > section .canvas-wrap { aspect-ratio:4/3; } }"
    legacy_processed_projection_block = "    function xyPlotGeometry(width, height) { const spanX=mapBounds[0][1]-mapBounds[0][0], spanY=mapBounds[1][1]-mapBounds[1][0], innerLeft=MAP_PAD, innerTop=MAP_PAD, innerWidth=Math.max(width-MAP_PAD*2,1), innerHeight=Math.max(height-MAP_PAD*2,1), scale=Math.min(innerWidth/spanX,innerHeight/spanY), plotWidth=spanX*scale, plotHeight=spanY*scale; return { left:innerLeft+(innerWidth-plotWidth)/2, right:innerLeft+(innerWidth+plotWidth)/2, top:innerTop+(innerHeight-plotHeight)/2, bottom:innerTop+(innerHeight+plotHeight)/2, width:plotWidth, height:plotHeight, scale }; } function xyProject(point, width, height) { const plot=xyPlotGeometry(width,height); return { x:plot.left+(Number(point[0])-mapBounds[0][0])*plot.scale, y:plot.bottom-(Number(point[1])-mapBounds[1][0])*plot.scale }; } function xzPlotGeometry(width, height) { const spanX=mapBounds[0][1]-mapBounds[0][0], spanZ=mapBounds[2][1]-mapBounds[2][0], frameLeft=36, frameTop=28, innerWidth=Math.max(width-48,1), innerHeight=Math.max(height-54,1), scale=Math.min(innerWidth/spanX,innerHeight/spanZ), plotWidth=spanX*scale, plotHeight=spanZ*scale; return { left:frameLeft+(innerWidth-plotWidth)/2, right:frameLeft+(innerWidth+plotWidth)/2, top:frameTop+(innerHeight-plotHeight)/2, bottom:frameTop+(innerHeight+plotHeight)/2, width:plotWidth, height:plotHeight, scale }; } function xzProject(point, width, height) { const plot=xzPlotGeometry(width,height); return { x:plot.left+(Number(point[0])-mapBounds[0][0])*plot.scale, y:plot.bottom-(Number(point.length>=3?point[2]:point[1])-mapBounds[2][0])*plot.scale }; }"
    legacy_fit_block = "function mapCorners3d() { const xs=mapBounds[0], ys=mapBounds[1], zs=mapBounds[2]; return [[xs[0],ys[0],zs[0]],[xs[0],ys[0],zs[1]],[xs[0],ys[1],zs[0]],[xs[0],ys[1],zs[1]],[xs[1],ys[0],zs[0]],[xs[1],ys[0],zs[1]],[xs[1],ys[1],zs[0]],[xs[1],ys[1],zs[1]]]; } function cameraCoordinates3d(point) { const center=worldCenter(), x=Number(point[0])-center.x, y=Number(point[1])-center.y, z=Number(point[2])-center.z, cy=Math.cos(cameraState.yaw), sy=Math.sin(cameraState.yaw), x1=cy*x-sy*y, y1=sy*x+cy*y, cp=Math.cos(cameraState.pitch), sp=Math.sin(cameraState.pitch); return { x:x1, y:cp*y1-sp*z, depth:sp*y1+cp*z }; } function mapFitScale3d(width,height) { const points=mapCorners3d().map(cameraCoordinates3d), minX=Math.min(...points.map(point=>point.x)), maxX=Math.max(...points.map(point=>point.x)), minY=Math.min(...points.map(point=>point.y)), maxY=Math.max(...points.map(point=>point.y)), padding=32; return Math.min(Math.max(width-padding*2,1)/Math.max(maxX-minX,EPSILON),Math.max(height-padding*2,1)/Math.max(maxY-minY,EPSILON)); } function project3d(point, width, height) { const view=cameraCoordinates3d(point), scale=mapFitScale3d(width,height)*cameraState.zoom; return { x:width/2+view.x*scale, y:height/2-view.y*scale, depth:view.depth }; }"
    fit_block = "function mapCorners3d() { const xs=mapBounds[0], ys=mapBounds[1], zs=mapBounds[2]; return [[xs[0],ys[0],zs[0]],[xs[0],ys[0],zs[1]],[xs[0],ys[1],zs[0]],[xs[0],ys[1],zs[1]],[xs[1],ys[0],zs[0]],[xs[1],ys[0],zs[1]],[xs[1],ys[1],zs[0]],[xs[1],ys[1],zs[1]]]; } function cameraCoordinates3d(point) { const center=worldCenter(), x=Number(point[0])-center.x, y=Number(point[1])-center.y, z=Number(point[2])-center.z, cy=Math.cos(cameraState.yaw), sy=Math.sin(cameraState.yaw), x1=cy*x-sy*y, y1=sy*x+cy*y, cp=Math.cos(cameraState.pitch), sp=Math.sin(cameraState.pitch); return { x:x1, y:cp*y1-sp*z, depth:sp*y1+cp*z }; } function mapFitScale3d(width,height) { const points=mapCorners3d().map(cameraCoordinates3d), minX=Math.min(...points.map(point=>point.x)), maxX=Math.max(...points.map(point=>point.x)), minY=Math.min(...points.map(point=>point.y)), maxY=Math.max(...points.map(point=>point.y)), padding=32; return Math.min(Math.max(width-padding*2,1)/Math.max(maxX-minX,1e-9),Math.max(height-padding*2,1)/Math.max(maxY-minY,1e-9)); } function project3d(point, width, height) { const view=cameraCoordinates3d(point), scale=mapFitScale3d(width,height)*cameraState.zoom; return { x:width/2+view.x*scale, y:height/2-view.y*scale, depth:view.depth }; }"
    resize_block = '  (() => {\n    "use strict";\n    const resizeReplayLayout = () => {\n      const layout = document.querySelector(".layout");\n      if (!layout) return;\n      const layoutTop = layout.getBoundingClientRect().top + window.scrollY;\n      const availableHeight = Math.max(320, window.innerHeight - layoutTop - 14);\n      layout.style.setProperty("--replay-plot-height", `${availableHeight}px`);\n    };\n    resizeReplayLayout();\n    window.addEventListener("resize", resizeReplayLayout);'
    old_resize_block = '  (() => {\n    "use strict";\n    const resizeReplayLayout = () => {\n      const layout = document.querySelector(".layout");\n      if (!layout) return;\n      const layoutTop = layout.getBoundingClientRect().top + window.scrollY;\n      const availableHeight = Math.max(320, window.innerHeight - layoutTop - 14);\n      layout.style.setProperty("--replay-plot-height", `${availableHeight}px`);\n    };\n    resizeReplayLayout();\n    window.addEventListener("resize", resizeReplayLayout);'
    raw_projection_block = "    function xyProject(point, width, height) { const spanX = mapBounds[0][1]-mapBounds[0][0], spanY = mapBounds[1][1]-mapBounds[1][0], scale = Math.min((width-MAP_PAD*2)/spanX,(height-MAP_PAD*2)/spanY); return { x:MAP_PAD+(Number(point[0])-mapBounds[0][0])*scale, y:height-MAP_PAD-(Number(point[1])-mapBounds[1][0])*scale }; } function xzProject(point, width, height) { const left=36, right=width-12, top=28, bottom=height-26, spanX=mapBounds[0][1]-mapBounds[0][0], spanZ=mapBounds[2][1]-mapBounds[2][0], scale=Math.min((right-left)/spanX,(bottom-top)/spanZ), plotW=spanX*scale, plotH=spanZ*scale, xOffset=(right-left-plotW)/2, yOffset=(bottom-top-plotH)/2; return { x:left+xOffset+(Number(point[0])-mapBounds[0][0])*scale, y:bottom-yOffset-(Number(point[1])-mapBounds[2][0])*scale }; }"
    current_projection_block = raw_projection_block.replace(
        "Number(point[1])-mapBounds[2][0]",
        "Number(point.length>=3?point[2]:point[1])-mapBounds[2][0]",
    )
    projection_block = "    function xyPlotGeometry(width, height) { const spanX=mapBounds[0][1]-mapBounds[0][0], spanY=mapBounds[1][1]-mapBounds[1][0], pad=30, innerWidth=Math.max(width-pad*2,1), innerHeight=Math.max(height-pad*2,1), scale=Math.min(innerWidth/spanX,innerHeight/spanY), plotWidth=spanX*scale, plotHeight=spanY*scale; return { left:pad+(innerWidth-plotWidth)/2, right:pad+(innerWidth+plotWidth)/2, top:pad+(innerHeight-plotHeight)/2, bottom:pad+(innerHeight+plotHeight)/2, width:plotWidth, height:plotHeight, scale }; } function xyProject(point, width, height) { const plot=xyPlotGeometry(width,height); return { x:plot.left+(Number(point[0])-mapBounds[0][0])*plot.scale, y:plot.bottom-(Number(point[1])-mapBounds[1][0])*plot.scale }; } function xzPlotGeometry(width, height) { const spanX=mapBounds[0][1]-mapBounds[0][0], spanZ=mapBounds[2][1]-mapBounds[2][0], frameLeft=36, frameTop=28, innerWidth=Math.max(width-48,1), innerHeight=Math.max(height-54,1), scale=Math.min(innerWidth/spanX,innerHeight/spanZ), plotWidth=spanX*scale, plotHeight=spanZ*scale; return { left:frameLeft+(innerWidth-plotWidth)/2, right:frameLeft+(innerWidth+plotWidth)/2, top:frameTop+(innerHeight-plotHeight)/2, bottom:frameTop+(innerHeight+plotHeight)/2, width:plotWidth, height:plotHeight, scale }; } function xzProject(point, width, height) { const spanX=mapBounds[0][1]-mapBounds[0][0], spanZ=mapBounds[2][1]-mapBounds[2][0], frameLeft=36, frameTop=28, innerWidth=Math.max(width-48,1), innerHeight=Math.max(height-54,1), scale=Math.min(innerWidth/spanX,innerHeight/spanZ), plotWidth=spanX*scale, plotHeight=spanZ*scale, left=frameLeft+(innerWidth-plotWidth)/2, bottom=frameTop+(innerHeight+plotHeight)/2; return { x:left+(Number(point[0])-mapBounds[0][0])*scale, y:bottom-(Number(point.length>=3?point[2]:point[1])-mapBounds[2][0])*scale }; }"
    replacements = (
        (("    .layout { display:grid; grid-template-columns:minmax(0,1.7fr) minmax(300px,.8fr); gap:14px; align-items:start; }", "    .layout { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); grid-template-rows:calc(var(--replay-plot-height)*.6) calc(var(--replay-plot-height)*.4) auto; grid-template-areas:\"scene xy\" \"xz xz\" \"audit audit\"; gap:14px; align-items:stretch; height:auto; min-height:0; } .layout > section:nth-child(1) { grid-area:scene; } .layout > aside > section:nth-child(1) { grid-area:xy; } .layout > aside > section:nth-child(2) { grid-area:xz; } .layout > aside > section:nth-child(3) { grid-area:audit; } .layout > aside { display:contents; } .layout > section:nth-child(1), .layout > aside > section { min-height:0; display:flex; flex-direction:column; } .layout > section:nth-child(1) .canvas-wrap, .layout > aside > section .canvas-wrap { flex:1 1 auto; min-height:0; }") , layout_css, "three-view grid"),
        (("#scene-3d { height:min(69vh,700px); min-height:460px; cursor:grab; touch-action:none; } #scene-3d.dragging { cursor:grabbing; } .mini-canvas { height:255px; }",), "#scene-3d { height:100%; min-height:0; cursor:grab; touch-action:none; } #scene-3d.dragging { cursor:grabbing; } .mini-canvas { height:100%; min-height:0; }", "canvas heights"),
        (("@media (max-width:900px) { header { display:block; } .badges { justify-content:flex-start; margin-top:10px; } .layout { grid-template-columns:1fr; } #scene-3d { height:58vh; min-height:390px; } }", "@media (max-width:900px) { header { display:block; } .badges { justify-content:flex-start; margin-top:10px; } .layout { height:auto; grid-template-columns:1fr; grid-template-rows:auto; grid-template-areas:\"scene\" \"xy\" \"xz\" \"audit\"; } .layout > section:nth-child(1) .canvas-wrap, .layout > aside > section .canvas-wrap { aspect-ratio:16/9; flex:0 0 auto; } }") , responsive_css, "responsive layout"),
        (("@media (max-width:520px) { .app { padding:10px; } h1 { font-size:18px; } input[type=range] { min-width:160px; flex:1 1 160px; } #scene-3d { min-height:330px; } }",), narrow_css, "narrow layout"),
        (("左侧大型 3D Canvas，右上 X-Y，右中 X-Z；三张画布读取同一个", "上排 3D 与 X-Y、下排跨全宽 X-Z；三张画布读取同一个"), "上排 3D 通栏，下排 X-Y 左 / X-Z 右；三张画布读取同一个", "layout copy"),
        (("可拖动 3D 主视图（Task 1 布局）", "可拖动 3D 主视图（纵向全宽）", "可拖动 3D 主视图（上排左）"), "可拖动 3D 主视图（上排通栏）", "heading copy"),
        (("拖动旋转、滚轮缩放；暂停后可操作相机，继续播放不会重置相机。", "拖动旋转、Ctrl+滚轮缩放；普通滚轮滚页面，暂停后可操作相机，继续播放不会重置相机。"), "拖动旋转、Ctrl+滚轮缩放；普通滚轮滚页面，暂停后可操作相机，继续播放不会重置相机。", "wheel hint"),
        ((projection_block, current_projection_block, raw_projection_block, legacy_processed_projection_block), projection_block, "equal-scale projections"),
        ((legacy_fit_block, "function project3d(point, width, height) { const center = worldCenter(), x = Number(point[0]) - center.x, y = Number(point[1]) - center.y, z = Number(point[2]) - center.z, cy = Math.cos(cameraState.yaw), sy = Math.sin(cameraState.yaw), x1 = cy*x - sy*y, y1 = sy*x + cy*y, cp = Math.cos(cameraState.pitch), sp = Math.sin(cameraState.pitch), y2 = cp*y1 - sp*z, depth = sp*y1 + cp*z, scale = Math.min(width,height) * 0.00023 * cameraState.zoom; return { x:width/2+x1*scale, y:height/2-y2*scale, depth }; }"), fit_block, "3d bbox fit"),
        (("ctx.strokeRect(MAP_PAD,MAP_PAD,width-MAP_PAD*2,height-MAP_PAD*2);",), "const plot=xyPlotGeometry(width,height);ctx.strokeRect(plot.left,plot.top,plot.width,plot.height);", "XY axis frame"),
        (("const left=36,right=width-12,top=28,bottom=height-26;ctx.strokeRect(left,top,right-left,bottom-top);",), "const plot=xzPlotGeometry(width,height),left=plot.left,right=plot.right,top=plot.top,bottom=plot.bottom;ctx.strokeRect(left,top,right-left,bottom-top);", "XZ axis frame"),
        (("const showSafety=document.getElementById(\"toggle-safety\").getAttribute(\"aria-pressed\")==\"true\", scale=Math.min((width-MAP_PAD*2)/(mapBounds[0][1]-mapBounds[0][0]),(height-MAP_PAD*2)/(mapBounds[1][1]-mapBounds[1][0]));",), "const showSafety=document.getElementById(\"toggle-safety\").getAttribute(\"aria-pressed\")==\"true\", scale=xyPlotGeometry(width,height).scale;", "XY circle scale"),
        ((
            "scene3d.addEventListener(\"wheel\",event=>{event.preventDefault();cameraState.zoom=clamp(cameraState.zoom*(event.deltaY>0?.91:1.1),.55,2.2);drawAll();},{passive:false});",
            "scene3d.addEventListener(\"wheel\",event=>{event.preventDefault();cameraState.zoom=clamp(cameraState.zoom*(event.deltaY > 0 ? 0.91 : 1.1),.55,2.2);drawAll();},{passive:false});",
        ), "scene3d.addEventListener(\"wheel\",event=>{if(!event.ctrlKey)return;event.preventDefault();cameraState.zoom=clamp(cameraState.zoom*(event.deltaY>0?.91:1.1),.55,2.2);drawAll();},{passive:false});", "wheel handling"),
        ((old_resize_block, '  (() => {\n    "use strict";'), resize_block, "viewport height"),
    )
    updated_html = html
    for old_variants, new, label in replacements:
        if label == "XY circle scale":
            pattern = r"(function obstacleRangesXY\([^\n]*?\bscale=)[^;]+;"
            updated_html, count = re.subn(pattern, r"\g<1>xyPlotGeometry(width,height).scale;", updated_html)
            if count != 1:
                raise ValueError("expected one XY circle scale")
            continue
        if label in ("equal-scale projections", "3d bbox fit"):
            pattern = (r"    function (?:xyPlotGeometry|xyProject)\([^\n]*?[\s\S]*?(?=    function projector)"
                       if label == "equal-scale projections" else
                       r"function (?:mapCorners3d|project3d)\([\s\S]*?(?=    function xyPlotGeometry)")
            found = list(re.finditer(pattern, updated_html))
            if len(found) != 1:
                raise ValueError(f"expected one {label} block")
            match = found[0]
            updated_html = updated_html[:match.start()] + new + "\n" + updated_html[match.end():]
            continue
        if updated_html.count(new) == 1:
            continue
        matches = [old for old in dict.fromkeys(old_variants) if updated_html.count(old)]
        if len(matches) > 1:
            raise ValueError(f"found multiple {label} sources")
        if matches:
            old = matches[0]
            if updated_html.count(old) != 1:
                raise ValueError(f"expected exactly one {label} source")
            updated_html = updated_html.replace(old, new, 1)
        elif updated_html.count(new) != 1:
            raise ValueError(f"missing {label} source")

    # Restore the original panel arrangement without reverting projection fixes.
    restored_layout = """/* restored-left-main */
    .layout { display:grid; grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr); grid-template-rows:auto auto auto; grid-template-areas:"scene xy" "scene xz" "audit audit"; gap:14px; align-items:start; height:auto; }
    .layout > aside { display:contents; gap:14px; min-width:0; }
    .layout > section:nth-child(1) { grid-area:scene; display:block; min-width:0; }
    .layout > aside > section:nth-child(1) { grid-area:xy; display:block; min-width:0; }
    .layout > aside > section:nth-child(2) { grid-area:xz; display:block; min-width:0; }
    .layout > aside > section:nth-child(3) { grid-area:audit; display:block; min-width:0; }
    .legend { display:flex; flex-wrap:wrap; gap:12px 24px; }
    .layout > section:nth-child(1) .canvas-wrap, .layout > aside > section .canvas-wrap { flex:none; aspect-ratio:auto; min-width:0; }
    #scene-3d { height:min(69vh,700px); min-height:460px; }
    .mini-canvas { height:340px; min-height:0; }
    #view-xy { height:auto; aspect-ratio:1 / 1; }
    @media (max-width:900px) { .layout { grid-template-columns:1fr; grid-template-areas:"scene" "xy" "xz" "audit"; grid-template-rows:auto auto auto auto; } #scene-3d { height:58vh; min-height:390px; } }
    @media (max-width:520px) { #scene-3d { min-height:330px; } }
    /* end-restored-left-main */"""
    updated_html = re.sub(r"/\* restored-left-main \*/[\s\S]*?/\* end-restored-left-main \*/\s*", "", updated_html)
    updated_html = updated_html.replace("</style>", restored_layout + "\n</style>", 1)
    updated_html = updated_html.replace("上排 3D 通栏，下排 X-Y 左 / X-Z 右；三张画布读取同一个", "左侧大型 3D Canvas，右上 X-Y，右中 X-Z；三张画布读取同一个")

    updated_html = refine_mini_display(updated_html)
    updated_data_start = updated_html.find(REPLAY_DATA_MARKER) + len(REPLAY_DATA_MARKER)
    updated_data_end = updated_html.find(REPLAY_DATA_END_MARKER, updated_data_start)
    updated_payload = json.loads(updated_html[updated_data_start:updated_data_end])
    semantic_hash_after = hashlib.sha256(
        json.dumps(updated_payload, sort_keys=True).encode()
    ).hexdigest()
    frames_hash_after = hashlib.sha256(
        json.dumps(updated_payload["frames"], sort_keys=True).encode()
    ).hexdigest()
    if semantic_hash_after != semantic_hash_before:
        raise ValueError("replay HTML postprocess changed replay data")
    if frames_hash_after != frames_hash_before:
        raise ValueError("replay HTML postprocess changed frames")

    html_path.write_text(updated_html, encoding="utf-8")
    return {
        "replay_data_sha256": semantic_hash_after,
        "frames_sha256": frames_hash_after,
        "frames_count": len(updated_payload["frames"]),
    }


def postprocess_replay_html(html_path: Path) -> dict[str, object]:
    """兼容原始回放和已处理回放，只更新显示层。"""

    html = html_path.read_text(encoding="utf-8")
    marker_start = html.find(REPLAY_DATA_MARKER)
    if marker_start < 0:
        raise ValueError(f"missing {REPLAY_DATA_MARKER!r} in {html_path}")
    data_start = marker_start + len(REPLAY_DATA_MARKER)
    data_end = html.find(REPLAY_DATA_END_MARKER, data_start)
    payload = json.loads(html[data_start:data_end])
    replay_range = float(payload.get("repulsion_range_m"))
    if replay_range == 200.0:
        audit = _postprocess_no_forward_replay_html(html_path)
    elif replay_range == 50.0:
        audit = {
            "old_repulsion_range_m": 50.0,
            "new_repulsion_range_m": 50.0,
            "frames_count": len(payload["frames"]),
            "frames_sha256": hashlib.sha256(
                json.dumps(payload["frames"], sort_keys=True).encode()
            ).hexdigest(),
        }
    else:
        raise ValueError(f"unexpected replay repulsion_range_m={replay_range}")

    html = html_path.read_text(encoding="utf-8")
    if html.count(_NO_FORWARD_HTML_NOTE) == 1:
        html = html.replace(_NO_FORWARD_HTML_NOTE, HTML_NO_CYLINDER_NOTE, 1)
        html_path.write_text(html, encoding="utf-8")
    elif html.count(HTML_NO_CYLINDER_NOTE) != 1:
        raise ValueError("expected one current or legacy safety note")
    audit["html_note"] = HTML_NO_CYLINDER_NOTE
    audit.update(_postprocess_replay_display(html_path))
    return audit


def main() -> int:
    output_root = EXPERIMENT_ROOT / "no_cylinder_escape_180s_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_fast_angular_pair_config(duration_s=180.0)
    from chapter4_simulation.artifacts import _jsonable
    previous = json.loads(BASELINE_CONFIG_PATH.read_text(encoding="utf-8"))
    effective = _jsonable(config)
    changed_fields = [key for key in set(previous) | set(effective) if previous.get(key) != effective.get(key)]
    if changed_fields != ["duration_s"]:
        raise ValueError(f"Expected duration-only config change, got {changed_fields}")
    with (
        soft_repulsion_50m_scope(),
        no_forward_probe_scope(),
        no_cylinder_escape_scope(),
        bounded_pair_safety_scope(),
    ):
        engine = DirectWaypointPairEngine(config, output_root)
        completed = engine.run()

    report = write_direct_waypoint_artifacts(engine, completed)
    output_dir = Path(report["artifacts"]["engine_output_dir"])
    replay_html_path = output_dir / "chapter4_replay.html"
    html_audit = postprocess_replay_html(replay_html_path)
    manifest_hashes = _update_replay_manifest_hashes(output_dir, replay_html_path)

    override_path = output_dir / "no_cylinder_escape_override.json"
    override = {
        "authorized_config_changes": changed_fields,
        "duration_s": float(config.duration_s),
        "environment_obstacle_force_probe_enabled": False,
        "environment_obstacle_force_probe_range_m": FORWARD_PROBE_RANGE_M,
        "ordinary_cylinder_soft_repulsion_cutoff_m": SOFT_REPULSION_CUTOFF_M,
        "ordinary_soft_repulsion_rule": "clearance_m < 50: original _repulsion_weight(clearance_m, config); clearance_m >= 50: 0",
        "config_repulsion_range_m": float(config.repulsion_range_m),
        "kinematic_cylinder_escape_enabled": False,
        "kinematic_cylinder_escape_rule": "planning._kinematic_cylinder_escape returns passed force/fraction unchanged",
        "kinematic_boundary_escape_unchanged": True,
        "boundary_rules_unchanged": True,
        "pid_astar_speed_and_waypoint_thresholds_unchanged": True,
        "waypoint_radius_m": float(config.waypoint_radius_m),
        "config_replaced_or_mutated": False,
        "production_code_modified": False,
        "old_outputs_overwritten": False,
        "html_soft_circle_display_m": float(html_audit["new_repulsion_range_m"]),
        "html_note": HTML_NO_CYLINDER_NOTE,
    }
    override_path.write_text(
        json.dumps(override, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "authorized_config_changes": changed_fields,
        "duration_s": float(config.duration_s),
        "forward_probe_enabled": False,
        "forward_probe_range_m": FORWARD_PROBE_RANGE_M,
        "ordinary_soft_repulsion_cutoff_m": SOFT_REPULSION_CUTOFF_M,
        "kinematic_cylinder_escape_enabled": False,
        "kinematic_boundary_escape_unchanged": True,
        "config_repulsion_range_m": float(config.repulsion_range_m),
        "baseline_config_json": str(BASELINE_CONFIG_PATH.resolve()),
        "termination": report["metrics"]["termination"],
        "end_time_s": report["metrics"]["end_time_s"],
        "waypoint_arrival_count": report["metrics"]["waypoint_arrival_count"],
        "last_waypoint_arrival": engine.pair_waypoint_arrivals[-1] if engine.pair_waypoint_arrivals else None,
        "full_config_json_equal": report["parameter_audit"]["full_config_json_equal"],
        "output_dir": report["artifacts"]["engine_output_dir"],
        "report_json": report["artifacts"]["report_json"],
        "override_json": str(override_path.resolve()),
        "html_soft_circle_display_m": html_audit["new_repulsion_range_m"],
        "html_note": HTML_NO_CYLINDER_NOTE,
        "html_frames_sha256": html_audit["frames_sha256"],
        "html_replay_data_sha256": html_audit["replay_data_sha256"],
        "affected_manifest_sha256": manifest_hashes,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["metrics"]["termination"] != "invalid" and changed_fields == ["duration_s"] else 1


__all__ = [
    "HTML_NO_CYLINDER_NOTE",
    "main",
    "no_cylinder_escape_scope",
    "postprocess_replay_html",
]


if __name__ == "__main__":
    raise SystemExit(main())
