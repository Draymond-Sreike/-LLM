"""只在本隔离运行中把普通圆柱软斥力硬截短到 50 m。"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Iterator

EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import planning
from run_direct_waypoint_pair import (
    DirectWaypointPairEngine,
    BASELINE_CONFIG_PATH,
    build_fast_angular_pair_config,
    write_direct_waypoint_artifacts,
)
from run_cascade_pair import bounded_pair_safety_scope


SOFT_REPULSION_CUTOFF_M = 50.0
SMOOTH_REPULSION_FADE_START_M = 40.0
REPLAY_DATA_MARKER = '<script id="task7-replay-data" type="application/json">'
REPLAY_DATA_END_MARKER = "</script>"
REPLAY_SOFT_RANGE_NOTE = (
    "实体、实体外 10 m 硬规划边界和实体外 50 m 普通软斥力圈保持不同语义；"
    "前方探测和高速保护仍为实体外 200 m。"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def postprocess_replay_html(html_path: Path) -> dict[str, object]:
    """只修正回放显示层的普通软斥力圈，不重写 frames 或控制数据。"""

    html = html_path.read_text(encoding="utf-8")
    marker_start = html.find(REPLAY_DATA_MARKER)
    if marker_start < 0:
        raise ValueError(f"missing {REPLAY_DATA_MARKER!r} in {html_path}")
    data_start = marker_start + len(REPLAY_DATA_MARKER)
    data_end = html.find(REPLAY_DATA_END_MARKER, data_start)
    if data_end < 0:
        raise ValueError(f"missing replay data end marker in {html_path}")

    raw_payload = html[data_start:data_end]
    payload = json.loads(raw_payload)
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
        raise ValueError("task7-replay-data must contain a frames list")
    old_range_m = float(payload.get("repulsion_range_m"))
    if old_range_m != 200.0:
        raise ValueError(f"unexpected replay repulsion_range_m={old_range_m}")

    range_matches = list(
        re.finditer(
            r'("repulsion_range_m"\s*:\s*)(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',
            raw_payload,
        )
    )
    if len(range_matches) != 1:
        raise ValueError("task7-replay-data must contain exactly one repulsion_range_m")
    range_match = range_matches[0]
    if float(range_match.group(2)) != old_range_m:
        raise ValueError("raw and parsed repulsion_range_m disagree")

    frames_hash_before = hashlib.sha256(
        json.dumps(payload["frames"], sort_keys=True).encode()
    ).hexdigest()
    updated_payload = (
        raw_payload[: range_match.start(2)]
        + "50.0"
        + raw_payload[range_match.end(2) :]
    )
    parsed_updated_payload = json.loads(updated_payload)
    if float(parsed_updated_payload.get("repulsion_range_m")) != 50.0:
        raise ValueError("failed to set replay display repulsion_range_m=50")
    frames_hash_after = hashlib.sha256(
        json.dumps(parsed_updated_payload["frames"], sort_keys=True).encode()
    ).hexdigest()
    if frames_hash_after != frames_hash_before:
        raise ValueError("replay HTML postprocess changed frames")

    old_xy_note = "实体、实体外 10 m 硬规划边界和实体外 200 m 软斥力范围保持不同语义。"
    if html.count(old_xy_note) != 1:
        raise ValueError("expected exactly one legacy X-Y safety note")
    updated_html = html[:data_start] + updated_payload + html[data_end:]
    updated_html = updated_html.replace(old_xy_note, REPLAY_SOFT_RANGE_NOTE, 1)
    old_legend = "实体外 200 m 软斥力范围"
    if updated_html.count(old_legend) != 1:
        raise ValueError("expected exactly one legacy soft-range legend")
    updated_html = updated_html.replace(old_legend, "实体外 50 m 普通软斥力圈", 1)
    html_path.write_text(updated_html, encoding="utf-8")
    return {
        "old_repulsion_range_m": old_range_m,
        "new_repulsion_range_m": 50.0,
        "frames_count": len(payload["frames"]),
        "frames_sha256": frames_hash_after,
    }


def _update_replay_manifest_hashes(output_dir: Path, replay_html_path: Path) -> dict[str, str]:
    """更新本次 HTML 后处理直接影响的两个清单记录。"""

    replay_html_sha256 = _sha256_file(replay_html_path)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"]["chapter4_replay.html"] = replay_html_sha256
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    direct_manifest_path = output_dir / "direct_waypoint_manifest.json"
    direct_manifest = json.loads(direct_manifest_path.read_text(encoding="utf-8"))
    direct_manifest["sha256"]["chapter4_replay.html"] = replay_html_sha256
    direct_manifest["sha256"]["manifest.json"] = _sha256_file(manifest_path)
    direct_manifest_path.write_text(
        json.dumps(direct_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "chapter4_replay.html": replay_html_sha256,
        "manifest.json": _sha256_file(manifest_path),
        "direct_waypoint_manifest.json": _sha256_file(direct_manifest_path),
    }


@contextmanager
def soft_repulsion_50m_scope() -> Iterator[dict[str, float]]:
    """临时把普通圆柱软斥力截短到 50 m，不改变传入配置。"""

    original_weight = planning._repulsion_weight

    def truncated_weight(clearance_m: float, config: object) -> float:
        # 实验边界是硬截断；50 m 处不做平滑，近区仍调用原始权重。
        if float(clearance_m) >= SOFT_REPULSION_CUTOFF_M:
            return 0.0
        return original_weight(clearance_m, config)

    planning._repulsion_weight = truncated_weight
    try:
        yield {"cutoff_m": SOFT_REPULSION_CUTOFF_M}
    finally:
        planning._repulsion_weight = original_weight


@contextmanager
def smooth_soft_repulsion_50m_scope() -> Iterator[dict[str, float]]:
    """在 40–50 m 外缘平滑关闭普通圆柱软斥力。"""

    original_weight = planning._repulsion_weight
    fade_width_m = SOFT_REPULSION_CUTOFF_M - SMOOTH_REPULSION_FADE_START_M

    def smooth_weight(clearance_m: float, config: object) -> float:
        clearance = float(clearance_m)
        if clearance >= SOFT_REPULSION_CUTOFF_M:
            return 0.0
        original = original_weight(clearance, config)
        if clearance <= SMOOTH_REPULSION_FADE_START_M:
            return original
        remaining = (SOFT_REPULSION_CUTOFF_M - clearance) / fade_width_m
        fade = remaining * remaining * (3.0 - 2.0 * remaining)
        return float(original * fade)

    planning._repulsion_weight = smooth_weight
    try:
        yield {
            "fade_start_m": SMOOTH_REPULSION_FADE_START_M,
            "cutoff_m": SOFT_REPULSION_CUTOFF_M,
        }
    finally:
        planning._repulsion_weight = original_weight


def main() -> int:
    output_root = EXPERIMENT_ROOT / "soft_repulsion_50m_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_fast_angular_pair_config(duration_s=80.0)
    with soft_repulsion_50m_scope(), bounded_pair_safety_scope():
        engine = DirectWaypointPairEngine(config, output_root)
        completed = engine.run()
    report = write_direct_waypoint_artifacts(engine, completed)
    output_dir = Path(report["artifacts"]["engine_output_dir"])
    replay_html_path = output_dir / "chapter4_replay.html"
    html_audit = postprocess_replay_html(replay_html_path)
    manifest_hashes = _update_replay_manifest_hashes(output_dir, replay_html_path)
    override_path = output_dir / "soft_repulsion_override.json"
    override = {
        "ordinary_cylinder_soft_repulsion_cutoff_m": SOFT_REPULSION_CUTOFF_M,
        "ordinary_soft_repulsion_rule": "clearance_m < 50: original _repulsion_weight(clearance_m, config); clearance_m >= 50: 0",
        "config_repulsion_range_m": float(config.repulsion_range_m),
        "environment_obstacle_force_detection_range_m": 200.0,
        "kinematic_cylinder_escape_range_m": 200.0,
        "boundary_rules_unchanged": True,
        "pid_astar_speed_and_waypoint_thresholds_unchanged": True,
        "waypoint_radius_m": float(config.waypoint_radius_m),
        "hard_cutoff_at_50m_discontinuous": True,
        "config_replaced_or_mutated": False,
        "production_code_modified": False,
        "html_soft_circle_display_m": float(html_audit["new_repulsion_range_m"]),
        "html_note": "本回放蓝色普通软斥力圈显示为实体表面外 50 m；前方探测和高速保护仍保持 200 m。",
    }
    override_path.write_text(json.dumps(override, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "soft_repulsion_cutoff_m": SOFT_REPULSION_CUTOFF_M,
        "config_repulsion_range_m": float(config.repulsion_range_m),
        "config_repulsion_split_m": float(config.repulsion_split_m),
        "baseline_config_json": str(BASELINE_CONFIG_PATH.resolve()),
        "termination": report["metrics"]["termination"],
        "waypoint_arrival_count": report["metrics"]["waypoint_arrival_count"],
        "last_waypoint_arrival": engine.pair_waypoint_arrivals[-1] if engine.pair_waypoint_arrivals else None,
        "full_config_json_equal": report["parameter_audit"]["full_config_json_equal"],
        "output_dir": report["artifacts"]["engine_output_dir"],
        "report_json": report["artifacts"]["report_json"],
        "override_json": str(override_path.resolve()),
        "html_soft_circle_display_m": html_audit["new_repulsion_range_m"],
        "html_frames_sha256": html_audit["frames_sha256"],
        "affected_manifest_sha256": manifest_hashes,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["metrics"]["termination"] != "invalid" and report["parameter_audit"]["full_config_json_equal"] else 1


__all__ = [
    "DirectWaypointPairEngine",
    "SMOOTH_REPULSION_FADE_START_M",
    "SOFT_REPULSION_CUTOFF_M",
    "bounded_pair_safety_scope",
    "build_fast_angular_pair_config",
    "main",
    "postprocess_replay_html",
    "smooth_soft_repulsion_50m_scope",
    "soft_repulsion_50m_scope",
    "write_direct_waypoint_artifacts",
]


if __name__ == "__main__":
    raise SystemExit(main())
