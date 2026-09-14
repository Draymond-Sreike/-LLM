"""隔离关闭环境层前方直线净空 probe 的真实一对一运行入口。"""

from __future__ import annotations

from contextlib import contextmanager
import json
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
from run_soft_repulsion_50m_pair import (
    BASELINE_CONFIG_PATH,
    DirectWaypointPairEngine,
    _update_replay_manifest_hashes,
    bounded_pair_safety_scope,
    build_fast_angular_pair_config,
    postprocess_replay_html as _postprocess_50m_replay_html,
    soft_repulsion_50m_scope,
    write_direct_waypoint_artifacts,
)


FORWARD_PROBE_RANGE_M = 200.0
HTML_NO_FORWARD_NOTE = "前方直线检查已关闭；高速运动学圆柱保护仍为实体外 200 m。"
_LEGACY_FORWARD_NOTE = "前方探测和高速保护仍为实体外 200 m。"


@contextmanager
def no_forward_probe_scope() -> Iterator[dict[str, object]]:
    """只在本次隔离运行中移除环境层前方直线 probe，保留普通力。"""

    original_environment_force = planning._environment_obstacle_force
    original_combined_guidance = planning.combined_guidance

    def ordinary_environment_force(
        position: object,
        desired_direction: object,
        obstacles: object,
        bounds: object,
        config: object,
    ):
        del desired_direction
        return original_combined_guidance(
            position,
            position,
            obstacles,
            bounds,
            config,
        ).copy()

    planning._environment_obstacle_force = ordinary_environment_force
    try:
        yield {
            "forward_probe_enabled": False,
            "forward_probe_range_m": FORWARD_PROBE_RANGE_M,
        }
    finally:
        planning._environment_obstacle_force = original_environment_force


def postprocess_replay_html(html_path: Path) -> dict[str, object]:
    """复用 50m helper，仅替换不适用于本组的前方说明。"""

    audit = _postprocess_50m_replay_html(html_path)
    html = html_path.read_text(encoding="utf-8")
    if html.count(_LEGACY_FORWARD_NOTE) != 1:
        raise ValueError("expected exactly one legacy forward-probe note")
    html_path.write_text(
        html.replace(_LEGACY_FORWARD_NOTE, HTML_NO_FORWARD_NOTE, 1),
        encoding="utf-8",
    )
    audit["html_note"] = HTML_NO_FORWARD_NOTE
    return audit


def main() -> int:
    output_root = EXPERIMENT_ROOT / "no_forward_probe_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_fast_angular_pair_config(duration_s=80.0)
    with soft_repulsion_50m_scope(), no_forward_probe_scope(), bounded_pair_safety_scope():
        engine = DirectWaypointPairEngine(config, output_root)
        completed = engine.run()

    report = write_direct_waypoint_artifacts(engine, completed)
    output_dir = Path(report["artifacts"]["engine_output_dir"])
    replay_html_path = output_dir / "chapter4_replay.html"
    html_audit = postprocess_replay_html(replay_html_path)
    manifest_hashes = _update_replay_manifest_hashes(output_dir, replay_html_path)

    override_path = output_dir / "no_forward_probe_override.json"
    override = {
        "environment_obstacle_force_probe_enabled": False,
        "environment_obstacle_force_probe_range_m": FORWARD_PROBE_RANGE_M,
        "environment_obstacle_force_rule": "ordinary combined_guidance(position, position, obstacles, bounds, config) only",
        "ordinary_cylinder_soft_repulsion_cutoff_m": 50.0,
        "ordinary_soft_repulsion_rule": "clearance_m < 50: original _repulsion_weight(clearance_m, config); clearance_m >= 50: 0",
        "config_repulsion_range_m": float(config.repulsion_range_m),
        "kinematic_cylinder_escape_enabled": True,
        "kinematic_cylinder_escape_range_m": 200.0,
        "boundary_rules_unchanged": True,
        "pid_astar_speed_and_waypoint_thresholds_unchanged": True,
        "waypoint_radius_m": float(config.waypoint_radius_m),
        "config_replaced_or_mutated": False,
        "production_code_modified": False,
        "old_outputs_overwritten": False,
        "html_soft_circle_display_m": float(html_audit["new_repulsion_range_m"]),
        "html_note": HTML_NO_FORWARD_NOTE,
    }
    override_path.write_text(
        json.dumps(override, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "forward_probe_enabled": False,
        "forward_probe_range_m": FORWARD_PROBE_RANGE_M,
        "ordinary_soft_repulsion_cutoff_m": 50.0,
        "kinematic_cylinder_escape_range_m": 200.0,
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
        "html_note": HTML_NO_FORWARD_NOTE,
        "html_frames_sha256": html_audit["frames_sha256"],
        "affected_manifest_sha256": manifest_hashes,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["metrics"]["termination"] != "invalid" and report["parameter_audit"]["full_config_json_equal"] else 1


__all__ = [
    "FORWARD_PROBE_RANGE_M",
    "HTML_NO_FORWARD_NOTE",
    "main",
    "no_forward_probe_scope",
    "postprocess_replay_html",
]


if __name__ == "__main__":
    raise SystemExit(main())
