"""固定跟踪当前 A* 航点的真实一对一有界运行入口。

只在本临时实验中替换选定友方 UAV 的控制输入：航点推进、敌方逃逸、
环境安全层和机体系真值传播仍走既有一对一链路；不建立或推进连续参考。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import planning, state_dynamics
from chapter4_simulation.artifacts import _jsonable
from run_cascade_pair import (
    PAIR_ENEMY_ID,
    PAIR_FRIENDLY_ID,
    CascadePairEngine,
    _control_payload,
    _hash_file,
    _limit_payload,
    _pair_metrics,
    _write_controls_csv,
    bounded_pair_safety_scope,
)
from run_continuous_cascade_pair import ContinuousCascadePairEngine
from run_fast_angular_cascade_pair import build_fast_angular_pair_config
from waypoint_tracking_validation.controller import ReferenceTarget


_EPS = 1e-12
BASELINE_CONFIG_PATH = (
    EXPERIMENT_ROOT
    / "continuous_cascade_reference_hook_fixed_runs"
    / "real_runs"
    / "chapter4-20260824-c9025da48fd5"
    / "config.json"
)


def _unit(value: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm > _EPS:
        return value / norm
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm > _EPS:
        return fallback / fallback_norm
    return np.array([1.0, 0.0, 0.0], dtype=float)


class _PredictiveEnemyEscapeConfig:
    """代理冻结场景配置，只为一对一敌机显式开启预测逃逸。"""

    __slots__ = ("_base",)
    enemy_predictive_escape_enabled = True

    def __init__(self, base: object) -> None:
        self._base = base

    def __getattr__(self, name: str) -> object:
        return getattr(self._base, name)


class DirectWaypointPairEngine(ContinuousCascadePairEngine):
    """复用串级控制器记录，但只把当前锁定 A* 航点送入制导。"""

    def __init__(self, *args, mode_handoff=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode_handoff = mode_handoff
        self._enemy_escape_config = _PredictiveEnemyEscapeConfig(self.config)

    def _initialize_runtime(self) -> None:
        # 直接走 CascadePairEngine 的初始化，绕过连续参考状态的创建逻辑。
        CascadePairEngine._initialize_runtime(self)
        if self.mode_handoff:
            self.controller.cross_medium = True
            self.controller.direction_pid.cross_medium = True
        self.reference_state = None
        self.reference_events = []
        self._pending_reference = None
        self._safety_calls_this_step = 0
        self.safety_call_count = 0
        self._unsupported_reference_reason = None

    def _apply_plan_batch(self) -> None:
        # 不调用 ContinuousCascadePairEngine._apply_plan_batch，避免构建 reference_state。
        CascadePairEngine._apply_plan_batch(self)

    def _refresh_route_progress(self, snapshot: object) -> None:
        # CascadePairEngine 的 MRO 命中 IsolatedPairEngine，保留 pair_waypoint_arrivals。
        CascadePairEngine._refresh_route_progress(self, snapshot)

    def _attach_pending_tail(self, owner_id: str) -> None:
        # 原链只附加正式路线，不创建连续参考尾段。
        CascadePairEngine._attach_pending_tail(self, owner_id)

    def _guidance_dynamics(self) -> dict[str, state_dynamics.GuidanceCommand]:
        self._safety_calls_this_step = 0
        self._pending_reference = None
        friend = self.world_state.states.get(PAIR_FRIENDLY_ID)
        enemy = self.world_state.states.get(PAIR_ENEMY_ID)
        if friend is None or enemy is None:
            raise RuntimeError("一对一直接航点入口缺少选定单位")
        route = self.routes.get(PAIR_FRIENDLY_ID)
        decision = self._plan_decisions.get(PAIR_FRIENDLY_ID) if self.mode_handoff else None
        near_pursuit = decision is not None and decision.mode == "potential_field"
        if route is None and not near_pursuit:
            raise RuntimeError("direct_waypoint_route_missing")
        if self.controller is None or self.profile is None:
            raise RuntimeError("直接航点控制器尚未初始化")

        actual_position = state_dynamics.world_position(friend)
        medium = state_dynamics._uav_medium(friend) if self.mode_handoff else "air"
        limits = self.config.uav_motion_limits[("friendly", medium)]
        if near_pursuit:
            active_waypoint = None
            reference_position = np.asarray(decision.attraction_point_m).copy()
            delta = reference_position - actual_position
            reference_direction = _unit(delta, self.controller.last_direction_w)
            feedforward_speed = float(limits.u_max_mps) if np.linalg.norm(delta) > _EPS else 0.
            route_speed_fraction = 1. if feedforward_speed > 0. else 0.
        elif route.terminal_mode or len(route.waypoints_m) == 0:
            active_waypoint = None
            reference_position = actual_position.copy()
            reference_direction = self.controller.last_direction_w.copy()
            feedforward_speed = 0.0
            route_speed_fraction = 0.0
        else:
            active_waypoint = np.asarray(route.waypoints_m[route.waypoint_index], dtype=float).copy()
            waypoint_delta = active_waypoint - actual_position
            reference_direction = _unit(waypoint_delta, self.controller.last_direction_w)
            if self.mode_handoff:
                owner = self._friendly_planning_states()[PAIR_FRIENDLY_ID]
                speed_cap = limits.u_max_mps * self._route_speed_fraction(owner)
            else:
                speed_cap = self._owner_speed_cap_mps(route)
            feedforward_speed = 0.0 if speed_cap is None else float(speed_cap)
            route_speed_fraction = float(feedforward_speed / max(float(limits.u_max_mps), _EPS))
            reference_position = active_waypoint.copy()

        position_error = reference_position - actual_position
        velocity_reference = reference_direction * feedforward_speed
        velocity_intent = velocity_reference + float(self.profile.gains.position_kp) * position_error
        intent_norm = float(np.linalg.norm(velocity_intent))
        intent_fraction = float(np.clip(intent_norm / max(float(limits.u_max_mps), _EPS), 0.0, 1.0))
        raw_command = state_dynamics.GuidanceCommand(
            tuple(float(value) for value in velocity_intent),
            intent_fraction,
        )
        safe_result = self._safe_once(friend, raw_command)
        safe_direction_raw = np.asarray(safe_result.desired_world_direction, dtype=float)
        safe_direction_norm = float(np.linalg.norm(safe_direction_raw))
        safe_fraction = float(np.clip(safe_result.desired_speed_fraction, 0.0, 1.0))
        if safe_direction_norm <= _EPS or safe_fraction <= _EPS:
            controller_direction = self.controller.last_direction_w.copy()
            controller_speed = 0.0
        else:
            controller_direction = safe_direction_raw / safe_direction_norm
            controller_speed = float(limits.u_max_mps) * safe_fraction
        controller_target = ReferenceTarget(
            actual_position.copy(),
            controller_direction,
            controller_speed,
        )
        reference_meta = {
            "continuous_reference_used": False,
            "reference_mode": "plan_decision_potential_field" if near_pursuit else "direct_locked_astar_waypoint",
            "planning_mode": decision.mode if decision is not None else "astar",
            "medium": medium,
            "active_waypoint_m": None if active_waypoint is None else active_waypoint.tolist(),
            "active_waypoint_index": None if active_waypoint is None else int(route.waypoint_index),
            "route_planned_at_s": None if route is None else float(route.planned_at_s),
            "reference_position_m": reference_position.tolist(),
            "reference_direction_w": reference_direction.tolist(),
            "reference_speed_mps": float(feedforward_speed),
            "feedforward_speed_mps": float(feedforward_speed),
            "route_speed_fraction_cap": float(route_speed_fraction),
            "position_error_for_p_m": position_error.tolist(),
            "velocity_reference_world_mps": velocity_reference.tolist(),
            "velocity_intent_before_safety_mps": velocity_intent.tolist(),
            "intent_speed_fraction": intent_fraction,
            "safe_direction_w": controller_direction.tolist(),
            "safe_speed_fraction": safe_fraction,
            "safety_applied_once": True,
        }
        self._pending_reference = {
            "target": controller_target,
            "reference_meta": reference_meta,
            "safe_command": safe_result,
            "controller_position_target_m": actual_position.tolist(),
            "position_error_after_safety_m": 0.0,
        }

        enemy_intent = planning.enemy_escape_intent(
            enemy,
            [friend],
            self._enemy_escape_config,
            self.config.enemy_escape_near_m,
            self.config.enemy_escape_far_m,
        )
        enemy_safe = self._safe_once(enemy, enemy_intent)
        self._current_guidances = {
            PAIR_FRIENDLY_ID: safe_result,
            PAIR_ENEMY_ID: enemy_safe,
        }
        if self._safety_calls_this_step != 2:
            raise RuntimeError(f"直接航点安全调用次数异常: {self._safety_calls_this_step}")
        return self._current_guidances


def _baseline_config_audit(config: Any) -> dict[str, Any]:
    effective = _jsonable(config)
    if not BASELINE_CONFIG_PATH.is_file():
        return {
            "baseline_config_json": str(BASELINE_CONFIG_PATH.resolve()),
            "baseline_config_exists": False,
            "full_config_json_equal": False,
            "effective_config": effective,
        }
    baseline = json.loads(BASELINE_CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "baseline_config_json": str(BASELINE_CONFIG_PATH.resolve()),
        "baseline_config_exists": True,
        "baseline_config_sha256": _hash_file(BASELINE_CONFIG_PATH),
        "full_config_json_equal": effective == baseline,
        "effective_config": effective,
    }


def write_direct_waypoint_artifacts(
    engine: DirectWaypointPairEngine,
    completed: Any,
) -> dict[str, Any]:
    """写独立控制记录、报告和哈希清单；回放保持引擎原始三 Canvas HTML。"""

    output_dir = Path(completed.output_dir)
    controls_json = output_dir / "direct_waypoint_controls.json"
    controls_csv = output_dir / "direct_waypoint_controls.csv"
    report_json = output_dir / "direct_waypoint_report.json"
    report_md = output_dir / "direct_waypoint_report.md"
    manifest_path = output_dir / "direct_waypoint_manifest.json"

    controls_json.write_text(
        json.dumps(_jsonable(engine.direct_control_records), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_controls_csv(controls_csv, engine.direct_control_records)

    metrics = _pair_metrics(engine, completed)
    metrics["pair_waypoint_arrivals"] = list(engine.pair_waypoint_arrivals)
    metrics["continuous_reference_record_count"] = sum(
        bool(record.get("reference", {}).get("continuous_reference_used"))
        for record in engine.direct_control_records
    )
    config_audit = _baseline_config_audit(engine.config)
    report = {
        "scope": {
            "experiment": "真实一对一 FUAV-G2-ST1 → EUAV-T1 直接跟踪当前 A* 航点",
            "friendly_id": PAIR_FRIENDLY_ID,
            "enemy_id": PAIR_ENEMY_ID,
            "seed": 20260824,
            "duration_s": float(engine.config.duration_s),
            "dt_s": float(engine.config.dt_s),
            "production_multito_multi_mainline_modified": False,
            "old_outputs_overwritten": False,
            "replay_overlay": "none; chapter4_replay.html is the original engine HTML",
        },
        "implementation_contract": {
            "reference_mode": "direct_locked_astar_waypoint",
            "continuous_reference_used": False,
            "moving_guide_point": False,
            "route_progress_chain": "DirectWaypointPairEngine -> CascadePairEngine -> IsolatedPairEngine -> SimulationEngine",
            "advance_rule": "existing advance_route; 3D distance <= waypoint_radius_m; at most one waypoint per call",
            "safety_calls_per_step": 2,
            "truth_velocity_attitude_reset_on_switch": False,
            "controller_integral_reset_on_switch": False,
            "position_target_after_safety": "actual_position_m",
        },
        "parameter_audit": {
            "source_builder": "run_fast_angular_cascade_pair.build_fast_angular_pair_config(20260824)",
            "full_config_json_equal": config_audit["full_config_json_equal"],
            "waypoint_radius_m": float(engine.config.waypoint_radius_m),
            "dt_s": float(engine.config.dt_s),
            "limit_payload": _limit_payload(engine.config),
            "baseline_config_audit": config_audit,
        },
        "speed_policy": {
            "name": "formal_friendly_air_u_max_times_post_safety_route_fraction",
            "meaning": "当前锁定航点方向上的原 route_speed_fraction；feedforward_speed=u_max*该比例，不增加渐近停车、提前混合或新减速参数。",
        },
        "metrics": metrics,
        "artifacts": {
            "engine_output_dir": str(output_dir.resolve()),
            "replay_html": str((output_dir / "chapter4_replay.html").resolve()),
            "controls_json": str(controls_json.resolve()),
            "controls_csv": str(controls_csv.resolve()),
            "report_json": str(report_json.resolve()),
            "report_markdown": str(report_md.resolve()),
            "manifest": str(manifest_path.resolve()),
        },
        "evidence_boundary": "固定 seed、真实一对一夹具和离线三 Canvas 回放；不等于正式多对多集成、实机能力或硬实时验证。",
    }
    report_json.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    arrivals_text = json.dumps(_jsonable(engine.pair_waypoint_arrivals), ensure_ascii=False, indent=2)
    report_md.write_text(
        "\n".join(
            [
                "# 真实一对一直接 A* 航点跟踪报告",
                "",
                f"对象：`{PAIR_FRIENDLY_ID} → {PAIR_ENEMY_ID}`；seed `20260824`；时长 `{engine.config.duration_s:.1f} s`；dt `{engine.config.dt_s:.1f} s`。",
                "",
                "## 运行结果",
                "",
                f"- termination：`{metrics['termination']}`；end_time：`{metrics['end_time_s']}` s；trace frames：`{metrics['trace_frame_count']}`。",
                f"- 控制步数：`{metrics['controller_step_count']}`；安全调用总数：`{engine.safety_call_count}`；每步期望两次。",
                f"- 连续参考记录数：`{metrics['continuous_reference_record_count']}`；应为 0。",
                f"- A* 航点到账次数：`{metrics['waypoint_arrival_count']}`；全部在 5 m 内：`{metrics['all_waypoint_arrivals_within_radius']}`。",
                "",
                "## pair_waypoint_arrivals 原数组",
                "",
                "```json",
                arrivals_text,
                "```",
                "",
                "## 边界",
                "",
                "- 直接使用当前锁定 A* 航点；三维距离 `<= waypoint_radius_m` 时沿用既有 `advance_route`，单次最多推进一个航点。",
                "- 不建立/推进 `reference_state`，不使用 90% 规则，不创建独立移动引路点。",
                "- 航点切换不重置 truth 速度、姿态或串级控制器积分；安全后位置目标锁回实际位置。",
                "- 回放是引擎原始三 Canvas HTML，没有连续参考 overlay；结果为 `invalid` 或 `timeout` 时原样保留。",
                "",
                "## 产物",
                "",
                f"- 回放：`{(output_dir / 'chapter4_replay.html').resolve()}`",
                f"- 控制记录：`{controls_json.resolve()}`、`{controls_csv.resolve()}`",
                f"- 报告：`{report_json.resolve()}`",
                f"- 哈希清单：`{manifest_path.resolve()}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    files = [
        output_dir / "config.json",
        output_dir / "manifest.json",
        output_dir / "diagnostics.json",
        output_dir / "chapter4_replay.html",
        controls_json,
        controls_csv,
        report_json,
        report_md,
    ]
    files = [path for path in files if path.is_file()]
    manifest_path.write_text(
        json.dumps(
            {
                "status": "invalid" if metrics["termination"] == "invalid" else "complete",
                "files": [path.name for path in files],
                "sha256": {path.name: _hash_file(path) for path in files},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    output_root = EXPERIMENT_ROOT / "direct_waypoint_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_fast_angular_pair_config(duration_s=80.0)
    with bounded_pair_safety_scope():
        engine = DirectWaypointPairEngine(config, output_root)
        completed = engine.run()
    report = write_direct_waypoint_artifacts(engine, completed)
    print(
        json.dumps(
            {
                "termination": report["metrics"]["termination"],
                "end_time_s": report["metrics"]["end_time_s"],
                "trace_frame_count": report["metrics"]["trace_frame_count"],
                "waypoint_arrival_count": report["metrics"]["waypoint_arrival_count"],
                "full_config_json_equal": report["parameter_audit"]["full_config_json_equal"],
                "continuous_reference_record_count": report["metrics"]["continuous_reference_record_count"],
                "output_dir": report["artifacts"]["engine_output_dir"],
                "replay_html": report["artifacts"]["replay_html"],
                "report_json": report["artifacts"]["report_json"],
                "fatal_diagnostic": report["metrics"]["fatal_diagnostic"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["metrics"]["termination"] != "invalid" and report["parameter_audit"]["full_config_json_equal"] else 1


__all__ = [
    "DirectWaypointPairEngine",
    "BASELINE_CONFIG_PATH",
    "build_fast_angular_pair_config",
    "main",
    "write_direct_waypoint_artifacts",
]


if __name__ == "__main__":
    raise SystemExit(main())
