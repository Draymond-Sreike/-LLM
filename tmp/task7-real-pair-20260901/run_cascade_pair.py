"""把已验收的 A* 串级控制器接入真实一对一追击夹具。

本实验只替换选定友方打击兵的执行控制：A*、目标量测／估计、敌方逃逸、
环境安全层、航点账本、事件链和原始机体系传播器均来自既有一对一入口。
运动能力、共享速度／加速度／角速度限制和 dt 全部直接来自
``build_fixed_scenario(20260824)``；不读取 ``fast_profile.py``。
"""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import state_dynamics
from chapter4_simulation.scenario import ScenarioConfig, build_fixed_scenario, validate_scenario
from chapter4_simulation.artifacts import _jsonable
from run_real_pair import (
    IsolatedPairEngine,
    PAIR_ENEMY_ID,
    PAIR_FRIENDLY_ID,
    SEED,
    bounded_pair_safety_scope,
)
from waypoint_tracking_validation.controller import CascadeController, ReferenceTarget
from waypoint_tracking_validation.profile import CascadeGains, TrackingProfile


_EPS = 1e-12
_CONTROL_FIELDS = (
    "a_u_mps2",
    "a_w_mps2",
    "alpha_q_radps2",
    "alpha_r_radps2",
)
_UAV_LIMIT_FIELDS = (
    "u_max_mps",
    "w_abs_max_mps",
    "linear_acceleration_max_mps2",
    "q_abs_max_radps",
    "r_abs_max_radps",
    "angular_acceleration_max_radps2",
    "u_acceleration_abs_max_mps2",
    "w_acceleration_abs_max_mps2",
    "q_angular_acceleration_abs_radps2",
    "r_angular_acceleration_abs_max_radps2",
    "v_fixed_mps",
    "p_fixed_radps",
)
_USV_LIMIT_FIELDS = (
    "u_max_mps",
    "linear_acceleration_max_mps2",
    "r_abs_max_radps",
    "angular_acceleration_max_radps2",
    "planar_acceleration_max_mps2",
    "v_fixed_mps",
)


def build_pair_config(*, duration_s: float = 80.0) -> ScenarioConfig:
    """构造本轮隔离配置；只把正式场景时长缩短到首轮 80 s。"""

    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s 必须是有限正数")
    config = replace(build_fixed_scenario(SEED), duration_s=duration)
    validate_scenario(config)
    if config.dt_s != 0.1:
        raise AssertionError("本轮必须复用原一对一／多对多时钟 dt=0.1 s")
    return config


def _limit_payload(config: ScenarioConfig) -> dict[str, Any]:
    uav: dict[str, Any] = {}
    for (side, medium), limits in sorted(config.uav_motion_limits.items(), key=lambda item: str(item[0])):
        uav[f"{side}/{medium}"] = {
            field: float(getattr(limits, field))
            for field in _UAV_LIMIT_FIELDS
        }
    usv: dict[str, Any] = {}
    for side, limits in sorted(config.usv_motion_limits.items(), key=lambda item: str(item[0])):
        usv[str(side)] = {
            field: float(getattr(limits, field))
            for field in _USV_LIMIT_FIELDS
        }
    return {
        "uav_motion_limits": uav,
        "usv_motion_limits": usv,
    }


def _control_payload(control: state_dynamics.UavBodyControl) -> dict[str, float]:
    return {field: float(getattr(control, field)) for field in _CONTROL_FIELDS}


def _speed_ellipse(velocity_b_mps: np.ndarray, limits: object) -> float:
    return float(
        math.hypot(
            float(velocity_b_mps[0]) / float(limits.u_max_mps),
            float(velocity_b_mps[2]) / float(limits.w_abs_max_mps),
        )
    )


def _constraint_usage(state: state_dynamics.TruthState, applied: state_dynamics.UavBodyControl, config: ScenarioConfig) -> dict[str, float]:
    assert state.uav_state is not None
    body = state.uav_state
    medium = state_dynamics._uav_medium(state)
    limits = config.uav_motion_limits[("friendly", medium)]
    acceleration = np.array([applied.a_u_mps2, 0.0, applied.a_w_mps2], dtype=float)
    angular_acceleration = np.array([0.0, applied.alpha_q_radps2, applied.alpha_r_radps2], dtype=float)
    rates = np.asarray(body.omega_b_radps, dtype=float)
    return {
        "medium": medium,
        "speed_ellipse": _speed_ellipse(np.asarray(body.velocity_b_mps, dtype=float), limits),
        "linear_acceleration_norm_mps2": float(np.linalg.norm(acceleration)),
        "linear_acceleration_ratio": float(np.linalg.norm(acceleration) / limits.linear_acceleration_max_mps2),
        "u_acceleration_ratio": float(abs(applied.a_u_mps2) / limits.u_acceleration_abs_max_mps2),
        "w_acceleration_ratio": float(abs(applied.a_w_mps2) / limits.w_acceleration_abs_max_mps2),
        "q_rate_ratio": float(abs(rates[1]) / limits.q_abs_max_radps),
        "r_rate_ratio": float(abs(rates[2]) / limits.r_abs_max_radps),
        "angular_acceleration_norm_radps2": float(np.linalg.norm(angular_acceleration)),
        "angular_acceleration_ratio": float(np.linalg.norm(angular_acceleration) / limits.angular_acceleration_max_radps2),
        "q_acceleration_ratio": float(abs(applied.alpha_q_radps2) / limits.q_angular_acceleration_abs_radps2),
        "r_acceleration_ratio": float(abs(applied.alpha_r_radps2) / limits.r_angular_acceleration_abs_radps2),
    }


class CascadePairEngine(IsolatedPairEngine):
    """真实一对一链路中使用 CascadeController 的隔离引擎。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.profile: TrackingProfile | None = None
        self.controller: CascadeController | None = None
        self.direct_control_records: list[dict[str, Any]] = []
        self.run_started_wall_s: float | None = None
        self.run_finished_wall_s: float | None = None

    def _initialize_runtime(self) -> None:
        super()._initialize_runtime()
        limits = self.config.uav_motion_limits[("friendly", "air")]
        self.profile = TrackingProfile(
            dt_s=float(self.config.dt_s),
            waypoint_radius_m=float(self.config.waypoint_radius_m),
            cruise_mps=float(limits.u_max_mps),
            max_duration_s=float(self.config.duration_s),
            gains=CascadeGains(),
        )
        self.controller = CascadeController(
            self.config,
            self.profile.gains,
            profile=self.profile,
        )
        self.direct_control_records = []

    def _reference_for_controller(self, state: state_dynamics.TruthState) -> tuple[ReferenceTarget, dict[str, Any]]:
        if self.controller is None:
            raise RuntimeError("controller 尚未初始化")
        position = state_dynamics.world_position(state)
        route = self.routes.get(PAIR_FRIENDLY_ID)
        active_waypoint = self._active_waypoint(route)
        safe_command = self._current_guidances.get(PAIR_FRIENDLY_ID)
        if safe_command is None:
            direction = self.controller.last_direction_w.copy()
            speed_fraction = 0.0
        else:
            direction = np.asarray(safe_command.desired_world_direction, dtype=float)
            speed_fraction = float(safe_command.desired_speed_fraction)
            if float(np.linalg.norm(direction)) <= _EPS:
                direction = self.controller.last_direction_w.copy()
        limits = self.config.uav_motion_limits[("friendly", "air")]
        active = active_waypoint is not None and route is not None and not route.terminal_mode
        # 安全层明确要求停住时，位置环目标也锁在当前位置，避免 P 项重新
        # 把机体拉回被安全层压制的方向。正常运行时仍以当前锁定航点为位置目标。
        if not active or speed_fraction <= _EPS:
            target_position = position.copy()
            target_speed = 0.0
        else:
            target_position = np.asarray(active_waypoint, dtype=float).copy()
            target_speed = float(limits.u_max_mps) * speed_fraction
        target = ReferenceTarget(target_position, direction, target_speed)
        return target, {
            "target_id": PAIR_ENEMY_ID,
            "active_waypoint_m": target_position.tolist() if active else None,
            "active_waypoint_index": int(route.waypoint_index) if active and route is not None else None,
            "route_planned_at_s": float(route.planned_at_s) if route is not None else None,
            "environment_safety_applied": True,
            "safe_direction_w": direction.tolist(),
            "safe_speed_fraction": speed_fraction,
            "reference_speed_mps": target_speed,
            "reference_speed_policy": "formal_friendly_air_u_max_times_post_safety_route_fraction",
        }

    def _truth_propagation(self) -> tuple[state_dynamics.WorldState, state_dynamics.WorldState]:
        if self.controller is None:
            raise RuntimeError("controller 尚未初始化")
        previous = self.world_state
        updated: dict[str, state_dynamics.TruthState] = {}
        limits = self.config.uav_motion_limits[("friendly", "air")]
        for unit_id in sorted(previous.states):
            truth = previous.states[unit_id]
            command = self._current_guidances.get(
                unit_id,
                state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0),
            )
            if unit_id != PAIR_FRIENDLY_ID:
                updated[unit_id] = state_dynamics.propagate_truth_state(
                    truth,
                    command,
                    self.config,
                    self.config.dt_s,
                )
                continue
            if state_dynamics.medium_of(truth) != "air":
                raise RuntimeError("当前 CascadeController 只支持本轮选定的空中一对一对象，禁止静默跨介质")
            reference, reference_meta = self._reference_for_controller(truth)
            started = time.perf_counter()
            requested = self.controller.request(truth, reference, self.config.dt_s)
            next_state, applied = state_dynamics.propagate_uav_body_control(
                truth,
                requested,
                limits,
                self.config.dt_s,
            )
            self.controller.observe_applied(applied, self.config.dt_s)
            elapsed = time.perf_counter() - started
            before_body = truth.uav_state
            after_body = next_state.uav_state
            assert before_body is not None and after_body is not None
            record = {
                "time_s": float(self.simulation_time_s),
                "unit_id": PAIR_FRIENDLY_ID,
                "target_id": PAIR_ENEMY_ID,
                "dt_s": float(self.config.dt_s),
                "medium": state_dynamics.medium_of(truth),
                "reference": reference_meta,
                "reference_position_m": [float(value) for value in reference.position_w_m],
                "reference_direction_w": [float(value) for value in reference.velocity_direction_w],
                "reference_speed_mps": float(reference.speed_mps),
                "position_before_m": [float(value) for value in state_dynamics.world_position(truth)],
                "position_after_m": [float(value) for value in state_dynamics.world_position(next_state)],
                "world_velocity_before_mps": [float(value) for value in state_dynamics.world_velocity(truth)],
                "world_velocity_after_mps": [float(value) for value in state_dynamics.world_velocity(next_state)],
                "body_velocity_before_mps": [float(value) for value in before_body.velocity_b_mps],
                "body_velocity_after_mps": [float(value) for value in after_body.velocity_b_mps],
                "body_rates_before_radps": [float(value) for value in before_body.omega_b_radps],
                "body_rates_after_radps": [float(value) for value in after_body.omega_b_radps],
                "requested_control": _control_payload(requested),
                "applied_control": _control_payload(applied),
                "constraint_usage_before": _constraint_usage(truth, applied, self.config),
                "constraint_usage_after": _constraint_usage(next_state, applied, self.config),
                "controller_velocity_error_uw": [float(value) for value in self.controller.last_velocity_error_uw],
                "controller_integral_uw": [float(value) for value in self.controller.integral_uw],
                "controller_elapsed_s": float(elapsed),
                "request_observe_contract": self.controller._pending is None,
                "applied_finite": all(math.isfinite(value) for value in _control_payload(applied).values()),
            }
            self.direct_control_records.append(record)
            updated[unit_id] = next_state
        self.world_state = state_dynamics.WorldState(updated)
        self.simulation_time_s = round(self.simulation_time_s + self.config.dt_s, 10)
        return previous, self.world_state

    def run(self):
        self.run_started_wall_s = time.perf_counter()
        completed = super().run()
        self.run_finished_wall_s = time.perf_counter()
        return completed


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_controls_csv(path: Path, records: list[Mapping[str, Any]]) -> None:
    fields = (
        "time_s",
        "unit_id",
        "target_id",
        "dt_s",
        "reference_speed_mps",
        "safe_speed_fraction",
        "active_waypoint_index",
        "controller_elapsed_s",
        "a_u_mps2",
        "a_w_mps2",
        "alpha_q_radps2",
        "alpha_r_radps2",
        "u_mps",
        "w_mps",
        "speed_ellipse_after",
        "linear_acceleration_ratio",
        "angular_acceleration_ratio",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            applied = record["applied_control"]
            body_after = record["body_velocity_after_mps"]
            usage = record["constraint_usage_after"]
            reference = record["reference"]
            writer.writerow({
                "time_s": record["time_s"],
                "unit_id": record["unit_id"],
                "target_id": record["target_id"],
                "dt_s": record["dt_s"],
                "reference_speed_mps": record["reference_speed_mps"],
                "safe_speed_fraction": reference["safe_speed_fraction"],
                "active_waypoint_index": reference["active_waypoint_index"],
                "controller_elapsed_s": record["controller_elapsed_s"],
                "a_u_mps2": applied["a_u_mps2"],
                "a_w_mps2": applied["a_w_mps2"],
                "alpha_q_radps2": applied["alpha_q_radps2"],
                "alpha_r_radps2": applied["alpha_r_radps2"],
                "u_mps": body_after[0],
                "w_mps": body_after[2],
                "speed_ellipse_after": usage["speed_ellipse"],
                "linear_acceleration_ratio": usage["linear_acceleration_ratio"],
                "angular_acceleration_ratio": usage["angular_acceleration_ratio"],
            })


def _pair_metrics(engine: CascadePairEngine, completed: Any) -> dict[str, Any]:
    distances: list[float] = []
    friendly_speeds: list[float] = []
    for step in engine.trace_steps:
        friendly = step.states.get(PAIR_FRIENDLY_ID)
        enemy = step.states.get(PAIR_ENEMY_ID)
        if friendly is None or enemy is None:
            continue
        distances.append(float(np.linalg.norm(
            state_dynamics.world_position(friendly) - state_dynamics.world_position(enemy)
        )))
        friendly_speeds.append(float(np.linalg.norm(state_dynamics.world_velocity(friendly))))
    controller_times = [float(record["controller_elapsed_s"]) for record in engine.direct_control_records]
    limits = engine.config.uav_motion_limits[("friendly", "air")]
    return {
        "termination": completed.result.termination,
        "end_time_s": float(completed.result.end_time_s),
        "trace_frame_count": len(engine.trace_steps),
        "route_count": len([route for route in engine.route_records if route.owner_id == PAIR_FRIENDLY_ID]),
        "waypoint_arrival_count": len(engine.pair_waypoint_arrivals),
        "all_waypoint_arrivals_within_radius": all(item["within_waypoint_radius"] for item in engine.pair_waypoint_arrivals),
        "friendly_speed_max_mps": max(friendly_speeds, default=0.0),
        "friendly_speed_final_mps": friendly_speeds[-1] if friendly_speeds else None,
        "initial_pair_distance_m": distances[0] if distances else None,
        "minimum_pair_distance_m": min(distances, default=None),
        "final_pair_distance_m": distances[-1] if distances else None,
        "controller_step_count": len(engine.direct_control_records),
        "controller_elapsed_mean_ms": (float(np.mean(controller_times) * 1000.0) if controller_times else None),
        "controller_elapsed_p95_ms": (float(np.percentile(controller_times, 95) * 1000.0) if controller_times else None),
        "controller_elapsed_max_ms": (float(max(controller_times) * 1000.0) if controller_times else None),
        "friendly_air_limit_u_max_mps": float(limits.u_max_mps),
        "friendly_air_limit_w_abs_max_mps": float(limits.w_abs_max_mps),
        "friendly_air_limit_linear_acceleration_max_mps2": float(limits.linear_acceleration_max_mps2),
        "friendly_air_limit_q_max_degps": float(math.degrees(limits.q_abs_max_radps)),
        "friendly_air_limit_r_max_degps": float(math.degrees(limits.r_abs_max_radps)),
        "fatal_diagnostic": getattr(engine, "_fatal_error", None),
        "result_diagnostics": list(completed.result.diagnostics),
    }


def _write_supplemental_artifacts(engine: CascadePairEngine, completed: Any) -> dict[str, Any]:
    output_dir = Path(completed.output_dir)
    controls_json = output_dir / "cascade_controls.json"
    controls_csv = output_dir / "cascade_controls.csv"
    report_json = output_dir / "cascade_pair_report.json"
    report_md = output_dir / "cascade_pair_report.md"
    controls_json.write_text(
        json.dumps(_jsonable(engine.direct_control_records), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_controls_csv(controls_csv, engine.direct_control_records)
    source = build_fixed_scenario(SEED)
    config = engine.config
    friendly_air_u_max = float(config.uav_motion_limits[("friendly", "air")].u_max_mps)
    motion_equal = (
        config.uav_motion_limits == source.uav_motion_limits
        and config.usv_motion_limits == source.usv_motion_limits
        and config.dt_s == source.dt_s
    )
    metrics = _pair_metrics(engine, completed)
    report = {
        "scope": {
            "experiment": "真实一对一 FUAV-G2-ST1 → EUAV-T1 串级控制器接入",
            "friendly_id": PAIR_FRIENDLY_ID,
            "enemy_id": PAIR_ENEMY_ID,
            "seed": SEED,
            "duration_s": float(config.duration_s),
            "dt_s": float(config.dt_s),
            "production_multito_multi_mainline_modified": False,
            "controller_source": "waypoint_tracking_validation.CascadeController",
            "model": "原 chapter4 简化机体系模型：v=p=0，主动 u/w/q/r，四元数传播",
        },
        "parameter_audit": {
            "source_builder": "chapter4_simulation.scenario.build_fixed_scenario(20260824)",
            "motion_limits_equal_source": motion_equal,
            "uav_motion_limits_equal_source": config.uav_motion_limits == source.uav_motion_limits,
            "usv_motion_limits_equal_source": config.usv_motion_limits == source.usv_motion_limits,
            "dt_equal_source": config.dt_s == source.dt_s,
            "planning_voxel_size_m": float(config.voxel_size_m),
            "waypoint_radius_m": float(config.waypoint_radius_m),
            "replan_period_s": float(config.replan_period_s),
            "hard_clearance_m": float(config.hard_clearance_m),
            "bounded_pair_boundary_override": {
                "xy_range_m": 200.0,
                "z_range_m": 33.333333333333336,
                "reason": "既有一对一隔离夹具的环境安全范围；不属于运动单位能力包",
            },
            "source_limits": _limit_payload(source),
            "effective_limits": _limit_payload(config),
            "fast_profile_used": False,
        },
        "speed_policy": {
            "name": "formal_friendly_air_u_max_times_post_safety_route_fraction",
            "cruise_reference_mps": float(config.uav_motion_limits[("friendly", "air")].u_max_mps),
            "meaning": "不把5 m/s写入本轮；每步使用原多对多友方空中 u_max 与原A*／安全层返回速度比例的乘积，转弯和接近时可按原限制减速",
        },
        "metrics": metrics,
        "artifacts": {
            "engine_output_dir": str(output_dir.resolve()),
            "replay_html": str((output_dir / "chapter4_replay.html").resolve()),
            "controls_json": str(controls_json.resolve()),
            "controls_csv": str(controls_csv.resolve()),
        },
        "evidence_boundary": "该结果是复用多对多运动参数的真实一对一隔离运行；不等于正式多对多集成，也不等于实机或硬实时验证。",
    }
    report_json.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(
        "\n".join([
            "# 真实一对一串级控制器接入报告",
            "",
            f"对象：`{PAIR_FRIENDLY_ID} → {PAIR_ENEMY_ID}`；seed `{SEED}`；时长 `{config.duration_s:.1f} s`；dt `{config.dt_s:.1f} s`。",
            "",
            "## 结论",
            "",
            f"- 终止状态：`{metrics['termination']}`，结束时刻 `{metrics['end_time_s']:.1f} s`。",
            f"- 串级控制器真实执行步数：`{metrics['controller_step_count']}`；控制器平均耗时：`{metrics['controller_elapsed_mean_ms']}` ms；P95：`{metrics['controller_elapsed_p95_ms']}` ms。",
            f"- A* 航点到达记录：`{metrics['waypoint_arrival_count']}`；到达均在 `{config.waypoint_radius_m}` m 半径内：`{metrics['all_waypoint_arrivals_within_radius']}`。",
            f"- 我方最大世界系速度：`{metrics['friendly_speed_max_mps']}` m/s；初始／最终敌我距离：`{metrics['initial_pair_distance_m']}` / `{metrics['final_pair_distance_m']}` m；最近距离：`{metrics['minimum_pair_distance_m']}` m。",
            "",
            "## 参数边界",
            "",
            f"- 运动限制来自 `build_fixed_scenario(20260824)`，逐字段一致：`{motion_equal}`。",
            f"- 时间步长复用原场景：`{config.dt_s}` s；没有使用 waypoint 实验的 `0.01 s`。",
            f"- 速度参考不是固定 5 m/s，而是原友方空中 `u_max={friendly_air_u_max}` m/s 乘以原A*／安全层速度比例。",
            "- 既有一对一夹具仍保留 XY 200 m、Z 33.333333333333336 m 的环境安全边界；它不是运动单位限制，已单独列出。",
            "- 不使用 `vendor/pid_validation/fast_profile.py` 的专项角速度／角加速度包。",
            "",
            "## 产物",
            "",
            f"- 三视图回放：`{(output_dir / 'chapter4_replay.html').resolve()}`",
            f"- 控制逐步数据：`{controls_json.resolve()}`、`{controls_csv.resolve()}`",
            f"- 本报告：`{report_json.resolve()}`",
            "",
            "证据边界：本轮只支持固定 seed、真实敌方移动和一对一隔离链路；不冒充正式多对多集成结果。",
        ]) + "\n",
        encoding="utf-8",
    )
    supplemental = (controls_json, controls_csv, report_json, report_md)
    manifest = {
        "status": "complete",
        "files": [path.name for path in supplemental],
        "sha256": {path.name: _hash_file(path) for path in supplemental},
    }
    (output_dir / "cascade_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    output_root = EXPERIMENT_ROOT / "cascade_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_pair_config()
    with bounded_pair_safety_scope():
        engine = CascadePairEngine(config, output_root)
        completed = engine.run()
    report = _write_supplemental_artifacts(engine, completed)
    summary = {
        "termination": report["metrics"]["termination"],
        "end_time_s": report["metrics"]["end_time_s"],
        "motion_limits_equal_source": report["parameter_audit"]["motion_limits_equal_source"],
        "fast_profile_used": report["parameter_audit"]["fast_profile_used"],
        "output_dir": report["artifacts"]["engine_output_dir"],
        "replay_html": report["artifacts"]["replay_html"],
        "report_json": report["artifacts"]["controls_json"].replace("cascade_controls.json", "cascade_pair_report.json"),
        "controller_step_count": report["metrics"]["controller_step_count"],
        "fatal_diagnostic": report["metrics"]["fatal_diagnostic"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["metrics"]["termination"] != "invalid" and report["parameter_audit"]["motion_limits_equal_source"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
