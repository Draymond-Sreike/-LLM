"""一对一连续参考对照实验的跨介质运动限制入口。

本入口复用 ``run_continuous_cascade_pair`` 的真实一对一引擎和三 Canvas
回放，把 ``fast_profile.LIMITS_DEG`` 中的五个友方空中角运动字段写入
独立配置，并将修改后的友方空中全部主动运动上限按 50% 派生到友方水下。
fast_profile 中的 ``DT_S=.01`` 不属于本实验，明确不读取。
"""

from __future__ import annotations

from dataclasses import fields, replace
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import state_dynamics
from chapter4_simulation.artifacts import _jsonable
from chapter4_simulation.scenario import ScenarioConfig, build_fixed_scenario, validate_scenario
from run_cascade_pair import (
    PAIR_ENEMY_ID,
    PAIR_FRIENDLY_ID,
    SEED,
    _hash_file,
    _limit_payload,
    bounded_pair_safety_scope,
)
from run_continuous_cascade_pair import (
    ContinuousCascadePairEngine,
    _augment_continuous_replay_html,
    _pair_metrics,
    _write_controls_csv,
)
from waypoint_tracking_validation.vendor.pid_validation.fast_profile import LIMITS_DEG


_AUTHORIZED_FIELDS = tuple(LIMITS_DEG)
_FRIENDLY_UNDERWATER_AIR_FRACTION = 0.5
_UNDERWATER_ACTIVE_LIMIT_FIELDS = (
    "u_max_mps",
    "w_abs_max_mps",
    "linear_acceleration_max_mps2",
    "q_abs_max_radps",
    "r_abs_max_radps",
    "angular_acceleration_max_radps2",
    "u_acceleration_abs_max_mps2",
    "w_acceleration_abs_max_mps2",
    "q_angular_acceleration_abs_radps2",
    "r_angular_acceleration_abs_radps2",
)
_EPS = 1e-12


def _validated_duration(duration_s: float) -> float:
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s 必须是有限正数")
    return duration


def build_baseline_pair_config(*, duration_s: float = 80.0) -> ScenarioConfig:
    """返回未修改角运动包的当前一对一基线配置。"""

    config = replace(build_fixed_scenario(SEED), duration_s=_validated_duration(duration_s))
    validate_scenario(config)
    if config.dt_s != 0.1:
        raise AssertionError("一对一基线 dt 必须为 0.1 s")
    return config


def build_fast_angular_pair_config(*, duration_s: float = 80.0) -> ScenarioConfig:
    """同步空中快角参数，并按空中有效上限的 50%派生友方水下主动上限。"""

    baseline = build_baseline_pair_config(duration_s=duration_s)
    mapping = dict(baseline.uav_motion_limits)
    baseline_limits = mapping[("friendly", "air")]
    mapping[("friendly", "air")] = replace(
        baseline_limits,
        **{field_name: math.radians(float(value)) for field_name, value in LIMITS_DEG.items()},
    )
    effective_air_limits = mapping[("friendly", "air")]
    baseline_underwater_limits = mapping[("friendly", "underwater")]
    mapping[("friendly", "underwater")] = replace(
        baseline_underwater_limits,
        **{
            field_name: float(getattr(effective_air_limits, field_name))
            * _FRIENDLY_UNDERWATER_AIR_FRACTION
            for field_name in _UNDERWATER_ACTIVE_LIMIT_FIELDS
        },
    )
    config = replace(baseline, uav_motion_limits=mapping)
    validate_scenario(config)
    if config.dt_s != 0.1:
        raise AssertionError("fast angular 对照必须保持 dt=0.1 s；不得使用 fast_profile.DT_S")
    return config


def _changed_limit_fields(
    baseline: ScenarioConfig,
    effective: ScenarioConfig,
    key: tuple[str, str],
) -> list[str]:
    base_limits = baseline.uav_motion_limits[key]
    effective_limits = effective.uav_motion_limits[key]
    return [
        field.name
        for field in fields(base_limits)
        if getattr(base_limits, field.name) != getattr(effective_limits, field.name)
    ]


def _direction_error_metrics(records: list[Mapping[str, Any]]) -> dict[str, float | int | None]:
    errors: list[float] = []
    for record in records:
        velocity = np.asarray(record["world_velocity_after_mps"], dtype=float)
        direction = np.asarray(record["reference_direction_w"], dtype=float)
        velocity_norm = float(np.linalg.norm(velocity))
        direction_norm = float(np.linalg.norm(direction))
        if velocity_norm <= _EPS or direction_norm <= _EPS:
            continue
        cosine = float(np.clip(np.dot(velocity, direction) / (velocity_norm * direction_norm), -1.0, 1.0))
        errors.append(math.degrees(math.acos(cosine)))
    return {
        "sample_count": len(errors),
        "max_deg": max(errors, default=None),
        "mean_deg": float(np.mean(errors)) if errors else None,
        "p95_deg": float(np.percentile(errors, 95)) if errors else None,
    }


def _trajectory_metrics(engine: ContinuousCascadePairEngine) -> dict[str, Any]:
    positions: list[np.ndarray] = []
    for step in engine.trace_steps:
        state = step.states.get(PAIR_FRIENDLY_ID)
        if state is not None:
            positions.append(state_dynamics.world_position(state).astype(float, copy=True))
    if len(positions) >= 2:
        deltas = [float(np.linalg.norm(second - first)) for first, second in zip(positions, positions[1:])]
        path_length = float(sum(deltas))
        net_displacement = float(np.linalg.norm(positions[-1] - positions[0]))
    else:
        path_length = 0.0
        net_displacement = 0.0

    records = list(engine.direct_control_records)
    direction_error = _direction_error_metrics(records)
    rate_ratios = [float(record["constraint_usage_after"]["r_rate_ratio"]) for record in records]
    q_rate_ratios = [float(record["constraint_usage_after"]["q_rate_ratio"]) for record in records]
    angular_acceleration_ratios = [
        float(record["constraint_usage_after"]["angular_acceleration_ratio"])
        for record in records
    ]
    r_acceleration_ratios = [
        float(record["constraint_usage_after"]["r_acceleration_ratio"])
        for record in records
    ]
    return {
        "friendly_actual_path_length_m": path_length,
        "friendly_net_displacement_m": net_displacement,
        "turning_error_world_velocity_vs_reference_deg": direction_error,
        "angular_limit_usage": {
            "r_rate_max_ratio": max(rate_ratios, default=None),
            "r_rate_mean_ratio": float(np.mean(rate_ratios)) if rate_ratios else None,
            "q_rate_max_ratio": max(q_rate_ratios, default=None),
            "angular_acceleration_max_ratio": max(angular_acceleration_ratios, default=None),
            "r_acceleration_max_ratio": max(r_acceleration_ratios, default=None),
        },
    }


def _update_engine_manifest(output_dir: Path) -> None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"引擎未生成 manifest.json: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("sha256", {})["chapter4_replay.html"] = _hash_file(output_dir / "chapter4_replay.html")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_fast_angular_artifacts(
    engine: ContinuousCascadePairEngine,
    completed: Any,
) -> dict[str, Any]:
    """写出独立报告并更新本次新产物的回放哈希。"""

    output_dir = Path(completed.output_dir)
    html_path = output_dir / "chapter4_replay.html"
    _augment_continuous_replay_html(html_path, engine.direct_control_records, float(engine.config.dt_s))
    _update_engine_manifest(output_dir)

    controls_json = output_dir / "fast_angular_controls.json"
    controls_csv = output_dir / "fast_angular_controls.csv"
    report_json = output_dir / "fast_angular_pair_report.json"
    report_md = output_dir / "fast_angular_pair_report.md"
    controls_json.write_text(
        json.dumps(_jsonable(engine.direct_control_records), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_controls_csv(controls_csv, engine.direct_control_records)

    baseline = build_baseline_pair_config(duration_s=float(engine.config.duration_s))
    friendly_air_changed_fields = _changed_limit_fields(baseline, engine.config, ("friendly", "air"))
    friendly_underwater_changed_fields = _changed_limit_fields(
        baseline,
        engine.config,
        ("friendly", "underwater"),
    )
    authorized_changed_fields = {
        "friendly/air": list(_AUTHORIZED_FIELDS),
        "friendly/underwater": list(_AUTHORIZED_FIELDS),
    }
    friendly_underwater_half_of_air = all(
        math.isclose(
            float(getattr(engine.config.uav_motion_limits[("friendly", "underwater")], field_name)),
            float(getattr(engine.config.uav_motion_limits[("friendly", "air")], field_name))
            * _FRIENDLY_UNDERWATER_AIR_FRACTION,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for field_name in _UNDERWATER_ACTIVE_LIMIT_FIELDS
    )
    only_authorized_friendly_motion_fields_changed = (
        set(friendly_air_changed_fields) == set(_AUTHORIZED_FIELDS)
        and set(friendly_underwater_changed_fields) == set(_AUTHORIZED_FIELDS)
        and all(
            engine.config.uav_motion_limits[key] == baseline.uav_motion_limits[key]
            for key in baseline.uav_motion_limits
            if key not in (("friendly", "air"), ("friendly", "underwater"))
        )
        and engine.config.usv_motion_limits == baseline.usv_motion_limits
    )
    metrics = _pair_metrics(engine, completed)
    metrics.update(_trajectory_metrics(engine))
    fast_manifest = output_dir / "fast_angular_manifest.json"
    parameter_audit = {
        "source_builder": "chapter4_simulation.scenario.build_fixed_scenario(20260824)",
        "angular_limit_source": "waypoint_tracking_validation/vendor/pid_validation/fast_profile.py::LIMITS_DEG",
        "friendly_air_changed_fields": friendly_air_changed_fields,
        "friendly_underwater_changed_fields": friendly_underwater_changed_fields,
        "authorized_changed_fields": authorized_changed_fields,
        "friendly_underwater_active_limit_fields": list(_UNDERWATER_ACTIVE_LIMIT_FIELDS),
        "only_authorized_friendly_motion_fields_changed": only_authorized_friendly_motion_fields_changed,
        "friendly_underwater_active_limits_half_of_friendly_air": friendly_underwater_half_of_air,
        "friendly_underwater_air_fraction": _FRIENDLY_UNDERWATER_AIR_FRACTION,
        "fast_profile_limits_used": True,
        "fast_profile_full_config_used": False,
        "fast_profile_dt_used": False,
        "dt_equal_source": engine.config.dt_s == baseline.dt_s == 0.1,
        "duration_s_equal_requested": float(engine.config.duration_s) == float(baseline.duration_s),
        "uav_enemy_limits_equal_source": all(
            engine.config.uav_motion_limits[key] == baseline.uav_motion_limits[key]
            for key in baseline.uav_motion_limits
            if key[0] == "enemy"
        ),
        "friendly_fixed_dof_equal_source": all(
            engine.config.uav_motion_limits[key].v_fixed_mps == baseline.uav_motion_limits[key].v_fixed_mps
            and engine.config.uav_motion_limits[key].p_fixed_radps == baseline.uav_motion_limits[key].p_fixed_radps
            for key in (("friendly", "air"), ("friendly", "underwater"))
        ),
        "usv_motion_limits_equal_source": engine.config.usv_motion_limits == baseline.usv_motion_limits,
        "source_limits": _limit_payload(baseline),
        "effective_limits": _limit_payload(engine.config),
    }
    report = {
        "scope": {
            "experiment": "真实一对一 FUAV-G2-ST1 → EUAV-T1 fast angular 连续参考串级对照",
            "friendly_id": PAIR_FRIENDLY_ID,
            "enemy_id": PAIR_ENEMY_ID,
            "seed": SEED,
            "duration_s": float(engine.config.duration_s),
            "dt_s": float(engine.config.dt_s),
            "production_multito_multi_mainline_modified": False,
            "old_outputs_overwritten": False,
            "controller_source": "waypoint_tracking_validation.CascadeController",
            "reference_source": "run_continuous_cascade_pair.ContinuousCascadePairEngine",
        },
        "parameter_audit": parameter_audit,
        "speed_policy": {
            "name": "existing route_speed_fraction with effective medium-specific friendly UAV u_max",
            "cruise_reference_mps": float(engine.config.uav_motion_limits[("friendly", "air")].u_max_mps),
            "five_mps_cruise_imported": False,
            "meaning": "空中同步 fast_profile 角运动字段；水下主动运动上限按有效空中对应值的 50% 派生；dt、参考推进、安全层和控制器保持基线。",
        },
        "metrics": metrics,
        "artifacts": {
            "engine_output_dir": str(output_dir.resolve()),
            "replay_html": str(html_path.resolve()),
            "controls_json": str(controls_json.resolve()),
            "controls_csv": str(controls_csv.resolve()),
            "report_json": str(report_json.resolve()),
            "report_markdown": str(report_md.resolve()),
            "manifest": str(fast_manifest.resolve()),
        },
        "evidence_boundary": "固定 seed、真实一对一夹具的有界诊断实验；不等于正式多对多集成、实机能力或最终参数定值。",
    }
    report_json.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(
        "\n".join(
            [
                "# 真实一对一 fast angular 角运动限制对照报告",
                "",
                f"对象：`{PAIR_FRIENDLY_ID} → {PAIR_ENEMY_ID}`；seed `{SEED}`；时长 `{engine.config.duration_s:.1f} s`；dt `{engine.config.dt_s:.1f} s`。",
                "",
                "## 变量合同",
                "",
                f"- 我方空中改变字段：`{', '.join(friendly_air_changed_fields)}`。",
                f"- 我方水下改变字段：`{', '.join(friendly_underwater_changed_fields)}`；均按有效空中对应上限的 `{_FRIENDLY_UNDERWATER_AIR_FRACTION:.1f}` 倍派生。",
                "- 空中目标值来自 `fast_profile.py::LIMITS_DEG`，内部转弧度；没有使用其中的 `DT_S=.01`。",
                "- 敌方、无人船、固定自由度 v/p、dt、参考推进、安全层和控制器保持基线。",
                "",
                "## 运行结果",
                "",
                f"- termination：`{metrics['termination']}`；end_time：`{metrics['end_time_s']}` s；帧数：`{metrics['trace_frame_count']}`。",
                f"- 航点到账：`{metrics['waypoint_arrival_count']}`；我方最大速度：`{metrics['friendly_speed_max_mps']}` m/s。",
                f"- 实际路程：`{metrics['friendly_actual_path_length_m']}` m；净位移：`{metrics['friendly_net_displacement_m']}` m。",
                f"- r 角速度最大限幅比：`{metrics['angular_limit_usage']['r_rate_max_ratio']}`；合角加速度最大限幅比：`{metrics['angular_limit_usage']['angular_acceleration_max_ratio']}`。",
                f"- 速度方向相对连续参考的最大误差：`{metrics['turning_error_world_velocity_vs_reference_deg']['max_deg']}` deg（只对非零速度样本统计）。",
                "",
                "## 产物",
                "",
                f"- 三 Canvas 回放：`{html_path.resolve()}`",
                f"- JSON 报告：`{report_json.resolve()}`",
                f"- 控制记录：`{controls_json.resolve()}`、`{controls_csv.resolve()}`",
                "",
                "证据边界：本结果只说明该五字段对固定一对一夹具的影响，不据路程变化直接宣称 S 弯消除。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    files = [
        output_dir / "config.json",
        output_dir / "manifest.json",
        html_path,
        controls_json,
        controls_csv,
        report_json,
        report_md,
    ]
    fast_manifest.write_text(
        json.dumps(
            {
                "status": "complete" if metrics["termination"] != "invalid" else "invalid",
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
    output_root = EXPERIMENT_ROOT / "continuous_cascade_fast_angular_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_fast_angular_pair_config()
    with bounded_pair_safety_scope():
        engine = ContinuousCascadePairEngine(config, output_root)
        completed = engine.run()
    report = write_fast_angular_artifacts(engine, completed)
    print(
        json.dumps(
            {
                "termination": report["metrics"]["termination"],
                "end_time_s": report["metrics"]["end_time_s"],
                "trace_frame_count": report["metrics"]["trace_frame_count"],
                "only_authorized_friendly_motion_fields_changed": report["parameter_audit"]["only_authorized_friendly_motion_fields_changed"],
                "friendly_underwater_active_limits_half_of_friendly_air": report["parameter_audit"]["friendly_underwater_active_limits_half_of_friendly_air"],
                "fast_profile_dt_used": report["parameter_audit"]["fast_profile_dt_used"],
                "output_dir": report["artifacts"]["engine_output_dir"],
                "replay_html": report["artifacts"]["replay_html"],
                "report_json": report["artifacts"]["report_json"],
                "fatal_diagnostic": report["metrics"]["fatal_diagnostic"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if (
        report["metrics"]["termination"] != "invalid"
        and report["parameter_audit"]["only_authorized_friendly_motion_fields_changed"]
        and report["parameter_audit"]["friendly_underwater_active_limits_half_of_friendly_air"]
    ) else 1


__all__ = [
    "ContinuousCascadePairEngine",
    "build_baseline_pair_config",
    "build_fast_angular_pair_config",
    "main",
    "write_fast_angular_artifacts",
]


if __name__ == "__main__":
    raise SystemExit(main())
