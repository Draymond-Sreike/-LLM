"""运行 Task 7 的真实一对一调试回放。

运行时仍使用固定 B' 场景的原始动力学、A*、制导、事件和产物链，
只把正式多对多中的 FUAV-G2-ST1 与 EUAV-T1 隔离出来，并把该打击兵
显式设为已经完成交接的主打击兵。这样不会把侦察兵路线冒充成打击兵路线。
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Iterator

import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import coordination, planning, state_dynamics
from chapter4_simulation.run_chapter4 import SimulationEngine
from chapter4_simulation.scenario import build_fixed_scenario


PAIR_FRIENDLY_ID = "FUAV-G2-ST1"
PAIR_ENEMY_ID = "EUAV-T1"
SEED = 20260824
PAIR_XY_BOUNDARY_RANGE_M = 200.0
PAIR_Z_BOUNDARY_RANGE_M = 33.333333333333336


def _pair_assignment() -> coordination.AssignmentState:
    return coordination.AssignmentState(
        group_targets={"FUAV-G2": PAIR_ENEMY_ID},
        striker_groups={PAIR_FRIENDLY_ID: "FUAV-G2"},
        handed_off_targets=frozenset({PAIR_ENEMY_ID}),
        primary_strikers={PAIR_ENEMY_ID: PAIR_FRIENDLY_ID},
    )


def _bounded_pair_boundary_repulsion(
    position: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """一对一夹具专用的三轴软边界力；不修改生产函数源码。"""

    force = np.zeros(3, dtype=float)
    ranges = (
        PAIR_XY_BOUNDARY_RANGE_M,
        PAIR_XY_BOUNDARY_RANGE_M,
        PAIR_Z_BOUNDARY_RANGE_M,
    )
    for axis, (low, high) in enumerate(bounds):
        boundary_range = ranges[axis]
        distance_low = float(position[axis] - low)
        distance_high = float(high - position[axis])
        if distance_low < boundary_range:
            force[axis] += max(0.0, min(1.0, (boundary_range - distance_low) / boundary_range))
        if distance_high < boundary_range:
            force[axis] -= max(0.0, min(1.0, (boundary_range - distance_high) / boundary_range))
    return force


@contextmanager
def bounded_pair_safety_scope() -> Iterator[dict[str, float]]:
    """只在一对一运行期间临时接入 bounded 边界力，并保证恢复生产入口。"""

    original_boundary = planning._boundary_repulsion
    original_safety = planning.apply_environment_safety

    def bounded_safety(state: object, command: state_dynamics.GuidanceCommand, config: object):
        return original_safety(state, command, config)

    planning._boundary_repulsion = _bounded_pair_boundary_repulsion
    planning.apply_environment_safety = bounded_safety
    try:
        yield {
            "xy_range_m": PAIR_XY_BOUNDARY_RANGE_M,
            "z_range_m": PAIR_Z_BOUNDARY_RANGE_M,
        }
    finally:
        planning._boundary_repulsion = original_boundary
        planning.apply_environment_safety = original_safety


class IsolatedPairEngine(SimulationEngine):
    """固定场景约束下的二单位运行夹具。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pair_waypoint_arrivals: list[dict[str, object]] = []

    def _initialize_runtime(self) -> None:
        super()._initialize_runtime()
        selected_ids = {PAIR_FRIENDLY_ID, PAIR_ENEMY_ID}
        self.world_state = state_dynamics.WorldState({
            unit_id: state
            for unit_id, state in self.world_state.states.items()
            if unit_id in selected_ids
        })
        self.measurement_streams = {
            PAIR_ENEMY_ID: self.measurement_streams[PAIR_ENEMY_ID],
        }
        self.estimator_adapters = {
            PAIR_ENEMY_ID: self.estimator_adapters[PAIR_ENEMY_ID],
        }
        # 固定场景的协调器要求完整四机小组；本调试夹具明确表示“交接已完成”，
        # 因而只保留选中的主打击兵作为唯一规划主体。
        self.assignment_state = _pair_assignment()

    def _update_coordination(self) -> None:
        # 先执行生产协调函数，再把夹具的“一对一且已交接”边界重新固定下来。
        # 这样每个周期仍经过正式快照／协调阶段，同时不会因隔离掉侦察兵而
        # 误删这个实验所需的主打击兵。
        before = self.assignment_state
        snapshot = self._build_planning_snapshot()
        updated = coordination.reassign_invalid_groups(before, snapshot)
        updated = coordination.update_handoffs_and_primaries(updated, snapshot)
        del updated
        fixed = _pair_assignment()
        self.assignment_state = fixed
        self._assignment_changed_pending = fixed != before

    def _refresh_route_progress(self, snapshot) -> None:
        super()._refresh_route_progress(snapshot)
        locked = self._route_arrivals.get(PAIR_FRIENDLY_ID)
        owner = snapshot.friendly_states.get(PAIR_FRIENDLY_ID)
        if locked is None or owner is None:
            return
        distance = float(np.linalg.norm(np.asarray(owner.position_m) - np.asarray(locked)))
        self.pair_waypoint_arrivals.append({
            "time_s": float(self.simulation_time_s),
            "locked_waypoint_m": [float(value) for value in locked],
            "position_at_arrival_check_m": [float(value) for value in owner.position_m],
            "distance_to_locked_waypoint_m": distance,
            "within_waypoint_radius": distance <= float(self.config.waypoint_radius_m) + 1e-9,
        })


def _probe_state(position: tuple[float, float, float], medium: str = "air") -> SimpleNamespace:
    return SimpleNamespace(
        unit_id=PAIR_FRIENDLY_ID,
        side="friendly",
        platform="uav",
        role="striker",
        medium=medium,
        position_m=np.asarray(position, dtype=float),
        velocity_mps=np.zeros(3, dtype=float),
        alive=True,
    )


def _boundary_probe(
    config: object,
    position: tuple[float, float, float],
    *,
    medium: str = "air",
) -> dict[str, object]:
    state = _probe_state(position, medium)
    raw_boundary = planning._boundary_repulsion(np.asarray(position, dtype=float), tuple(config.map_bounds_m))
    safe = planning.apply_environment_safety(
        state,
        state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0),
        config,
    )
    return {
        "position_m": [float(value) for value in position],
        "boundary_force": [float(value) for value in raw_boundary],
        "safe_direction": [float(value) for value in safe.desired_world_direction],
        "safe_speed_fraction": float(safe.desired_speed_fraction),
    }


def _runtime_metrics(engine: IsolatedPairEngine) -> dict[str, object]:
    samples = []
    for step in engine.trace_steps:
        friendly = step.states.get(PAIR_FRIENDLY_ID)
        enemy = step.states.get(PAIR_ENEMY_ID)
        if friendly is None or enemy is None:
            continue
        friendly_position = np.asarray(state_dynamics.world_position(friendly), dtype=float)
        enemy_position = np.asarray(state_dynamics.world_position(enemy), dtype=float)
        friendly_velocity = np.asarray(state_dynamics.world_velocity(friendly), dtype=float)
        samples.append((float(step.time_s), friendly_position, enemy_position, friendly_velocity))
    if not samples:
        return {"trace_frame_count": 0}

    friendly_positions = [sample[1] for sample in samples]
    friendly_speeds = [float(np.linalg.norm(sample[3])) for sample in samples]
    initial_friendly = friendly_positions[0]
    final_friendly = friendly_positions[-1]
    initial_enemy = samples[0][2]
    final_enemy = samples[-1][2]
    cumulative_path = float(
        sum(np.linalg.norm(friendly_positions[index] - friendly_positions[index - 1]) for index in range(1, len(friendly_positions)))
    )
    final_route = engine.trace_steps[-1].routes.get(PAIR_FRIENDLY_ID)
    final_waypoint = None
    final_waypoint_index = None
    final_z_error = None
    if final_route is not None and not final_route.terminal_mode and len(final_route.waypoints_m) > 0:
        final_waypoint_index = int(final_route.waypoint_index)
        final_waypoint = [float(value) for value in final_route.waypoints_m[final_route.waypoint_index]]
        final_z_error = float(final_friendly[2] - final_route.waypoints_m[final_route.waypoint_index][2])
    route_records = [
        {
            "planned_at_s": float(route.planned_at_s),
            "disposition": route.disposition,
            "success": bool(route.success),
            "waypoint_count": len(route.waypoints_m),
            "waypoint_index": int(route.waypoint_index),
            "reason": route.reason,
        }
        for route in engine.route_records
        if route.owner_id == PAIR_FRIENDLY_ID and route.target_id == PAIR_ENEMY_ID
    ]
    pending_records = [
        record
        for record in route_records
        if "pending" in str(record["disposition"])
    ]
    return {
        "trace_frame_count": len(samples),
        "initial_time_s": samples[0][0],
        "final_time_s": samples[-1][0],
        "friendly_initial_position_m": [float(value) for value in initial_friendly],
        "friendly_final_position_m": [float(value) for value in final_friendly],
        "enemy_initial_position_m": [float(value) for value in initial_enemy],
        "enemy_final_position_m": [float(value) for value in final_enemy],
        "friendly_cumulative_path_m": cumulative_path,
        "friendly_net_displacement_m": float(np.linalg.norm(final_friendly - initial_friendly)),
        "friendly_speed_initial_mps": friendly_speeds[0],
        "friendly_speed_final_mps": friendly_speeds[-1],
        "friendly_speed_max_mps": max(friendly_speeds),
        "final_z_m": float(final_friendly[2]),
        "final_active_waypoint_m": final_waypoint,
        "final_active_waypoint_index": final_waypoint_index,
        "final_active_waypoint_z_error_m": final_z_error,
        "waypoint_radius_m": float(engine.config.waypoint_radius_m),
        "waypoint_arrivals": list(engine.pair_waypoint_arrivals),
        "waypoint_arrival_count": len(engine.pair_waypoint_arrivals),
        "all_waypoint_arrivals_within_radius": all(
            bool(item["within_waypoint_radius"]) for item in engine.pair_waypoint_arrivals
        ),
        "route_record_count": len(route_records),
        "pending_tail_record_count": len(pending_records),
        "pending_tail_records": pending_records,
        "pending_tail_active_at_end": PAIR_FRIENDLY_ID in engine._pending_tails,
    }


def _protected_paths(output_root: Path) -> tuple[Path, ...]:
    candidates = [
        WORKSPACE_ROOT / "chapter4_simulation" / "planning.py",
        WORKSPACE_ROOT / "chapter4_simulation" / "run_chapter4.py",
        WORKSPACE_ROOT / "chapter4_simulation" / "scenario.py",
        output_root / "chapter4_replay.html",
    ]
    formal_output_root = WORKSPACE_ROOT / "chapter4_simulation" / "output"
    candidates.extend(sorted(formal_output_root.glob("chapter4-*/chapter4_replay.html")))
    return tuple(path for path in candidates if path.is_file())


def _file_hashes(paths: tuple[Path, ...]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        try:
            name = str(path.relative_to(WORKSPACE_ROOT))
        except ValueError:
            name = str(path.resolve())
        hashes[name] = digest.hexdigest()
    return hashes


def _write_diagnostic_report(
    output_dir: Path,
    config: object,
    engine: IsolatedPairEngine,
    completed,
    probes: dict[str, object],
    functions_restored: bool,
    protected_hashes_before: dict[str, str],
    protected_hashes_after: dict[str, str],
) -> tuple[Path, Path]:
    metrics = _runtime_metrics(engine)
    report = {
        "report_scope": {
            "source_scope": "fixed_multi_to_multi_task7_scenario_runtime_isolated_pair",
            "independent_one_to_one_rerun": True,
            "friendly_id": PAIR_FRIENDLY_ID,
            "enemy_id": PAIR_ENEMY_ID,
            "seed": SEED,
            "duration_s": float(config.duration_s),
            "dt_s": float(config.dt_s),
            "xy_boundary_range_m": PAIR_XY_BOUNDARY_RANGE_M,
            "z_boundary_range_m": PAIR_Z_BOUNDARY_RANGE_M,
            "waypoint_radius_m": float(config.waypoint_radius_m),
            "production_code_modified": False,
        },
        "boundary_force_probes": probes,
        "safety_scope_restored_after_run": bool(functions_restored),
        "protected_file_hashes_before": protected_hashes_before,
        "protected_file_hashes_after": protected_hashes_after,
        "protected_files_unchanged": (
            protected_hashes_before == protected_hashes_after
            and set(protected_hashes_before) == set(protected_hashes_after)
        ),
        "metrics": metrics,
        "termination": {
            "termination": completed.result.termination,
            "end_time_s": float(completed.result.end_time_s),
            "t_all_s": completed.result.t_all_s,
            "remaining_targets": list(completed.result.remaining_targets),
            "exited_friendlies": list(completed.result.exited_friendlies),
            "diagnostics": list(completed.result.diagnostics),
        },
        "artifact": {
            "run_output_dir": str(completed.output_dir.resolve()),
            "html": str((completed.output_dir / "chapter4_replay.html").resolve()),
            "diagnostics_json": str((completed.output_dir / "diagnostics.json").resolve()),
            "manifest": str((completed.output_dir / "manifest.json").resolve()),
        },
        "evidence_boundary": (
            "HTML 是独立一对一真实运行产物；边界作用域只通过临时包装生产安全入口生效，"
            "不修改 chapter4_simulation 生产文件，也不覆盖旧一对一 HTML。"
        ),
    }
    json_path = output_dir / "bounded_pair_diagnostic.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics_text = [
        "# bounded 一对一真实运行诊断报告",
        "",
        f"对象：`{PAIR_FRIENDLY_ID} → {PAIR_ENEMY_ID}`；seed `{SEED}`；仿真 `{config.duration_s:.1f} s`；dt `{config.dt_s:.1f} s`。",
        "",
        "## 结论",
        "",
        f"- 终止状态：`{completed.result.termination}`，结束时刻 `{completed.result.end_time_s:.1f} s`。",
        f"- 5 m 航点到达检查：`{metrics.get('waypoint_arrival_count', 0)}` 次；全部在半径内：`{metrics.get('all_waypoint_arrivals_within_radius')}`。",
        f"- 我方实际路程：`{metrics.get('friendly_cumulative_path_m')}` m；净位移：`{metrics.get('friendly_net_displacement_m')}` m。",
        f"- 我方速度：初始 `{metrics.get('friendly_speed_initial_mps')}` m/s，末值 `{metrics.get('friendly_speed_final_mps')}` m/s，最大 `{metrics.get('friendly_speed_max_mps')}` m/s。",
        f"- 最终 z：`{metrics.get('final_z_m')}` m；当前航点 z 误差：`{metrics.get('final_active_waypoint_z_error_m')}` m。",
        f"- pending tail 记录：`{metrics.get('pending_tail_record_count')}` 条；结束时仍存在：`{metrics.get('pending_tail_active_at_end')}`。",
        f"- 作用域退出后生产函数已恢复：`{functions_restored}`。",
        f"- 主线保护文件哈希前后一致：`{report['protected_files_unchanged']}`（共 `{len(protected_hashes_before)}` 个文件）。",
        "",
        "## 边界力调用前后",
        "",
        "| 阶段 | z=285 m 距上边界 15 m 的边界力 | z=285 m 安全方向 |",
        "|---|---:|---|",
        f"| 作用域前（生产默认） | `{probes['before']['boundary_force']}` | `{probes['before']['safe_direction']}` |",
        f"| 作用域内（bounded） | `{probes['during']['boundary_force']}` | `{probes['during']['safe_direction']}` |",
        f"| 作用域后（生产恢复） | `{probes['after']['boundary_force']}` | `{probes['after']['safe_direction']}` |",
        "",
        "X/Y 仍为 200 m，z 仅在一对一作用域内为 33.333333333333336 m；普通高度 z=0 的 z 边界力为零。",
        "",
        "## 产物",
        "",
        f"- Canvas HTML：`{(completed.output_dir / 'chapter4_replay.html').resolve()}`",
        f"- 运行 diagnostics：`{(completed.output_dir / 'diagnostics.json').resolve()}`",
        f"- 本报告 JSON：`{json_path.resolve()}`",
        "",
        "证据边界：本报告只支持本次固定种子、固定一对一夹具和离线同步运行；不等同于正式多对多结果，也不宣称墙钟实时或真实硬件验证。",
    ]
    markdown_path = output_dir / "bounded_pair_diagnostic.md"
    markdown_path.write_text("\n".join(metrics_text) + "\n", encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    output_root = Path(__file__).resolve().parent
    bounded_root = output_root / "bounded_runs"
    run_root = bounded_root / "real_runs"
    run_root.mkdir(parents=True, exist_ok=True)

    # 80 s 足以观察多次 5 s 周期重规划和连续航点推进；bounded 只在本夹具作用域内生效。
    config = replace(build_fixed_scenario(SEED), duration_s=80.0)
    protected_paths = _protected_paths(output_root)
    protected_hashes_before = _file_hashes(protected_paths)
    original_boundary = planning._boundary_repulsion
    original_safety = planning.apply_environment_safety
    probes = {
        "before": _boundary_probe(config, (1500.0, 2500.0, 285.0)),
    }
    with bounded_pair_safety_scope():
        probes["during"] = _boundary_probe(config, (1500.0, 2500.0, 285.0))
        completed_engine = IsolatedPairEngine(config, run_root)
        completed = completed_engine.run()
    probes["after"] = _boundary_probe(config, (1500.0, 2500.0, 285.0))
    functions_restored = (
        planning._boundary_repulsion is original_boundary
        and planning.apply_environment_safety is original_safety
    )
    protected_hashes_after = _file_hashes(protected_paths)
    diagnostic_json, diagnostic_markdown = _write_diagnostic_report(
        completed.output_dir,
        config,
        completed_engine,
        completed,
        probes,
        functions_restored,
        protected_hashes_before,
        protected_hashes_after,
    )

    summary = {
        "source_scope": "fixed_multi_to_multi_task7_scenario_runtime_isolated_pair",
        "independent_one_to_one_rerun": True,
        "random_seed": SEED,
        "friendly_id": PAIR_FRIENDLY_ID,
        "enemy_id": PAIR_ENEMY_ID,
        "group_target_mapping": "FUAV-G2 -> EUAV-T1",
        "runtime_unit_ids": [PAIR_ENEMY_ID, PAIR_FRIENDLY_ID],
        "obstacle_count": len(config.obstacles),
        "hard_clearance_m": config.hard_clearance_m,
        "waypoint_radius_m": config.waypoint_radius_m,
        "replan_period_s": config.replan_period_s,
        "xy_boundary_range_m": PAIR_XY_BOUNDARY_RANGE_M,
        "z_boundary_range_m": PAIR_Z_BOUNDARY_RANGE_M,
        "source_output_dir": str(completed.output_dir.resolve()),
        "html": str((completed.output_dir / "chapter4_replay.html").resolve()),
        "diagnostic_json": str(diagnostic_json.resolve()),
        "diagnostic_markdown": str(diagnostic_markdown.resolve()),
        "termination": completed.result.termination,
        "end_time_s": completed.result.end_time_s,
        "safety_scope_restored_after_run": functions_restored,
        "protected_files_unchanged": protected_hashes_before == protected_hashes_after,
    }
    (bounded_root / "pair_runtime_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if completed.result.termination != "invalid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
