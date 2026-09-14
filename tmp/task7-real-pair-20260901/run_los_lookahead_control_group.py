"""单个 FUAV-G2 小组追击冻结版 EUAV-T1 的独立仿真入口。

该入口保留正式 B' 地图、三维 A*、协调与事件链，只把运行对象隔离为
一架侦察兵、三架打击兵和一个敌方目标。已冻结的一对一入口不在此修改。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
for _path in (EXPERIMENT_ROOT, WORKSPACE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from chapter4_simulation import coordination, planning, state_dynamics
from chapter4_simulation.artifacts import _jsonable
from chapter4_simulation.run_chapter4 import SimulationEngine
from chapter4_simulation.scenario import ScenarioConfig
import create_speed_layout_preview
import group_replay_overlay
from run_cascade_pair import _constraint_usage, _control_payload
from run_direct_waypoint_pair import _PredictiveEnemyEscapeConfig
from run_los_lookahead_control_pair import (
    LOOKAHEAD_M,
    EnemyCornerEscapeController,
    LookaheadGeometry,
    build_enemy_half_attitude_pair_config,
    original_runtime_scopes,
    project_and_lookahead,
)
from waypoint_tracking_validation.controller import CascadeController, ReferenceTarget
from waypoint_tracking_validation.profile import CascadeGains, TrackingProfile


GROUP_ID = "FUAV-G2"
SCOUT_ID = "FUAV-G2-SC"
STRIKER_IDS = ("FUAV-G2-ST1", "FUAV-G2-ST2", "FUAV-G2-ST3")
ENEMY_ID = "EUAV-T1"
FRIENDLY_IDS = (SCOUT_ID, *STRIKER_IDS)
RUNTIME_IDS = frozenset((*FRIENDLY_IDS, ENEMY_ID))
OUTPUT_PARENT = EXPERIMENT_ROOT / "single_group_vs_target_runs"
_EPS = 1e-12


def build_group_config(*, duration_s: float = 300.0) -> ScenarioConfig:
    """复用一对一冻结版的敌机、运动上限、地图与仿真时间步。"""

    return build_enemy_half_attitude_pair_config(duration_s=float(duration_s))


def group_assignment() -> coordination.AssignmentState:
    """返回单组初始任务；初始未交接且没有主攻打击兵。"""

    return coordination.AssignmentState(
        group_targets={GROUP_ID: ENEMY_ID},
        striker_groups={striker_id: GROUP_ID for striker_id in STRIKER_IDS},
        handed_off_targets=frozenset(),
        primary_strikers={},
    )


group_runtime_scopes = original_runtime_scopes


def _unit(vector: Sequence[float] | np.ndarray, fallback: Sequence[float] | np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if norm > _EPS:
        return value / norm
    backup = np.asarray(fallback, dtype=float)
    backup_norm = float(np.linalg.norm(backup))
    if backup_norm > _EPS:
        return backup / backup_norm
    return np.array([1.0, 0.0, 0.0], dtype=float)


class SingleGroupLosLookaheadEngine(SimulationEngine):
    """正式组级协调链上的四控制器 Q 前视追击夹具。"""

    def __init__(
        self,
        config: ScenarioConfig,
        artifact_root: Path,
        *,
        lookahead_m: float = LOOKAHEAD_M,
        enemy_corner_escape: bool = True,
    ) -> None:
        super().__init__(config, artifact_root)
        distance = float(lookahead_m)
        if not math.isfinite(distance) or distance <= 0.0:
            raise ValueError("lookahead_m must be positive and finite")
        self.lookahead_m = distance
        self.enemy_corner_escape_enabled = bool(enemy_corner_escape)
        self.enemy_corner_escape_controller = EnemyCornerEscapeController()
        self.enemy_corner_escape_events: list[dict[str, Any]] = []
        self.enemy_threat_history: list[dict[str, Any]] = []
        self.controllers: dict[str, CascadeController] = {}
        self.profiles: dict[str, TrackingProfile] = {}
        self.control_records: list[dict[str, Any]] = []
        self.route_progress_events: list[dict[str, Any]] = []
        self._q_geometry_by_owner: dict[str, LookaheadGeometry] = {}
        self.run_started_wall_s: float | None = None
        self.run_finished_wall_s: float | None = None

    def _initialize_runtime(self) -> None:
        super()._initialize_runtime()
        self.world_state = state_dynamics.WorldState({
            unit_id: state
            for unit_id, state in self.world_state.states.items()
            if unit_id in RUNTIME_IDS
        })
        self.measurement_streams = {ENEMY_ID: self.measurement_streams[ENEMY_ID]}
        self.estimator_adapters = {ENEMY_ID: self.estimator_adapters[ENEMY_ID]}
        self.assignment_state = group_assignment()
        self.controllers = {}
        self.profiles = {}
        for unit_id in FRIENDLY_IDS:
            limits = self.config.uav_motion_limits[("friendly", "air")]
            profile = TrackingProfile(
                dt_s=float(self.config.dt_s),
                waypoint_radius_m=float(self.config.waypoint_radius_m),
                cruise_mps=float(limits.u_max_mps),
                max_duration_s=float(self.config.duration_s),
                gains=CascadeGains(),
            )
            controller = CascadeController(
                self.config,
                profile.gains,
                profile=profile,
            )
            controller.cross_medium = True
            controller.direction_pid.cross_medium = True
            self.profiles[unit_id] = profile
            self.controllers[unit_id] = controller
        self.control_records = []
        self.route_progress_events = []
        self.enemy_threat_history = []
        self.enemy_corner_escape_events = []
        self.enemy_corner_escape_controller.reset()
        self._q_geometry_by_owner = {}

    def _refresh_route_progress(self, snapshot: object) -> None:
        """以 P 的沿程位置补充原有 5 m 航点命中判据，并按主体隔离。"""

        routes_before = dict(self.routes)
        super()._refresh_route_progress(snapshot)  # type: ignore[arg-type]
        friendly_states = getattr(snapshot, "friendly_states", {})
        for owner_id, route_before in sorted(routes_before.items()):
            route = self.routes.get(owner_id)
            owner = friendly_states.get(owner_id)
            if route is None or owner is None or not owner.alive:
                continue
            if route.terminal_mode or len(route.waypoints_m) < 2:
                continue
            if (
                route.waypoint_index != route_before.waypoint_index
                or route.terminal_mode != route_before.terminal_mode
            ):
                continue
            index = int(route.waypoint_index)
            start_segment = min(max(index - 1, 0), len(route.waypoints_m) - 2)
            geometry = project_and_lookahead(
                owner.position_m,
                route.waypoints_m,
                lookahead_m=self.lookahead_m,
                start_segment_index=start_segment,
            )
            segment_lengths = np.linalg.norm(np.diff(route.waypoints_m, axis=0), axis=1)
            waypoint_progress = float(np.sum(segment_lengths[:index]))
            if geometry.path_progress_m < waypoint_progress - 1e-9:
                continue
            locked = np.asarray(route.waypoints_m[index], dtype=float).copy()
            new_index = index + 1 if index < len(route.waypoints_m) - 1 else index
            terminal = index == len(route.waypoints_m) - 1
            self.routes[owner_id] = replace(
                route,
                waypoint_index=new_index,
                terminal_mode=terminal,
                progress_window=(),
            )
            self._route_arrivals[owner_id] = locked
            self.route_progress_events.append({
                "time_s": float(self.simulation_time_s),
                "unit_id": owner_id,
                "progress_rule": "projection_passed",
                "locked_waypoint_m": locked.tolist(),
                "projection_point_m": geometry.projection_point_m.tolist(),
                "distance_to_locked_waypoint_m": float(
                    np.linalg.norm(np.asarray(owner.position_m, dtype=float) - locked)
                ),
            })

    def _owner_guidance_direction(self, owner: object, decision: object) -> np.ndarray:
        owner_id = str(getattr(owner, "unit_id"))
        self._q_geometry_by_owner.pop(owner_id, None)
        if getattr(decision, "mode", None) != "astar":
            return super()._owner_guidance_direction(owner, decision)  # type: ignore[arg-type]
        route = self.routes.get(owner_id)
        if route is None or route.terminal_mode or len(route.waypoints_m) < 2:
            return super()._owner_guidance_direction(owner, decision)  # type: ignore[arg-type]
        index = int(route.waypoint_index)
        start_segment = min(max(index - 1, 0), len(route.waypoints_m) - 2)
        geometry = project_and_lookahead(
            getattr(owner, "position_m"),
            route.waypoints_m,
            lookahead_m=self.lookahead_m,
            start_segment_index=start_segment,
        )
        self._q_geometry_by_owner[owner_id] = geometry
        return np.asarray(geometry.lookahead_point_m) - np.asarray(getattr(owner, "position_m"))

    def _command_from_direction(
        self,
        direction: np.ndarray,
        owner: object,
        *,
        speed_fraction: float = 1.0,
        preserve_forward_momentum_during_reorientation: bool = False,
    ) -> state_dynamics.GuidanceCommand:
        owner_id = str(getattr(owner, "unit_id"))
        geometry = self._q_geometry_by_owner.get(owner_id)
        decision = self._plan_decisions.get(owner_id)
        if geometry is None or decision is None or decision.mode != "astar":
            return super()._command_from_direction(
                direction,
                owner,  # type: ignore[arg-type]
                speed_fraction=speed_fraction,
                preserve_forward_momentum_during_reorientation=(
                    preserve_forward_momentum_during_reorientation
                ),
            )
        profile = self.profiles[owner_id]
        medium = str(getattr(owner, "medium"))
        limits = self.config.uav_motion_limits[("friendly", medium)]
        position = np.asarray(getattr(owner, "position_m"), dtype=float)
        position_error = geometry.lookahead_point_m - position
        desired_direction = _unit(direction, self.controllers[owner_id].last_direction_w)
        feedforward_speed = float(limits.u_max_mps) * float(np.clip(speed_fraction, 0.0, 1.0))
        velocity_intent = (
            desired_direction * feedforward_speed
            + float(profile.gains.position_kp) * position_error
        )
        intent_fraction = float(
            np.clip(
                float(np.linalg.norm(velocity_intent)) / max(float(limits.u_max_mps), _EPS),
                0.0,
                1.0,
            )
        )
        return state_dynamics.GuidanceCommand(
            tuple(float(value) for value in velocity_intent),
            intent_fraction,
            preserve_forward_momentum_during_reorientation=(
                preserve_forward_momentum_during_reorientation
            ),
        )

    def _guidance_dynamics(self) -> dict[str, state_dynamics.GuidanceCommand]:
        self._q_geometry_by_owner = {}
        original_enemy_escape = planning.enemy_escape_intent
        predictive_config = _PredictiveEnemyEscapeConfig(self.config)

        def group_enemy_escape(
            target_state: object,
            threats: Sequence[object],
            config: object,
            near_distance_m: float,
            far_distance_m: float,
        ) -> state_dynamics.GuidanceCommand:
            del config
            active_threats = sorted(
                (
                    threat
                    for threat in threats
                    if bool(getattr(threat, "alive", True))
                    and str(getattr(threat, "unit_id", "")) in STRIKER_IDS
                ),
                key=lambda threat: str(getattr(threat, "unit_id")),
            )
            threat_ids = [str(getattr(threat, "unit_id")) for threat in active_threats]
            self.enemy_threat_history.append({
                "time_s": float(self.simulation_time_s),
                "threat_ids": threat_ids,
            })
            command = original_enemy_escape(
                target_state,
                active_threats,
                predictive_config,
                near_distance_m,
                far_distance_m,
            )
            if self.enemy_corner_escape_enabled and active_threats:
                target_position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
                nearest = min(
                    active_threats,
                    key=lambda threat: (
                        float(
                            np.linalg.norm(
                                state_dynamics.world_position(threat) - target_position  # type: ignore[arg-type]
                            )
                        ),
                        str(getattr(threat, "unit_id")),
                    ),
                )
                update = self.enemy_corner_escape_controller.update(
                    target_state,
                    nearest,
                    command,
                    self.config,
                    time_s=float(self.simulation_time_s),
                )
                command = update.command
                if update.event is not None:
                    self.enemy_corner_escape_events.append({
                        "time_s": float(self.simulation_time_s),
                        "event": update.event,
                        "phase": update.phase,
                        "threat_id": str(getattr(nearest, "unit_id")),
                        "primary_axis": update.primary_axis,
                        "corner_sides": update.corner_sides,
                        "target_m": update.target_m,
                    })
            return command

        planning.enemy_escape_intent = group_enemy_escape
        try:
            return super()._guidance_dynamics()
        finally:
            planning.enemy_escape_intent = original_enemy_escape

    def _role_mode(self, unit_id: str) -> str:
        decision = self._plan_decisions.get(unit_id)
        if decision is None:
            return "follow_scout"
        if decision.mode == "astar":
            return "astar_q"
        if unit_id == SCOUT_ID and ENEMY_ID in self.assignment_state.handed_off_targets:
            return "scout_standoff"
        if self.assignment_state.primary_strikers.get(ENEMY_ID) == unit_id:
            return "primary_pursuit"
        return "potential_field"

    def _reference_meta(
        self,
        unit_id: str,
        state: state_dynamics.TruthState,
        command: state_dynamics.GuidanceCommand,
    ) -> dict[str, Any]:
        route = self.routes.get(unit_id)
        geometry = self._q_geometry_by_owner.get(unit_id)
        decision = self._plan_decisions.get(unit_id)
        active_waypoint = None
        active_index = None
        if route is not None and not route.terminal_mode and len(route.waypoints_m):
            active_index = int(route.waypoint_index)
            active_waypoint = np.asarray(route.waypoints_m[active_index], dtype=float).tolist()
        direction = np.asarray(command.desired_world_direction, dtype=float)
        direction = _unit(direction, self.controllers[unit_id].last_direction_w)
        medium = state_dynamics.medium_of(state)
        limits = self.config.uav_motion_limits[("friendly", medium)]
        q_active = geometry is not None and decision is not None and decision.mode == "astar"
        return {
            "target_id": ENEMY_ID,
            "role_mode": self._role_mode(unit_id),
            "primary_striker": self.assignment_state.primary_strikers.get(ENEMY_ID) == unit_id,
            "planning_mode": None if decision is None else decision.mode,
            "active_waypoint_m": active_waypoint,
            "active_waypoint_index": active_index,
            "route_planned_at_s": None if route is None else float(route.planned_at_s),
            "projection_point_m": None if geometry is None else geometry.projection_point_m.tolist(),
            "lookahead_point_m": None if geometry is None else geometry.lookahead_point_m.tolist(),
            "cross_track_distance_m": None if geometry is None else geometry.cross_track_distance_m,
            "projection_segment_index": None if geometry is None else geometry.projection_segment_index,
            "path_progress_m": None if geometry is None else geometry.path_progress_m,
            "requested_lookahead_m": self.lookahead_m,
            "realized_lookahead_m": None if geometry is None else geometry.realized_lookahead_m,
            "q_controls_guidance": q_active,
            "reference_position_m": (
                geometry.lookahead_point_m.tolist()
                if q_active
                else state_dynamics.world_position(state).tolist()
            ),
            "reference_direction_w": direction.tolist(),
            "reference_speed_mps": float(limits.u_max_mps)
            * float(command.desired_speed_fraction),
            "safe_direction_w": direction.tolist(),
            "safe_speed_fraction": float(command.desired_speed_fraction),
            "safety_applied_once": True,
        }

    def _truth_propagation(
        self,
    ) -> tuple[state_dynamics.WorldState, state_dynamics.WorldState]:
        previous = self.world_state
        updated: dict[str, state_dynamics.TruthState] = {}
        for unit_id in sorted(previous.states):
            truth = previous.states[unit_id]
            command = self._current_guidances.get(
                unit_id,
                state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0),
            )
            if unit_id not in FRIENDLY_IDS or not truth.alive:
                updated[unit_id] = state_dynamics.propagate_truth_state(
                    truth,
                    command,
                    self.config,
                    self.config.dt_s,
                )
                continue

            controller = self.controllers[unit_id]
            meta = self._reference_meta(unit_id, truth, command)
            actual_position = state_dynamics.world_position(truth)
            direction = np.asarray(meta["safe_direction_w"], dtype=float)
            reference = ReferenceTarget(
                actual_position.copy(),
                direction,
                float(meta["reference_speed_mps"]),
            )
            started = time.perf_counter()
            next_state, requested, applied = controller.step(
                truth,
                reference,
                self.config.dt_s,
                guidance=command,
            )
            elapsed = time.perf_counter() - started
            before_body = truth.uav_state
            after_body = next_state.uav_state
            assert before_body is not None and after_body is not None
            record = {
                "time_s": float(self.simulation_time_s),
                "unit_id": unit_id,
                "target_id": ENEMY_ID,
                "dt_s": float(self.config.dt_s),
                "medium": state_dynamics.medium_of(truth),
                "propagation_api": "cascade_controller_step_cross_medium",
                "reference": meta,
                "reference_position_m": meta["reference_position_m"],
                "reference_direction_w": meta["reference_direction_w"],
                "reference_speed_mps": meta["reference_speed_mps"],
                "position_before_m": actual_position.tolist(),
                "position_after_m": state_dynamics.world_position(next_state).tolist(),
                "world_velocity_before_mps": state_dynamics.world_velocity(truth).tolist(),
                "world_velocity_after_mps": state_dynamics.world_velocity(next_state).tolist(),
                "body_velocity_before_mps": before_body.velocity_b_mps.tolist(),
                "body_velocity_after_mps": after_body.velocity_b_mps.tolist(),
                "body_rates_before_radps": before_body.omega_b_radps.tolist(),
                "body_rates_after_radps": after_body.omega_b_radps.tolist(),
                "acceleration_after_mps2": after_body.acceleration_b_mps2.tolist(),
                "angular_acceleration_after_radps2": (
                    after_body.angular_acceleration_b_radps2.tolist()
                ),
                "requested_control": _control_payload(requested),
                "applied_control": _control_payload(applied),
                "constraint_usage_before": _constraint_usage(truth, applied, self.config),
                "constraint_usage_after": _constraint_usage(next_state, applied, self.config),
                "controller_velocity_error_uw": controller.last_velocity_error_uw.tolist(),
                "controller_integral_uw": controller.integral_uw.tolist(),
                "controller_elapsed_s": float(elapsed),
                "request_observe_contract": controller._pending is None,
                "applied_finite": all(
                    math.isfinite(value) for value in _control_payload(applied).values()
                ),
            }
            self.control_records.append(record)
            updated[unit_id] = next_state
        self.world_state = state_dynamics.WorldState(updated)
        self.simulation_time_s = round(self.simulation_time_s + self.config.dt_s, 10)
        return previous, self.world_state

    def run(self):
        self.run_started_wall_s = time.perf_counter()
        completed = super().run()
        self.run_finished_wall_s = time.perf_counter()
        return completed


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _group_metrics(engine: SingleGroupLosLookaheadEngine) -> dict[str, Any]:
    handoff_time_s: float | None = None
    primary_history: list[dict[str, Any]] = []
    previous_primary: str | None = None
    for step in engine.trace_steps:
        assignment = dict(step.assignments)
        handed_off = set(assignment.get("handed_off_targets", ()))
        primary = dict(assignment.get("primary_strikers", {})).get(ENEMY_ID)
        if handoff_time_s is None and ENEMY_ID in handed_off:
            handoff_time_s = float(step.time_s)
        if primary != previous_primary:
            primary_history.append({"time_s": float(step.time_s), "primary_striker": primary})
            previous_primary = primary

    q_by_unit: dict[str, int] = {}
    mode_steps: dict[str, dict[str, int]] = {}
    max_cross_track: dict[str, float | None] = {}
    for unit_id in FRIENDLY_IDS:
        unit_records = [record for record in engine.control_records if record["unit_id"] == unit_id]
        q_records = [
            record
            for record in unit_records
            if bool(record.get("reference", {}).get("q_controls_guidance"))
        ]
        q_by_unit[unit_id] = len(q_records)
        mode_counts: dict[str, int] = {}
        for record in unit_records:
            mode = str(record.get("reference", {}).get("role_mode"))
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        mode_steps[unit_id] = mode_counts
        cross_track_values = [
            float(record["reference"]["cross_track_distance_m"])
            for record in q_records
            if record["reference"].get("cross_track_distance_m") is not None
        ]
        max_cross_track[unit_id] = max(cross_track_values, default=None)

    collisions = [
        {
            "time_s": float(event.time_s),
            "friendly_id": event.friendly_id,
            "enemy_id": event.enemy_id,
            "position_m": list(event.position_m),
        }
        for event in engine.event_records
        if event.code == "collision" and event.effective
    ]
    return {
        "trace_frame_count": len(engine.trace_steps),
        "control_record_count": len(engine.control_records),
        "handoff_time_s": handoff_time_s,
        "primary_history": primary_history,
        "q_control_steps_by_unit": q_by_unit,
        "role_mode_steps_by_unit": mode_steps,
        "maximum_cross_track_distance_m_by_unit": max_cross_track,
        "enemy_threat_excludes_scout": all(
            SCOUT_ID not in item["threat_ids"] for item in engine.enemy_threat_history
        ),
        "enemy_corner_escape_events": list(engine.enemy_corner_escape_events),
        "collisions": collisions,
    }


def run_experiment(
    *,
    duration_s: float = 300.0,
    output_parent: Path = OUTPUT_PARENT,
    lookahead_m: float = LOOKAHEAD_M,
) -> dict[str, Any]:
    """运行一个正式地图上的单组追击实验，并写出独立审计产物。"""

    run_root = Path(output_parent) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    config = build_group_config(duration_s=float(duration_s))
    with group_runtime_scopes():
        engine = SingleGroupLosLookaheadEngine(
            config,
            run_root,
            lookahead_m=float(lookahead_m),
            enemy_corner_escape=True,
        )
        completed = engine.run()

    output_dir = Path(completed.output_dir)
    (output_dir / ".gitattributes").write_bytes(b"* -text\n")
    controls_path = output_dir / "cross_medium_controls.json"
    controls_path.write_text(
        json.dumps(_jsonable(engine.control_records), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    base_replay = output_dir / "chapter4_replay.html"
    q_replay = output_dir / "chapter4_replay_los_q_group.html"
    group_replay_overlay.build_q_replay(base_replay, q_replay, engine.control_records)
    charted_replay = output_dir / "chapter4_replay_los_q_group_speed_layout.html"
    chart_result = create_speed_layout_preview.transform_html(
        q_replay,
        charted_replay,
        controls_path=controls_path,
    )
    charted_replay = Path(chart_result["output_path"])
    group_replay_overlay.filter_motion_chart_to_selected_unit(charted_replay)
    group_replay_overlay.enhance_group_display(charted_replay)

    result_payload = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    metrics = _group_metrics(engine)
    enemy = next(unit for unit in config.enemy_targets if unit.unit_id == ENEMY_ID)
    report = {
        "experiment": "single_group_vs_frozen_enemy_pursuit",
        "runtime_unit_ids": sorted(RUNTIME_IDS),
        "initial_assignment": {
            "group_id": GROUP_ID,
            "target_id": ENEMY_ID,
            "scout_id": SCOUT_ID,
            "striker_ids": list(STRIKER_IDS),
            "handed_off": False,
        },
        "target_contract": {
            "target_id": ENEMY_ID,
            "behavior": "frozen_one_to_one_enemy_escape",
            "initial_position_m": list(enemy.initial_position_m),
            "initial_medium": enemy.initial_medium,
            "predictive_escape": True,
            "corner_escape": True,
            "threats": "alive_group_strikers_only",
        },
        "control_contract": {
            "planning": "3d_astar",
            "projection_and_arc_length_are_3d": True,
            "lookahead_distance_m": float(lookahead_m),
            "q_controls_astar_guidance": True,
            "handoff_distance_m": float(config.uav_detection_range_m),
            "scout_standoff_m": float(config.uav_scout_standoff_m),
            "follow_soft_limit_m": float(config.uav_follow_soft_limit_m),
            "one_primary_two_backups": True,
            "contact_distance_m": float(config.collision_distance_m),
            "effective_contact": "striker_and_enemy_both_exit",
            "scout_contact_ignored": True,
        },
        "environment_contract": {
            "map_bounds_m": _jsonable(config.map_bounds_m),
            "water_surface_z_m": float(config.water_surface_z_m),
            "obstacle_count": len(config.obstacles),
            "hard_clearance_m": float(config.hard_clearance_m),
            "repulsion_range_m": float(config.repulsion_range_m),
            "dt_s": float(config.dt_s),
            "duration_s": float(config.duration_s),
        },
        "metrics": metrics,
        "result": result_payload,
        "motion_chart": chart_result,
        "artifacts": {
            "output_dir": str(output_dir.resolve()),
            "base_replay_html": str(base_replay.resolve()),
            "q_replay_html": str(q_replay.resolve()),
            "replay_html": str(charted_replay.resolve()),
            "controls_json": str(controls_path.resolve()),
        },
    }
    report_path = output_dir / "los_lookahead_group_report.json"
    report_path.write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_path = output_dir / "los_lookahead_group_manifest.json"
    files = (base_replay, q_replay, charted_replay, controls_path, report_path)
    manifest_path.write_text(
        json.dumps(
            {
                "status": "invalid" if completed.result.termination == "invalid" else "complete",
                "files": [path.name for path in files],
                "sha256": {path.name: _sha256(path) for path in files},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "exit_code": 1 if completed.result.termination == "invalid" else 0,
        "termination": completed.result.termination,
        "output_dir": str(output_dir.resolve()),
        "replay_html": str(charted_replay.resolve()),
        "q_control_replay_html": str(q_replay.resolve()),
        "record_count": len(engine.control_records),
        "q_control_record_count": sum(metrics["q_control_steps_by_unit"].values()),
        "handoff_time_s": metrics["handoff_time_s"],
        "collisions": metrics["collisions"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    return int(run_experiment()["exit_code"])


__all__ = [
    "ENEMY_ID",
    "FRIENDLY_IDS",
    "GROUP_ID",
    "LOOKAHEAD_M",
    "OUTPUT_PARENT",
    "RUNTIME_IDS",
    "SCOUT_ID",
    "STRIKER_IDS",
    "SingleGroupLosLookaheadEngine",
    "build_group_config",
    "group_assignment",
    "group_runtime_scopes",
    "run_experiment",
]


if __name__ == "__main__":
    raise SystemExit(main())
