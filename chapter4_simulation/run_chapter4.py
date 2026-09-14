"""第四章 Task 7：同步、非墙钟实时仿真编排入口。

本模块只负责把 Tasks 1--6 的合同按固定顺序串起来。算法细节仍由
``estimation``、``coordination``、``planning``、``state_dynamics`` 和
``events`` 提供；规划器只接收显式 ``PlanningSnapshot``，不接收敌方真值。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from . import artifacts, coordination, events, planning, state_dynamics
from .estimation import (
    EstimatedTargetState,
    FriendlyPlanningState,
    NoisyPositionMeasurement,
    PlanningSnapshot,
    TargetEstimatorAdapter,
    TargetMeasurementStream,
    build_planning_snapshot,
)
from .scenario import Platform, ScenarioConfig, build_fixed_scenario, validate_scenario


_EPS = 1e-12
_CLEARANCE_TOLERANCE_M = 1e-9
_LEGAL_PURSUITS: Mapping[Platform, tuple[Platform, ...]] = {
    "uav": ("uav", "usv"),
    "usv": ("usv",),
}


@dataclass(frozen=True, slots=True)
class CompletedRun:
    """一次已写入独立产物目录的运行。"""

    result: events.RunResult
    output_dir: Path


@dataclass(frozen=True, slots=True)
class _PlanDecision:
    owner_id: str
    target_id: str
    platform: Platform
    mode: str
    attraction_point_m: np.ndarray
    target_estimate: EstimatedTargetState
    reasons: tuple[str, ...]
    old_route: planning.RouteState | None

    def __post_init__(self) -> None:
        point = np.asarray(self.attraction_point_m, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("attraction_point_m must be a finite 3-vector")
        point = point.copy()
        point.setflags(write=False)
        object.__setattr__(self, "attraction_point_m", point)


@dataclass(frozen=True, slots=True)
class _PlanRequest:
    decision: _PlanDecision
    start_m: np.ndarray
    snapshot: PlanningSnapshot
    tail_replan: bool = False

    def __post_init__(self) -> None:
        start = np.asarray(self.start_m, dtype=float)
        if start.shape != (3,) or not np.all(np.isfinite(start)):
            raise ValueError("start_m must be a finite 3-vector")
        start = start.copy()
        start.setflags(write=False)
        object.__setattr__(self, "start_m", start)


@dataclass(frozen=True, slots=True)
class _PendingTail:
    """从已锁定航点继续规划得到的、尚未接入活动路线的尾部。"""

    route: planning.RouteState
    locked_waypoint_m: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.route, planning.RouteState):
            raise TypeError("route must be a RouteState")
        locked = np.asarray(self.locked_waypoint_m, dtype=float)
        if locked.shape != (3,) or not np.all(np.isfinite(locked)):
            raise ValueError("locked_waypoint_m must be a finite 3-vector")
        locked = locked.copy()
        locked.setflags(write=False)
        object.__setattr__(self, "locked_waypoint_m", locked)


def _finite_vector(value: object, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return vector.copy()


def _normalise(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _EPS:
        return np.zeros(3, dtype=float)
    return vector / norm


def _field(value: object, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _platform_speed_mps(owner: FriendlyPlanningState, config: ScenarioConfig) -> float:
    if owner.platform == "usv":
        return float(config.usv_motion_limits["friendly"].u_max_mps)
    medium = "underwater" if owner.medium == "underwater" else "air"
    return float(config.uav_motion_limits[("friendly", medium)].u_max_mps)


def _friendly_linear_deceleration_mps2(owner: FriendlyPlanningState, config: ScenarioConfig) -> float:
    """读取当前平台／介质的既有友方线加速度上限作为定距减速度。"""

    if owner.platform == "usv":
        return float(config.usv_motion_limits["friendly"].linear_acceleration_max_mps2)
    medium = "underwater" if owner.medium == "underwater" else "air"
    return float(config.uav_motion_limits[("friendly", medium)].linear_acceleration_max_mps2)


def _route_turn_speed_limit_mps(
    angle_rad: float,
    turn_length_m: float,
    rate_limit_radps: float,
    angular_acceleration_limit_radps2: float,
) -> float:
    """由既有角运动能力给出一段折线的可行通过速度上限。

    这里不把中间航点当成停车点，而把转角看成需要在相邻航段长度内
    完成的航向变化。以两条等长弦近似转弯，曲率为
    ``2*sin(angle/2)/turn_length``；角加速度从零建立到峰值时，
    ``sqrt(alpha*angle)`` 是三角角速度曲线的峰值，因此最终速度上限
    同时受角速度和角加速度约束。所有量都来自当前平台已有能力包或原始
    A* 航段几何，不新增场景阈值。
    """

    angle = max(0.0, float(angle_rad))
    length = max(0.0, float(turn_length_m))
    rate_limit = max(0.0, float(rate_limit_radps))
    acceleration_limit = max(0.0, float(angular_acceleration_limit_radps2))
    if angle <= _EPS or length <= _EPS:
        return math.inf
    chord_factor = 2.0 * math.sin(angle / 2.0)
    if chord_factor <= _EPS:
        return math.inf
    reachable_rate = math.sqrt(max(0.0, acceleration_limit * angle))
    turn_rate = min(rate_limit, reachable_rate)
    return float(turn_rate * length / chord_factor)


def _angle_between_horizontal(first: np.ndarray, second: np.ndarray) -> float:
    first_xy = np.asarray(first, dtype=float)[:2]
    second_xy = np.asarray(second, dtype=float)[:2]
    first_norm = float(np.linalg.norm(first_xy))
    second_norm = float(np.linalg.norm(second_xy))
    if first_norm <= _EPS or second_norm <= _EPS:
        return 0.0
    cosine = float(np.dot(first_xy, second_xy) / (first_norm * second_norm))
    return float(math.acos(np.clip(cosine, -1.0, 1.0)))


def _elevation_angle(vector: np.ndarray) -> float:
    horizontal = float(np.linalg.norm(np.asarray(vector, dtype=float)[:2]))
    return float(math.atan2(float(vector[2]), horizontal))


def _follower_speed_fraction(
    scout: FriendlyPlanningState,
    scout_command: state_dynamics.GuidanceCommand,
    config: ScenarioConfig,
) -> float:
    """按侦察兵实际速度和最终期望速度计算跟随兵本步速度比例。"""

    expected_fraction = float(scout_command.desired_speed_fraction)
    if expected_fraction <= _EPS:
        return 0.0
    speed_limit = _platform_speed_mps(scout, config)
    actual_speed = max(0.0, float(np.linalg.norm(scout.velocity_mps)))
    reachable_speed = min(
        speed_limit,
        actual_speed + _friendly_linear_deceleration_mps2(scout, config) * config.dt_s,
    )
    return float(np.clip(min(expected_fraction, reachable_speed / max(speed_limit, _EPS)), 0.0, 1.0))


def _target_for_owner(owner: FriendlyPlanningState, assignment: coordination.AssignmentState) -> str:
    if owner.group_id is None:
        raise ValueError(f"{owner.unit_id} has no group_id")
    target_id = assignment.group_targets.get(owner.group_id)
    if not isinstance(target_id, str) or not target_id:
        raise ValueError(f"{owner.unit_id} has no active target")
    return target_id


def role_attraction_point(
    owner: FriendlyPlanningState,
    target_estimate: EstimatedTargetState,
    assignment: coordination.AssignmentState,
    config: ScenarioConfig,
) -> np.ndarray:
    """计算一个规划主体当前角色的吸引点。

    交接前侦察兵和交接后的主打击兵使用当前估计状态的几何拦截点；交接后
    侦察兵使用以自身当前位置为径向参考的定距点，绝不把目标中心当作吸引点。
    """

    if not isinstance(owner, FriendlyPlanningState):
        raise TypeError("owner must be FriendlyPlanningState")
    if not isinstance(target_estimate, EstimatedTargetState):
        raise TypeError("target_estimate must be EstimatedTargetState")
    target_id = _target_for_owner(owner, assignment)
    if target_id != target_estimate.target_id:
        raise ValueError("target_estimate does not match owner assignment")
    owner_position = _finite_vector(owner.position_m, "owner.position_m")
    target_position = _finite_vector(target_estimate.position_m, "target_estimate.position_m")

    if owner.role == "scout" and target_id in assignment.handed_off_targets:
        standoff = config.uav_scout_standoff_m if owner.platform == "uav" else config.usv_scout_standoff_m
        radial = target_position - owner_position
        norm = float(np.linalg.norm(radial))
        if norm <= _EPS:
            velocity = _finite_vector(target_estimate.velocity_mps, "target_estimate.velocity_mps")
            radial = velocity if float(np.linalg.norm(velocity)) > _EPS else np.array([1.0, 0.0, 0.0])
            norm = float(np.linalg.norm(radial))
        point = target_position - radial / norm * float(standoff)
        point.setflags(write=False)
        return point

    speed = _platform_speed_mps(owner, config)
    velocity = target_estimate.velocity_mps if target_estimate.initialization_complete else np.zeros(3, dtype=float)
    return planning.compute_intercept_point(
        owner_position,
        target_position,
        velocity,
        speed,
        config.map_bounds_m,
    )


def select_plan_mode(
    current_position_m: Sequence[float] | np.ndarray,
    target_estimate: EstimatedTargetState,
    attraction_point_m: Sequence[float] | np.ndarray,
    platform: Platform,
    obstacles: Sequence[object],
    config: ScenarioConfig,
) -> str:
    """执行方案 B 的近端双门槛判定，返回 ``potential_field`` 或 ``astar``。"""

    return "astar" if _plan_b_gate_failure_reasons(
        current_position_m,
        target_estimate,
        attraction_point_m,
        platform,
        obstacles,
        config,
    ) else "potential_field"


def _plan_b_gate_failure_reasons(
    current_position_m: Sequence[float] | np.ndarray,
    target_estimate: EstimatedTargetState,
    attraction_point_m: Sequence[float] | np.ndarray,
    platform: Platform,
    obstacles: Sequence[object],
    config: ScenarioConfig,
) -> tuple[str, ...]:
    """返回方案 B 当前失效的稳定、可审计原因。"""

    if platform not in ("uav", "usv"):
        raise ValueError("platform must be 'uav' or 'usv'")
    current = _finite_vector(current_position_m, "current_position_m")
    attraction = _finite_vector(attraction_point_m, "attraction_point_m")
    target = _finite_vector(target_estimate.position_m, "target_estimate.position_m")
    range_m = config.uav_detection_range_m if platform == "uav" else config.usv_detection_range_m
    target_distance = float(np.linalg.norm(target - current))
    reasons: list[str] = []
    if target_distance > range_m:
        reasons.append("plan_b_distance_exceeded")
    hard = float(config.hard_clearance_m)
    if any(
        planning.segment_clearance_to_cylinder(current, attraction, obstacle)
        < hard - _CLEARANCE_TOLERANCE_M
        for obstacle in obstacles
    ):
        reasons.append("plan_b_corridor_clearance_failed")
    return tuple(reasons)


class SimulationEngine:
    """同步、非墙钟实时的第四章闭环编排器。"""

    def __init__(self, config: ScenarioConfig, artifact_root: Path) -> None:
        if not isinstance(config, ScenarioConfig):
            raise TypeError("config must be a ScenarioConfig")
        validate_scenario(config)
        self.config = config
        self.artifact_root = Path(artifact_root)
        self.simulation_time_s = 0.0
        self.world_state = state_dynamics.WorldState({})
        self.measurements: dict[str, NoisyPositionMeasurement] = {}
        self.estimates: dict[str, EstimatedTargetState] = {}
        self.measurement_streams: dict[str, TargetMeasurementStream] = {}
        self.estimator_adapters: dict[str, TargetEstimatorAdapter] = {}
        self.assignment_state = coordination.AssignmentState({}, {}, frozenset(), {})
        self.routes: dict[str, planning.RouteState] = {}
        self.trace_steps: list[artifacts.StepRecord] = []
        self.route_records: list[artifacts.RouteRecord] = []
        self.event_records: list[artifacts.EventRecord] = []
        self.diagnostic_records: list[dict[str, Any]] = []
        self.phase_log: list[str] = []
        self._planning_snapshot: PlanningSnapshot | None = None
        self._snapshot_counter = 0
        self._assignment_changed_pending = True
        self._plan_decisions: dict[str, _PlanDecision] = {}
        self._plan_requests: tuple[_PlanRequest, ...] = ()
        self._plan_results: dict[str, planning.PlanResult] = {}
        self._current_guidances: dict[str, state_dynamics.GuidanceCommand] = {}
        self._current_route_modes: dict[str, str] = {}
        self._pending_tails: dict[str, _PendingTail] = {}
        self._last_plan_attempt_s: dict[str, float] = {}
        self._route_progress_refreshed: set[str] = set()
        self._route_arrivals: dict[str, np.ndarray] = {}
        self._step_events: tuple[artifacts.EventRecord, ...] = ()
        self._step_invalid_events: tuple[events.InvalidRunEvent, ...] = ()
        self._pending_termination: events.RunResult | None = None
        self._fatal_error: str | None = None
        self._initial_recorded = False
        self._active_batch_diagnostic: dict[str, Any] | None = None

    @property
    def planning_snapshot(self) -> PlanningSnapshot | None:
        """当前规划批次的唯一快照；规划计算完成后清空。"""

        return self._planning_snapshot

    def _mark_phase(self, name: str) -> None:
        self.phase_log.append(name)

    def _initialize_runtime(self) -> None:
        states = {
            unit.unit_id: state_dynamics.truth_state_from_unit_spec(unit)
            for unit in (*self.config.friendly_units, *self.config.enemy_targets)
        }
        self.world_state = state_dynamics.WorldState(states)
        self.measurement_streams = {
            unit.unit_id: TargetMeasurementStream(
                unit.unit_id,
                unit.platform,
                self.config.target_noise_seeds[unit.unit_id],
                self.config.position_noise_sigma_m,
            )
            for unit in self.config.enemy_targets
        }
        self.estimator_adapters = {
            unit.unit_id: TargetEstimatorAdapter(unit.unit_id, unit.platform, self.config.dt_s)
            for unit in self.config.enemy_targets
        }
        self.assignment_state = coordination.load_initial_assignments(self.config)
        self.simulation_time_s = 0.0
        self.routes = {}
        self.estimates = {}
        self.trace_steps = []
        self.route_records = []
        self.event_records = []
        self.diagnostic_records = []
        self._pending_tails = {}
        self._last_plan_attempt_s = {}
        self._route_progress_refreshed = set()
        self._route_arrivals = {}
        self._current_route_modes = {}
        self._assignment_changed_pending = True
        self._initial_recorded = False

    def _measure_targets(self) -> dict[str, NoisyPositionMeasurement]:
        measured: dict[str, NoisyPositionMeasurement] = {}
        for target_id in sorted(self.measurement_streams):
            target_state = self.world_state.states[target_id]
            if not target_state.alive:
                continue
            measured[target_id] = self.measurement_streams[target_id].measure(
                self.simulation_time_s,
                state_dynamics.world_position(target_state),
            )
        self.measurements = measured
        return measured

    def _update_estimates(self) -> dict[str, EstimatedTargetState]:
        estimates: dict[str, EstimatedTargetState] = {}
        for target_id in sorted(self.measurements):
            estimate = self.estimator_adapters[target_id].update(self.measurements[target_id])
            estimates[target_id] = estimate
            if not estimate.valid:
                raise RuntimeError(f"目标 {target_id} 当前估计无效: {self.estimator_adapters[target_id].diagnostics[-1]}")
        self.estimates = estimates
        return estimates

    def _friendly_planning_states(self) -> dict[str, FriendlyPlanningState]:
        states: dict[str, FriendlyPlanningState] = {}
        for unit_id in sorted(self.world_state.states):
            truth = self.world_state.states[unit_id]
            if truth.side != "friendly":
                continue
            states[unit_id] = FriendlyPlanningState(
                unit_id=truth.unit_id,
                platform=truth.platform,
                role=truth.role,  # type: ignore[arg-type]
                group_id=truth.group_id,
                medium=state_dynamics.medium_of(truth),
                position_m=state_dynamics.world_position(truth),
                velocity_mps=state_dynamics.world_velocity(truth),
                alive=truth.alive,
            )
        return states

    def _build_planning_snapshot(self) -> PlanningSnapshot:
        live_estimates = {
            target_id: estimate
            for target_id, estimate in self.estimates.items()
            if estimate.valid and self.world_state.states.get(target_id, None) is not None and self.world_state.states[target_id].alive
        }
        return build_planning_snapshot(
            target_estimates=live_estimates,
            friendly_states=self._friendly_planning_states(),
            obstacles=self.config.obstacles,
            legal_pursuits=_LEGAL_PURSUITS,
            group_targets=self.assignment_state.group_targets,
        )

    def _update_coordination(self) -> None:
        before = self.assignment_state
        snapshot = self._build_planning_snapshot()
        updated = coordination.reassign_invalid_groups(before, snapshot)
        updated = coordination.update_handoffs_and_primaries(updated, snapshot)
        self.assignment_state = updated
        self._assignment_changed_pending = updated != before

    def _owner_for_group(
        self,
        group_id: str,
        target_id: str,
        snapshot: PlanningSnapshot,
    ) -> FriendlyPlanningState | None:
        members = [state for state in snapshot.friendly_states.values() if state.group_id == group_id and state.alive]
        if not members:
            return None
        if target_id in self.assignment_state.handed_off_targets:
            primary_id = self.assignment_state.primary_strikers.get(target_id)
            if primary_id:
                primary = snapshot.friendly_states.get(primary_id)
                if primary is not None and primary.alive:
                    return primary
        scouts = sorted((state for state in members if state.role == "scout"), key=lambda state: state.unit_id)
        return scouts[0] if scouts else None

    def _planning_owners_for_group(
        self,
        group_id: str,
        target_id: str,
        snapshot: PlanningSnapshot,
    ) -> tuple[FriendlyPlanningState, ...]:
        """返回当前组所有需要独立制导／规划决策的主体。"""

        members = [
            state
            for state in snapshot.friendly_states.values()
            if state.group_id == group_id and state.alive
        ]
        scouts = sorted(
            (state for state in members if state.role == "scout"),
            key=lambda state: state.unit_id,
        )
        owners: list[FriendlyPlanningState] = list(scouts[:1])
        if target_id in self.assignment_state.handed_off_targets:
            primary_id = self.assignment_state.primary_strikers.get(target_id)
            primary = snapshot.friendly_states.get(primary_id) if primary_id else None
            if primary is not None and primary.alive and primary.role == "striker":
                owners.append(primary)
        return tuple(
            sorted(
                {owner.unit_id: owner for owner in owners}.values(),
                key=lambda state: state.unit_id,
            )
        )

    def _point_inside_map(self, point_m: Sequence[float] | np.ndarray) -> bool:
        point = _finite_vector(point_m, "map point")
        return all(
            low <= float(point[index]) < high
            for index, (low, high) in enumerate(self.config.map_bounds_m)
        )

    def _active_waypoint(self, route: planning.RouteState | None) -> np.ndarray | None:
        if route is None or route.terminal_mode or len(route.waypoints_m) == 0:
            return None
        return np.asarray(route.waypoints_m[route.waypoint_index], dtype=float).copy()

    def _locked_segment_failure_reasons(
        self,
        owner: FriendlyPlanningState,
        route: planning.RouteState,
        locked_waypoint_m: np.ndarray | None,
    ) -> tuple[str, ...]:
        """检查 P→W 是否仍可执行；失败时本次必须解除单航点锁定。"""

        if locked_waypoint_m is None:
            return ("active_waypoint_missing",)
        current = _finite_vector(owner.position_m, "owner.position_m")
        locked = _finite_vector(locked_waypoint_m, "locked_waypoint_m")
        reasons: list[str] = []
        if not self._point_inside_map(current):
            reasons.append("locked_current_position_invalid")
        if not self._point_inside_map(locked):
            reasons.append("locked_waypoint_invalid")
        if not reasons:
            hard = float(self.config.hard_clearance_m)
            if any(
                planning.segment_clearance_to_cylinder(current, locked, obstacle)
                < hard - _CLEARANCE_TOLERANCE_M
                for obstacle in self.config.obstacles
            ):
                reasons.append("locked_segment_clearance_failed")
        return tuple(reasons)

    def _refresh_route_progress(self, snapshot: PlanningSnapshot) -> None:
        """每个仿真步只推进一次当前航点，并记录是否刚刚到达 W。"""

        self._route_progress_refreshed = set()
        self._route_arrivals = {}
        for owner_id in sorted(tuple(self.routes)):
            owner = snapshot.friendly_states.get(owner_id)
            if owner is None or not owner.alive:
                self.routes.pop(owner_id, None)
                self._pending_tails.pop(owner_id, None)
                self._last_plan_attempt_s.pop(owner_id, None)
                continue
            route = self.routes[owner_id]
            locked = self._active_waypoint(route)
            updated = planning.advance_route(
                route,
                owner.position_m,
                self.simulation_time_s,
                self.config,
            )
            self.routes[owner_id] = updated
            self._route_progress_refreshed.add(owner_id)
            if locked is not None and (
                updated.waypoint_index != route.waypoint_index
                or updated.terminal_mode != route.terminal_mode
            ):
                self._route_arrivals[owner_id] = locked

    def _attach_pending_tail(self, owner_id: str) -> None:
        pending = self._pending_tails.pop(owner_id, None)
        if pending is not None:
            self.routes[owner_id] = pending.route

    def _collect_plan_decisions(self, snapshot: PlanningSnapshot) -> tuple[_PlanRequest, ...]:
        decisions: dict[str, _PlanDecision] = {}
        requests: list[_PlanRequest] = []
        previous_modes = dict(self._current_route_modes)
        self._refresh_route_progress(snapshot)
        for group_id, target_id in sorted(self.assignment_state.group_targets.items()):
            estimate = snapshot.target_estimates.get(target_id)
            if estimate is None:
                continue
            for owner in self._planning_owners_for_group(group_id, target_id, snapshot):
                attraction = role_attraction_point(owner, estimate, self.assignment_state, self.config)
                mode = select_plan_mode(
                    owner.position_m,
                    estimate,
                    attraction,
                    owner.platform,
                    snapshot.obstacles,
                    self.config,
                )
                old_route = self.routes.get(owner.unit_id)
                arrival_waypoint = self._route_arrivals.get(owner.unit_id)
                if (
                    arrival_waypoint is not None
                    and old_route is not None
                    and old_route.target_id == target_id
                    and mode == "astar"
                    and not self._assignment_changed_pending
                    and not self._locked_segment_failure_reasons(owner, old_route, arrival_waypoint)
                ):
                    self._attach_pending_tail(owner.unit_id)
                    old_route = self.routes.get(owner.unit_id)
                pending_tail = self._pending_tails.get(owner.unit_id)
                if pending_tail is not None:
                    replan_reference_route = pending_tail.route
                elif old_route is not None:
                    last_attempt_s = self._last_plan_attempt_s.get(owner.unit_id)
                    if last_attempt_s is not None and last_attempt_s > old_route.planned_at_s:
                        replan_reference_route = replace(old_route, planned_at_s=last_attempt_s)
                    else:
                        replan_reference_route = old_route
                else:
                    replan_reference_route = None
                replan_reasons = planning.replan_reasons(
                    replan_reference_route,
                    target_id,
                    estimate,
                    self.simulation_time_s,
                    self._assignment_changed_pending,
                )
                mode_failure_reasons: tuple[str, ...] = ()
                if mode == "astar" and previous_modes.get(owner.unit_id) != "astar":
                    mode_failure_reasons = (
                        *_plan_b_gate_failure_reasons(
                            owner.position_m,
                            estimate,
                            attraction,
                            owner.platform,
                            snapshot.obstacles,
                            self.config,
                        ),
                        "plan_b_mode_transition_to_astar",
                    )
                lock = self._active_waypoint(old_route)
                lock_failure_reasons = (
                    self._locked_segment_failure_reasons(owner, old_route, lock)
                    if old_route is not None and mode == "astar"
                    else ()
                )
                reasons = tuple(dict.fromkeys((*replan_reasons, *mode_failure_reasons, *lock_failure_reasons)))
                decision = _PlanDecision(
                    owner_id=owner.unit_id,
                    target_id=target_id,
                    platform=owner.platform,
                    mode=mode,
                    attraction_point_m=attraction,
                    target_estimate=estimate,
                    reasons=reasons,
                    old_route=old_route,
                )
                decisions[owner.unit_id] = decision
                if mode != "astar":
                    self._pending_tails.pop(owner.unit_id, None)
                if mode == "astar" and reasons:
                    has_full_replan_reason = bool(
                        old_route is None
                        or "target_changed" in reasons
                        or "plan_b_mode_transition_to_astar" in reasons
                        or any(reason in reasons for reason in (
                            "active_waypoint_missing",
                            "locked_current_position_invalid",
                            "locked_waypoint_invalid",
                            "locked_segment_clearance_failed",
                        ))
                    )
                    if has_full_replan_reason:
                        start = _finite_vector(owner.position_m, "owner.position_m")
                        tail_replan = False
                    else:
                        if lock is None:
                            start = _finite_vector(owner.position_m, "owner.position_m")
                            tail_replan = False
                        else:
                            start = _finite_vector(lock, "locked_waypoint_m")
                            tail_replan = True
                    requests.append(_PlanRequest(decision, start, snapshot, tail_replan))
        self._plan_decisions = decisions
        self._current_route_modes = {owner_id: decision.mode for owner_id, decision in decisions.items()}
        self._assignment_changed_pending = False
        active_owner_ids = set(decisions)
        for owner_id in tuple(self.routes):
            if owner_id not in active_owner_ids:
                self.routes.pop(owner_id, None)
                self._pending_tails.pop(owner_id, None)
                self._last_plan_attempt_s.pop(owner_id, None)
        for owner_id in tuple(self._pending_tails):
            if owner_id not in active_owner_ids:
                self._pending_tails.pop(owner_id, None)
                self._last_plan_attempt_s.pop(owner_id, None)
        return tuple(sorted(requests, key=lambda request: request.decision.owner_id))

    def _compute_astar_plan(
        self,
        *,
        owner_id: str,
        start_m: np.ndarray,
        goal_m: np.ndarray,
        platform: Platform,
        snapshot: PlanningSnapshot,
    ) -> planning.PlanResult:
        """计算一条 A* 候选；子类测试可只替换这个慢边界。"""

        return planning.plan_astar(start_m, goal_m, platform, self.config)

    def _plan_batch(self, requests: tuple[_PlanRequest, ...]) -> None:
        self._plan_requests = requests
        self._plan_results = {}
        snapshot = requests[0].snapshot if requests else self._planning_snapshot
        if snapshot is None:
            raise RuntimeError("planning batch requires a frozen PlanningSnapshot")
        if any(request.snapshot is not snapshot for request in requests):
            raise RuntimeError("all plans in a batch must use the same PlanningSnapshot")
        self._planning_snapshot = snapshot
        snapshot_id = f"snapshot-{self._snapshot_counter:06d}"
        batch_started = time.perf_counter()
        stable_ids = [request.decision.owner_id for request in requests]
        batch: dict[str, Any] = {
            "simulation_time_s": self.simulation_time_s,
            "snapshot_id": snapshot_id,
            "planned_owner_ids": stable_ids,
            "stable_owner_order": stable_ids,
            "requested_route_count": len(requests),
            "routes": [],
            "planning_wall_clock_seconds": 0.0,
            "clock_semantics": "5 s 是仿真时间周期；规划墙钟耗时不计入 T_all",
        }
        self._active_batch_diagnostic = batch
        for request in requests:
            decision = request.decision
            self._last_plan_attempt_s[decision.owner_id] = self.simulation_time_s
            started = time.perf_counter()
            try:
                result = self._compute_astar_plan(
                    owner_id=decision.owner_id,
                    start_m=request.start_m,
                    goal_m=decision.attraction_point_m,
                    platform=decision.platform,
                    snapshot=snapshot,
                )
                if not isinstance(result, planning.PlanResult):
                    raise TypeError("A* hook must return PlanResult")
            except Exception as error:  # noqa: BLE001 - structured failure is part of the audit contract
                elapsed = max(0.0, time.perf_counter() - started)
                result = planning.PlanResult(False, np.empty((0, 3)), f"planner_exception:{type(error).__name__}", 0, elapsed, math.inf)
            self._plan_results[decision.owner_id] = result
            elapsed = max(0.0, time.perf_counter() - started)
            batch["routes"].append({
                "owner_id": decision.owner_id,
                "target_id": decision.target_id,
                "origin": "locked_waypoint" if request.tail_replan else "current_position",
                "success": result.success,
                "reason": result.reason,
                "planning_seconds": float(result.planning_seconds),
                "observed_wall_clock_seconds": elapsed,
                "expanded_nodes": result.expanded_nodes,
                "minimum_clearance_m": result.minimum_clearance_m,
            })
        batch["planning_wall_clock_seconds"] = max(0.0, time.perf_counter() - batch_started)
        self.diagnostic_records.append(batch)

    def _route_record(
        self,
        decision: _PlanDecision,
        result: planning.PlanResult,
        application: planning.PlanApplication,
        snapshot_id: str,
        *,
        disposition: str | None = None,
        route: planning.RouteState | None = None,
        reason: str | None = None,
    ) -> artifacts.RouteRecord:
        selected_route = application.route if route is None else route
        return artifacts.RouteRecord(
            owner_id=decision.owner_id,
            target_id=decision.target_id,
            planned_at_s=self.simulation_time_s,
            trigger="+".join(decision.reasons),
            mode="astar",
            disposition=application.disposition if disposition is None else disposition,
            success=result.success,
            planned_target_position_m=tuple(float(value) for value in decision.target_estimate.position_m),
            waypoints_m=() if selected_route is None else tuple(tuple(float(value) for value in point) for point in selected_route.waypoints_m),
            waypoint_index=0 if selected_route is None else selected_route.waypoint_index,
            minimum_clearance_m=result.minimum_clearance_m,
            expanded_nodes=result.expanded_nodes,
            planning_seconds=result.planning_seconds,
            snapshot_id=snapshot_id,
            reason=(application.reason if result.success else result.reason) if reason is None else reason,
        )

    def _apply_plan_batch(self) -> None:
        snapshot = self._planning_snapshot
        if snapshot is None:
            raise RuntimeError("cannot apply a plan without a frozen snapshot")
        snapshot_id = f"snapshot-{self._snapshot_counter:06d}"
        applications: list[dict[str, Any]] = []
        for request in self._plan_requests:
            decision = request.decision
            result = self._plan_results[decision.owner_id]
            previous_pending = self._pending_tails.get(decision.owner_id)
            force_unlock = any(
                reason in decision.reasons
                for reason in (
                    "target_changed",
                    "plan_b_mode_transition_to_astar",
                    "active_waypoint_missing",
                    "locked_current_position_invalid",
                    "locked_waypoint_invalid",
                    "locked_segment_clearance_failed",
                )
            )
            application = planning.apply_plan_result(
                result,
                current_position_m=request.start_m,
                owner_id=decision.owner_id,
                target_id=decision.target_id,
                target_position_m=decision.target_estimate.position_m,
                planned_at_s=self.simulation_time_s,
                trigger="+".join(decision.reasons),
                old_route=(
                    None
                    if force_unlock
                    else decision.old_route
                ),
            )
            owner_id = decision.owner_id
            if request.tail_replan:
                if result.success and application.route is not None:
                    self._pending_tails[owner_id] = _PendingTail(
                        application.route,
                        request.start_m,
                    )
                    record = self._route_record(
                        decision,
                        result,
                        application,
                        snapshot_id,
                        disposition="pending_tail",
                        route=application.route,
                        reason="successful_pending_tail",
                    )
                    disposition = "pending_tail"
                    reason = "successful_pending_tail"
                elif previous_pending is not None:
                    record = self._route_record(
                        decision,
                        result,
                        application,
                        snapshot_id,
                        disposition="preserve_pending_tail",
                        route=previous_pending.route,
                        reason="failed_candidate_preserved_pending_tail",
                    )
                    disposition = "preserve_pending_tail"
                    reason = "failed_candidate_preserved_pending_tail"
                else:
                    if application.route is None:
                        self.routes.pop(owner_id, None)
                    else:
                        self.routes[owner_id] = application.route
                    record = self._route_record(decision, result, application, snapshot_id)
                    disposition = application.disposition
                    reason = application.reason
            else:
                self._pending_tails.pop(owner_id, None)
                if application.route is None:
                    self.routes.pop(owner_id, None)
                else:
                    self.routes[owner_id] = application.route
                record = self._route_record(decision, result, application, snapshot_id)
                disposition = application.disposition
                reason = application.reason
            self.route_records.append(record)
            applications.append({
                "owner_id": owner_id,
                "origin": "locked_waypoint" if request.tail_replan else "current_position",
                "disposition": disposition,
                "reason": reason,
                "success": result.success,
            })
        if self._active_batch_diagnostic is not None:
            self._active_batch_diagnostic["applications"] = applications
            self._active_batch_diagnostic["applied_owner_ids"] = [item["owner_id"] for item in applications]
            self._active_batch_diagnostic["batch_success"] = all(item["success"] for item in applications)
        self._snapshot_counter += 1

    def _orientation_quaternion(self, direction: np.ndarray) -> np.ndarray:
        horizontal = math.hypot(float(direction[0]), float(direction[1]))
        yaw = math.atan2(float(direction[1]), float(direction[0])) if horizontal > _EPS else 0.0
        # FLU 机体系的正俯仰会让机体前向轴的世界系 z 分量变小；
        # 因此要让前向轴指向正 z 航点，四元数中的俯仰角需取反。
        pitch = -math.atan2(float(direction[2]), horizontal) if float(np.linalg.norm(direction)) > _EPS else 0.0
        q_yaw = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
        q_pitch = np.array([math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0])
        return kinematics_quaternion_multiply(q_yaw, q_pitch)

    def _orient_initial_states(self) -> None:
        """首次成功路线应用后只调整姿态；不赋初速度、不推进时间。"""

        updated = dict(self.world_state.states)
        for owner_id, route in sorted(self.routes.items()):
            state = updated.get(owner_id)
            if state is None or not state.alive or len(route.waypoints_m) == 0:
                continue
            direction = np.asarray(route.waypoints_m[route.waypoint_index], dtype=float) - state_dynamics.world_position(state)
            if state.platform == "uav" and state.uav_state is not None and float(np.linalg.norm(direction)) > _EPS:
                body = state.uav_state
                body_next = type(body)(
                    position_w_m=np.asarray(body.position_w_m),
                    quaternion_wb=self._orientation_quaternion(direction),
                    velocity_b_mps=np.asarray(body.velocity_b_mps),
                    omega_b_radps=np.asarray(body.omega_b_radps),
                    acceleration_b_mps2=np.asarray(body.acceleration_b_mps2),
                    angular_acceleration_b_radps2=np.asarray(body.angular_acceleration_b_radps2),
                )
                updated[owner_id] = replace(state, uav_state=body_next)
            elif state.platform == "usv" and state.usv_state is not None and float(np.linalg.norm(direction[:2])) > _EPS:
                body = state.usv_state
                updated[owner_id] = replace(
                    state,
                    usv_state=replace(body, psi_rad=math.atan2(float(direction[1]), float(direction[0]))),
                )
        self.world_state = state_dynamics.WorldState(updated)

    def _command_from_direction(
        self,
        direction: np.ndarray,
        owner: FriendlyPlanningState,
        *,
        speed_fraction: float = 1.0,
        preserve_forward_momentum_during_reorientation: bool = False,
    ) -> state_dynamics.GuidanceCommand:
        finite_direction = _finite_vector(direction, "guidance direction")
        if float(np.linalg.norm(finite_direction)) <= _EPS or speed_fraction <= _EPS:
            return state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0)
        return state_dynamics.GuidanceCommand(
            tuple(float(value) for value in finite_direction),
            float(np.clip(speed_fraction, 0.0, 1.0)),
            preserve_forward_momentum_during_reorientation=preserve_forward_momentum_during_reorientation,
        )

    def _route_speed_fraction(self, owner: FriendlyPlanningState) -> float:
        """按航点接近状态给出可达的期望速度比例。

        中间航点是必须进入的几何检查门，不是必须停车的站。接近航点时
        只把速度降到当前折线转角允许的通过速度；只有最后一个航点才把
        通过速度设为零。
        """

        route = self.routes.get(owner.unit_id)
        if route is None or route.terminal_mode or len(route.waypoints_m) == 0:
            return 0.0
        position = _finite_vector(owner.position_m, "owner.position_m")
        waypoint = _finite_vector(route.waypoints_m[route.waypoint_index], "route waypoint")
        to_waypoint = waypoint - position
        distance = float(np.linalg.norm(to_waypoint))
        remaining = max(0.0, distance - float(self.config.waypoint_radius_m))

        speed_limit = max(_platform_speed_mps(owner, self.config), _EPS)
        deceleration = max(_friendly_linear_deceleration_mps2(owner, self.config), _EPS)
        velocity = _finite_vector(owner.velocity_mps, "owner.velocity_mps")
        current_speed = max(0.0, float(np.linalg.norm(velocity)))
        approach = (
            velocity / current_speed
            if current_speed > _EPS
            else to_waypoint / max(distance, _EPS)
        )

        # 当前航点方向与当前速度方向偏差较大时，按纯追踪曲率给出一个
        # 局部跟踪速度上限，避免有限偏航率把机体带过航点。该上限只改变
        # 期望速度比例，不修改 A* 原始航点、不混合下一段方向，也不替代
        # 后续唯一一次机体系动力学限幅。
        turn_speed_limit = math.inf
        turn_target = to_waypoint[:2]
        turn_approach = velocity[:2]
        target_norm = float(np.linalg.norm(turn_target))
        approach_norm = float(np.linalg.norm(turn_approach))
        if owner.platform == "usv":
            turn_rate = float(self.config.usv_motion_limits["friendly"].r_abs_max_radps)
        else:
            medium = "underwater" if owner.medium == "underwater" else "air"
            limits = self.config.uav_motion_limits[("friendly", medium)]
            turn_rate = float(limits.r_abs_max_radps)
        if turn_rate > _EPS and target_norm > _EPS and approach_norm > _EPS:
            target_unit = turn_target / target_norm
            approach_unit = turn_approach / approach_norm
            turn_angle = math.acos(float(np.clip(np.dot(target_unit, approach_unit), -1.0, 1.0)))
            sine = math.sin(turn_angle)
            if turn_angle > 1e-3 and sine > _EPS:
                # 纯追踪近似曲率 kappa=2*sin(angle)/distance，故
                # v <= r_max/kappa；同向或近垂直接近时不额外限速。
                turn_speed_limit = turn_rate * target_norm / (2.0 * sine)

        # 计算当前航点之后的折线转角。相邻原始航段长度是实际可用于建立
        # 角速度的几何尺度；首个航点没有入射航段时，使用当前速度方向
        # （没有速度则使用当前到航点方向），但长度仍取出射航段长度。
        corner_speed_limit = speed_limit
        index = route.waypoint_index
        if index < len(route.waypoints_m) - 1:
            next_waypoint = _finite_vector(
                route.waypoints_m[index + 1],
                "next route waypoint",
            )
            outgoing = next_waypoint - waypoint
            outgoing_length = float(np.linalg.norm(outgoing))
            if outgoing_length > _EPS:
                if index > 0:
                    previous_waypoint = _finite_vector(
                        route.waypoints_m[index - 1],
                        "previous route waypoint",
                    )
                    incoming = waypoint - previous_waypoint
                    incoming_length = float(np.linalg.norm(incoming))
                else:
                    incoming = velocity if current_speed > _EPS else to_waypoint
                    incoming_length = outgoing_length
                turn_length = max(
                    min(max(incoming_length, _EPS), outgoing_length),
                    _EPS,
                )
                horizontal_angle = _angle_between_horizontal(incoming, outgoing)
                vertical_angle = abs(
                    _elevation_angle(outgoing) - _elevation_angle(incoming)
                )
                if owner.platform == "usv":
                    limits = self.config.usv_motion_limits["friendly"]
                    corner_speed_limit = min(
                        speed_limit,
                        _route_turn_speed_limit_mps(
                            horizontal_angle,
                            turn_length,
                            limits.r_abs_max_radps,
                            limits.angular_acceleration_max_radps2,
                        ),
                    )
                else:
                    medium = "underwater" if owner.medium == "underwater" else "air"
                    limits = self.config.uav_motion_limits[("friendly", medium)]
                    corner_speed_limit = min(
                        speed_limit,
                        _route_turn_speed_limit_mps(
                            horizontal_angle,
                            turn_length,
                            limits.r_abs_max_radps,
                            limits.r_angular_acceleration_abs_max_radps2,
                        ),
                        _route_turn_speed_limit_mps(
                            vertical_angle,
                            turn_length,
                            limits.q_abs_max_radps,
                            limits.q_angular_acceleration_abs_max_radps2,
                        ),
                    )

        # 中间航点的速度下界是折线转角允许的通过速度；终点没有下一段，
        # 因此通过速度为零。剩余距离只负责从当前速度平滑减到该下界。
        through_speed = 0.0 if index >= len(route.waypoints_m) - 1 else corner_speed_limit
        speed_ceiling = min(speed_limit, turn_speed_limit, corner_speed_limit)
        braking_speed = min(
            speed_ceiling,
            math.sqrt(max(0.0, through_speed * through_speed + 2.0 * deceleration * remaining)),
        )
        if current_speed > braking_speed:
            target_speed = max(
                min(through_speed, speed_ceiling),
                current_speed - deceleration * float(self.config.dt_s),
            )
            target_speed = min(target_speed, speed_ceiling)
        else:
            target_speed = braking_speed
        return float(np.clip(target_speed / speed_limit, 0.0, 1.0))

    def _route_direction(self, owner: FriendlyPlanningState, decision: _PlanDecision) -> np.ndarray:
        route = self.routes.get(owner.unit_id)
        if route is None:
            return np.zeros(3, dtype=float)
        if owner.unit_id not in self._route_progress_refreshed:
            previous = route
            locked = self._active_waypoint(route)
            route = planning.advance_route(route, owner.position_m, self.simulation_time_s, self.config)
            self.routes[owner.unit_id] = route
            reached = locked is not None and (
                route.waypoint_index != previous.waypoint_index
                or route.terminal_mode != previous.terminal_mode
            )
            if (
                reached
                and route.target_id == decision.target_id
                and not self._locked_segment_failure_reasons(owner, previous, locked)
            ):
                self._attach_pending_tail(owner.unit_id)
                route = self.routes.get(owner.unit_id, route)
        if route.terminal_mode or len(route.waypoints_m) == 0:
            return np.zeros(3, dtype=float)
        waypoint = route.waypoints_m[route.waypoint_index]
        return planning.task_intent_direction(
            owner.position_m,
            waypoint,
        )

    def _owner_guidance_direction(self, owner: FriendlyPlanningState, decision: _PlanDecision) -> np.ndarray:
        if decision.mode == "potential_field":
            return planning.task_intent_direction(
                owner.position_m,
                decision.attraction_point_m,
            )
        return self._route_direction(owner, decision)

    def _guidance_dynamics(self) -> dict[str, state_dynamics.GuidanceCommand]:
        snapshot = self._planning_snapshot
        if snapshot is None:
            raise RuntimeError("guidance requires a frozen planning snapshot")
        directions: dict[str, np.ndarray] = {}
        commands: dict[str, state_dynamics.GuidanceCommand] = {}

        def astar_reorientation_intent(
            unit_id: str,
            decision: _PlanDecision,
            direction: np.ndarray,
            fraction: float,
        ) -> bool:
            route = self.routes.get(unit_id)
            return (
                decision.mode == "astar"
                and route is not None
                and not route.terminal_mode
                and len(route.waypoints_m) > 0
                and float(np.linalg.norm(direction)) > _EPS
                and fraction > _EPS
            )

        def safe_command(unit_id: str, command: state_dynamics.GuidanceCommand) -> state_dynamics.GuidanceCommand:
            truth = self.world_state.states.get(unit_id)
            if truth is None:
                raise RuntimeError(f"guidance unit {unit_id!r} is missing from the world state")
            safe_result = planning.apply_environment_safety(truth, command, self.config)
            if not command.preserve_forward_momentum_during_reorientation:
                return safe_result
            fraction_not_lowered = (
                safe_result.desired_speed_fraction
                >= command.desired_speed_fraction - _EPS
            )
            fraction_is_positive = safe_result.desired_speed_fraction > _EPS
            if not fraction_not_lowered or not fraction_is_positive:
                return safe_result
            return state_dynamics.GuidanceCommand(
                safe_result.desired_world_direction,
                safe_result.desired_speed_fraction,
                preserve_forward_momentum_during_reorientation=True,
            )

        scouts = sorted((state for state in snapshot.friendly_states.values() if state.role == "scout" and state.alive), key=lambda state: state.unit_id)
        for scout in scouts:
            decision = self._plan_decisions.get(scout.unit_id)
            if decision is None:
                raw_command = self._command_from_direction(np.zeros(3), scout, speed_fraction=0.0)
                commands[scout.unit_id] = safe_command(scout.unit_id, raw_command)
                directions[scout.unit_id] = np.asarray(commands[scout.unit_id].desired_world_direction, dtype=float)
                continue
            direction = self._owner_guidance_direction(scout, decision)
            if decision.target_id in self.assignment_state.handed_off_targets and decision.mode == "potential_field":
                estimate = snapshot.target_estimates.get(decision.target_id)
                if estimate is not None:
                    standoff = self.config.uav_scout_standoff_m if scout.platform == "uav" else self.config.usv_scout_standoff_m
                    guidance = coordination.scout_standoff_guidance(
                        scout,
                        estimate,
                        standoff,
                        _friendly_linear_deceleration_mps2(scout, self.config),
                    )
                    desired_velocity = np.asarray(guidance.desired_world_velocity_mps, dtype=float)
                    direction = desired_velocity
                    fraction = float(np.linalg.norm(desired_velocity) / max(_platform_speed_mps(scout, self.config), _EPS))
                else:
                    fraction = 0.0
            else:
                fraction = 1.0
            if decision.mode == "astar":
                fraction = min(fraction, self._route_speed_fraction(scout))
            raw_command = self._command_from_direction(
                direction,
                scout,
                speed_fraction=fraction,
                preserve_forward_momentum_during_reorientation=astar_reorientation_intent(
                    scout.unit_id,
                    decision,
                    direction,
                    fraction,
                ),
            )
            commands[scout.unit_id] = safe_command(scout.unit_id, raw_command)
            directions[scout.unit_id] = np.asarray(commands[scout.unit_id].desired_world_direction, dtype=float)

        for striker in sorted((state for state in snapshot.friendly_states.values() if state.role == "striker" and state.alive), key=lambda state: state.unit_id):
            decision = self._plan_decisions.get(striker.unit_id)
            if decision is not None:
                direction = self._owner_guidance_direction(striker, decision)
                fraction = self._route_speed_fraction(striker) if decision.mode == "astar" else 1.0
                raw_command = self._command_from_direction(
                    direction,
                    striker,
                    speed_fraction=fraction,
                    preserve_forward_momentum_during_reorientation=astar_reorientation_intent(
                        striker.unit_id,
                        decision,
                        direction,
                        fraction,
                    ),
                )
                commands[striker.unit_id] = safe_command(striker.unit_id, raw_command)
                directions[striker.unit_id] = np.asarray(commands[striker.unit_id].desired_world_direction, dtype=float)
                continue
            scout = next(
                (candidate for candidate in scouts if candidate.group_id == striker.group_id),
                None,
            )
            if scout is None:
                direction = np.zeros(3, dtype=float)
                fraction = 0.0
            else:
                scout_command = commands.get(scout.unit_id)
                direction = coordination.follow_guidance(
                    striker,
                    scout,
                    directions.get(scout.unit_id, np.zeros(3)),
                    self.config.uav_follow_soft_limit_m if striker.platform == "uav" else self.config.usv_follow_soft_limit_m,
                )
                fraction = _follower_speed_fraction(
                    scout,
                    scout_command if scout_command is not None else state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0),
                    self.config,
                )
            directions[striker.unit_id] = direction
            raw_command = self._command_from_direction(direction, striker, speed_fraction=fraction)
            commands[striker.unit_id] = safe_command(striker.unit_id, raw_command)
            directions[striker.unit_id] = np.asarray(commands[striker.unit_id].desired_world_direction, dtype=float)

        friendly_truth_strikers = [
            state for state in self.world_state.states.values()
            if state.side == "friendly" and state.role == "striker" and state.alive
        ]
        for target_id in sorted(self.estimates):
            target_truth = self.world_state.states.get(target_id)
            if target_truth is None or not target_truth.alive:
                continue
            raw_command = planning.enemy_escape_intent(
                target_truth,
                friendly_truth_strikers,
                self.config,
                self.config.enemy_escape_near_m,
                self.config.enemy_escape_far_m,
            )
            commands[target_id] = safe_command(target_id, raw_command)
        for unit_id, truth in sorted(self.world_state.states.items()):
            if truth.alive and unit_id not in commands:
                raw_command = state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0)
                commands[unit_id] = safe_command(unit_id, raw_command)
        self._current_guidances = commands
        return commands

    def _truth_propagation(self) -> tuple[state_dynamics.WorldState, state_dynamics.WorldState]:
        previous = self.world_state
        updated: dict[str, state_dynamics.TruthState] = {}
        for unit_id in sorted(previous.states):
            truth = previous.states[unit_id]
            command = self._current_guidances.get(unit_id, state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0))
            updated[unit_id] = state_dynamics.propagate_truth_state(
                truth,
                command,
                self.config,
                self.config.dt_s,
            )
        self.world_state = state_dynamics.WorldState(updated)
        self.simulation_time_s = round(self.simulation_time_s + self.config.dt_s, 10)
        return previous, self.world_state

    def _process_events(
        self,
        previous: state_dynamics.WorldState,
        current: state_dynamics.WorldState,
    ) -> None:
        step_start = self.simulation_time_s - self.config.dt_s
        collisions = events.collect_enemy_collisions(
            previous,
            current,
            step_start,
            self.config.dt_s,
            self.config.collision_distance_m,
        )
        invalid_events = events.cylinder_intrusions(previous, current, self.config)
        updated, applied = events.apply_collision_events(current, collisions)
        self.world_state = updated
        records: list[artifacts.EventRecord] = []
        for event in applied:
            records.append(artifacts.EventRecord(
                time_s=event.contact_time_s,
                code="collision",
                friendly_id=event.friendly_id,
                enemy_id=event.enemy_id,
                position_m=tuple(float(value) for value in event.contact_position_m),
                effective=True,
                details="普通打击兵—敌方目标连续有效碰撞",
            ))
        for event in invalid_events:
            records.append(artifacts.EventRecord(
                time_s=event.time_s,
                code=event.code,
                friendly_id=event.unit_id,
                enemy_id="",
                position_m=state_dynamics.world_position(current.states[event.unit_id]),
                effective=False,
                details=event.details,
            ))
        self._step_events = tuple(sorted(records, key=lambda item: (item.time_s, item.code, item.friendly_id, item.enemy_id)))
        self.event_records.extend(self._step_events)
        self._step_invalid_events = invalid_events
        if invalid_events:
            self._fatal_error = "; ".join(f"{event.code}:{event.unit_id}:{event.details}" for event in invalid_events)

    def _exit_and_reassign(self) -> None:
        before = self.assignment_state
        snapshot = self._build_planning_snapshot()
        self.assignment_state = coordination.reassign_invalid_groups(before, snapshot)
        self._assignment_changed_pending = self.assignment_state != before

    def _termination(self) -> events.RunResult | None:
        if self._fatal_error is not None:
            remaining = tuple(sorted(
                unit_id for unit_id, state in self.world_state.states.items()
                if state.side == "enemy" and state.role == "target" and state.alive
            ))
            exited = tuple(sorted(
                unit_id for unit_id, state in self.world_state.states.items()
                if state.side == "friendly" and not state.alive
            ))
            return events.RunResult(
                termination="invalid",
                end_time_s=self.simulation_time_s,
                t_all_s=None,
                remaining_targets=remaining,
                exited_friendlies=exited,
                diagnostics=(self._fatal_error,),
            )
        return events.evaluate_termination(self.world_state, self.simulation_time_s, self.config)

    def _assignment_record(self) -> dict[str, Any]:
        return {
            "group_targets": dict(self.assignment_state.group_targets),
            "striker_groups": dict(self.assignment_state.striker_groups),
            "handed_off_targets": tuple(sorted(self.assignment_state.handed_off_targets)),
            "primary_strikers": dict(self.assignment_state.primary_strikers),
        }

    def _append_step_record(self, step_events: Sequence[artifacts.EventRecord], *, time_s: float) -> None:
        self.trace_steps.append(artifacts.StepRecord(
            time_s=time_s,
            states=dict(self.world_state.states),
            estimates=dict(self.estimates),
            assignments=self._assignment_record(),
            routes=dict(self.routes),
            events=tuple(step_events),
        ))

    def _record_step(self) -> None:
        self._append_step_record(self._step_events, time_s=self.simulation_time_s)

    def _run_one_step(self) -> None:
        self._step_events = ()
        self._step_invalid_events = ()
        self._mark_phase("measurement")
        self._measure_targets()
        self._mark_phase("estimation")
        self._update_estimates()
        self._mark_phase("coordination")
        self._update_coordination()
        self._mark_phase("replan_decision")
        self._mark_phase("snapshot_frozen")
        self._planning_snapshot = self._build_planning_snapshot()
        requests = self._collect_plan_decisions(self._planning_snapshot)
        self._mark_phase("plan_batch")
        self._plan_batch(requests)
        self._mark_phase("apply_batch")
        self._apply_plan_batch()
        if self._snapshot_counter == 1:
            self._orient_initial_states()
            if not self._initial_recorded:
                self._append_step_record((), time_s=self.simulation_time_s)
                self._initial_recorded = True
        self._mark_phase("guidance_dynamics")
        self._guidance_dynamics()
        self._mark_phase("truth_propagation")
        previous, current = self._truth_propagation()
        self._mark_phase("events")
        self._process_events(previous, current)
        self._mark_phase("exit_reassign")
        self._exit_and_reassign()
        self._mark_phase("termination")
        self._pending_termination = self._termination()
        self._mark_phase("record")
        self._record_step()
        # 规划快照生命周期严格止于本批次的控制输入完成；记录层只保存副本。
        self._planning_snapshot = None

    def _trace(self) -> artifacts.RunTrace:
        return artifacts.RunTrace(
            steps=tuple(self.trace_steps),
            routes=tuple(self.route_records),
            events=tuple(self.event_records),
            diagnostics=tuple(self.diagnostic_records),
        )

    def _failure_result(self, error: BaseException) -> events.RunResult:
        self._fatal_error = f"{type(error).__name__}: {error}"
        remaining = tuple(sorted(
            unit_id for unit_id, state in self.world_state.states.items()
            if state.side == "enemy" and state.role == "target" and state.alive
        ))
        exited = tuple(sorted(
            unit_id for unit_id, state in self.world_state.states.items()
            if state.side == "friendly" and not state.alive
        ))
        return events.RunResult("invalid", self.simulation_time_s, None, remaining, exited, (self._fatal_error,))

    def run(self) -> CompletedRun:
        self._initialize_runtime()
        try:
            while self._pending_termination is None:
                self._run_one_step()
                if self.simulation_time_s >= self.config.duration_s and self._pending_termination is None:
                    self._pending_termination = events.evaluate_termination(self.world_state, self.simulation_time_s, self.config)
            result = self._pending_termination
            assert result is not None
        except Exception as error:  # noqa: BLE001 - failed runs are still auditable
            result = self._failure_result(error)
            if not self.trace_steps:
                self._append_step_record((), time_s=self.simulation_time_s)
        output_dir = artifacts.write_run_artifacts(self.artifact_root, self.config, self._trace(), result)
        return CompletedRun(result=result, output_dir=output_dir)


def kinematics_quaternion_multiply(first: Sequence[float], second: Sequence[float]) -> np.ndarray:
    """局部保留姿态初始化所需的四元数乘法，避免修改 Task 2 动力学模块。"""

    w1, x1, y1, z1 = (float(value) for value in first)
    w2, x2, y2, z2 = (float(value) for value in second)
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def run_chapter4(random_seed: int) -> CompletedRun:
    """运行固定 B′ 场景；对外唯一业务参数是 ``random_seed``。"""

    config = build_fixed_scenario(random_seed)
    artifact_root = Path(__file__).resolve().parent / "output"
    return SimulationEngine(config, artifact_root).run()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行第四章固定 B′ 场景的同步、非墙钟实时仿真")
    parser.add_argument("--random-seed", type=int, required=True, help="可复现实验种子")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    completed = run_chapter4(args.random_seed)
    print(json_result_line(completed))
    return 0 if completed.result.termination != "invalid" else 1


def json_result_line(completed: CompletedRun) -> str:
    return (
        f"termination={completed.result.termination} "
        f"end_time_s={completed.result.end_time_s:.12g} "
        f"t_all_s={completed.result.t_all_s if completed.result.t_all_s is not None else 'null'} "
        f"output_dir={completed.output_dir}"
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = (
    "CompletedRun",
    "SimulationEngine",
    "role_attraction_point",
    "run_chapter4",
    "select_plan_mode",
)
