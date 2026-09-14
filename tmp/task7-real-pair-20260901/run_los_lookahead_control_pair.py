"""在原始同高度一对一场景中，让三维 A* 路线的 Q 前视点参与真实控制。"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterator, Sequence

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import planning, state_dynamics
from chapter4_simulation.artifacts import _jsonable
from chapter4_simulation.scenario import validate_scenario
import create_speed_layout_preview
from inject_los_lookahead_demo import inject_los_lookahead_demo
from run_cascade_pair import PAIR_ENEMY_ID, PAIR_FRIENDLY_ID
import run_cross_medium_handoff_pair as cross_medium_runner
from run_direct_waypoint_pair import DirectWaypointPairEngine, _unit
import run_smooth_cross_medium_handoff_pair as smooth_runner
from waypoint_tracking_validation.controller import ReferenceTarget


LOOKAHEAD_M = 100.0
OUTPUT_PARENT = EXPERIMENT_ROOT / "los_lookahead_control_runs"
ORIGINAL_RUN_CONFIG = (
    EXPERIMENT_ROOT
    / "smooth_cross_medium_handoff_runs"
    / "20260912-124315-605800"
    / "chapter4-20260824-75e98758186b"
    / "config.json"
)
_EPS = 1e-12
_ENEMY_LINEAR_ACCELERATION_FIELDS = (
    "linear_acceleration_max_mps2",
    "u_acceleration_abs_max_mps2",
    "w_acceleration_abs_max_mps2",
)
_ENEMY_ATTITUDE_FIELDS = (
    "q_abs_max_radps",
    "r_abs_max_radps",
    "angular_acceleration_max_radps2",
    "q_angular_acceleration_abs_radps2",
    "r_angular_acceleration_abs_radps2",
)
_ENEMY_MANEUVER_PARITY_FIELDS = (
    *_ENEMY_LINEAR_ACCELERATION_FIELDS,
    *_ENEMY_ATTITUDE_FIELDS,
)
ENEMY_ATTITUDE_RATIO = 0.5
CORNER_RELEASE_FACTOR = 1.5
CORNER_TARGET_FACTOR = 2.0


@dataclass(frozen=True, slots=True)
class LookaheadGeometry:
    projection_point_m: np.ndarray
    lookahead_point_m: np.ndarray
    cross_track_distance_m: float
    projection_segment_index: int
    path_progress_m: float
    requested_lookahead_m: float
    realized_lookahead_m: float


@dataclass(frozen=True, slots=True)
class CornerEscapeUpdate:
    command: state_dynamics.GuidanceCommand
    active: bool
    phase: str
    event: str | None
    primary_axis: int | None
    corner_sides: tuple[int, int] | None
    target_m: tuple[float, float, float] | None


class EnemyCornerEscapeController:
    """在双水平边界角区内保持两阶段三维脱困通道。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._corner_sides: tuple[int, int] | None = None
        self._primary_axis: int | None = None
        self._phase = "inactive"
        self._primary_target_m: np.ndarray | None = None
        self._final_target_m: np.ndarray | None = None

    @staticmethod
    def _position(state: object) -> np.ndarray:
        try:
            return state_dynamics.world_position(state)  # type: ignore[arg-type]
        except (AttributeError, AssertionError, TypeError, ValueError):
            return _point3(getattr(state, "position_m"), "state.position_m")

    @staticmethod
    def _velocity(state: object) -> np.ndarray:
        try:
            return state_dynamics.world_velocity(state)  # type: ignore[arg-type]
        except (AttributeError, AssertionError, TypeError, ValueError):
            value = getattr(state, "velocity_mps", np.zeros(3, dtype=float))
            return _point3(value, "state.velocity_mps")

    @staticmethod
    def _boundary_clearance(
        position_m: np.ndarray,
        bounds: np.ndarray,
        axis: int,
        outward_sign: int,
    ) -> float:
        low, high = bounds[axis]
        return (
            float(position_m[axis] - low)
            if outward_sign < 0
            else float(high - position_m[axis])
        )

    @classmethod
    def _corner_at(
        cls,
        position_m: np.ndarray,
        bounds: np.ndarray,
        warning_range_m: float,
    ) -> tuple[int, int] | None:
        sides: list[int] = []
        for axis in (0, 1):
            low_clearance = float(position_m[axis] - bounds[axis, 0])
            high_clearance = float(bounds[axis, 1] - position_m[axis])
            if low_clearance < warning_range_m:
                sides.append(-1)
            elif high_clearance < warning_range_m:
                sides.append(1)
            else:
                return None
        return (sides[0], sides[1])

    @staticmethod
    def _interior_coordinate(
        bounds: np.ndarray,
        axis: int,
        outward_sign: int,
        target_clearance_m: float,
    ) -> float:
        low, high = bounds[axis]
        return float(low + target_clearance_m if outward_sign < 0 else high - target_clearance_m)

    @staticmethod
    def _vertical_target(
        position_m: np.ndarray,
        threat_position_m: np.ndarray,
        bounds: np.ndarray,
        surface_z_m: float,
        medium: str,
    ) -> float:
        if medium == "underwater" or (medium not in ("air", "underwater") and position_m[2] < 0.0):
            low, high = float(bounds[2, 0]), float(surface_z_m)
        else:
            low, high = float(surface_z_m), float(bounds[2, 1])
        span = max(0.0, high - low)
        candidates = (low + 0.25 * span, low + 0.75 * span)
        return float(
            max(
                candidates,
                key=lambda value: (abs(value - float(threat_position_m[2])), -abs(value - float(position_m[2]))),
            )
        )

    def _enter(
        self,
        position_m: np.ndarray,
        velocity_mps: np.ndarray,
        threat_position_m: np.ndarray,
        bounds: np.ndarray,
        corner_sides: tuple[int, int],
        target_clearance_m: float,
        vertical_target_m: float,
    ) -> None:
        candidates: list[tuple[tuple[float, float, int], int, np.ndarray]] = []
        velocity_norm = float(np.linalg.norm(velocity_mps))
        velocity_direction = velocity_mps / velocity_norm if velocity_norm > _EPS else np.zeros(3)
        for axis in (0, 1):
            target = position_m.copy()
            target[axis] = self._interior_coordinate(
                bounds,
                axis,
                corner_sides[axis],
                target_clearance_m,
            )
            target[2] = vertical_target_m
            delta = target - position_m
            delta_norm = float(np.linalg.norm(delta))
            direction = delta / delta_norm if delta_norm > _EPS else np.zeros(3)
            score = (
                float(np.linalg.norm(target - threat_position_m)),
                float(np.dot(direction, velocity_direction)),
                -axis,
            )
            candidates.append((score, axis, target))
        _, primary_axis, primary_target = max(candidates, key=lambda item: item[0])
        final_target = primary_target.copy()
        secondary_axis = 1 - primary_axis
        final_target[secondary_axis] = self._interior_coordinate(
            bounds,
            secondary_axis,
            corner_sides[secondary_axis],
            target_clearance_m,
        )
        self._corner_sides = corner_sides
        self._primary_axis = primary_axis
        self._phase = "primary_exit"
        self._primary_target_m = primary_target
        self._final_target_m = final_target

    def _result(
        self,
        command: state_dynamics.GuidanceCommand,
        *,
        active: bool,
        event: str | None,
        target_m: np.ndarray | None,
    ) -> CornerEscapeUpdate:
        return CornerEscapeUpdate(
            command=command,
            active=active,
            phase=self._phase if active else "inactive",
            event=event,
            primary_axis=self._primary_axis if active else None,
            corner_sides=self._corner_sides if active else None,
            target_m=None if target_m is None else tuple(float(value) for value in target_m),
        )

    def update(
        self,
        enemy_state: object,
        threat_state: object,
        fallback_command: state_dynamics.GuidanceCommand,
        config: object,
        *,
        time_s: float,
    ) -> CornerEscapeUpdate:
        del time_s  # 时间只由调用方记录；状态切换由几何滞回触发。
        position = self._position(enemy_state)
        velocity = self._velocity(enemy_state)
        threat_position = self._position(threat_state)
        bounds = np.asarray(getattr(config, "map_bounds_m"), dtype=float)
        if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
            raise ValueError("config.map_bounds_m must be a finite 3x2 array")
        warning_range = float(getattr(config, "repulsion_range_m"))
        release_range = CORNER_RELEASE_FACTOR * warning_range
        horizontal_half_span = 0.5 * float(np.min(bounds[:2, 1] - bounds[:2, 0]))
        release_range = min(release_range, horizontal_half_span)
        target_clearance = min(CORNER_TARGET_FACTOR * warning_range, horizontal_half_span)

        if self._corner_sides is None:
            corner_sides = self._corner_at(position, bounds, warning_range)
            if corner_sides is None:
                return self._result(fallback_command, active=False, event=None, target_m=None)
            surface = float(getattr(config, "water_surface_z_m", 0.0))
            medium_value = getattr(enemy_state, "medium", None)
            if medium_value is None:
                medium_value = state_dynamics.medium_of(enemy_state)  # type: ignore[arg-type]
            medium = str(medium_value)
            vertical_target = self._vertical_target(
                position,
                threat_position,
                bounds,
                surface,
                medium,
            )
            self._enter(
                position,
                velocity,
                threat_position,
                bounds,
                corner_sides,
                target_clearance,
                vertical_target,
            )
            event = "entered"
        else:
            assert self._primary_axis is not None
            clearances = tuple(
                self._boundary_clearance(position, bounds, axis, self._corner_sides[axis])
                for axis in (0, 1)
            )
            if all(clearance >= release_range for clearance in clearances):
                self.reset()
                return self._result(fallback_command, active=False, event="exited", target_m=None)
            event = None
            if self._phase == "primary_exit" and clearances[self._primary_axis] >= release_range:
                self._phase = "secondary_exit"
                event = "phase_changed"

        target = self._primary_target_m if self._phase == "primary_exit" else self._final_target_m
        assert target is not None
        delta = target - position
        if float(np.linalg.norm(delta)) <= _EPS:
            command = fallback_command
        else:
            command = state_dynamics.GuidanceCommand(
                tuple(float(value) for value in delta),
                float(fallback_command.desired_speed_fraction),
                fallback_command.preserve_forward_momentum_during_reorientation,
            )
        return self._result(command, active=True, event=event, target_m=target)


def _point3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be a finite three-vector")
    return point.copy()


def project_and_lookahead(
    position_m: Sequence[float] | np.ndarray,
    waypoints_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    lookahead_m: float,
    start_segment_index: int = 0,
) -> LookaheadGeometry:
    """将位置投影到三维折线 P，并沿三维弧长前推得到 Q。"""

    position = _point3(position_m, "position_m")
    points = np.asarray(waypoints_m, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2:
        raise ValueError("waypoints_m must contain at least two three-dimensional points")
    if not np.all(np.isfinite(points)):
        raise ValueError("waypoints_m must be finite")
    distance = float(lookahead_m)
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("lookahead_m must be a non-negative finite number")
    if isinstance(start_segment_index, bool) or not isinstance(start_segment_index, int):
        raise TypeError("start_segment_index must be an int")
    if start_segment_index < 0 or start_segment_index >= len(points) - 1:
        raise ValueError("start_segment_index is outside the route")

    segment_vectors = points[1:] - points[:-1]
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    best: tuple[float, float, int, np.ndarray] | None = None
    for index in range(start_segment_index, len(points) - 1):
        length = float(segment_lengths[index])
        if length <= _EPS:
            continue
        vector = segment_vectors[index]
        fraction = float(np.clip(np.dot(position - points[index], vector) / (length * length), 0.0, 1.0))
        projection = points[index] + fraction * vector
        distance_squared = float(np.dot(position - projection, position - projection))
        progress = float(cumulative[index] + fraction * length)
        candidate = (distance_squared, -progress, index, projection)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise ValueError("route cannot consist only of duplicate points")

    distance_squared, negative_progress, segment_index, projection = best
    path_progress = -negative_progress
    target_progress = min(path_progress + distance, float(cumulative[-1]))
    lookahead_point = points[-1].copy()
    for index in range(segment_index, len(points) - 1):
        length = float(segment_lengths[index])
        if length <= _EPS:
            continue
        if target_progress <= float(cumulative[index + 1]) + _EPS:
            fraction = float(np.clip((target_progress - cumulative[index]) / length, 0.0, 1.0))
            lookahead_point = points[index] + fraction * segment_vectors[index]
            break
    return LookaheadGeometry(
        projection_point_m=np.asarray(projection, dtype=float).copy(),
        lookahead_point_m=np.asarray(lookahead_point, dtype=float).copy(),
        cross_track_distance_m=math.sqrt(max(distance_squared, 0.0)),
        projection_segment_index=int(segment_index),
        path_progress_m=float(path_progress),
        requested_lookahead_m=distance,
        realized_lookahead_m=float(target_progress - path_progress),
    )


def build_original_pair_config(*, duration_s: float = 120.0):
    """复用当前同高度基线，不改变双方初始位置或其他参数。"""

    return smooth_runner.baseline.build_fast_angular_pair_config(duration_s=float(duration_s))


def build_enemy_maneuver_parity_pair_config(*, duration_s: float = 120.0):
    """敌机只保留较低 u/w 上限，其余主动加速度与角机动能力同步我方。"""

    config = build_original_pair_config(duration_s=float(duration_s))
    mapping = dict(config.uav_motion_limits)
    for medium in ("air", "underwater"):
        friendly = mapping[("friendly", medium)]
        enemy = mapping[("enemy", medium)]
        mapping[("enemy", medium)] = replace(
            enemy,
            **{
                field_name: float(getattr(friendly, field_name))
                for field_name in _ENEMY_MANEUVER_PARITY_FIELDS
            },
        )
    updated = replace(config, uav_motion_limits=mapping)
    validate_scenario(updated)
    return updated


def build_enemy_half_attitude_pair_config(*, duration_s: float = 120.0):
    """敌机保持较低速度、同线加速度，姿态运动能力取我方 50%。"""

    config = build_original_pair_config(duration_s=float(duration_s))
    mapping = dict(config.uav_motion_limits)
    for medium in ("air", "underwater"):
        friendly = mapping[("friendly", medium)]
        enemy = mapping[("enemy", medium)]
        updates = {
            field_name: float(getattr(friendly, field_name))
            for field_name in _ENEMY_LINEAR_ACCELERATION_FIELDS
        }
        updates.update({
            field_name: ENEMY_ATTITUDE_RATIO * float(getattr(friendly, field_name))
            for field_name in _ENEMY_ATTITUDE_FIELDS
        })
        mapping[("enemy", medium)] = replace(enemy, **updates)
    updated = replace(config, uav_motion_limits=mapping)
    validate_scenario(updated)
    return updated


def config_payload(config: object) -> dict[str, Any]:
    return _jsonable(config)


@contextmanager
def original_runtime_scopes() -> Iterator[None]:
    """逐项复用当前平滑斥力跨介质回放的四个运行期作用域。"""

    with ExitStack() as stack:
        stack.enter_context(smooth_runner.ordinary_soft_repulsion_scope())
        stack.enter_context(smooth_runner.baseline.no_forward_probe_scope())
        stack.enter_context(smooth_runner.baseline.no_cylinder_escape_scope())
        stack.enter_context(smooth_runner.baseline.bounded_pair_safety_scope())
        yield


class LosLookaheadControlPairEngine(DirectWaypointPairEngine):
    """仅在 A* 模式下以固定距离 Q 取代当前离散航点作为制导目标。"""

    def __init__(
        self,
        *args: object,
        lookahead_m: float = LOOKAHEAD_M,
        enemy_corner_escape: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not math.isfinite(float(lookahead_m)) or float(lookahead_m) <= 0.0:
            raise ValueError("lookahead_m must be positive and finite")
        self.lookahead_m = float(lookahead_m)
        self.enemy_corner_escape_enabled = bool(enemy_corner_escape)
        self.enemy_corner_escape_controller = EnemyCornerEscapeController()
        self.enemy_corner_escape_events: list[dict[str, Any]] = []

    def _refresh_route_progress(self, snapshot: object) -> None:
        """LOS 模式以 P 的沿程位置补充原有 5 m 航点命中判据。"""

        route_before = self.routes.get(PAIR_FRIENDLY_ID)
        super()._refresh_route_progress(snapshot)
        route = self.routes.get(PAIR_FRIENDLY_ID)
        owner = getattr(snapshot, "friendly_states", {}).get(PAIR_FRIENDLY_ID)
        if route_before is None or route is None or owner is None or not owner.alive:
            return
        if route.terminal_mode or len(route.waypoints_m) < 2:
            return
        if (
            route.waypoint_index != route_before.waypoint_index
            or route.terminal_mode != route_before.terminal_mode
        ):
            return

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
            return

        locked = np.asarray(route.waypoints_m[index], dtype=float).copy()
        new_index = index + 1 if index < len(route.waypoints_m) - 1 else index
        terminal = index == len(route.waypoints_m) - 1
        self.routes[PAIR_FRIENDLY_ID] = replace(
            route,
            waypoint_index=new_index,
            terminal_mode=terminal,
            progress_window=(),
        )
        self._route_arrivals[PAIR_FRIENDLY_ID] = locked
        distance = float(np.linalg.norm(np.asarray(owner.position_m, dtype=float) - locked))
        self.pair_waypoint_arrivals.append({
            "time_s": float(self.simulation_time_s),
            "locked_waypoint_m": locked.tolist(),
            "position_at_arrival_check_m": [float(value) for value in owner.position_m],
            "distance_to_locked_waypoint_m": distance,
            "within_waypoint_radius": distance <= float(self.config.waypoint_radius_m) + 1e-9,
            "progress_rule": "projection_passed",
            "projection_point_m": geometry.projection_point_m.tolist(),
            "path_progress_m": geometry.path_progress_m,
            "locked_waypoint_progress_m": waypoint_progress,
        })

    def _guidance_dynamics(self) -> dict[str, state_dynamics.GuidanceCommand]:
        self._safety_calls_this_step = 0
        self._pending_reference = None
        friend = self.world_state.states.get(PAIR_FRIENDLY_ID)
        enemy = self.world_state.states.get(PAIR_ENEMY_ID)
        if friend is None or enemy is None:
            raise RuntimeError("一对一 Q 前视入口缺少选定单位")
        route = self.routes.get(PAIR_FRIENDLY_ID)
        decision = self._plan_decisions.get(PAIR_FRIENDLY_ID) if self.mode_handoff else None
        near_pursuit = decision is not None and decision.mode == "potential_field"
        if route is None and not near_pursuit:
            raise RuntimeError("los_lookahead_route_missing")
        if self.controller is None or self.profile is None:
            raise RuntimeError("Q 前视控制器尚未初始化")

        actual_position = state_dynamics.world_position(friend)
        medium = state_dynamics._uav_medium(friend) if self.mode_handoff else "air"
        limits = self.config.uav_motion_limits[("friendly", medium)]
        geometry: LookaheadGeometry | None = None
        q_controls_guidance = False
        if near_pursuit:
            active_waypoint = None
            reference_position = np.asarray(decision.attraction_point_m, dtype=float).copy()
            delta = reference_position - actual_position
            reference_direction = _unit(delta, self.controller.last_direction_w)
            feedforward_speed = float(limits.u_max_mps) if np.linalg.norm(delta) > _EPS else 0.0
            route_speed_fraction = 1.0 if feedforward_speed > 0.0 else 0.0
            reference_mode = "plan_decision_potential_field"
        elif route.terminal_mode or len(route.waypoints_m) == 0:
            active_waypoint = None
            reference_position = actual_position.copy()
            reference_direction = self.controller.last_direction_w.copy()
            feedforward_speed = 0.0
            route_speed_fraction = 0.0
            reference_mode = "terminal_hold"
        elif len(route.waypoints_m) == 1:
            active_waypoint = np.asarray(route.waypoints_m[0], dtype=float).copy()
            reference_position = active_waypoint.copy()
            reference_direction = _unit(reference_position - actual_position, self.controller.last_direction_w)
            owner = self._friendly_planning_states()[PAIR_FRIENDLY_ID]
            route_speed_fraction = float(self._route_speed_fraction(owner))
            feedforward_speed = float(limits.u_max_mps) * route_speed_fraction
            reference_mode = "single_waypoint_fallback"
        else:
            active_waypoint = np.asarray(route.waypoints_m[route.waypoint_index], dtype=float).copy()
            start_segment = min(max(int(route.waypoint_index) - 1, 0), len(route.waypoints_m) - 2)
            geometry = project_and_lookahead(
                actual_position,
                route.waypoints_m,
                lookahead_m=self.lookahead_m,
                start_segment_index=start_segment,
            )
            reference_position = geometry.lookahead_point_m.copy()
            reference_direction = _unit(reference_position - actual_position, self.controller.last_direction_w)
            if self.mode_handoff:
                owner = self._friendly_planning_states()[PAIR_FRIENDLY_ID]
                route_speed_fraction = float(self._route_speed_fraction(owner))
                feedforward_speed = float(limits.u_max_mps) * route_speed_fraction
            else:
                speed_cap = self._owner_speed_cap_mps(route)
                feedforward_speed = 0.0 if speed_cap is None else float(speed_cap)
                route_speed_fraction = float(feedforward_speed / max(float(limits.u_max_mps), _EPS))
            reference_mode = "los_projected_fixed_lookahead_q"
            q_controls_guidance = True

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
        controller_target = ReferenceTarget(actual_position.copy(), controller_direction, controller_speed)
        reference_meta = {
            "continuous_reference_used": False,
            "reference_mode": reference_mode,
            "planning_mode": decision.mode if decision is not None else "astar",
            "medium": medium,
            "active_waypoint_m": None if active_waypoint is None else active_waypoint.tolist(),
            "active_waypoint_index": None if active_waypoint is None else int(route.waypoint_index),
            "route_planned_at_s": None if route is None else float(route.planned_at_s),
            "projection_point_m": None if geometry is None else geometry.projection_point_m.tolist(),
            "lookahead_point_m": None if geometry is None else geometry.lookahead_point_m.tolist(),
            "cross_track_distance_m": None if geometry is None else geometry.cross_track_distance_m,
            "projection_segment_index": None if geometry is None else geometry.projection_segment_index,
            "path_progress_m": None if geometry is None else geometry.path_progress_m,
            "requested_lookahead_m": self.lookahead_m,
            "realized_lookahead_m": None if geometry is None else geometry.realized_lookahead_m,
            "q_controls_guidance": q_controls_guidance,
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
        if self.enemy_corner_escape_enabled:
            corner_update = self.enemy_corner_escape_controller.update(
                enemy,
                friend,
                enemy_intent,
                self.config,
                time_s=float(self.simulation_time_s),
            )
            enemy_intent = corner_update.command
            if corner_update.event is not None:
                self.enemy_corner_escape_events.append({
                    "time_s": float(self.simulation_time_s),
                    "event": corner_update.event,
                    "phase": corner_update.phase,
                    "primary_axis": corner_update.primary_axis,
                    "corner_sides": corner_update.corner_sides,
                    "target_m": corner_update.target_m,
                    "enemy_position_m": state_dynamics.world_position(enemy).tolist(),
                    "friendly_position_m": state_dynamics.world_position(friend).tolist(),
                })
        enemy_safe = self._safe_once(enemy, enemy_intent)
        self._current_guidances = {
            PAIR_FRIENDLY_ID: safe_result,
            PAIR_ENEMY_ID: enemy_safe,
        }
        if self._safety_calls_this_step != 2:
            raise RuntimeError(f"Q 前视安全调用次数异常: {self._safety_calls_this_step}")
        return self._current_guidances


def _actual_overlay_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overlay: list[dict[str, Any]] = []
    for record in records:
        reference = record.get("reference", {})
        if not reference.get("q_controls_guidance"):
            continue
        projection = reference.get("projection_point_m")
        lookahead = reference.get("lookahead_point_m")
        if not isinstance(projection, list) or not isinstance(lookahead, list):
            continue
        overlay.append({
            "time_s": float(record["time_s"]),
            "valid_until_s": float(record["time_s"]) + float(record["dt_s"]),
            "projection_point_m": projection,
            "lookahead_point_m": lookahead,
            "cross_track_distance_m": float(reference["cross_track_distance_m"]),
            "projection_segment_index": int(reference["projection_segment_index"]),
            "path_progress_m": float(reference["path_progress_m"]),
            "requested_lookahead_m": float(reference["requested_lookahead_m"]),
            "realized_lookahead_m": float(reference["realized_lookahead_m"]),
        })
    return overlay


def _promote_overlay_to_actual_control(html_path: Path, records: list[dict[str, Any]]) -> None:
    html = Path(html_path).read_text(encoding="utf-8")
    overlay_records = _actual_overlay_records(records)
    payload = json.dumps(overlay_records, ensure_ascii=False, separators=(",", ":"))
    data_script = f'  <script id="los-q-control-records" type="application/json">{payload}</script>\n'
    anchor = '  <script id="los-lookahead-geometry">'
    if html.count(anchor) != 1:
        raise RuntimeError("Q 控制回放缺少唯一 LOS 几何脚本锚点")
    html = html.replace(anchor, data_script + anchor, 1)
    html = html.replace(
        "解释性覆盖层，不改变本次真实轨迹",
        "Q 已参与真实控制",
        1,
    )
    html = html.replace(
        "Q：从 P 沿路线向前滚动的前视点；黄色箭头为 LOS 方向",
        "Q 前视点（真实控制目标）：从 P 沿三维路线向前滚动；黄色箭头为实际 LOS 制导方向",
        1,
    )
    html = html.replace(
        'id="los-lookahead-distance" type="range"',
        'id="los-lookahead-distance" type="range" disabled',
        1,
    )
    pattern = re.compile(
        r"    function losDemoState\(\) \{.*?\n    \}\n(?=    (?:const drawCurrentWaypoint|function drawLosArrow))",
        re.DOTALL,
    )
    replacement = r'''    const losQControlRecords = JSON.parse(document.getElementById("los-q-control-records").textContent);
    function losControlRecordAtCurrentFrame() {
      const frame = currentFrame();
      if (!frame || !losQControlRecords.length) return null;
      let low=0, high=losQControlRecords.length-1, answer=-1;
      while(low<=high){const middle=(low+high)>>1;if(losQControlRecords[middle].time_s<=frame.time_s+1e-7){answer=middle;low=middle+1;}else{high=middle-1;}}
      if(answer<0)return null;
      const record=losQControlRecords[answer];
      return frame.time_s>=record.valid_until_s-1e-7 ? null : record;
    }
    function losDemoState() {
      const subject = losDemoUnitAndRoute();
      const record = losControlRecordAtCurrentFrame();
      if (!subject || !record || !Array.isArray(subject.unit.position_m)) return null;
      return {...subject, geometry:{
        projectionPointM:record.projection_point_m,
        lookaheadPointM:record.lookahead_point_m,
        crossTrackDistanceM:record.cross_track_distance_m,
        projectionSegmentIndex:record.projection_segment_index,
        pathProgressM:record.path_progress_m,
        requestedLookaheadM:record.requested_lookahead_m,
        realizedLookaheadM:record.realized_lookahead_m,
      }};
    }
'''
    html, count = pattern.subn(replacement, html, count=1)
    if count != 1:
        raise RuntimeError(f"Q 控制回放状态函数替换异常: count={count}")
    Path(html_path).write_text(html, encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_audit(config: object) -> dict[str, Any]:
    actual = config_payload(config)
    baseline = json.loads(ORIGINAL_RUN_CONFIG.read_text(encoding="utf-8"))
    normalized_baseline = dict(baseline)
    normalized_baseline["duration_s"] = actual["duration_s"]
    baseline_config = build_original_pair_config(duration_s=float(actual["duration_s"]))
    friend_before = next(unit for unit in baseline_config.friendly_units if unit.unit_id == PAIR_FRIENDLY_ID)
    enemy_before = next(unit for unit in baseline_config.enemy_targets if unit.unit_id == PAIR_ENEMY_ID)
    friend_after = next(unit for unit in config.friendly_units if unit.unit_id == PAIR_FRIENDLY_ID)
    enemy_after = next(unit for unit in config.enemy_targets if unit.unit_id == PAIR_ENEMY_ID)
    return {
        "baseline_config": str(ORIGINAL_RUN_CONFIG.resolve()),
        "full_config_json_equal": actual == normalized_baseline,
        "start_positions_equal": (
            friend_before.initial_position_m == friend_after.initial_position_m
            and enemy_before.initial_position_m == enemy_after.initial_position_m
        ),
        "friendly_start_m": list(friend_after.initial_position_m),
        "enemy_start_m": list(enemy_after.initial_position_m),
    }


def run_experiment(
    *,
    duration_s: float = 120.0,
    output_parent: Path = OUTPUT_PARENT,
    lookahead_m: float = LOOKAHEAD_M,
    enemy_maneuver_parity: bool = False,
    enemy_half_attitude: bool = False,
    enemy_corner_escape: bool = False,
) -> dict[str, Any]:
    if enemy_maneuver_parity and enemy_half_attitude:
        raise ValueError("enemy_maneuver_parity and enemy_half_attitude are mutually exclusive")
    run_root = Path(output_parent) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if enemy_half_attitude:
        config = build_enemy_half_attitude_pair_config(duration_s=float(duration_s))
    elif enemy_maneuver_parity:
        config = build_enemy_maneuver_parity_pair_config(duration_s=float(duration_s))
    else:
        config = build_original_pair_config(duration_s=float(duration_s))
    with original_runtime_scopes():
        engine = LosLookaheadControlPairEngine(
            config,
            run_root,
            lookahead_m=float(lookahead_m),
            enemy_corner_escape=bool(enemy_corner_escape),
            mode_handoff=True,
        )
        completed = engine.run()

    output_dir = Path(completed.output_dir)
    records = engine.direct_control_records
    controls_path = output_dir / "cross_medium_controls.json"
    controls_path.write_text(
        json.dumps(_jsonable(records), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    exit_code = cross_medium_runner.summarize(output_dir, records, config)
    replay_path = output_dir / "chapter4_replay.html"
    controlled_replay_path = output_dir / "chapter4_replay_los_q_control.html"
    inject_los_lookahead_demo(replay_path, controlled_replay_path)
    _promote_overlay_to_actual_control(controlled_replay_path, records)
    charted_replay_path = output_dir / "chapter4_replay_los_q_control_speed_layout.html"
    chart_result = create_speed_layout_preview.transform_html(
        controlled_replay_path,
        charted_replay_path,
        controls_path=controls_path,
    )
    charted_replay_path = Path(chart_result["output_path"])

    audit = _config_audit(config)
    if enemy_maneuver_parity:
        differing_fields_by_medium: dict[str, list[str]] = {}
        for medium in ("air", "underwater"):
            enemy_limits = config.uav_motion_limits[("enemy", medium)]
            friendly_limits = config.uav_motion_limits[("friendly", medium)]
            differing_fields_by_medium[medium] = sorted(
                field.name
                for field in fields(enemy_limits)
                if getattr(enemy_limits, field.name) != getattr(friendly_limits, field.name)
            )
        audit["enemy_maneuver_parity"] = {
            "enabled": True,
            "only_translational_speed_limits_differ": all(
                names == ["u_max_mps", "w_abs_max_mps"]
                for names in differing_fields_by_medium.values()
            ),
            "differing_fields_by_medium": differing_fields_by_medium,
            "preserved_lower_speed_fields": ["u_max_mps", "w_abs_max_mps"],
            "synchronized_fields": list(_ENEMY_MANEUVER_PARITY_FIELDS),
        }
    if enemy_half_attitude:
        differing_fields_by_medium = {}
        linear_acceleration_matches_friendly = True
        attitude_ratios_match = True
        for medium in ("air", "underwater"):
            enemy_limits = config.uav_motion_limits[("enemy", medium)]
            friendly_limits = config.uav_motion_limits[("friendly", medium)]
            differing_fields_by_medium[medium] = sorted(
                field.name
                for field in fields(enemy_limits)
                if getattr(enemy_limits, field.name) != getattr(friendly_limits, field.name)
            )
            linear_acceleration_matches_friendly = (
                linear_acceleration_matches_friendly
                and all(
                    getattr(enemy_limits, field_name) == getattr(friendly_limits, field_name)
                    for field_name in _ENEMY_LINEAR_ACCELERATION_FIELDS
                )
            )
            attitude_ratios_match = (
                attitude_ratios_match
                and all(
                    math.isclose(
                        getattr(enemy_limits, field_name),
                        ENEMY_ATTITUDE_RATIO * getattr(friendly_limits, field_name),
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    for field_name in _ENEMY_ATTITUDE_FIELDS
                )
            )
        audit["enemy_half_attitude"] = {
            "enabled": True,
            "friendly_attitude_ratio": ENEMY_ATTITUDE_RATIO,
            "linear_acceleration_matches_friendly": linear_acceleration_matches_friendly,
            "attitude_ratios_match": attitude_ratios_match,
            "preserved_lower_speed_fields": ["u_max_mps", "w_abs_max_mps"],
            "equal_linear_acceleration_fields": list(_ENEMY_LINEAR_ACCELERATION_FIELDS),
            "scaled_attitude_fields": list(_ENEMY_ATTITUDE_FIELDS),
            "differing_fields_by_medium": differing_fields_by_medium,
        }
    q_records = _actual_overlay_records(records)
    if enemy_half_attitude and enemy_corner_escape:
        experiment_name = "enemy_half_attitude_corner_escape_with_real_los_q_control"
    elif enemy_half_attitude:
        experiment_name = "enemy_half_attitude_with_real_los_q_control"
    elif enemy_maneuver_parity and enemy_corner_escape:
        experiment_name = "enemy_maneuver_parity_corner_escape_with_real_los_q_control"
    elif enemy_maneuver_parity:
        experiment_name = "enemy_maneuver_parity_with_real_los_q_control"
    elif enemy_corner_escape:
        experiment_name = "enemy_corner_escape_with_real_los_q_control"
    else:
        experiment_name = "original_pair_with_real_los_q_control"
    report = {
        "experiment": experiment_name,
        "control_contract": {
            "reference_mode": "los_projected_fixed_lookahead_q",
            "lookahead_distance_m": float(lookahead_m),
            "projection_and_arc_length_are_3d": True,
            "q_controls_astar_guidance": True,
            "potential_field_handoff_unchanged": True,
            "environment_safety_layer_unchanged": True,
        },
        "parameter_audit": audit,
        "enemy_corner_escape": {
            "enabled": bool(enemy_corner_escape),
            "warning_range_m": float(config.repulsion_range_m),
            "release_range_m": CORNER_RELEASE_FACTOR * float(config.repulsion_range_m),
            "target_clearance_m": CORNER_TARGET_FACTOR * float(config.repulsion_range_m),
            "strategy": "threat_aware_two_stage_3d_inward_corridor_with_geometric_hysteresis",
            "events": list(engine.enemy_corner_escape_events),
        },
        "result": json.loads((output_dir / "result.json").read_text(encoding="utf-8")),
        "metrics": {
            "trace_frame_count": len(engine.trace_steps),
            "controller_record_count": len(records),
            "q_control_record_count": len(q_records),
            "maximum_cross_track_distance_m": max((item["cross_track_distance_m"] for item in q_records), default=None),
            "motion_chart_available_point_count": chart_result["available_point_count"],
            "motion_chart_unmatched_control_count": chart_result["unmatched_control_count"],
        },
        "artifacts": {
            "output_dir": str(output_dir.resolve()),
            "replay_html": str(charted_replay_path.resolve()),
            "q_control_replay_html": str(controlled_replay_path.resolve()),
            "controls_json": str(controls_path.resolve()),
        },
    }
    report_path = output_dir / "los_lookahead_control_report.json"
    report_path.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = output_dir / "los_lookahead_control_manifest.json"
    files = (replay_path, controlled_replay_path, charted_replay_path, controls_path, report_path)
    manifest_path.write_text(
        json.dumps(
            {
                "status": "complete" if exit_code == 0 else "invalid",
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
        "exit_code": int(exit_code),
        "output_dir": str(output_dir.resolve()),
        "replay_html": str(charted_replay_path.resolve()),
        "q_control_replay_html": str(controlled_replay_path.resolve()),
        "record_count": len(records),
        "q_control_record_count": len(q_records),
        "termination": report["result"]["termination"],
        "enemy_maneuver_parity": bool(enemy_maneuver_parity),
        "enemy_half_attitude": bool(enemy_half_attitude),
        "enemy_corner_escape": bool(enemy_corner_escape),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    return int(run_experiment()["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
