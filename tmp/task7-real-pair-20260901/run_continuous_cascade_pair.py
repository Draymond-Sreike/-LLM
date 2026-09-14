"""把完整的弧长连续参考接入真实一对一追击夹具。

本文件只新增隔离实验入口，不修改第四章正式多对多主循环。A* 原始航点
仍由 ``SimulationEngine`` 负责按真实位置进入 5 m 球推进；本适配器只在
其上维护连续参考、一次环境安全处理和已验收串级控制器的输入记录。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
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

from chapter4_simulation import planning, state_dynamics
from chapter4_simulation.artifacts import _jsonable
from chapter4_simulation.scenario import build_fixed_scenario
from run_cascade_pair import (
    PAIR_ENEMY_ID,
    PAIR_FRIENDLY_ID,
    SEED,
    CascadePairEngine,
    _constraint_usage,
    _control_payload,
    _hash_file,
    _limit_payload,
    bounded_pair_safety_scope,
    build_pair_config,
)
from waypoint_tracking_validation.controller import ReferenceTarget
from waypoint_tracking_validation.reference import ReferencePath, build_reference
from waypoint_tracking_validation.profile import CascadeGains, TrackingProfile


_EPS = 1e-12
_MINIMUM_REFERENCE_SPEED_MPS = 0.5


def _array(value: object, *, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} 形状必须是 {shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 不能包含非有限值")
    return result.copy()


def _unit(value: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm > _EPS:
        return value / norm
    if fallback is not None:
        fallback_norm = float(np.linalg.norm(fallback))
        if fallback_norm > _EPS:
            return fallback / fallback_norm
    return np.array([1.0, 0.0, 0.0], dtype=float)


def _angle_between(first: np.ndarray, second: np.ndarray) -> float:
    first_unit = _unit(first)
    second_unit = _unit(second)
    return float(math.acos(float(np.clip(np.dot(first_unit, second_unit), -1.0, 1.0))))


@dataclass
class ReferenceSample:
    """某一物理步实际送入串级适配器的连续参考。"""

    progress_m: float
    delta_progress_m: float
    feedforward_speed_mps: float
    lag_scale: float
    reference_position_m: np.ndarray
    reference_direction_w: np.ndarray
    nominal_speed_mps: float
    raw_waypoint_limit_m: float
    transition_active: bool = False
    attach_continuity_checked: bool = False
    reference_position_jump_m: float = 0.0
    direction_jump_rad: float = 0.0
    speed_jump_mps: float = 0.0
    shared_anchor_m: np.ndarray | None = None


@dataclass
class _ReferenceTransition:
    start: ReferenceSample
    end: ReferenceSample
    duration_s: float
    elapsed_s: float = 0.0


@dataclass
class ContinuousReferenceState:
    """一条活动 A* 路线对应的持久连续参考状态。"""

    path: ReferencePath
    raw_waypoints_m: np.ndarray
    anchor_m: np.ndarray
    raw_index_offset: int
    dt_s: float
    route_signature: str = ""
    route_planned_at_s: float | None = None
    progress_m: float = 0.0
    last_sample: ReferenceSample | None = None
    transition: _ReferenceTransition | None = None
    transition_metadata: dict[str, Any] | None = None

    @property
    def raw_waypoint_distances_m(self) -> np.ndarray:
        return self.path.raw_waypoint_distances_m


def build_reference_state(
    raw_waypoints_m: object,
    *,
    anchor_m: object,
    radius_m: float,
    cruise_mps: float,
    dt_s: float = 0.1,
    minimum_speed_mps: float = _MINIMUM_REFERENCE_SPEED_MPS,
) -> ContinuousReferenceState:
    """以 synthetic anchor 建立参考；anchor 不属于 A* 到达账本。"""

    raw = _array(raw_waypoints_m, name="raw_waypoints_m")
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] == 0:
        raise ValueError("raw_waypoints_m 必须是非空 (N,3) 数组")
    anchor = _array(anchor_m, name="anchor_m", shape=(3,))
    dt = float(dt_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt_s 必须是有限正数")
    reference_points = np.vstack((anchor, raw))
    path = build_reference(
        reference_points,
        radius_m,
        cruise_mps,
        minimum_speed_mps=minimum_speed_mps,
    )
    return ContinuousReferenceState(
        path=path,
        raw_waypoints_m=raw,
        anchor_m=anchor,
        raw_index_offset=1,
        dt_s=dt,
    )


def _path_sample(
    state: ContinuousReferenceState,
    *,
    progress_m: float,
    delta_progress_m: float,
    feedforward_speed_mps: float,
    lag_scale: float,
    raw_waypoint_limit_m: float,
    transition_active: bool = False,
    attach_continuity_checked: bool = False,
    reference_position_jump_m: float = 0.0,
    direction_jump_rad: float = 0.0,
    speed_jump_mps: float = 0.0,
    shared_anchor_m: np.ndarray | None = None,
) -> ReferenceSample:
    position, direction, nominal = state.path.sample(progress_m)
    return ReferenceSample(
        progress_m=float(progress_m),
        delta_progress_m=float(delta_progress_m),
        feedforward_speed_mps=float(feedforward_speed_mps),
        lag_scale=float(lag_scale),
        reference_position_m=np.asarray(position, dtype=float).copy(),
        reference_direction_w=_unit(np.asarray(direction, dtype=float)),
        nominal_speed_mps=float(nominal),
        raw_waypoint_limit_m=float(raw_waypoint_limit_m),
        transition_active=bool(transition_active),
        attach_continuity_checked=bool(attach_continuity_checked),
        reference_position_jump_m=float(reference_position_jump_m),
        direction_jump_rad=float(direction_jump_rad),
        speed_jump_mps=float(speed_jump_mps),
        shared_anchor_m=None if shared_anchor_m is None else np.asarray(shared_anchor_m, dtype=float).copy(),
    )


def sample_reference_state(state: ContinuousReferenceState) -> ReferenceSample:
    """读取当前参考，不推进弧长；接续过渡优先返回旧参考样本。"""

    if state.last_sample is not None and state.transition is not None:
        return state.last_sample
    sample = _path_sample(
        state,
        progress_m=state.progress_m,
        delta_progress_m=0.0,
        feedforward_speed_mps=0.0,
        lag_scale=1.0,
        raw_waypoint_limit_m=state.path.total_length_m,
    )
    state.last_sample = sample
    return sample


def _advance_transition(state: ContinuousReferenceState) -> ReferenceSample:
    transition = state.transition
    if transition is None:
        raise RuntimeError("reference transition is missing")
    alpha = float(np.clip(transition.elapsed_s / max(transition.duration_s, state.dt_s), 0.0, 1.0))
    smooth = alpha * alpha * (3.0 - 2.0 * alpha)
    start = transition.start
    end = transition.end
    position = (1.0 - smooth) * start.reference_position_m + smooth * end.reference_position_m
    direction = _unit(
        (1.0 - smooth) * start.reference_direction_w + smooth * end.reference_direction_w,
        start.reference_direction_w,
    )
    speed = (1.0 - smooth) * start.feedforward_speed_mps + smooth * end.nominal_speed_mps
    previous_position = start.reference_position_m if alpha <= _EPS else state.last_sample.reference_position_m  # type: ignore[union-attr]
    delta = float(np.linalg.norm(position - previous_position))
    sample = ReferenceSample(
        progress_m=0.0,
        delta_progress_m=delta,
        feedforward_speed_mps=delta / state.dt_s,
        lag_scale=1.0,
        reference_position_m=position.copy(),
        reference_direction_w=direction.copy(),
        nominal_speed_mps=float(speed),
        raw_waypoint_limit_m=state.path.raw_waypoint_distances_m[state.raw_index_offset]
        if len(state.raw_waypoint_distances_m) > state.raw_index_offset
        else state.path.total_length_m,
        transition_active=True,
        attach_continuity_checked=alpha <= _EPS,
        reference_position_jump_m=0.0,
        direction_jump_rad=0.0,
        speed_jump_mps=0.0,
        shared_anchor_m=(
            None
            if state.transition_metadata is None
            else np.asarray(state.transition_metadata["shared_anchor_m"], dtype=float)
        ),
    )
    transition.elapsed_s += state.dt_s
    state.last_sample = sample
    if alpha >= 1.0 - _EPS:
        state.transition = None
        state.progress_m = 0.0
        state.last_sample = _path_sample(
            state,
            progress_m=0.0,
            delta_progress_m=delta,
            feedforward_speed_mps=delta / state.dt_s,
            lag_scale=1.0,
            raw_waypoint_limit_m=sample.raw_waypoint_limit_m,
        )
    return sample


def advance_continuous_reference(
    state: ContinuousReferenceState,
    *,
    actual_position_m: object,
    next_waypoint_index: int,
    dt_s: float,
    speed_cap_mps: float | None = None,
) -> ReferenceSample:
    """推进连续参考一次；真实航点账本由外部 ``RouteState`` 提供。"""

    if state.transition is not None:
        return _advance_transition(state)
    actual = _array(actual_position_m, name="actual_position_m", shape=(3,))
    dt = float(dt_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt_s 必须是有限正数")
    if abs(dt - state.dt_s) > 1e-12:
        raise ValueError("dt_s 必须与连续参考状态一致")
    index = int(next_waypoint_index)
    current_position, _, path_speed = state.path.sample(state.progress_m)
    tracking_error = float(np.linalg.norm(current_position - actual))
    lag_scale = max(0.1, 1.0 - min(tracking_error / 20.0, 0.9))
    if 0 <= index < len(state.raw_waypoints_m):
        raw_position_index = state.raw_index_offset + index
        raw_limit = float(state.path.raw_waypoint_distances_m[raw_position_index])
    else:
        raw_limit = float(state.path.total_length_m)
    next_limit = max(float(state.progress_m), min(float(state.path.total_length_m), raw_limit))
    nominal_speed = float(path_speed)
    if speed_cap_mps is not None:
        cap = float(speed_cap_mps)
        if not math.isfinite(cap) or cap < 0.0:
            raise ValueError("speed_cap_mps 必须是有限非负数")
        nominal_speed = min(nominal_speed, cap)
    next_progress = min(
        next_limit,
        float(state.progress_m) + nominal_speed * dt * lag_scale,
    )
    delta = max(0.0, next_progress - float(state.progress_m))
    feedforward = delta / dt
    position, direction, _ = state.path.sample(next_progress)
    sample = ReferenceSample(
        progress_m=float(next_progress),
        delta_progress_m=float(delta),
        feedforward_speed_mps=float(feedforward),
        lag_scale=float(lag_scale),
        reference_position_m=np.asarray(position, dtype=float).copy(),
        reference_direction_w=_unit(np.asarray(direction, dtype=float)),
        nominal_speed_mps=float(nominal_speed),
        raw_waypoint_limit_m=float(next_limit),
    )
    state.progress_m = float(next_progress)
    state.last_sample = sample
    return sample


def attach_reference_tail(
    previous_state: ContinuousReferenceState,
    raw_tail_waypoints_m: object,
    *,
    shared_anchor_m: object,
    radius_m: float,
    cruise_mps: float,
    previous_sample: ReferenceSample | None,
) -> ContinuousReferenceState:
    """在真实到达后接入新尾段，并显式保留旧样本的短连接过渡。"""

    previous = previous_sample if previous_sample is not None else sample_reference_state(previous_state)
    shared_anchor = _array(shared_anchor_m, name="shared_anchor_m", shape=(3,))
    state = build_reference_state(
        raw_tail_waypoints_m,
        anchor_m=shared_anchor,
        radius_m=radius_m,
        cruise_mps=cruise_mps,
        dt_s=previous_state.dt_s,
    )
    end_position, end_direction, end_nominal_speed = state.path.sample(0.0)
    end = ReferenceSample(
        progress_m=0.0,
        delta_progress_m=0.0,
        feedforward_speed_mps=0.0,
        lag_scale=1.0,
        reference_position_m=np.asarray(end_position, dtype=float).copy(),
        reference_direction_w=_unit(np.asarray(end_direction, dtype=float)),
        nominal_speed_mps=float(end_nominal_speed),
        raw_waypoint_limit_m=(
            float(state.path.raw_waypoint_distances_m[state.raw_index_offset])
            if len(state.path.raw_waypoint_distances_m) > state.raw_index_offset
            else float(state.path.total_length_m)
        ),
    )
    connection_distance = float(np.linalg.norm(previous.reference_position_m - end.reference_position_m))
    connection_speed = max(previous.feedforward_speed_mps, end.nominal_speed_mps, 0.5)
    duration = max(previous_state.dt_s, connection_distance / connection_speed)
    state.transition_metadata = {
        "shared_anchor_m": shared_anchor.tolist(),
        "old_sample_position_m": previous.reference_position_m.tolist(),
        "new_path_start_position_m": end.reference_position_m.tolist(),
        "raw_position_jump_m": connection_distance,
        "raw_direction_jump_rad": _angle_between(previous.reference_direction_w, end.reference_direction_w),
        "raw_speed_jump_mps": abs(previous.feedforward_speed_mps - end.nominal_speed_mps),
        "duration_s": duration,
    }
    state.transition = _ReferenceTransition(previous, end, duration)
    state.last_sample = ReferenceSample(
        progress_m=previous.progress_m,
        delta_progress_m=0.0,
        feedforward_speed_mps=previous.feedforward_speed_mps,
        lag_scale=previous.lag_scale,
        reference_position_m=previous.reference_position_m.copy(),
        reference_direction_w=previous.reference_direction_w.copy(),
        nominal_speed_mps=previous.nominal_speed_mps,
        raw_waypoint_limit_m=end.raw_waypoint_limit_m,
        transition_active=True,
        attach_continuity_checked=True,
        reference_position_jump_m=0.0,
        direction_jump_rad=0.0,
        speed_jump_mps=0.0,
        shared_anchor_m=shared_anchor.copy(),
    )
    return state


def _route_signature(route: object) -> str:
    points = np.asarray(getattr(route, "waypoints_m"), dtype=float)
    digest = hashlib.sha256()
    digest.update(points.tobytes())
    digest.update(str(float(getattr(route, "planned_at_s"))).encode("ascii"))
    return digest.hexdigest()


class ContinuousCascadePairEngine(CascadePairEngine):
    """只替换选定友方 UAV 的逐点输入，保留原一对一编排和敌方链路。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.reference_state: ContinuousReferenceState | None = None
        self.reference_events: list[dict[str, Any]] = []
        self._pending_reference: dict[str, Any] | None = None
        self._safety_calls_this_step = 0
        self.safety_call_count = 0
        self._unsupported_reference_reason: str | None = None

    def _initialize_runtime(self) -> None:
        super()._initialize_runtime()
        self.reference_state = None
        self.reference_events = []
        self._pending_reference = None
        self._safety_calls_this_step = 0
        self.safety_call_count = 0
        self._unsupported_reference_reason = None

    def _profile_values(self) -> tuple[float, float, float]:
        if self.profile is None:
            raise RuntimeError("连续参考 profile 尚未初始化")
        limits = self.config.uav_motion_limits[("friendly", "air")]
        return (
            float(self.profile.waypoint_radius_m),
            float(limits.u_max_mps),
            float(self.profile.reference_minimum_speed_mps),
        )

    def _build_state_for_route(self, route: object, anchor_m: np.ndarray, reason: str) -> None:
        if len(route.waypoints_m) == 0:
            self._unsupported_reference_reason = f"empty_route:{reason}"
            self.reference_state = None
            return
        radius, cruise, minimum_speed = self._profile_values()
        state = build_reference_state(
            np.asarray(route.waypoints_m, dtype=float),
            anchor_m=anchor_m,
            radius_m=radius,
            cruise_mps=cruise,
            dt_s=float(self.config.dt_s),
            minimum_speed_mps=minimum_speed,
        )
        state.route_signature = _route_signature(route)
        state.route_planned_at_s = float(route.planned_at_s)
        self.reference_state = state
        self.reference_events.append({
            "event": "reference_created",
            "reason": reason,
            "time_s": float(self.simulation_time_s),
            "route_planned_at_s": float(route.planned_at_s),
            "anchor_m": [float(value) for value in anchor_m],
            "raw_waypoint_count": int(len(route.waypoints_m)),
        })

    def _apply_plan_batch(self) -> None:
        previous_signature = None if self.reference_state is None else self.reference_state.route_signature
        super()._apply_plan_batch()
        route = self.routes.get(PAIR_FRIENDLY_ID)
        if route is None or len(route.waypoints_m) == 0:
            if route is not None and route.terminal_mode:
                self._unsupported_reference_reason = "terminal_route_without_reference_points"
            return
        signature = _route_signature(route)
        if self.reference_state is None or previous_signature is None:
            anchor = state_dynamics.world_position(self.world_state.states[PAIR_FRIENDLY_ID])
            self._build_state_for_route(route, np.asarray(anchor, dtype=float), "initial_or_first_route")
        elif self.reference_state.route_signature != signature:
            # pending tail normally enters through _attach_pending_tail; this branch is
            # only for a true active-route replacement before that hook can map it.
            anchor = state_dynamics.world_position(self.world_state.states[PAIR_FRIENDLY_ID])
            self._build_state_for_route(route, np.asarray(anchor, dtype=float), "active_route_replacement")

    def _refresh_route_progress(self, snapshot: object) -> None:
        super()._refresh_route_progress(snapshot)
        route = self.routes.get(PAIR_FRIENDLY_ID)
        if route is not None and route.terminal_mode and self.reference_state is not None:
            self.reference_state.progress_m = float(self.reference_state.path.total_length_m)
            self.reference_state.transition = None

    def _attach_pending_tail(self, owner_id: str) -> None:
        old_route = self.routes.get(owner_id)
        old_state = self.reference_state if owner_id == PAIR_FRIENDLY_ID else None
        old_sample = None if old_state is None else sample_reference_state(old_state)
        shared_anchor = self._route_arrivals.get(owner_id)
        if shared_anchor is None and old_route is not None and len(old_route.waypoints_m) > 0:
            shared_anchor = np.asarray(old_route.waypoints_m[old_route.waypoint_index], dtype=float)
        super()._attach_pending_tail(owner_id)
        if owner_id != PAIR_FRIENDLY_ID:
            return
        route = self.routes.get(owner_id)
        if route is None or len(route.waypoints_m) == 0 or old_state is None or shared_anchor is None:
            return
        radius, cruise, minimum_speed = self._profile_values()
        del minimum_speed  # the tail helper uses the same frozen reference default.
        self.reference_state = attach_reference_tail(
            old_state,
            np.asarray(route.waypoints_m, dtype=float),
            shared_anchor_m=np.asarray(shared_anchor, dtype=float),
            radius_m=radius,
            cruise_mps=cruise,
            previous_sample=old_sample,
        )
        self.reference_state.route_signature = _route_signature(route)
        self.reference_state.route_planned_at_s = float(route.planned_at_s)
        self.reference_events.append({
            "event": "pending_tail_attached",
            "time_s": float(self.simulation_time_s),
            "shared_anchor_m": [float(value) for value in shared_anchor],
            "route_planned_at_s": float(route.planned_at_s),
            "transition": dict(self.reference_state.transition_metadata or {}),
        })

    def _owner_speed_cap_mps(self, route: object) -> float | None:
        if route.terminal_mode:
            return None
        owner = self._friendly_planning_states().get(PAIR_FRIENDLY_ID)
        if owner is None:
            raise RuntimeError("连续参考缺少友方 planning state")
        fraction = self._route_speed_fraction(owner)
        limits = self.config.uav_motion_limits[("friendly", "air")]
        return float(limits.u_max_mps) * float(np.clip(fraction, 0.0, 1.0))

    def _safe_once(self, truth: state_dynamics.TruthState, command: state_dynamics.GuidanceCommand) -> state_dynamics.GuidanceCommand:
        self._safety_calls_this_step += 1
        self.safety_call_count += 1
        return planning.apply_environment_safety(truth, command, self.config)

    def _guidance_dynamics(self) -> dict[str, state_dynamics.GuidanceCommand]:
        self._safety_calls_this_step = 0
        self._pending_reference = None
        friend = self.world_state.states.get(PAIR_FRIENDLY_ID)
        enemy = self.world_state.states.get(PAIR_ENEMY_ID)
        if friend is None or enemy is None:
            raise RuntimeError("一对一连续参考入口缺少选定单位")
        route = self.routes.get(PAIR_FRIENDLY_ID)
        state = self.reference_state
        if route is None or state is None:
            raise RuntimeError(self._unsupported_reference_reason or "continuous_reference_missing")
        actual_position = state_dynamics.world_position(friend)
        if route.terminal_mode:
            state.progress_m = float(state.path.total_length_m)
            sample = sample_reference_state(state)
            route_speed_fraction = 0.0
        else:
            route_speed_cap = self._owner_speed_cap_mps(route)
            sample = advance_continuous_reference(
                state,
                actual_position_m=actual_position,
                next_waypoint_index=int(route.waypoint_index),
                dt_s=float(self.config.dt_s),
                speed_cap_mps=route_speed_cap,
            )
            limits = self.config.uav_motion_limits[("friendly", "air")]
            route_speed_fraction = float(route_speed_cap / max(float(limits.u_max_mps), _EPS))

        limits = self.config.uav_motion_limits[("friendly", "air")]
        profile = self.profile
        if profile is None or self.controller is None:
            raise RuntimeError("连续参考控制器尚未初始化")
        velocity_reference = sample.reference_direction_w * sample.feedforward_speed_mps
        position_error = sample.reference_position_m - actual_position
        velocity_intent = velocity_reference + float(profile.gains.position_kp) * position_error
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
        # The position target is deliberately the same actual state used above.
        # CascadeController therefore keeps its default P implementation but adds
        # exactly zero position correction after the single safety call.
        controller_target = ReferenceTarget(
            np.asarray(actual_position, dtype=float).copy(),
            controller_direction,
            controller_speed,
        )
        reference_meta = {
            "continuous_reference_used": True,
            "active_waypoint_m": (
                [float(value) for value in route.waypoints_m[route.waypoint_index]]
                if not route.terminal_mode and len(route.waypoints_m) > 0
                else None
            ),
            "active_waypoint_index": None if route.terminal_mode else int(route.waypoint_index),
            "route_planned_at_s": float(route.planned_at_s),
            "reference_position_m": [float(value) for value in sample.reference_position_m],
            "reference_direction_w": [float(value) for value in sample.reference_direction_w],
            "reference_speed_mps": float(sample.feedforward_speed_mps),
            "feedforward_speed_mps": float(sample.feedforward_speed_mps),
            "delta_progress_m": float(sample.delta_progress_m),
            "progress_m": float(sample.progress_m),
            "lag_scale": float(sample.lag_scale),
            "nominal_speed_mps": float(sample.nominal_speed_mps),
            "raw_waypoint_limit_m": float(sample.raw_waypoint_limit_m),
            "route_speed_fraction_cap": float(route_speed_fraction),
            "transition_active": bool(sample.transition_active),
            "attach_continuity_checked": bool(sample.attach_continuity_checked),
            "reference_position_jump_m": float(sample.reference_position_jump_m),
            "reference_direction_jump_rad": float(sample.direction_jump_rad),
            "reference_speed_jump_mps": float(sample.speed_jump_mps),
            "transition_metadata": dict(state.transition_metadata or {}),
            "position_error_for_p_m": [float(value) for value in position_error],
            "velocity_reference_world_mps": [float(value) for value in velocity_reference],
            "velocity_intent_before_safety_mps": [float(value) for value in velocity_intent],
            "intent_speed_fraction": intent_fraction,
            "safe_direction_w": [float(value) for value in controller_direction],
            "safe_speed_fraction": safe_fraction,
            "safety_applied_once": True,
        }
        self._pending_reference = {
            "target": controller_target,
            "reference_meta": reference_meta,
            "safe_command": safe_result,
            "controller_position_target_m": [float(value) for value in actual_position],
            "position_error_after_safety_m": float(np.linalg.norm(controller_target.position_w_m - actual_position)),
        }

        friendly_strikers = [friend]
        enemy_intent = planning.enemy_escape_intent(
            enemy,
            friendly_strikers,
            self.config,
            self.config.enemy_escape_near_m,
            self.config.enemy_escape_far_m,
        )
        enemy_safe = self._safe_once(enemy, enemy_intent)
        self._current_guidances = {
            PAIR_FRIENDLY_ID: safe_result,
            PAIR_ENEMY_ID: enemy_safe,
        }
        if self._safety_calls_this_step != 2:
            raise RuntimeError(f"连续参考安全调用次数异常: {self._safety_calls_this_step}")
        return self._current_guidances

    def _truth_propagation(self) -> tuple[state_dynamics.WorldState, state_dynamics.WorldState]:
        if self.controller is None or self._pending_reference is None:
            raise RuntimeError("连续参考控制输入尚未生成")
        previous = self.world_state
        updated: dict[str, state_dynamics.TruthState] = {}
        limits = self.config.uav_motion_limits[("friendly", "air")]
        pending = self._pending_reference
        truth = previous.states[PAIR_FRIENDLY_ID]
        started = time.perf_counter()
        if self.controller.cross_medium:
            next_friend, requested, applied = self.controller.step(
                truth, pending["target"], self.config.dt_s,
                guidance=self._current_guidances[PAIR_FRIENDLY_ID],
            )
        else:
            requested = self.controller.request(truth, pending["target"], self.config.dt_s)
            next_friend, applied = state_dynamics.propagate_uav_body_control(
                truth, requested, limits, self.config.dt_s,
            )
            self.controller.observe_applied(applied, self.config.dt_s)
        elapsed = time.perf_counter() - started
        before_body = truth.uav_state
        after_body = next_friend.uav_state
        assert before_body is not None and after_body is not None
        record = {
            "time_s": float(self.simulation_time_s),
            "unit_id": PAIR_FRIENDLY_ID,
            "target_id": PAIR_ENEMY_ID,
            "dt_s": float(self.config.dt_s),
            "medium": state_dynamics.medium_of(truth),
            "propagation_api": "cascade_controller_step_cross_medium" if self.controller.cross_medium else "propagate_uav_body_control",
            "state_contract_errors_after": list(state_dynamics.state_contract_errors(next_friend, self.config)),
            "quaternion_after": after_body.quaternion_wb.tolist(),
            "acceleration_after_mps2": after_body.acceleration_b_mps2.tolist(),
            "angular_acceleration_after_radps2": after_body.angular_acceleration_b_radps2.tolist(),
            "reference": pending["reference_meta"],
            "reference_position_m": pending["reference_meta"]["reference_position_m"],
            "reference_direction_w": pending["reference_meta"]["reference_direction_w"],
            "reference_speed_mps": pending["reference_meta"]["reference_speed_mps"],
            "position_before_m": [float(value) for value in state_dynamics.world_position(truth)],
            "position_after_m": [float(value) for value in state_dynamics.world_position(next_friend)],
            "world_velocity_before_mps": [float(value) for value in state_dynamics.world_velocity(truth)],
            "world_velocity_after_mps": [float(value) for value in state_dynamics.world_velocity(next_friend)],
            "body_velocity_before_mps": [float(value) for value in before_body.velocity_b_mps],
            "body_velocity_after_mps": [float(value) for value in after_body.velocity_b_mps],
            "body_rates_before_radps": [float(value) for value in before_body.omega_b_radps],
            "body_rates_after_radps": [float(value) for value in after_body.omega_b_radps],
            "requested_control": _control_payload(requested),
            "applied_control": _control_payload(applied),
            "constraint_usage_before": _constraint_usage(truth, applied, self.config),
            "constraint_usage_after": _constraint_usage(next_friend, applied, self.config),
            "controller_velocity_error_uw": [float(value) for value in self.controller.last_velocity_error_uw],
            "controller_integral_uw": [float(value) for value in self.controller.integral_uw],
            "controller_elapsed_s": float(elapsed),
            "controller_position_target_m": pending["controller_position_target_m"],
            "position_error_after_safety_m": pending["position_error_after_safety_m"],
            "safety_calls_this_step": int(self._safety_calls_this_step),
            "request_observe_contract": self.controller._pending is None,
            "applied_finite": all(math.isfinite(value) for value in _control_payload(applied).values()),
        }
        self.direct_control_records.append(record)
        updated[PAIR_FRIENDLY_ID] = next_friend
        enemy = previous.states[PAIR_ENEMY_ID]
        updated[PAIR_ENEMY_ID] = state_dynamics.propagate_truth_state(
            enemy,
            self._current_guidances[PAIR_ENEMY_ID],
            self.config,
            self.config.dt_s,
        )
        self.world_state = state_dynamics.WorldState(updated)
        self.simulation_time_s = round(self.simulation_time_s + self.config.dt_s, 10)
        self._pending_reference = None
        return previous, self.world_state


def _write_controls_csv(path: Path, records: list[Mapping[str, Any]]) -> None:
    fields = (
        "time_s", "unit_id", "target_id", "dt_s", "reference_speed_mps",
        "safe_speed_fraction", "active_waypoint_index", "progress_m",
        "delta_progress_m", "lag_scale", "controller_elapsed_s", "a_u_mps2",
        "a_w_mps2", "alpha_q_radps2", "alpha_r_radps2", "u_mps", "w_mps",
        "speed_ellipse_after", "linear_acceleration_ratio", "angular_acceleration_ratio",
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
                "progress_m": reference["progress_m"],
                "delta_progress_m": reference["delta_progress_m"],
                "lag_scale": reference["lag_scale"],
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


def _continuous_reference_overlay_records(
    records: list[Mapping[str, Any]],
    dt_s: float,
) -> list[dict[str, Any]]:
    """压缩连续参考记录，供隔离回放的三张 Canvas 同步读取。"""

    result: list[dict[str, Any]] = []
    for record in records:
        reference = record["reference"]
        result.append({
            "frame_index": int(round(float(record["time_s"]) / float(dt_s))),
            "time_s": float(record["time_s"]),
            "unit_id": str(record["unit_id"]),
            "reference_position_m": list(reference["reference_position_m"]),
            "reference_direction_w": list(reference["reference_direction_w"]),
            "feedforward_speed_mps": float(reference["feedforward_speed_mps"]),
            "progress_m": float(reference["progress_m"]),
            "delta_progress_m": float(reference["delta_progress_m"]),
            "active_waypoint_index": reference["active_waypoint_index"],
            "transition_active": bool(reference["transition_active"]),
            "position_before_m": list(record["position_before_m"]),
            "position_error_for_p_m": list(reference["position_error_for_p_m"]),
        })
    return result


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"连续参考回放注入点异常: {label} count={count}")
    return text.replace(old, new, 1)


def _augment_continuous_replay_html(
    html_path: Path,
    records: list[Mapping[str, Any]],
    dt_s: float,
) -> None:
    """只增强本次隔离产物，不修改正式多对多回放模板。"""

    html = html_path.read_text(encoding="utf-8")
    if 'id="continuous-reference-data"' in html:
        raise RuntimeError("连续参考回放已经注入，拒绝重复改写")
    overlay_payload = {
        "schema_version": 1,
        "dt_s": float(dt_s),
        "records": _continuous_reference_overlay_records(records, dt_s),
    }
    payload = json.dumps(_jsonable(overlay_payload), ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    data_script = f'  <script id="continuous-reference-data" type="application/json">{payload}</script>\n'
    html = _replace_once(
        html,
        '  <script>\n  (() => {\n    "use strict";',
        data_script + '  <script>\n  (() => {\n    "use strict";',
        "data_script",
    )
    html = _replace_once(
        html,
        'A* 原始路线／真实轨迹</div>',
        'A* 原始路线／真实轨迹</div><div class="legend-row"><i class="swatch" style="background:#22d3ee"></i>连续参考点；青色虚线为当前位置误差</div>',
        "legend",
    )
    html = _replace_once(
        html,
        '    const data = JSON.parse(document.getElementById("task7-replay-data").textContent);\n',
        '    const data = JSON.parse(document.getElementById("task7-replay-data").textContent);\n    const continuousReferenceData = JSON.parse(document.getElementById("continuous-reference-data").textContent);\n    const continuousReferenceByFrame = new Map((continuousReferenceData.records || []).map(record => [Number(record.frame_index), record]));\n',
        "data_binding",
    )
    helper_js = '''    function continuousReferenceForFrame() {
      let record = continuousReferenceByFrame.get(frameIndex) || null;
      if (!record && frameIndex >= data.frames.length - 1) {
        const records = continuousReferenceData.records || [];
        record = records.length ? records[records.length - 1] : null;
      }
      return record;
    }
    function drawContinuousReference(ctx, canvas, mode) {
      const record = continuousReferenceForFrame();
      if (!record || !Array.isArray(record.reference_position_m)) return;
      const project = projector(canvas, mode);
      const referencePoint = project(record.reference_position_m);
      if (!Number.isFinite(referencePoint.x) || !Number.isFinite(referencePoint.y)) return;
      const unit = unitById(record.unit_id);
      ctx.save();
      if (unit && Array.isArray(unit.position_m)) {
        const actualPoint = project(unit.position_m);
        line(ctx, [actualPoint, referencePoint], "#22d3ee", 1.5, [4, 3]);
      }
      ctx.fillStyle = "#22d3ee";
      ctx.strokeStyle = "#d9fbff";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(referencePoint.x, referencePoint.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      if (document.getElementById("toggle-labels").getAttribute("aria-pressed") === "true") {
        ctx.fillStyle = "#d9fbff";
        ctx.font = "10px Segoe UI,Microsoft YaHei,sans-serif";
        ctx.fillText("连续参考点", referencePoint.x + 8, referencePoint.y + 12);
      }
      ctx.restore();
    }
'''
    html = _replace_once(html, '    function history(unitId)', helper_js + '    function history(unitId)', "helpers")
    html = _replace_once(
        html,
        'drawTrailsAndRoutes(ctx,scene3d,"3d");drawEstimates',
        'drawTrailsAndRoutes(ctx,scene3d,"3d");drawContinuousReference(ctx,scene3d,"3d");drawEstimates',
        "draw3d",
    )
    html = _replace_once(
        html,
        'drawTrailsAndRoutes(ctx,canvasXY,"xy");drawEstimates',
        'drawTrailsAndRoutes(ctx,canvasXY,"xy");drawContinuousReference(ctx,canvasXY,"xy");drawEstimates',
        "drawXY",
    )
    html = _replace_once(
        html,
        'drawTrailsAndRoutes(ctx,canvasXZ,"xz");drawEstimates',
        'drawTrailsAndRoutes(ctx,canvasXZ,"xz");drawContinuousReference(ctx,canvasXZ,"xz");drawEstimates',
        "drawXZ",
    )
    html = _replace_once(
        html,
        'trajectory_units:unitList().map(unit=>unit.unit_id),current_waypoints:Object.fromEntries',
        'trajectory_units:unitList().map(unit=>unit.unit_id),continuous_reference:continuousReferenceForFrame(),current_waypoints:Object.fromEntries',
        "route_audit",
    )
    html_path.write_text(html, encoding="utf-8")


def _pair_metrics(engine: ContinuousCascadePairEngine, completed: Any) -> dict[str, Any]:
    distances: list[float] = []
    speeds: list[float] = []
    for step in engine.trace_steps:
        friend = step.states.get(PAIR_FRIENDLY_ID)
        enemy = step.states.get(PAIR_ENEMY_ID)
        if friend is None or enemy is None:
            continue
        distances.append(float(np.linalg.norm(state_dynamics.world_position(friend) - state_dynamics.world_position(enemy))))
        speeds.append(float(np.linalg.norm(state_dynamics.world_velocity(friend))))
    limits = engine.config.uav_motion_limits[("friendly", "air")]
    return {
        "termination": completed.result.termination,
        "end_time_s": float(completed.result.end_time_s),
        "trace_frame_count": len(engine.trace_steps),
        "route_count": len([route for route in engine.route_records if route.owner_id == PAIR_FRIENDLY_ID]),
        "waypoint_arrival_count": len(engine.pair_waypoint_arrivals),
        "all_waypoint_arrivals_within_radius": all(item["within_waypoint_radius"] for item in engine.pair_waypoint_arrivals),
        "friendly_speed_max_mps": max(speeds, default=0.0),
        "friendly_speed_final_mps": speeds[-1] if speeds else None,
        "initial_pair_distance_m": distances[0] if distances else None,
        "minimum_pair_distance_m": min(distances, default=None),
        "final_pair_distance_m": distances[-1] if distances else None,
        "controller_step_count": len(engine.direct_control_records),
        "safety_call_count": engine.safety_call_count,
        "controller_elapsed_mean_ms": float(np.mean([r["controller_elapsed_s"] for r in engine.direct_control_records]) * 1000.0)
        if engine.direct_control_records else None,
        "controller_elapsed_p95_ms": float(np.percentile([r["controller_elapsed_s"] for r in engine.direct_control_records], 95) * 1000.0)
        if engine.direct_control_records else None,
        "controller_elapsed_max_ms": max((float(r["controller_elapsed_s"]) * 1000.0 for r in engine.direct_control_records), default=None),
        "friendly_air_limit_u_max_mps": float(limits.u_max_mps),
        "friendly_air_limit_w_abs_max_mps": float(limits.w_abs_max_mps),
        "friendly_air_limit_linear_acceleration_max_mps2": float(limits.linear_acceleration_max_mps2),
        "friendly_air_limit_q_max_degps": float(math.degrees(limits.q_abs_max_radps)),
        "friendly_air_limit_r_max_degps": float(math.degrees(limits.r_abs_max_radps)),
        "reference_events": list(engine.reference_events),
        "fatal_diagnostic": getattr(engine, "_fatal_error", None),
        "result_diagnostics": list(completed.result.diagnostics),
    }


def _transition_sample_payload(
    records: list[Mapping[str, Any]],
    index: int,
) -> dict[str, Any]:
    record = records[index]
    reference = record["reference"]
    position = np.asarray(reference["reference_position_m"], dtype=float)
    direction = np.asarray(reference["reference_direction_w"], dtype=float)
    feedforward = float(reference["feedforward_speed_mps"])
    dt_s = float(record["dt_s"])
    previous = records[index - 1] if index > 0 else None
    if previous is None:
        position_jump = None
        direction_jump = None
        speed_jump = None
    else:
        previous_reference = previous["reference"]
        position_jump = float(
            np.linalg.norm(
                position - np.asarray(previous_reference["reference_position_m"], dtype=float)
            )
        )
        direction_jump = _angle_between(
            direction,
            np.asarray(previous_reference["reference_direction_w"], dtype=float),
        )
        speed_jump = abs(feedforward - float(previous_reference["feedforward_speed_mps"]))
    return {
        "time_s": float(record["time_s"]),
        "transition_active": bool(reference["transition_active"]),
        "reference_position_m": [float(value) for value in position],
        "reference_direction_w": [float(value) for value in direction],
        "feedforward_speed_mps": feedforward,
        "delta_progress_m": float(reference["delta_progress_m"]),
        "ds_dt_mps": float(reference["delta_progress_m"]) / dt_s,
        "ds_dt_consistency_error_mps": abs(
            feedforward - float(reference["delta_progress_m"]) / dt_s
        ),
        "sampled_position_jump_m": position_jump,
        "sampled_direction_jump_rad": direction_jump,
        "sampled_speed_jump_mps": speed_jump,
    }


def _build_transition_audit(
    records: list[Mapping[str, Any]],
    reference_events: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for event in reference_events:
        if event.get("event") != "pending_tail_attached":
            continue
        event_time = float(event["time_s"])
        start_index = next(
            (
                index
                for index, record in enumerate(records)
                if abs(float(record["time_s"]) - event_time) <= 1e-9
            ),
            None,
        )
        if start_index is None:
            audits.append({
                "time_s": event_time,
                "status": "missing_start_sample",
                "transition": dict(event.get("transition", {})),
            })
            continue
        end_index = start_index
        while (
            end_index + 1 < len(records)
            and bool(records[end_index + 1]["reference"]["transition_active"])
        ):
            end_index += 1
        midpoint_index = start_index + (end_index - start_index) // 2
        selected = [
            ("start", start_index),
            ("mid", midpoint_index),
            ("end", end_index),
        ]
        samples: list[dict[str, Any]] = []
        seen_indices: set[int] = set()
        for phase, index in selected:
            if index in seen_indices:
                continue
            seen_indices.add(index)
            sample = _transition_sample_payload(records, index)
            sample["phase"] = phase
            samples.append(sample)
        all_samples = [
            _transition_sample_payload(records, index)
            for index in range(start_index, end_index + 1)
        ]
        position_jumps = [
            float(item["sampled_position_jump_m"])
            for item in all_samples
            if item["sampled_position_jump_m"] is not None
        ]
        direction_jumps = [
            float(item["sampled_direction_jump_rad"])
            for item in all_samples
            if item["sampled_direction_jump_rad"] is not None
        ]
        speed_jumps = [
            float(item["sampled_speed_jump_mps"])
            for item in all_samples
            if item["sampled_speed_jump_mps"] is not None
        ]
        ds_dt_errors = [float(item["ds_dt_consistency_error_mps"]) for item in all_samples]
        transition = dict(event.get("transition", {}))
        audits.append({
            "time_s": event_time,
            "status": "audited",
            "raw_connection_candidate": {
                "position_jump_m": transition.get("raw_position_jump_m"),
                "direction_jump_rad": transition.get("raw_direction_jump_rad"),
                "speed_jump_mps": transition.get("raw_speed_jump_mps"),
                "duration_s": transition.get("duration_s"),
            },
            "sample_window": {
                "start_index": start_index,
                "end_index": end_index,
                "sample_count": end_index - start_index + 1,
                "sampled_duration_s": float(records[end_index]["time_s"]) - event_time,
            },
            "samples": samples,
            "observed_discrete_step_max": {
                "position_jump_m": max(position_jumps, default=0.0),
                "direction_jump_rad": max(direction_jumps, default=0.0),
                "speed_jump_mps": max(speed_jumps, default=0.0),
                "ds_dt_consistency_error_mps": max(ds_dt_errors, default=0.0),
            },
        })
    return audits


def _write_versioned_transition_report(output_dir: Path) -> dict[str, Any]:
    """从已完成运行的原始控制记录生成 v2 更正报告，不覆盖 v1。"""

    controls_path = output_dir / "continuous_cascade_controls.json"
    base_report_path = output_dir / "continuous_cascade_pair_report.json"
    records = json.loads(controls_path.read_text(encoding="utf-8"))
    base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
    metrics = dict(base_report["metrics"])
    elapsed_ms = [float(record["controller_elapsed_s"]) * 1000.0 for record in records]
    if elapsed_ms:
        metrics["controller_elapsed_mean_ms"] = float(np.mean(elapsed_ms))
        metrics["controller_elapsed_p95_ms"] = float(np.percentile(elapsed_ms, 95))
        metrics["controller_elapsed_max_ms"] = max(elapsed_ms)
    transition_audit = _build_transition_audit(records, list(base_report.get("reference_events", [])))
    report = {
        "report_version": 2,
        "derived_from": {
            "base_report": str(base_report_path.resolve()),
            "controls_json": str(controls_path.resolve()),
            "controls_sha256": _hash_file(controls_path),
            "no_simulation_rerun": True,
        },
        "corrections": [
            "controller_elapsed_max_ms 统一按秒值乘1000，修正旧报告将秒与毫秒混列的问题。",
            "raw_connection_candidate 是旧参考样本与新路径起点的候选端点差；sample_window.samples 是实际送入控制链的离散连续参考记录。",
            "每个样本同时列出 feedforward_speed_mps、delta_progress_m/dt 和一致性误差。",
        ],
        "metrics_corrected": metrics,
        "transition_audit": transition_audit,
        "evidence_boundary": "v2 只更正既有固定 seed 一对一 80 s 运行的报告与回放显示，不代表正式多对多集成或实机验证。",
    }
    report_json = output_dir / "continuous_cascade_pair_report_v2.json"
    report_md = output_dir / "continuous_cascade_pair_report_v2.md"
    report_json.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 真实一对一连续参考接入报告 v2（更正）",
        "",
        "本文件由已完成的 80 s 原始控制记录派生，不重跑仿真；v1 报告和原清单保留。",
        "",
        "## 计时单位更正",
        "",
        f"- 控制器耗时均值：`{metrics.get('controller_elapsed_mean_ms')}` ms。",
        f"- 控制器耗时 P95：`{metrics.get('controller_elapsed_p95_ms')}` ms。",
        f"- 控制器耗时最大值：`{metrics.get('controller_elapsed_max_ms')}` ms。",
        "- 三者均由 `controller_elapsed_s × 1000` 得到。",
        "",
        "## 过渡接续核查",
        "",
        "`raw_connection_candidate` 只表示候选端点差；实际采样值在 `samples` 中按起点／中点／末点列出。",
    ]
    for audit in transition_audit:
        if audit.get("status") != "audited":
            lines.append(f"- t={audit.get('time_s')} s：缺少起点采样。")
            continue
        raw = audit["raw_connection_candidate"]
        observed = audit["observed_discrete_step_max"]
        window = audit["sample_window"]
        lines.append(
            f"- t={audit['time_s']} s：候选端点位置差 `{raw['position_jump_m']}` m、"
            f"速度差 `{raw['speed_jump_mps']}` m/s、过渡时长 `{raw['duration_s']}` s；"
            f"实际采样 {window['sample_count']} 点，离散位置步进最大 `{observed['position_jump_m']}` m，"
            f"方向步进最大 `{observed['direction_jump_rad']}` rad，速度步进最大 `{observed['speed_jump_mps']}` m/s，"
            f"ds/dt 一致性误差最大 `{observed['ds_dt_consistency_error_mps']}` m/s。"
        )
    lines.extend([
        "",
        "详细起／中／末位置、切向、前馈速度、`delta_progress_m` 和 `delta_progress_m/dt` 见同目录 `continuous_cascade_pair_report_v2.json`。",
        "",
        report["evidence_boundary"],
    ])
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "status": "complete",
        "report_version": 2,
        "files": [report_json.name, report_md.name],
        "sha256": {
            report_json.name: _hash_file(report_json),
            report_md.name: _hash_file(report_md),
        },
    }
    manifest_path = output_dir / "continuous_cascade_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _write_supplemental_artifacts(engine: ContinuousCascadePairEngine, completed: Any) -> dict[str, Any]:
    output_dir = Path(completed.output_dir)
    controls_json = output_dir / "continuous_cascade_controls.json"
    controls_csv = output_dir / "continuous_cascade_controls.csv"
    report_json = output_dir / "continuous_cascade_pair_report.json"
    report_md = output_dir / "continuous_cascade_pair_report.md"
    _augment_continuous_replay_html(
        output_dir / "chapter4_replay.html",
        engine.direct_control_records,
        float(engine.config.dt_s),
    )
    controls_json.write_text(json.dumps(_jsonable(engine.direct_control_records), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_controls_csv(controls_csv, engine.direct_control_records)
    source = build_fixed_scenario(SEED)
    config = engine.config
    motion_equal = config.uav_motion_limits == source.uav_motion_limits and config.usv_motion_limits == source.usv_motion_limits and config.dt_s == source.dt_s
    metrics = _pair_metrics(engine, completed)
    report = {
        "scope": {
            "experiment": "真实一对一 FUAV-G2-ST1 → EUAV-T1 完整连续参考串级控制器接入",
            "friendly_id": PAIR_FRIENDLY_ID,
            "enemy_id": PAIR_ENEMY_ID,
            "seed": SEED,
            "duration_s": float(config.duration_s),
            "dt_s": float(config.dt_s),
            "production_multito_multi_mainline_modified": False,
            "reference_source": "waypoint_tracking_validation.build_reference/ReferencePath.sample",
            "controller_source": "waypoint_tracking_validation.CascadeController",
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
            "bounded_pair_boundary_override": {"xy_range_m": 200.0, "z_range_m": 33.333333333333336},
            "source_limits": _limit_payload(source),
            "effective_limits": _limit_payload(config),
            "fast_profile_used": False,
        },
        "speed_policy": {
            "name": "ReferencePath ds_dt capped by existing route_speed_fraction",
            "cruise_reference_mps": float(config.uav_motion_limits[("friendly", "air")].u_max_mps),
            "meaning": "连续参考的 ds/dt 由 ReferencePath 速度安排和原 A* route_speed_fraction 上限共同决定；不使用5 m/s巡航。",
        },
        "metrics": metrics,
        "reference_events": list(engine.reference_events),
        "artifacts": {
            "engine_output_dir": str(output_dir.resolve()),
            "replay_html": str((output_dir / "chapter4_replay.html").resolve()),
            "controls_json": str(controls_json.resolve()),
            "controls_csv": str(controls_csv.resolve()),
        },
        "evidence_boundary": "本轮是复用原运动参数的一对一隔离验证，不等于正式多对多集成或实机验证。",
    }
    report_json.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(
        "\n".join([
            "# 真实一对一完整连续参考接入报告", "",
            f"对象：`{PAIR_FRIENDLY_ID} → {PAIR_ENEMY_ID}`；seed `{SEED}`；时长 `{config.duration_s:.1f} s`；dt `{config.dt_s:.1f} s`。", "",
            "## 结论", "",
            f"- 终止状态：`{metrics['termination']}`；连续参考控制步数：`{metrics['controller_step_count']}`。",
            f"- 安全层真实调用次数：`{metrics['safety_call_count']}`；航点到账记录：`{metrics['waypoint_arrival_count']}`。",
            f"- 我方最大世界系速度：`{metrics['friendly_speed_max_mps']}` m/s；初始／最终敌我距离：`{metrics['initial_pair_distance_m']}` / `{metrics['final_pair_distance_m']}` m。", "",
            "## 参数边界", "",
            f"- 原运动参数逐字段一致：`{motion_equal}`；dt `{config.dt_s}` s。",
            "- 未使用5 m/s巡航、fast_profile、增益修改或多对多主循环改动。",
            "- 既有一对一边界安全范围仍为 XY 200 m、Z 33.333333333333336 m，单独列为夹具边界。", "",
            "## 产物", "",
            f"- 回放：`{(output_dir / 'chapter4_replay.html').resolve()}`",
            f"- 连续参考控制记录：`{controls_json.resolve()}`、`{controls_csv.resolve()}`",
            f"- 报告：`{report_json.resolve()}`", "",
            "证据边界：只支持固定 seed 的真实一对一链路；不冒充正式多对多集成结果。",
        ]) + "\n",
        encoding="utf-8",
    )
    supplemental = (controls_json, controls_csv, report_json, report_md)
    manifest = {"status": "complete", "files": [path.name for path in supplemental], "sha256": {path.name: _hash_file(path) for path in supplemental}}
    (output_dir / "continuous_cascade_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    output_root = EXPERIMENT_ROOT / "continuous_cascade_runs" / "real_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    config = build_pair_config()
    with bounded_pair_safety_scope():
        engine = ContinuousCascadePairEngine(config, output_root)
        completed = engine.run()
    report = _write_supplemental_artifacts(engine, completed)
    print(json.dumps({
        "termination": report["metrics"]["termination"],
        "end_time_s": report["metrics"]["end_time_s"],
        "motion_limits_equal_source": report["parameter_audit"]["motion_limits_equal_source"],
        "fast_profile_used": report["parameter_audit"]["fast_profile_used"],
        "output_dir": report["artifacts"]["engine_output_dir"],
        "replay_html": report["artifacts"]["replay_html"],
        "report_json": report["artifacts"]["controls_json"].replace("continuous_cascade_controls.json", "continuous_cascade_pair_report.json"),
        "controller_step_count": report["metrics"]["controller_step_count"],
        "safety_call_count": report["metrics"]["safety_call_count"],
        "fatal_diagnostic": report["metrics"]["fatal_diagnostic"],
    }, ensure_ascii=False))
    return 0


__all__ = [
    "ContinuousCascadePairEngine",
    "ContinuousReferenceState",
    "ReferenceSample",
    "attach_reference_tail",
    "advance_continuous_reference",
    "build_pair_config",
    "build_reference_state",
    "main",
    "sample_reference_state",
]


if __name__ == "__main__":
    raise SystemExit(main())
