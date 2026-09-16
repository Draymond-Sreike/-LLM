"""Task 1：单组连续追击双目标的独立真实仿真入口。

本文件只创建一个新的双目标夹具。已有的一对一 runner、第四章正式多组
入口和旧产物均不在本任务中修改。动力学、估计、协调、A*、Q 前视控制、
敌机逃逸和事件链继续复用当前已验收的实现。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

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
import group_two_target_replay_overlay
from run_cascade_pair import _constraint_usage, _control_payload
from run_direct_waypoint_pair import _PredictiveEnemyEscapeConfig
from run_los_lookahead_control_group import (
    LOOKAHEAD_M,
    EnemyCornerEscapeController,
    LookaheadGeometry,
    SingleGroupLosLookaheadEngine,
    group_runtime_scopes as inherited_group_runtime_scopes,
    project_and_lookahead,
)
from run_los_lookahead_control_pair import CornerEscapeUpdate
from waypoint_tracking_validation.controller import CascadeController, ReferenceTarget
from waypoint_tracking_validation.profile import CascadeGains, TrackingProfile


GROUP_ID = "FUAV-G2"
SCOUT_ID = "FUAV-G2-SC"
STRIKER_IDS = ("FUAV-G2-ST1", "FUAV-G2-ST2", "FUAV-G2-ST3")
FRIENDLY_IDS = (SCOUT_ID, *STRIKER_IDS)
TARGET_IDS = ("EUAV-T1", "EUAV-T2")
ENEMY_ID = TARGET_IDS[0]
INITIAL_TARGET_POSITIONS = {
    "EUAV-T1": (2200.0, 2000.0, 160.0),
    "EUAV-T2": (2700.0, 2600.0, 220.0),
}
RUNTIME_IDS = frozenset((*FRIENDLY_IDS, *TARGET_IDS))
OUTPUT_PARENT = EXPERIMENT_ROOT / "single_group_vs_two_targets_runs"
COLLISION_DISTANCE_M = 5.0
PRIMARY_LIMIT_PER_TARGET = 1
UNASSIGNED_LOCAL_THREAT_DISTANCE_M = 1000.0
UNASSIGNED_LOCAL_THREAT_BLEND_START_DISTANCE_M = 1100.0
UNASSIGNED_PATROL_BOUNDARY_INSET_M = 500.0
UNASSIGNED_PATROL_SPEED_FRACTION = 0.60
SINGLE_BOUNDARY_RECOVERY_BREAKOUT_START_FACTOR = 1.75
SINGLE_BOUNDARY_RECOVERY_RELEASE_FACTOR = 2.50
SINGLE_BOUNDARY_RECOVERY_INWARD_WEIGHT = 0.50
ESCAPE_MANEUVER_HOLD_S = 1.0
ESCAPE_MANEUVER_SWITCH_ADVANTAGE = 0.10
_EPS = 1e-12


@contextmanager
def group_runtime_scopes():
    """保留冻结版作用域，但恢复双目标运行所需的预测式圆柱安全。"""

    cylinder_escape = planning._kinematic_cylinder_escape
    with inherited_group_runtime_scopes():
        inherited_passthrough = planning._kinematic_cylinder_escape
        planning._kinematic_cylinder_escape = cylinder_escape
        try:
            yield
        finally:
            planning._kinematic_cylinder_escape = inherited_passthrough


def build_group_config(*, duration_s: float = 300.0) -> ScenarioConfig:
    """复用一对一真实链路的地图和能力包，同时保留 T1、T2 两个目标。"""

    from run_los_lookahead_control_group import build_group_config as build_one_target_config

    config = build_one_target_config(duration_s=float(duration_s))
    actual_positions = {
        unit.unit_id: tuple(float(value) for value in unit.initial_position_m)
        for unit in config.enemy_targets
        if unit.unit_id in TARGET_IDS
    }
    if actual_positions != INITIAL_TARGET_POSITIONS:
        raise AssertionError(
            f"双目标初始位置发生漂移: expected={INITIAL_TARGET_POSITIONS!r}, actual={actual_positions!r}"
        )
    if config.collision_distance_m != COLLISION_DISTANCE_M:
        raise AssertionError("双目标有效打击半径必须保持 5 m")
    return config


def group_assignment() -> coordination.AssignmentState:
    """单组初始分配：整组负责 T1，T2 明确保持未分配。"""

    return coordination.AssignmentState(
        group_targets={GROUP_ID: "EUAV-T1"},
        striker_groups={striker_id: GROUP_ID for striker_id in STRIKER_IDS},
        handed_off_targets=frozenset(),
        primary_strikers={},
    )


def reassign_after_target_exit(
    state: coordination.AssignmentState,
    snapshot: object,
) -> coordination.AssignmentState:
    """经正式协调函数为失效目标重分配；不拆分小组成员。"""

    return coordination.reassign_invalid_groups(state, snapshot)  # type: ignore[arg-type]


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


def _active_environment_boundary_directions(
    target_state: object,
    safe_command: state_dynamics.GuidanceCommand,
    config: object,
) -> tuple[np.ndarray, ...]:
    """返回统一环境层当前已经要求保持的地图内向半空间。"""

    position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
    bounds = np.asarray(getattr(config, "map_bounds_m"), dtype=float)
    if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("config.map_bounds_m must be a finite 3x2 array")
    warning_range = float(getattr(config, "repulsion_range_m"))
    if not math.isfinite(warning_range) or warning_range < 0.0:
        raise ValueError("config.repulsion_range_m must be finite and non-negative")
    if not isinstance(safe_command, state_dynamics.GuidanceCommand):
        raise TypeError("safe_command must be GuidanceCommand")
    axes = (0, 1, 2) if getattr(target_state, "platform", None) == "uav" else (0, 1)
    required: list[np.ndarray] = []
    for axis in axes:
        low, high = bounds[axis]
        for clearance, inward_sign in (
            (float(position[axis] - low), 1.0),
            (float(high - position[axis]), -1.0),
        ):
            if clearance > warning_range + _EPS:
                continue
            inward = np.zeros(3, dtype=float)
            inward[axis] = inward_sign
            required.append(inward)
    return tuple(required)


def _active_environment_safety_sources(
    target_state: object,
    config: object,
) -> tuple[str, ...]:
    """标记当前统一环境安全层可能接管的边界或圆柱来源。"""

    position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
    warning_range = float(getattr(config, "repulsion_range_m"))
    if not math.isfinite(warning_range) or warning_range < 0.0:
        raise ValueError("config.repulsion_range_m must be finite and non-negative")
    bounds = np.asarray(getattr(config, "map_bounds_m"), dtype=float)
    if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("config.map_bounds_m must be a finite 3x2 array")

    sources: list[str] = []
    axis_names = ("x", "y", "z")
    axes = (0, 1, 2) if getattr(target_state, "platform", None) == "uav" else (0, 1)
    for axis in axes:
        low, high = bounds[axis]
        if float(position[axis] - low) <= warning_range + _EPS:
            sources.append(f"map_boundary:{axis_names[axis]}_low")
        if float(high - position[axis]) <= warning_range + _EPS:
            sources.append(f"map_boundary:{axis_names[axis]}_high")

    for obstacle in getattr(config, "obstacles"):
        if not (
            float(getattr(obstacle, "z_min_m")) - _EPS
            <= float(position[2])
            <= float(getattr(obstacle, "z_max_m")) + _EPS
        ):
            continue
        center_xy = np.asarray(getattr(obstacle, "center_xy_m"), dtype=float)
        clearance = float(np.linalg.norm(position[:2] - center_xy)) - float(
            getattr(obstacle, "radius_m")
        )
        if clearance <= warning_range + _EPS:
            sources.append(f"cylinder:{getattr(obstacle, 'obstacle_id')}")
    return tuple(sources)


@dataclass(frozen=True, slots=True)
class SingleBoundaryRecoveryUpdate:
    """单条水平边界脱离控制器的一步输出。"""

    command: state_dynamics.GuidanceCommand
    active: bool
    event: str | None
    boundary_axis: int | None
    boundary_side: int | None
    clearance_m: float | None


class SingleBoundaryRecoveryController:
    """贴近单条水平边界时沿边运动并保持温和向内分量。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._boundary_axis: int | None = None
        self._boundary_side: int | None = None
        self._breakout_started = False

    @staticmethod
    def _boundary_clearance(
        position_m: np.ndarray,
        bounds: np.ndarray,
        axis: int,
        side: int,
    ) -> float:
        low, high = bounds[axis]
        return float(position_m[axis] - low if side < 0 else high - position_m[axis])

    @classmethod
    def _near_horizontal_boundaries(
        cls,
        position_m: np.ndarray,
        bounds: np.ndarray,
        warning_range_m: float,
    ) -> list[tuple[int, int, float]]:
        nearby: list[tuple[int, int, float]] = []
        for axis in (0, 1):
            low_clearance = cls._boundary_clearance(position_m, bounds, axis, -1)
            high_clearance = cls._boundary_clearance(position_m, bounds, axis, 1)
            if low_clearance < warning_range_m:
                nearby.append((axis, -1, low_clearance))
            elif high_clearance < warning_range_m:
                nearby.append((axis, 1, high_clearance))
        return nearby

    def _result(
        self,
        command: state_dynamics.GuidanceCommand,
        *,
        active: bool,
        event: str | None,
        clearance_m: float | None,
    ) -> SingleBoundaryRecoveryUpdate:
        return SingleBoundaryRecoveryUpdate(
            command=command,
            active=active,
            event=event,
            boundary_axis=self._boundary_axis if active else None,
            boundary_side=self._boundary_side if active else None,
            clearance_m=clearance_m,
        )

    def update(
        self,
        target_state: object,
        fallback_command: state_dynamics.GuidanceCommand,
        config: object,
    ) -> SingleBoundaryRecoveryUpdate:
        position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
        bounds = np.asarray(getattr(config, "map_bounds_m"), dtype=float)
        if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
            raise ValueError("config.map_bounds_m must be a finite 3x2 array")
        warning_range = float(getattr(config, "repulsion_range_m"))
        breakout_start_range = (
            SINGLE_BOUNDARY_RECOVERY_BREAKOUT_START_FACTOR * warning_range
        )
        release_range = SINGLE_BOUNDARY_RECOVERY_RELEASE_FACTOR * warning_range
        nearby = self._near_horizontal_boundaries(
            position,
            bounds,
            warning_range,
        )

        if len(nearby) >= 2:
            event = "deferred_to_corner" if self._boundary_axis is not None else None
            self.reset()
            return self._result(
                fallback_command,
                active=False,
                event=event,
                clearance_m=min(item[2] for item in nearby),
            )

        event: str | None = None
        if self._boundary_axis is None:
            if len(nearby) != 1:
                return self._result(
                    fallback_command,
                    active=False,
                    event=None,
                    clearance_m=None,
                )
            self._boundary_axis, self._boundary_side, clearance = nearby[0]
            event = "entered"
        else:
            assert self._boundary_side is not None
            clearance = self._boundary_clearance(
                position,
                bounds,
                self._boundary_axis,
                self._boundary_side,
            )
            if clearance >= release_range:
                self.reset()
                return self._result(
                    fallback_command,
                    active=False,
                    event="exited",
                    clearance_m=clearance,
                )
            if not self._breakout_started and clearance >= breakout_start_range:
                self._breakout_started = True
                event = "breakout_started"

        assert self._boundary_axis is not None
        assert self._boundary_side is not None
        fallback_direction = np.asarray(
            fallback_command.desired_world_direction,
            dtype=float,
        )
        tangent = fallback_direction.copy()
        tangent[self._boundary_axis] = 0.0
        if float(np.linalg.norm(tangent)) <= _EPS:
            tangent = state_dynamics.world_velocity(target_state)  # type: ignore[arg-type]
            tangent = np.asarray(tangent, dtype=float)
            tangent[self._boundary_axis] = 0.0
        if float(np.linalg.norm(tangent)) <= _EPS:
            tangent = np.zeros(3, dtype=float)
            tangent[1 - self._boundary_axis] = 1.0
        tangent = _unit(tangent, (1.0, 0.0, 0.0))
        inward = np.zeros(3, dtype=float)
        inward[self._boundary_axis] = -float(self._boundary_side)
        direction = _unit(
            tangent + SINGLE_BOUNDARY_RECOVERY_INWARD_WEIGHT * inward,
            inward,
        )
        command = state_dynamics.GuidanceCommand(
            tuple(float(value) for value in direction),
            float(fallback_command.desired_speed_fraction),
            fallback_command.preserve_forward_momentum_during_reorientation,
        )
        return self._result(
            command,
            active=True,
            event=event,
            clearance_m=clearance,
        )


def _unassigned_inner_patrol_intent(
    target_state: object,
    config: object,
) -> state_dynamics.GuidanceCommand:
    """让远离打击兵的未分配目标在地图内圈作确定性水平巡航。"""

    bounds = np.asarray(getattr(config, "map_bounds_m"), dtype=float)
    if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("map_bounds_m must be a finite (3, 2) array")
    horizontal_span = bounds[:2, 1] - bounds[:2, 0]
    if np.any(horizontal_span <= 0.0):
        raise ValueError("horizontal map bounds must have positive span")

    center_xy = np.mean(bounds[:2], axis=1)
    half_min_span = 0.5 * float(np.min(horizontal_span))
    patrol_radius_m = max(
        half_min_span - UNASSIGNED_PATROL_BOUNDARY_INSET_M,
        0.5 * half_min_span,
    )
    position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
    radial_xy = np.asarray(position[:2], dtype=float) - center_xy
    radial_distance_m = float(np.linalg.norm(radial_xy))
    if radial_distance_m <= _EPS:
        radial_unit_xy = np.array([1.0, 0.0], dtype=float)
    else:
        radial_unit_xy = radial_xy / radial_distance_m

    # 逆时针切向量维持巡航；径向项把目标收敛到距边界至少 500 m 的内圈。
    tangent_xy = np.array([-radial_unit_xy[1], radial_unit_xy[0]], dtype=float)
    normalized_radial_error = (
        patrol_radius_m - radial_distance_m
    ) / max(patrol_radius_m, _EPS)
    radial_weight = float(np.clip(2.0 * normalized_radial_error, -2.0, 2.0))
    horizontal_direction = tangent_xy + radial_weight * radial_unit_xy
    direction = np.array(
        [horizontal_direction[0], horizontal_direction[1], 0.0],
        dtype=float,
    )
    direction = _unit(direction, (1.0, 0.0, 0.0))
    return state_dynamics.GuidanceCommand(
        tuple(float(value) for value in direction),
        UNASSIGNED_PATROL_SPEED_FRACTION,
    )


def _blend_guidance_commands(
    patrol_command: state_dynamics.GuidanceCommand,
    escape_command: state_dynamics.GuidanceCommand,
    escape_weight: float,
) -> state_dynamics.GuidanceCommand:
    """在巡航和局部逃逸之间连续插值，避免距离阈值处方向跳变。"""

    weight = float(np.clip(escape_weight, 0.0, 1.0))
    patrol_direction = np.asarray(
        patrol_command.desired_world_direction,
        dtype=float,
    )
    escape_direction = np.asarray(
        escape_command.desired_world_direction,
        dtype=float,
    )
    direction = _unit(
        (1.0 - weight) * patrol_direction + weight * escape_direction,
        escape_direction,
    )
    speed_fraction = (
        (1.0 - weight) * float(patrol_command.desired_speed_fraction)
        + weight * float(escape_command.desired_speed_fraction)
    )
    return state_dynamics.GuidanceCommand(
        tuple(float(value) for value in direction),
        speed_fraction,
        (
            patrol_command.preserve_forward_momentum_during_reorientation
            or escape_command.preserve_forward_momentum_during_reorientation
        ),
    )


@dataclass(frozen=True, slots=True)
class EscapeManeuverHoldUpdate:
    """逐目标短时逃逸机动保持的一步输出。"""

    command: state_dynamics.GuidanceCommand
    active: bool
    held: bool
    event: str | None
    hold_age_s: float | None
    raw_away_projection: float | None
    held_away_projection: float | None
    switch_advantage: float | None
    held_direction_w: tuple[float, float, float] | None


class EscapeManeuverHoldController:
    """抑制预测候选因微小评分差而在相邻控制拍之间反复切换。"""

    def __init__(
        self,
        *,
        minimum_hold_s: float = ESCAPE_MANEUVER_HOLD_S,
        switch_advantage: float = ESCAPE_MANEUVER_SWITCH_ADVANTAGE,
    ) -> None:
        if not math.isfinite(minimum_hold_s) or minimum_hold_s < 0.0:
            raise ValueError("minimum_hold_s must be finite and non-negative")
        if not math.isfinite(switch_advantage) or switch_advantage < 0.0:
            raise ValueError("switch_advantage must be finite and non-negative")
        self.minimum_hold_s = float(minimum_hold_s)
        self.switch_advantage = float(switch_advantage)
        self.reset()

    def reset(self) -> None:
        self._held_direction_w: np.ndarray | None = None
        self._hold_started_s: float | None = None

    def _select(self, direction: np.ndarray, time_s: float) -> None:
        self._held_direction_w = direction.copy()
        self._hold_started_s = float(time_s)

    @staticmethod
    def _command_with_direction(
        raw_command: state_dynamics.GuidanceCommand,
        direction: np.ndarray,
    ) -> state_dynamics.GuidanceCommand:
        return state_dynamics.GuidanceCommand(
            tuple(float(value) for value in direction),
            float(raw_command.desired_speed_fraction),
            raw_command.preserve_forward_momentum_during_reorientation,
        )

    def update(
        self,
        target_state: object,
        threat_state: object | None,
        raw_command: state_dynamics.GuidanceCommand,
        config: object,
        *,
        time_s: float,
        active: bool,
        required_directions: Sequence[np.ndarray] = (),
    ) -> EscapeManeuverHoldUpdate:
        del config
        now_s = float(time_s)
        if not math.isfinite(now_s):
            raise ValueError("time_s must be finite")
        if not active or threat_state is None:
            event = "released" if self._held_direction_w is not None else None
            self.reset()
            return EscapeManeuverHoldUpdate(
                command=raw_command,
                active=False,
                held=False,
                event=event,
                hold_age_s=None,
                raw_away_projection=None,
                held_away_projection=None,
                switch_advantage=None,
                held_direction_w=None,
            )

        raw_direction = _unit(
            np.asarray(raw_command.desired_world_direction, dtype=float),
            (1.0, 0.0, 0.0),
        )
        target_position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
        threat_position = state_dynamics.world_position(threat_state)  # type: ignore[arg-type]
        away_direction = _unit(target_position - threat_position, raw_direction)
        constraints = tuple(
            _unit(np.asarray(direction, dtype=float), raw_direction)
            for direction in required_directions
        )
        raw_away_projection = float(np.dot(raw_direction, away_direction))

        if self._held_direction_w is None or self._hold_started_s is None:
            self._select(raw_direction, now_s)
            return EscapeManeuverHoldUpdate(
                command=self._command_with_direction(raw_command, raw_direction),
                active=True,
                held=False,
                event="selected",
                hold_age_s=0.0,
                raw_away_projection=raw_away_projection,
                held_away_projection=raw_away_projection,
                switch_advantage=0.0,
                held_direction_w=tuple(float(value) for value in raw_direction),
            )

        held_direction = self._held_direction_w
        held_away_projection = float(np.dot(held_direction, away_direction))
        advantage = raw_away_projection - held_away_projection
        hold_age_s = max(0.0, now_s - self._hold_started_s)
        held_is_safe = bool(
            held_away_projection >= -1e-9
            and all(
                float(np.dot(held_direction, direction)) >= -1e-9
                for direction in constraints
            )
        )
        same_direction = np.allclose(
            held_direction,
            raw_direction,
            rtol=0.0,
            atol=1e-12,
        )

        event: str | None = None
        hold_previous = False
        if not held_is_safe:
            event = "unsafe_switch"
        elif same_direction:
            hold_previous = False
        elif hold_age_s < self.minimum_hold_s - _EPS:
            hold_previous = True
        elif advantage < self.switch_advantage - _EPS:
            hold_previous = True
        else:
            event = "advantage_switch"

        if hold_previous:
            output_direction = held_direction
        else:
            output_direction = raw_direction
            if event is not None:
                self._select(raw_direction, now_s)

        return EscapeManeuverHoldUpdate(
            command=self._command_with_direction(raw_command, output_direction),
            active=True,
            held=hold_previous,
            event=event,
            hold_age_s=hold_age_s,
            raw_away_projection=raw_away_projection,
            held_away_projection=held_away_projection,
            switch_advantage=advantage,
            held_direction_w=tuple(
                float(value) for value in self._held_direction_w
            ),
        )

    def reanchor_from_safe_command(
        self,
        safe_command: state_dynamics.GuidanceCommand,
        *,
        time_s: float,
    ) -> tuple[float, float, float] | None:
        """环境安全层接管后，以实际安全方向重建机动保持状态。"""

        if self._held_direction_w is None:
            return None
        direction = np.asarray(safe_command.desired_world_direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm <= _EPS:
            self.reset()
            return None
        direction = direction / norm
        self._select(direction, float(time_s))
        return tuple(float(value) for value in direction)


@dataclass(frozen=True, slots=True)
class EscapeHeadingLockUpdate:
    """近距逃逸航向锁的一步输出。"""

    command: state_dynamics.GuidanceCommand
    active: bool
    constrained: bool
    event: str | None
    entry_forward_w: tuple[float, float, float] | None
    raw_entry_projection: float | None
    final_entry_projection: float | None
    final_away_projection: float | None


class EscapeHeadingLockController:
    """锁定进入近距区时的前向半球，禁止逃逸指令逐步掉头。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._entry_forward_w: np.ndarray | None = None
        self._previous_direction_w: np.ndarray | None = None

    @staticmethod
    def _append_candidate(
        candidates: list[np.ndarray],
        candidate: np.ndarray,
        required_directions: Sequence[np.ndarray],
    ) -> None:
        norm = float(np.linalg.norm(candidate))
        if norm <= _EPS:
            return
        direction = candidate / norm
        if any(
            float(np.dot(direction, required_direction)) < -1e-9
            for required_direction in required_directions
        ):
            return
        if any(
            np.allclose(direction, existing, rtol=0.0, atol=1e-12)
            for existing in candidates
        ):
            return
        candidates.append(direction)

    @classmethod
    def _front_hemisphere_direction(
        cls,
        raw_direction: np.ndarray,
        entry_forward: np.ndarray,
        away_direction: np.ndarray,
        required_directions: Sequence[np.ndarray] = (),
        *,
        allow_infeasible_fallback: bool = True,
    ) -> np.ndarray | None:
        constraints = tuple(
            _unit(np.asarray(direction, dtype=float), entry_forward)
            for direction in (
                entry_forward,
                away_direction,
                *required_directions,
            )
        )
        candidates: list[np.ndarray] = []
        cls._append_candidate(candidates, raw_direction, constraints)
        for constraint in constraints:
            cls._append_candidate(
                candidates,
                raw_direction
                - float(np.dot(raw_direction, constraint)) * constraint,
                constraints,
            )
            cls._append_candidate(candidates, constraint, constraints)

        for first_index, first in enumerate(constraints):
            for second in constraints[first_index + 1 :]:
                intersection_axis = np.cross(first, second)
                for candidate in (intersection_axis, -intersection_axis):
                    cls._append_candidate(candidates, candidate, constraints)

        reference_axis = (
            np.array([0.0, 0.0, 1.0], dtype=float)
            if abs(float(entry_forward[2])) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=float)
        )
        lateral = _unit(np.cross(entry_forward, reference_axis), (0.0, 1.0, 0.0))
        vertical = _unit(np.cross(entry_forward, lateral), (0.0, 0.0, 1.0))
        basis_directions = (
            lateral,
            -lateral,
            vertical,
            -vertical,
            np.array([1.0, 0.0, 0.0], dtype=float),
            np.array([-1.0, 0.0, 0.0], dtype=float),
            np.array([0.0, 1.0, 0.0], dtype=float),
            np.array([0.0, -1.0, 0.0], dtype=float),
            np.array([0.0, 0.0, 1.0], dtype=float),
            np.array([0.0, 0.0, -1.0], dtype=float),
        )
        for candidate in basis_directions:
            cls._append_candidate(candidates, candidate, constraints)

        if not candidates:
            if not allow_infeasible_fallback:
                return None
            return lateral
        return max(
            candidates,
            key=lambda candidate: (
                float(np.dot(candidate, raw_direction)),
                min(float(np.dot(candidate, item)) for item in constraints),
                sum(float(np.dot(candidate, item)) for item in constraints),
            ),
        )

    @staticmethod
    def _direction_step_limit_rad(target_state: object, config: object) -> float:
        position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
        velocity = state_dynamics.world_velocity(target_state)  # type: ignore[arg-type]
        if float(position[2]) < -_EPS:
            medium = "underwater"
        elif float(position[2]) > _EPS:
            medium = "air"
        else:
            medium = "underwater" if float(velocity[2]) < 0.0 else "air"
        limits = getattr(config, "uav_motion_limits")[
            (str(getattr(target_state, "side", "enemy")), medium)
        ]
        angular_rate = max(
            float(getattr(limits, "q_abs_max_radps")),
            float(getattr(limits, "r_abs_max_radps")),
        )
        return angular_rate * float(getattr(config, "dt_s"))

    @staticmethod
    def _slew_direction(
        previous: np.ndarray,
        target: np.ndarray,
        max_step_rad: float,
    ) -> np.ndarray:
        cosine = float(np.clip(np.dot(previous, target), -1.0, 1.0))
        angle = float(np.arccos(cosine))
        if angle <= max(max_step_rad, 0.0) + _EPS:
            return target
        if angle <= _EPS:
            return previous
        fraction = max(max_step_rad, 0.0) / angle
        sine = float(np.sin(angle))
        if abs(sine) <= _EPS:
            return _unit(
                (1.0 - fraction) * previous + fraction * target,
                target,
            )
        direction = (
            np.sin((1.0 - fraction) * angle) / sine * previous
            + np.sin(fraction * angle) / sine * target
        )
        return _unit(direction, target)

    def update(
        self,
        target_state: object,
        threat_state: object | None,
        raw_command: state_dynamics.GuidanceCommand,
        config: object,
        *,
        active: bool,
        required_directions: Sequence[np.ndarray] = (),
    ) -> EscapeHeadingLockUpdate:
        if not active or threat_state is None:
            event = "released" if self._entry_forward_w is not None else None
            self.reset()
            return EscapeHeadingLockUpdate(
                command=raw_command,
                active=False,
                constrained=False,
                event=event,
                entry_forward_w=None,
                raw_entry_projection=None,
                final_entry_projection=None,
                final_away_projection=None,
            )

        raw_direction = _unit(
            np.asarray(raw_command.desired_world_direction, dtype=float),
            (1.0, 0.0, 0.0),
        )
        event: str | None = None
        if self._entry_forward_w is None:
            velocity = state_dynamics.world_velocity(target_state)  # type: ignore[arg-type]
            self._entry_forward_w = _unit(velocity, raw_direction)
            event = "entered"
        entry_forward = self._entry_forward_w
        target_position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
        threat_position = state_dynamics.world_position(threat_state)  # type: ignore[arg-type]
        away_direction = _unit(target_position - threat_position, raw_direction)
        direction = self._front_hemisphere_direction(
            raw_direction,
            entry_forward,
            away_direction,
            required_directions,
        )
        assert direction is not None
        if self._previous_direction_w is not None:
            previous = self._previous_direction_w
            previous_is_still_safe = (
                float(np.dot(previous, entry_forward)) >= -1e-9
                and float(np.dot(previous, away_direction)) >= -1e-9
                and all(
                    float(np.dot(previous, direction)) >= -1e-9
                    for direction in required_directions
                )
            )
            if previous_is_still_safe:
                direction = self._slew_direction(
                    previous,
                    direction,
                    self._direction_step_limit_rad(target_state, config),
                )
        self._previous_direction_w = direction.copy()
        constrained = not np.allclose(
            direction,
            raw_direction,
            rtol=0.0,
            atol=1e-12,
        )
        command = state_dynamics.GuidanceCommand(
            tuple(float(value) for value in direction),
            float(raw_command.desired_speed_fraction),
            raw_command.preserve_forward_momentum_during_reorientation,
        )
        return EscapeHeadingLockUpdate(
            command=command,
            active=True,
            constrained=constrained,
            event=event,
            entry_forward_w=tuple(float(value) for value in entry_forward),
            raw_entry_projection=float(np.dot(raw_direction, entry_forward)),
            final_entry_projection=float(np.dot(direction, entry_forward)),
            final_away_projection=float(np.dot(direction, away_direction)),
        )

    def reanchor_from_safe_command(
        self,
        safe_command: state_dynamics.GuidanceCommand,
    ) -> tuple[float, float, float] | None:
        """安全层突破软航向约束后，以实际安全航向建立下一拍的新锁。"""

        if self._entry_forward_w is None:
            return None
        direction = np.asarray(safe_command.desired_world_direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm <= _EPS:
            self._previous_direction_w = None
            return None
        direction = direction / norm
        self._entry_forward_w = direction.copy()
        self._previous_direction_w = direction.copy()
        return tuple(float(value) for value in direction)


class _PredictiveEscapeAuditConfig:
    """记录正式逃逸函数是否读取了预测开关，同时透传全部配置。"""

    def __init__(self, base: object, evidence: dict[str, Any]) -> None:
        self._base = base
        self._evidence = evidence

    def __getattr__(self, name: str) -> object:
        value = getattr(self._base, name)
        if name == "enemy_predictive_escape_enabled":
            self._evidence.setdefault("predictive_flag_values", []).append(value)
            self._evidence["predictive_flag_reads"] = int(
                self._evidence.get("predictive_flag_reads", 0)
            ) + 1
        return value


class _PerTargetCornerEscapeDispatcher:
    """把父类的角点逃逸调用路由到每个目标自己的有状态控制器。"""

    def __init__(
        self,
        controllers: dict[str, EnemyCornerEscapeController],
        call_counts: dict[str, int],
        call_records: list[dict[str, Any]],
        is_enabled: Callable[[str], bool],
    ) -> None:
        self.controllers = controllers
        self.call_counts = call_counts
        self.call_records = call_records
        self.is_enabled = is_enabled

    def reset(self) -> None:
        for controller in self.controllers.values():
            controller.reset()

    def update(
        self,
        enemy_state: object,
        threat_state: object,
        fallback_command: state_dynamics.GuidanceCommand,
        config: object,
        *,
        time_s: float,
    ) -> Any:
        target_id = str(getattr(enemy_state, "unit_id", ""))
        controller = self.controllers.get(target_id)
        if controller is None:
            raise RuntimeError(f"双目标角点控制器缺少目标: {target_id!r}")
        if not self.is_enabled(target_id):
            controller.reset()
            return CornerEscapeUpdate(
                command=fallback_command,
                active=False,
                phase="inactive",
                event=None,
                primary_axis=None,
                corner_sides=None,
                target_m=None,
            )
        update = controller.update(
            enemy_state,
            threat_state,
            fallback_command,
            config,
            time_s=time_s,
        )
        self.call_counts[target_id] = self.call_counts.get(target_id, 0) + 1
        self.call_records.append({
            "time_s": float(time_s),
            "target_id": target_id,
            "threat_id": str(getattr(threat_state, "unit_id", "")),
            "active": bool(update.active),
            "phase": str(update.phase),
            "event": update.event,
            "primary_axis": update.primary_axis,
            "corner_sides": update.corner_sides,
            "target_m": None if update.target_m is None else list(update.target_m),
        })
        return update


class SingleGroupTwoTargetEngine(SingleGroupLosLookaheadEngine):
    """复用组级 Q 前视控制、但把目标身份提升为逐记录动态字段。"""

    def __init__(
        self,
        config: ScenarioConfig,
        artifact_root: Path,
        *,
        lookahead_m: float = LOOKAHEAD_M,
        enemy_corner_escape: bool = True,
    ) -> None:
        super().__init__(
            config,
            artifact_root,
            lookahead_m=lookahead_m,
            enemy_corner_escape=enemy_corner_escape,
        )
        self.target_measurement_counts: dict[str, int] = {}
        self.target_estimate_counts: dict[str, int] = {}
        self.assignment_history: list[dict[str, Any]] = []
        self.reassignment_events: list[dict[str, Any]] = []
        self.metadata_clear_events: list[dict[str, Any]] = []
        self.planning_input_records: list[dict[str, Any]] = []
        self.enemy_escape_call_counts = {target_id: 0 for target_id in TARGET_IDS}
        self.enemy_escape_call_records: list[dict[str, Any]] = []
        self.predictive_enemy_escape_call_counts = {
            target_id: 0 for target_id in TARGET_IDS
        }
        self.predictive_enemy_escape_call_records: list[dict[str, Any]] = []
        self.enemy_corner_escape_controllers = {
            target_id: EnemyCornerEscapeController()
            for target_id in TARGET_IDS
        }
        self.single_boundary_recovery_controllers = {
            target_id: SingleBoundaryRecoveryController()
            for target_id in TARGET_IDS
        }
        self.escape_maneuver_hold_controllers = {
            target_id: EscapeManeuverHoldController()
            for target_id in TARGET_IDS
        }
        self.escape_heading_lock_controllers = {
            target_id: EscapeHeadingLockController()
            for target_id in TARGET_IDS
        }
        self.enemy_corner_escape_call_counts = {
            target_id: 0 for target_id in TARGET_IDS
        }
        self.enemy_corner_escape_call_records: list[dict[str, Any]] = []
        self.enemy_corner_escape_controller = _PerTargetCornerEscapeDispatcher(
            self.enemy_corner_escape_controllers,
            self.enemy_corner_escape_call_counts,
            self.enemy_corner_escape_call_records,
            lambda target_id: target_id
            in {
                str(value)
                for value in self.assignment_state.group_targets.values()
                if value
            },
        )

    def _reset_escape_audit(self) -> None:
        self.enemy_escape_call_records.clear()
        for target_id in TARGET_IDS:
            self.enemy_escape_call_counts[target_id] = 0
            self.predictive_enemy_escape_call_counts[target_id] = 0
        self.predictive_enemy_escape_call_records.clear()
        self.enemy_corner_escape_call_records.clear()
        for target_id in TARGET_IDS:
            self.enemy_corner_escape_call_counts[target_id] = 0
            self.single_boundary_recovery_controllers[target_id].reset()
            self.escape_maneuver_hold_controllers[target_id].reset()
            self.escape_heading_lock_controllers[target_id].reset()

    def _initialize_runtime(self) -> None:
        # 先让正式引擎创建完整的估计器／动力学对象，再在运行时做严格白名单隔离。
        SimulationEngine._initialize_runtime(self)
        self.world_state = state_dynamics.WorldState({
            unit_id: state
            for unit_id, state in self.world_state.states.items()
            if unit_id in RUNTIME_IDS
        })
        self.measurement_streams = {
            target_id: self.measurement_streams[target_id]
            for target_id in TARGET_IDS
        }
        self.estimator_adapters = {
            target_id: self.estimator_adapters[target_id]
            for target_id in TARGET_IDS
        }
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
        self._reset_escape_audit()
        self._q_geometry_by_owner = {}
        self.run_started_wall_s = None
        self.run_finished_wall_s = None

        self.target_measurement_counts = {target_id: 0 for target_id in TARGET_IDS}
        self.target_estimate_counts = {target_id: 0 for target_id in TARGET_IDS}
        self.assignment_history = []
        self.reassignment_events = []
        self.metadata_clear_events = []
        self.planning_input_records = []

    def _guidance_dynamics(self) -> dict[str, state_dynamics.GuidanceCommand]:
        original_enemy_escape = planning.enemy_escape_intent
        original_predictive_escape = planning._predictive_enemy_escape_command
        final_heading_context: dict[
            str,
            tuple[object, object, tuple[np.ndarray, ...], dict[str, Any]],
        ] = {}

        def audited_predictive_escape(
            enemy_state: state_dynamics.TruthState,
            threat_states: tuple[object, ...],
            config: object,
            preferred_direction: np.ndarray,
            legacy_direction: np.ndarray,
            speed_fraction: float,
        ) -> state_dynamics.GuidanceCommand | None:
            target_id = str(getattr(enemy_state, "unit_id", ""))
            command = original_predictive_escape(
                enemy_state,
                threat_states,
                config,
                preferred_direction,
                legacy_direction,
                speed_fraction,
            )
            self.predictive_enemy_escape_call_counts[target_id] = (
                self.predictive_enemy_escape_call_counts.get(target_id, 0) + 1
            )
            self.predictive_enemy_escape_call_records.append({
                "time_s": float(self.simulation_time_s),
                "target_id": target_id,
                "threat_ids": sorted(
                    str(getattr(threat, "unit_id", "")) for threat in threat_states
                ),
                "called": True,
                "returned_non_none": command is not None,
                "selected": command is not None,
            })
            return command

        def audited_enemy_escape(
            target_state: object,
            threats: Sequence[object],
            config: object,
            near_distance_m: float,
            far_distance_m: float,
        ) -> state_dynamics.GuidanceCommand:
            target_id = str(getattr(target_state, "unit_id", ""))
            target_position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
            candidate_threats = tuple(threats)
            threat_distances = {
                str(getattr(threat, "unit_id", "")): float(
                    np.linalg.norm(
                        state_dynamics.world_position(threat) - target_position  # type: ignore[arg-type]
                    )
                )
                for threat in candidate_threats
            }
            local_threats = tuple(
                threat
                for threat in candidate_threats
                if threat_distances[str(getattr(threat, "unit_id", ""))]
                <= UNASSIGNED_LOCAL_THREAT_DISTANCE_M + _EPS
            )
            transition_threats = tuple(
                threat
                for threat in candidate_threats
                if threat_distances[str(getattr(threat, "unit_id", ""))]
                <= UNASSIGNED_LOCAL_THREAT_BLEND_START_DISTANCE_M + _EPS
            )
            assigned_target_ids = {
                str(value)
                for value in self.assignment_state.group_targets.values()
                if value
            }
            assigned = target_id in assigned_target_ids
            if assigned:
                selected_threats = candidate_threats
                escape_mode = "assigned_predictive_escape"
            else:
                selected_threats = ()
                escape_mode = "unassigned_inner_patrol"
            evidence: dict[str, Any] = {
                "time_s": float(self.simulation_time_s),
                "target_id": target_id,
                "threat_ids": sorted(threat_distances),
                "local_threat_ids": sorted(
                    str(getattr(threat, "unit_id", "")) for threat in local_threats
                ),
                "transition_threat_ids": sorted(
                    str(getattr(threat, "unit_id", ""))
                    for threat in transition_threats
                ),
                "selected_threat_ids": sorted(
                    str(getattr(threat, "unit_id", "")) for threat in selected_threats
                ),
                "nearest_threat_distance_m": (
                    min(threat_distances.values()) if threat_distances else None
                ),
                "local_threat_distance_m": UNASSIGNED_LOCAL_THREAT_DISTANCE_M,
                "local_threat_blend_start_distance_m": (
                    UNASSIGNED_LOCAL_THREAT_BLEND_START_DISTANCE_M
                ),
                "assigned_target": assigned,
                "escape_mode": escape_mode,
                "predictive_config_type": type(config).__name__,
                "predictive_flag_reads": 0,
                "predictive_flag_values": [],
            }
            if not assigned:
                command = _unassigned_inner_patrol_intent(target_state, config)
            else:
                command = original_enemy_escape(
                    target_state,
                    selected_threats,
                    _PredictiveEscapeAuditConfig(config, evidence),
                    near_distance_m,
                    far_distance_m,
                )
                evidence["escape_blend_weight"] = 1.0
            nearest_transition_threat = (
                min(
                    transition_threats,
                    key=lambda threat: threat_distances[
                        str(getattr(threat, "unit_id", ""))
                    ],
                )
                if assigned and transition_threats
                else None
            )
            if assigned:
                recovery = self.single_boundary_recovery_controllers[target_id].update(
                    target_state,
                    command,
                    config,
                )
            else:
                self.single_boundary_recovery_controllers[target_id].reset()
                recovery = SingleBoundaryRecoveryUpdate(
                    command=command,
                    active=False,
                    event=None,
                    boundary_axis=None,
                    boundary_side=None,
                    clearance_m=None,
                )
            command = recovery.command
            evidence["single_boundary_recovery_active"] = bool(recovery.active)
            evidence["single_boundary_recovery_event"] = recovery.event
            evidence["single_boundary_recovery_axis"] = recovery.boundary_axis
            evidence["single_boundary_recovery_side"] = recovery.boundary_side
            evidence["single_boundary_recovery_clearance_m"] = recovery.clearance_m
            heading_constraints: tuple[np.ndarray, ...] = ()
            if (
                recovery.active
                and recovery.boundary_axis is not None
                and recovery.boundary_side is not None
            ):
                inward_direction = np.zeros(3, dtype=float)
                inward_direction[recovery.boundary_axis] = -float(
                    recovery.boundary_side
                )
                heading_constraints = (inward_direction,)
            maneuver_hold = self.escape_maneuver_hold_controllers[target_id].update(
                target_state,
                nearest_transition_threat,
                command,
                config,
                time_s=float(self.simulation_time_s),
                active=nearest_transition_threat is not None,
                required_directions=heading_constraints,
            )
            command = maneuver_hold.command
            evidence["escape_maneuver_hold_active"] = bool(maneuver_hold.active)
            evidence["escape_maneuver_hold_held"] = bool(maneuver_hold.held)
            evidence["escape_maneuver_hold_event"] = maneuver_hold.event
            evidence["escape_maneuver_hold_age_s"] = maneuver_hold.hold_age_s
            evidence["escape_maneuver_hold_raw_away_projection"] = (
                maneuver_hold.raw_away_projection
            )
            evidence["escape_maneuver_hold_previous_away_projection"] = (
                maneuver_hold.held_away_projection
            )
            evidence["escape_maneuver_hold_switch_advantage"] = (
                maneuver_hold.switch_advantage
            )
            evidence["escape_maneuver_hold_direction_w"] = (
                None
                if maneuver_hold.held_direction_w is None
                else list(maneuver_hold.held_direction_w)
            )
            heading_lock = self.escape_heading_lock_controllers[target_id].update(
                target_state,
                nearest_transition_threat,
                command,
                config,
                active=nearest_transition_threat is not None,
                required_directions=heading_constraints,
            )
            command = heading_lock.command
            evidence["escape_heading_lock_active"] = bool(heading_lock.active)
            evidence["escape_heading_lock_constrained"] = bool(
                heading_lock.constrained
            )
            evidence["escape_heading_lock_event"] = heading_lock.event
            evidence["escape_heading_lock_entry_forward_w"] = (
                None
                if heading_lock.entry_forward_w is None
                else list(heading_lock.entry_forward_w)
            )
            evidence["escape_heading_lock_raw_entry_projection"] = (
                heading_lock.raw_entry_projection
            )
            evidence["escape_heading_lock_final_entry_projection"] = (
                heading_lock.final_entry_projection
            )
            evidence["escape_heading_lock_final_away_projection"] = (
                heading_lock.final_away_projection
            )
            evidence["command_direction_w"] = [
                float(value) for value in command.desired_world_direction
            ]
            evidence["command_speed_fraction"] = float(
                command.desired_speed_fraction
            )
            if heading_lock.active and nearest_transition_threat is not None:
                final_heading_context[target_id] = (
                    target_state,
                    nearest_transition_threat,
                    heading_constraints,
                    evidence,
                )
            else:
                final_heading_context.pop(target_id, None)
            self.enemy_escape_call_counts[target_id] = (
                self.enemy_escape_call_counts.get(target_id, 0) + 1
            )
            self.enemy_escape_call_records.append(evidence)
            return command

        planning.enemy_escape_intent = audited_enemy_escape
        planning._predictive_enemy_escape_command = audited_predictive_escape
        try:
            commands = super()._guidance_dynamics()
            for target_id, context in final_heading_context.items():
                target_state, threat_state, required_directions, evidence = context
                final_command = commands.get(target_id)
                if final_command is None:
                    continue
                environment_boundary_directions = (
                    _active_environment_boundary_directions(
                        target_state,
                        final_command,
                        self.config,
                    )
                )
                pre_safety_direction = _unit(
                    np.asarray(evidence["command_direction_w"], dtype=float),
                    (1.0, 0.0, 0.0),
                )
                final_direction_value = np.asarray(
                    final_command.desired_world_direction,
                    dtype=float,
                )
                final_direction_norm = float(np.linalg.norm(final_direction_value))
                final_direction = (
                    final_direction_value / final_direction_norm
                    if final_direction_norm > _EPS
                    else np.zeros(3, dtype=float)
                )
                entry_forward_value = evidence.get(
                    "escape_heading_lock_entry_forward_w"
                )
                entry_forward = (
                    None
                    if entry_forward_value is None
                    else _unit(
                        np.asarray(entry_forward_value, dtype=float),
                        pre_safety_direction,
                    )
                )
                target_position = state_dynamics.world_position(target_state)  # type: ignore[arg-type]
                threat_position = state_dynamics.world_position(threat_state)  # type: ignore[arg-type]
                away_direction = _unit(
                    target_position - threat_position,
                    pre_safety_direction,
                )
                safety_direction_changed = (
                    final_direction_norm <= _EPS
                    or not np.allclose(
                        final_direction,
                        pre_safety_direction,
                        rtol=0.0,
                        atol=1e-12,
                    )
                )
                soft_heading_violated = bool(
                    final_direction_norm > _EPS
                    and entry_forward is not None
                    and (
                        float(np.dot(final_direction, entry_forward)) < -1e-9
                        or float(np.dot(final_direction, away_direction)) < -1e-9
                        or any(
                            float(np.dot(final_direction, direction)) < -1e-9
                            for direction in required_directions
                        )
                    )
                )
                safety_override = bool(
                    safety_direction_changed and soft_heading_violated
                )
                reanchored_heading = None
                if safety_override:
                    reanchored_heading = self.escape_heading_lock_controllers[
                        target_id
                    ].reanchor_from_safe_command(final_command)
                reanchored_maneuver = None
                if safety_direction_changed:
                    reanchored_maneuver = self.escape_maneuver_hold_controllers[
                        target_id
                    ].reanchor_from_safe_command(
                        final_command,
                        time_s=float(self.simulation_time_s),
                    )
                evidence["post_safety_command_direction_w"] = [
                    float(value)
                    for value in final_command.desired_world_direction
                ]
                evidence["escape_heading_lock_environment_boundary_directions"] = [
                    [float(value) for value in direction]
                    for direction in environment_boundary_directions
                ]
                evidence["escape_heading_lock_safety_sources"] = list(
                    _active_environment_safety_sources(
                        target_state,
                        self.config,
                    )
                )
                evidence["escape_heading_lock_safety_direction_changed"] = bool(
                    safety_direction_changed
                )
                evidence["escape_heading_lock_safety_override"] = safety_override
                evidence["escape_heading_lock_reanchored_heading_w"] = (
                    None
                    if reanchored_heading is None
                    else list(reanchored_heading)
                )
                evidence["escape_maneuver_hold_reanchored_direction_w"] = (
                    None
                    if reanchored_maneuver is None
                    else list(reanchored_maneuver)
                )
            self._current_guidances = commands
            return commands
        finally:
            planning._predictive_enemy_escape_command = original_predictive_escape
            planning.enemy_escape_intent = original_enemy_escape

    def _measure_targets(self) -> dict[str, Any]:
        measured = SimulationEngine._measure_targets(self)
        for target_id in measured:
            self.target_measurement_counts[target_id] += 1
        return measured

    def _update_estimates(self) -> dict[str, Any]:
        estimates = SimulationEngine._update_estimates(self)
        for target_id in estimates:
            self.target_estimate_counts[target_id] += 1
        return estimates

    def _planning_input_evidence(
        self,
        decision: object,
        snapshot: object | None,
    ) -> dict[str, Any]:
        if decision is None:
            return {
                "planning_input_source": "inherited_scout_guidance",
                "planning_snapshot_used": False,
                "estimate_identity_matches_snapshot": False,
            }
        target_id = str(getattr(decision, "target_id", ""))
        target_estimate = getattr(decision, "target_estimate", None)
        snapshot_estimates = getattr(snapshot, "target_estimates", {})
        snapshot_estimate = (
            snapshot_estimates.get(target_id)
            if hasattr(snapshot_estimates, "get")
            else None
        )
        snapshot_used = snapshot is not None and snapshot is self._planning_snapshot
        estimate_identity_matches_snapshot = (
            target_estimate is not None
            and snapshot_estimate is target_estimate
        )
        verified = snapshot_used and estimate_identity_matches_snapshot
        return {
            "planning_input_source": (
                "planning_snapshot.corrected_estimate" if verified else "unverified"
            ),
            "planning_snapshot_used": bool(snapshot_used),
            "estimate_identity_matches_snapshot": bool(
                estimate_identity_matches_snapshot
            ),
        }

    def _plan_batch(self, requests: tuple[Any, ...]) -> None:
        super()._plan_batch(requests)
        snapshot = self._planning_snapshot
        snapshot_id = f"snapshot-{max(self._snapshot_counter - 1, 0):06d}"
        for request in requests:
            estimate = request.decision.target_estimate
            evidence = self._planning_input_evidence(request.decision, request.snapshot)
            self.planning_input_records.append({
                "time_s": float(self.simulation_time_s),
                "snapshot_id": snapshot_id,
                "owner_id": request.decision.owner_id,
                "target_id": request.decision.target_id,
                **evidence,
                "target_estimate_position_m": [float(value) for value in estimate.position_m],
            })

    def _clear_transition_metadata(self, group_id: str, old_target_id: str, new_target_id: str) -> None:
        """切换前清除所有只属于上一目标的活动控制状态。"""

        del old_target_id, new_target_id
        self.routes.clear()
        self._pending_tails.clear()
        self._q_geometry_by_owner.clear()
        self._plan_decisions.clear()
        self._plan_requests = ()
        self._plan_results.clear()
        self._current_route_modes.clear()
        self._current_guidances.clear()
        self._route_progress_refreshed.clear()
        self._route_arrivals.clear()
        self._last_plan_attempt_s.clear()
        self.metadata_clear_events.append({
            "time_s": float(self.simulation_time_s),
            "group_id": group_id,
            "cleared": [
                "handoff",
                "primary",
                "routes",
                "pending_tails",
                "q_geometry",
                "planning_decisions",
                "_plan_requests",
                "_plan_results",
                "current_guidances",
            ],
        })

    def _exit_and_reassign(self) -> None:
        before = self.assignment_state
        snapshot = self._build_planning_snapshot()
        updated = reassign_after_target_exit(before, snapshot)
        for group_id, old_target_id in sorted(before.group_targets.items()):
            new_target_id = updated.group_targets.get(group_id)
            if new_target_id is None or new_target_id == old_target_id:
                continue
            self._clear_transition_metadata(group_id, old_target_id, new_target_id)
            self.reassignment_events.append({
                "time_s": float(self.simulation_time_s),
                "group_id": group_id,
                "from_target": old_target_id,
                "to_target": new_target_id,
            })
        self.assignment_state = updated
        self._assignment_changed_pending = updated != before

    def _role_mode(self, unit_id: str) -> str:
        decision = self._plan_decisions.get(unit_id)
        if decision is None:
            return "follow_scout"
        if decision.mode == "astar":
            return "astar_q"
        owner = self.world_state.states.get(unit_id)
        group_id = getattr(owner, "group_id", None)
        target_id = self.assignment_state.group_targets.get(group_id)
        if (
            unit_id == SCOUT_ID
            and target_id in self.assignment_state.handed_off_targets
        ):
            return "scout_standoff"
        if self.assignment_state.primary_strikers.get(target_id) == unit_id:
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
        target_id = (
            decision.target_id
            if decision is not None
            else self.assignment_state.group_targets.get(state.group_id, "")
        )
        planning_evidence = self._planning_input_evidence(
            decision,
            self._planning_snapshot,
        )
        return {
            "target_id": target_id,
            **planning_evidence,
            "role_mode": self._role_mode(unit_id),
            "primary_striker": self.assignment_state.primary_strikers.get(target_id) == unit_id,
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
            "reference_speed_mps": float(limits.u_max_mps) * float(command.desired_speed_fraction),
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
            self.control_records.append({
                "time_s": float(self.simulation_time_s),
                "unit_id": unit_id,
                "target_id": meta["target_id"],
                "dt_s": float(self.config.dt_s),
                "medium": state_dynamics.medium_of(truth),
                "propagation_api": "cascade_controller_step_cross_medium",
                "planning_input_source": meta["planning_input_source"],
                "planning_snapshot_used": meta["planning_snapshot_used"],
                "estimate_identity_matches_snapshot": meta[
                    "estimate_identity_matches_snapshot"
                ],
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
                "angular_acceleration_after_radps2": after_body.angular_acceleration_b_radps2.tolist(),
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
            })
            updated[unit_id] = next_state
        self.world_state = state_dynamics.WorldState(updated)
        self.simulation_time_s = round(self.simulation_time_s + self.config.dt_s, 10)
        return previous, self.world_state

    def _append_step_record(self, step_events: Sequence[Any], *, time_s: float) -> None:
        super()._append_step_record(step_events, time_s=time_s)
        step = self.trace_steps[-1]
        self.assignment_history.append({
            "time_s": float(step.time_s),
            "group_targets": dict(step.assignments.get("group_targets", {})),
            "handed_off_targets": list(step.assignments.get("handed_off_targets", ())),
            "primary_strikers": dict(step.assignments.get("primary_strikers", {})),
        })


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _execution_status(result: object) -> dict[str, Any]:
    """从真实终止结果拆分产物完成状态与目标是否满足。"""

    if isinstance(result, dict):
        termination = result.get("termination")
        t_all_s = result.get("t_all_s")
    else:
        termination = getattr(result, "termination", None)
        t_all_s = getattr(result, "t_all_s", None)
    termination = str(termination)
    return {
        "artifact_status": "invalid" if termination == "invalid" else "complete",
        "goal_status": termination,
        "goal_satisfied": termination == "success" and t_all_s is not None,
    }


def _group_metrics(engine: SingleGroupTwoTargetEngine) -> dict[str, Any]:
    assignment_history: list[dict[str, Any]] = []
    primary_history_by_target: dict[str, list[dict[str, Any]]] = {
        target_id: [] for target_id in TARGET_IDS
    }
    previous_primary: dict[str, object] = {target_id: object() for target_id in TARGET_IDS}
    max_simultaneous_primary_count = 0
    active_target_at_end: str | None = None

    for step in engine.trace_steps:
        assignment = dict(step.assignments)
        group_targets = dict(assignment.get("group_targets", {}))
        handed_off = set(assignment.get("handed_off_targets", ()))
        primary = dict(assignment.get("primary_strikers", {}))
        active_target_at_end = group_targets.get(GROUP_ID)
        assignment_history.append({
            "time_s": float(step.time_s),
            "group_targets": group_targets,
            "handed_off_targets": sorted(handed_off),
            "primary_strikers": primary,
        })
        simultaneous = sum(
            1 for target_id in TARGET_IDS
            if target_id in group_targets and target_id in primary
        )
        max_simultaneous_primary_count = max(max_simultaneous_primary_count, simultaneous)
        for target_id in TARGET_IDS:
            current = primary.get(target_id)
            if current != previous_primary[target_id]:
                primary_history_by_target[target_id].append({
                    "time_s": float(step.time_s),
                    "primary_striker": current,
                })
                previous_primary[target_id] = current

    q_by_unit: dict[str, int] = {}
    mode_steps: dict[str, dict[str, int]] = {}
    q_by_target: dict[str, int] = {target_id: 0 for target_id in TARGET_IDS}
    max_cross_track: dict[str, float | None] = {}
    for unit_id in FRIENDLY_IDS:
        unit_records = [record for record in engine.control_records if record["unit_id"] == unit_id]
        q_records = [
            record for record in unit_records
            if bool(record.get("reference", {}).get("q_controls_guidance"))
        ]
        q_by_unit[unit_id] = len(q_records)
        for record in q_records:
            target_id = str(record.get("target_id", ""))
            if target_id in q_by_target:
                q_by_target[target_id] += 1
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
    effective_collisions_by_target = {
        target_id: [event for event in collisions if event["enemy_id"] == target_id]
        for target_id in TARGET_IDS
    }
    predictive_flag_read_counts = {
        target_id: sum(
            int(record.get("predictive_flag_reads", 0))
            for record in engine.enemy_escape_call_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    predictive_inner_records = list(engine.predictive_enemy_escape_call_records)
    predictive_inner_call_counts = {
        target_id: sum(
            bool(record.get("called"))
            for record in predictive_inner_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    predictive_returned_non_none_counts = {
        target_id: sum(
            bool(record.get("returned_non_none"))
            for record in predictive_inner_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    predictive_selected_counts = {
        target_id: sum(
            bool(record.get("selected"))
            for record in predictive_inner_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    enemy_escape_mode_counts: dict[str, dict[str, int]] = {
        target_id: {} for target_id in TARGET_IDS
    }
    for record in engine.enemy_escape_call_records:
        target_id = str(record.get("target_id", ""))
        mode = str(record.get("escape_mode", "unknown"))
        if target_id not in enemy_escape_mode_counts:
            continue
        target_counts = enemy_escape_mode_counts[target_id]
        target_counts[mode] = target_counts.get(mode, 0) + 1
    single_boundary_recovery_active_steps = {
        target_id: sum(
            bool(record.get("single_boundary_recovery_active"))
            for record in engine.enemy_escape_call_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    single_boundary_recovery_events = [
        {
            "time_s": float(record["time_s"]),
            "target_id": str(record["target_id"]),
            "event": str(record["single_boundary_recovery_event"]),
            "boundary_axis": record.get("single_boundary_recovery_axis"),
            "boundary_side": record.get("single_boundary_recovery_side"),
            "clearance_m": record.get("single_boundary_recovery_clearance_m"),
        }
        for record in engine.enemy_escape_call_records
        if record.get("single_boundary_recovery_event") is not None
    ]
    escape_maneuver_hold_held_steps = {
        target_id: sum(
            bool(record.get("escape_maneuver_hold_held"))
            for record in engine.enemy_escape_call_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    escape_maneuver_hold_events = [
        {
            "time_s": float(record["time_s"]),
            "target_id": str(record["target_id"]),
            "event": str(record["escape_maneuver_hold_event"]),
            "hold_age_s": record.get("escape_maneuver_hold_age_s"),
            "raw_away_projection": record.get(
                "escape_maneuver_hold_raw_away_projection"
            ),
            "previous_away_projection": record.get(
                "escape_maneuver_hold_previous_away_projection"
            ),
            "switch_advantage": record.get(
                "escape_maneuver_hold_switch_advantage"
            ),
            "held_direction_w": record.get("escape_maneuver_hold_direction_w"),
        }
        for record in engine.enemy_escape_call_records
        if record.get("escape_maneuver_hold_event") is not None
    ]
    escape_heading_lock_safety_override_counts = {
        target_id: sum(
            bool(record.get("escape_heading_lock_safety_override"))
            for record in engine.enemy_escape_call_records
            if record.get("target_id") == target_id
        )
        for target_id in TARGET_IDS
    }
    escape_heading_lock_safety_override_events = [
        {
            "time_s": float(record["time_s"]),
            "target_id": str(record["target_id"]),
            "environment_boundary_directions": record.get(
                "escape_heading_lock_environment_boundary_directions",
                [],
            ),
            "safety_sources": record.get(
                "escape_heading_lock_safety_sources",
                [],
            ),
            "reanchored_heading_w": record.get(
                "escape_heading_lock_reanchored_heading_w"
            ),
        }
        for record in engine.enemy_escape_call_records
        if record.get("escape_heading_lock_safety_override")
    ]
    planning_records = list(engine.planning_input_records)
    planning_verification = [
        bool(record.get("planning_snapshot_used"))
        and bool(record.get("estimate_identity_matches_snapshot"))
        and record.get("planning_input_source") == "planning_snapshot.corrected_estimate"
        for record in planning_records
    ]
    return {
        "trace_frame_count": len(engine.trace_steps),
        "control_record_count": len(engine.control_records),
        "target_assignment_history": assignment_history,
        "reassignment_events": list(engine.reassignment_events),
        "metadata_clear_events": list(engine.metadata_clear_events),
        "active_target_at_end": active_target_at_end,
        "primary_history_by_target": primary_history_by_target,
        "max_simultaneous_primary_count": max_simultaneous_primary_count,
        "q_control_steps_by_unit": q_by_unit,
        "q_control_steps_by_target": q_by_target,
        "role_mode_steps_by_unit": mode_steps,
        "maximum_cross_track_distance_m_by_unit": max_cross_track,
        "measurement_stream_ids": list(TARGET_IDS),
        "estimator_stream_ids": list(TARGET_IDS),
        "measurement_count_by_target": dict(engine.target_measurement_counts),
        "estimate_count_by_target": dict(engine.target_estimate_counts),
        "planning_input_count": len(planning_records),
        "planning_input_sources": sorted({
            str(record["planning_input_source"]) for record in planning_records
        }),
        "planning_inputs_all_verified": bool(planning_verification)
        and all(planning_verification),
        "planning_unverified_input_count": sum(
            1 for verified in planning_verification if not verified
        ),
        "predictive_enemy_escape_call_count_by_target": dict(
            engine.enemy_escape_call_counts
        ),
        "predictive_enemy_escape_flag_read_count_by_target": predictive_flag_read_counts,
        "predictive_enemy_escape_inner_call_count_by_target": predictive_inner_call_counts,
        "predictive_enemy_escape_returned_non_none_by_target": predictive_returned_non_none_counts,
        "predictive_enemy_escape_selected_count_by_target": predictive_selected_counts,
        "enemy_escape_mode_count_by_target": enemy_escape_mode_counts,
        "unassigned_local_threat_distance_m": UNASSIGNED_LOCAL_THREAT_DISTANCE_M,
        "single_boundary_recovery_active_steps_by_target": (
            single_boundary_recovery_active_steps
        ),
        "single_boundary_recovery_events": single_boundary_recovery_events,
        "single_boundary_recovery_entry_range_m": float(
            engine.config.repulsion_range_m
        ),
        "single_boundary_recovery_breakout_start_range_m": float(
            SINGLE_BOUNDARY_RECOVERY_BREAKOUT_START_FACTOR
            * engine.config.repulsion_range_m
        ),
        "single_boundary_recovery_release_range_m": float(
            SINGLE_BOUNDARY_RECOVERY_RELEASE_FACTOR
            * engine.config.repulsion_range_m
        ),
        "escape_maneuver_hold_held_steps_by_target": (
            escape_maneuver_hold_held_steps
        ),
        "escape_maneuver_hold_events": escape_maneuver_hold_events,
        "escape_maneuver_minimum_hold_s": ESCAPE_MANEUVER_HOLD_S,
        "escape_maneuver_switch_advantage_threshold": (
            ESCAPE_MANEUVER_SWITCH_ADVANTAGE
        ),
        "escape_heading_lock_safety_override_count_by_target": (
            escape_heading_lock_safety_override_counts
        ),
        "escape_heading_lock_safety_override_events": (
            escape_heading_lock_safety_override_events
        ),
        "corner_escape_call_count_by_target": dict(
            engine.enemy_corner_escape_call_counts
        ),
        "enemy_threat_excludes_scout": all(
            SCOUT_ID not in item["threat_ids"] for item in engine.enemy_threat_history
        ),
        "enemy_corner_escape_events": list(engine.enemy_corner_escape_events),
        "collision_contract": {
            "distance_m": COLLISION_DISTANCE_M,
            "geometry": "continuous_3d_segment_contact",
            "effective_roles": ["striker", "target"],
            "scout_contact_ignored": True,
            "mutual_destruction": True,
        },
        "collisions": collisions,
        "effective_collision_count_by_target": {
            target_id: len(effective_collisions_by_target[target_id])
            for target_id in TARGET_IDS
        },
        "effective_collisions_by_target": effective_collisions_by_target,
        "both_targets_effectively_collided": all(effective_collisions_by_target[target_id] for target_id in TARGET_IDS),
    }


def run_experiment(
    *,
    duration_s: float = 300.0,
    output_parent: Path = OUTPUT_PARENT,
    lookahead_m: float = LOOKAHEAD_M,
) -> dict[str, Any]:
    """运行双目标独立链路并写入只属于本次运行的审计产物。"""

    run_root = Path(output_parent) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    config = build_group_config(duration_s=float(duration_s))
    with group_runtime_scopes():
        engine = SingleGroupTwoTargetEngine(
            config,
            run_root,
            lookahead_m=float(lookahead_m),
            enemy_corner_escape=True,
        )
        completed = engine.run()

    output_dir = Path(completed.output_dir)
    (output_dir / ".gitattributes").write_bytes(b"* -text\n")
    controls_path = output_dir / "two_target_controls.json"
    controls_path.write_text(
        json.dumps(_jsonable(engine.control_records), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    base_replay = output_dir / "chapter4_replay.html"
    q_replay = output_dir / "chapter4_replay_two_targets.html"
    source_bytes_before = base_replay.read_bytes()
    group_two_target_replay_overlay.build_q_replay(
        base_replay,
        q_replay,
        engine.control_records,
        assignment_history=engine.assignment_history,
        reassignment_events=engine.reassignment_events,
    )
    if base_replay.read_bytes() != source_bytes_before:
        raise RuntimeError("双目标回放覆盖层不得改写源 replay payload")

    charted_replay = output_dir / "chapter4_replay_two_targets_speed_layout.html"
    chart_result = create_speed_layout_preview.transform_html(
        q_replay,
        charted_replay,
        controls_path=controls_path,
    )
    charted_replay = Path(chart_result["output_path"])
    group_two_target_replay_overlay.filter_motion_chart_to_selected_unit(charted_replay)
    group_two_target_replay_overlay.enhance_group_display(charted_replay)

    result_payload = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    metrics = _group_metrics(engine)
    report = {
        "experiment": "single_group_vs_two_targets_los_lookahead_control",
        "runtime_unit_ids": sorted(RUNTIME_IDS),
        "initial_assignment": {
            "group_id": GROUP_ID,
            "target_id": "EUAV-T1",
            "unassigned_target_id": "EUAV-T2",
            "scout_id": SCOUT_ID,
            "striker_ids": list(STRIKER_IDS),
            "handed_off": False,
        },
        "target_contract": {
            "target_ids": list(TARGET_IDS),
            "initial_positions_m": {
                target_id: list(position)
                for target_id, position in INITIAL_TARGET_POSITIONS.items()
            },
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
            "primary_limit_per_target": PRIMARY_LIMIT_PER_TARGET,
            "contact_distance_m": COLLISION_DISTANCE_M,
            "effective_contact": "striker_and_target_both_exit",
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
        "evidence_boundary": "短时运行用于回归；正式 300 s 产物由控制器另行验收，本任务未运行。",
    }
    report_path = output_dir / "single_group_vs_two_targets_report.json"
    report_path.write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_path = output_dir / "single_group_vs_two_targets_manifest.json"
    files = (base_replay, q_replay, charted_replay, controls_path, report_path)
    execution_status = _execution_status(completed.result)
    manifest = {
        "status": execution_status["artifact_status"],
        **execution_status,
        "files": [path.name for path in files],
        "sha256": {path.name: _sha256(path) for path in files},
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    group_two_target_replay_overlay.validate_manifest(manifest, output_dir)
    summary = {
        "exit_code": 1 if completed.result.termination == "invalid" else 0,
        **execution_status,
        "termination": completed.result.termination,
        "output_dir": str(output_dir.resolve()),
        "replay_html": str(charted_replay.resolve()),
        "q_control_replay_html": str(q_replay.resolve()),
        "record_count": len(engine.control_records),
        "q_control_record_count": sum(metrics["q_control_steps_by_unit"].values()),
        "reassignment_events": metrics["reassignment_events"],
        "collisions": metrics["collisions"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    return int(run_experiment()["exit_code"])


__all__ = [
    "COLLISION_DISTANCE_M",
    "ENEMY_ID",
    "FRIENDLY_IDS",
    "GROUP_ID",
    "INITIAL_TARGET_POSITIONS",
    "LOOKAHEAD_M",
    "OUTPUT_PARENT",
    "PRIMARY_LIMIT_PER_TARGET",
    "RUNTIME_IDS",
    "SCOUT_ID",
    "STRIKER_IDS",
    "TARGET_IDS",
    "SingleGroupTwoTargetEngine",
    "build_group_config",
    "group_assignment",
    "group_runtime_scopes",
    "reassign_after_target_exit",
    "run_experiment",
]


if __name__ == "__main__":
    raise SystemExit(main())
