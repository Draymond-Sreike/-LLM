"""Task 4：组级分配、松散跟随、交接和终端主备。

本模块只接收 :class:`PlanningSnapshot` 中的当前校正估计和己方自身状态。
它不接收完整世界状态、敌方真值或第三章滤波器内部对象。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from .estimation import EstimatedTargetState, FriendlyPlanningState, PlanningSnapshot
from .scenario import Platform, ScenarioConfig


_MACHINE_EPS = np.finfo(float).eps
_UAV_DETECTION_RANGE_M = 450.0
_USV_DETECTION_RANGE_M = 350.0
ScoutStandoffMode = Literal["approach", "brake", "hold", "retreat"]


@dataclass(frozen=True, slots=True)
class AssignmentState:
    """协调模块的不可变状态。

    ``group_targets`` 记录完整小组当前负责的目标，``striker_groups`` 记录每个
    打击兵当前归属的组。交接后的目标集合和终端主打击兵分别由后两个字段记录。
    编队不在此对象中保存拓扑、槽位或变形状态。
    """

    group_targets: Mapping[str, str]
    striker_groups: Mapping[str, str]
    handed_off_targets: frozenset[str]
    primary_strikers: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "group_targets", MappingProxyType(dict(self.group_targets)))
        object.__setattr__(self, "striker_groups", MappingProxyType(dict(self.striker_groups)))
        object.__setattr__(self, "handed_off_targets", frozenset(self.handed_off_targets))
        object.__setattr__(self, "primary_strikers", MappingProxyType(dict(self.primary_strikers)))


@dataclass(frozen=True, slots=True)
class ScoutStandoffGuidance:
    """交接后侦察兵制动式定距跟随的一帧只读输出。"""

    mode: ScoutStandoffMode
    desired_world_velocity_mps: np.ndarray
    distance_m: float
    distance_error_m: float
    closing_speed_mps: float
    braking_distance_m: float

    def __post_init__(self) -> None:
        if self.mode not in ("approach", "brake", "hold", "retreat"):
            raise ValueError(f"不支持的定距跟随模式: {self.mode!r}")
        desired = np.asarray(self.desired_world_velocity_mps, dtype=float)
        if desired.shape != (3,) or not np.all(np.isfinite(desired)):
            raise ValueError("desired_world_velocity_mps 必须是有限的三维向量")
        desired = desired.copy()
        desired.setflags(write=False)
        object.__setattr__(self, "desired_world_velocity_mps", desired)
        for name in ("distance_m", "distance_error_m", "closing_speed_mps", "braking_distance_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} 必须是有限数")
            object.__setattr__(self, name, value)


def _position(value: Any, name: str) -> np.ndarray:
    """读取并复制一个有限三维位置。"""

    if hasattr(value, "position_m"):
        value = value.position_m
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 必须是有限的三维向量")
    return array.copy()


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _MACHINE_EPS:
        return np.zeros(3, dtype=float)
    return vector / norm


def _distance(first: Any, second: Any) -> float:
    return float(np.linalg.norm(_position(first, "first") - _position(second, "second")))


def _target_platform(target_id: str) -> Platform | None:
    if target_id.startswith("EUAV-"):
        return "uav"
    if target_id.startswith("EUSV-"):
        return "usv"
    return None


def _scout_for_group(
    snapshot: PlanningSnapshot,
    group_id: str,
    *,
    alive_only: bool = False,
) -> FriendlyPlanningState | None:
    scouts = [
        state
        for state in snapshot.friendly_states.values()
        if state.role == "scout"
        and state.group_id == group_id
        and (not alive_only or state.alive)
    ]
    return min(scouts, key=lambda state: state.unit_id) if scouts else None


def _group_platform(snapshot: PlanningSnapshot, group_id: str) -> Platform | None:
    scout = _scout_for_group(snapshot, group_id)
    if scout is not None:
        return scout.platform
    strikers = [
        state
        for state in snapshot.friendly_states.values()
        if state.role == "striker" and state.group_id == group_id
    ]
    if strikers:
        return min(strikers, key=lambda state: state.unit_id).platform
    if group_id.startswith("FUAV-"):
        return "uav"
    if group_id.startswith("FUSV-"):
        return "usv"
    return None


def _is_legal_target(
    target_id: str,
    platform: Platform | None,
    snapshot: PlanningSnapshot,
) -> bool:
    if platform is None or target_id not in snapshot.target_estimates:
        return False
    target_platform = _target_platform(target_id)
    if target_platform is None:
        return False
    return target_platform in snapshot.legal_pursuits.get(platform, ())


def _candidate_targets(
    platform: Platform | None,
    scout_position: np.ndarray,
    snapshot: PlanningSnapshot,
) -> list[tuple[float, str]]:
    if platform is None:
        return []
    candidates: list[tuple[float, str]] = []
    for target_id, estimate in snapshot.target_estimates.items():
        if not _is_legal_target(target_id, platform, snapshot):
            continue
        candidates.append((
            float(np.linalg.norm(scout_position - _position(estimate, "target_estimate.position_m"))),
            target_id,
        ))
    return sorted(candidates, key=lambda item: (item[0], item[1]))


def _state_with(
    state: AssignmentState,
    *,
    group_targets: Mapping[str, str] | None = None,
    striker_groups: Mapping[str, str] | None = None,
    handed_off_targets: Sequence[str] | frozenset[str] | None = None,
    primary_strikers: Mapping[str, str] | None = None,
) -> AssignmentState:
    return AssignmentState(
        group_targets=dict(state.group_targets if group_targets is None else group_targets),
        striker_groups=dict(state.striker_groups if striker_groups is None else striker_groups),
        handed_off_targets=frozenset(
            state.handed_off_targets if handed_off_targets is None else handed_off_targets
        ),
        primary_strikers=dict(
            state.primary_strikers if primary_strikers is None else primary_strikers
        ),
    )


def load_initial_assignments(config: ScenarioConfig) -> AssignmentState:
    """直接加载 Task 1 冻结的初始任务表，不在运行时重新计算距离。"""

    striker_groups = {
        unit.unit_id: unit.initial_group_id
        for unit in sorted(config.friendly_units, key=lambda unit: unit.unit_id)
        if unit.role == "striker" and unit.initial_group_id is not None
    }
    return AssignmentState(
        group_targets=dict(config.initial_group_targets),
        striker_groups={unit_id: group_id for unit_id, group_id in striker_groups.items()},
        handed_off_targets=frozenset(),
        primary_strikers={},
    )


def reassign_invalid_groups(
    state: AssignmentState,
    snapshot: PlanningSnapshot,
) -> AssignmentState:
    """只为当前目标已失效或不合法的完整小组执行一次确定性贪心重分配。

    合法目标不会因为另一个目标更近而切换；候选目标不做全局占用，因而允许
    多个小组在目标失效后的重分配步骤中选择同一个目标。
    """

    group_targets = dict(state.group_targets)
    for group_id in sorted(tuple(group_targets)):
        scout = _scout_for_group(snapshot, group_id, alive_only=True)
        if scout is None:
            continue
        current_target = group_targets[group_id]
        if _is_legal_target(current_target, scout.platform, snapshot):
            continue
        candidates = _candidate_targets(scout.platform, _position(scout, "scout.position_m"), snapshot)
        if candidates:
            group_targets[group_id] = candidates[0][1]
        else:
            group_targets.pop(group_id, None)

    assigned_targets = set(group_targets.values())
    handed_off = {
        target_id
        for target_id in state.handed_off_targets
        if target_id in assigned_targets and target_id in snapshot.target_estimates
    }
    primary = {
        target_id: striker_id
        for target_id, striker_id in state.primary_strikers.items()
        if target_id in handed_off
    }
    return _state_with(
        state,
        group_targets=group_targets,
        handed_off_targets=handed_off,
        primary_strikers=primary,
    )


def _detection_range(platform: Platform) -> float:
    return _UAV_DETECTION_RANGE_M if platform == "uav" else _USV_DETECTION_RANGE_M


def _active_strikers_for_target(
    group_targets: Mapping[str, str],
    striker_groups: Mapping[str, str],
    target_id: str,
    snapshot: PlanningSnapshot,
    eligible_group_ids: set[str] | None = None,
) -> list[tuple[float, str]]:
    candidates: list[tuple[float, str]] = []
    for striker_id, group_id in striker_groups.items():
        if eligible_group_ids is not None and group_id not in eligible_group_ids:
            continue
        striker = snapshot.friendly_states.get(striker_id)
        if striker is None or not striker.alive or striker.role != "striker":
            continue
        if group_targets.get(group_id) != target_id:
            continue
        scout = _scout_for_group(snapshot, group_id, alive_only=True)
        if scout is None or scout.platform != striker.platform:
            continue
        if not _is_legal_target(target_id, striker.platform, snapshot):
            continue
        estimate = snapshot.target_estimates[target_id]
        candidates.append((_distance(striker, estimate), striker_id))
    return sorted(candidates, key=lambda item: (item[0], item[1]))


def update_handoffs_and_primaries(
    state: AssignmentState,
    snapshot: PlanningSnapshot,
) -> AssignmentState:
    """执行当前步交接，并保持已选主打击兵直到其退出。"""

    group_targets = dict(state.group_targets)
    assigned_targets = set(group_targets.values())
    handed_off = {
        target_id
        for target_id in state.handed_off_targets
        if target_id in assigned_targets and target_id in snapshot.target_estimates
    }
    triggered_groups_by_target: dict[str, set[str]] = {}

    # 先检查所有组的探测范围；一旦任一同组存活打击兵进入范围，本步立即交接。
    for group_id in sorted(group_targets):
        target_id = group_targets[group_id]
        scout = _scout_for_group(snapshot, group_id, alive_only=True)
        if scout is None or not _is_legal_target(target_id, scout.platform, snapshot):
            continue
        estimate = snapshot.target_estimates[target_id]
        detection_range = _detection_range(scout.platform)
        striker_ids = [
            striker_id
            for striker_id, current_group in state.striker_groups.items()
            if current_group == group_id
            and striker_id in snapshot.friendly_states
            and snapshot.friendly_states[striker_id].alive
            and snapshot.friendly_states[striker_id].role == "striker"
            and snapshot.friendly_states[striker_id].platform == scout.platform
        ]
        if any(
            _distance(snapshot.friendly_states[striker_id], estimate) <= detection_range
            for striker_id in striker_ids
        ):
            handed_off.add(target_id)
            triggered_groups_by_target.setdefault(target_id, set()).add(group_id)

    primary = {
        target_id: striker_id
        for target_id, striker_id in state.primary_strikers.items()
        if target_id in handed_off
    }
    for target_id in sorted(handed_off):
        current = primary.get(target_id)
        first_handoff_without_primary = (
            target_id not in state.handed_off_targets
            and target_id not in state.primary_strikers
        )
        active = _active_strikers_for_target(
            group_targets,
            state.striker_groups,
            target_id,
            snapshot,
            eligible_group_ids=(
                triggered_groups_by_target.get(target_id, set())
                if first_handoff_without_primary
                else None
            ),
        )
        if current is not None and any(striker_id == current for _, striker_id in active):
            # 主打击兵仍存活时保持其角色，不因距离排序波动切换。
            continue
        if active:
            primary[target_id] = active[0][1]
        else:
            primary.pop(target_id, None)

    return _state_with(
        state,
        handed_off_targets=handed_off,
        primary_strikers=primary,
    )


def follow_guidance(
    striker: FriendlyPlanningState,
    scout: FriendlyPlanningState,
    scout_desired_direction: Sequence[float] | np.ndarray,
    max_separation_m: float,
) -> np.ndarray:
    """沿侦察兵制导方向跟随，并在超限后连续增加回拢分量。"""

    limit = float(max_separation_m)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("max_separation_m 必须为正的有限数")
    if striker.platform != scout.platform:
        raise ValueError("striker 与 scout 必须属于同一平台")
    direction = _position(scout_desired_direction, "scout_desired_direction")
    scout_position = _position(scout, "scout.position_m")
    striker_position = _position(striker, "striker.position_m")
    desired = _normalize(direction)
    separation = float(np.linalg.norm(scout_position - striker_position))
    if separation <= limit:
        return desired
    excess_ratio = min(1.0, (separation - limit) / limit)
    reconverge = _normalize(scout_position - striker_position)
    return _normalize((1.0 - excess_ratio) * desired + excess_ratio * reconverge)


def scout_standoff_guidance(
    scout: FriendlyPlanningState,
    target_estimate: EstimatedTargetState,
    standoff_m: float,
    deceleration_mps2: float,
) -> ScoutStandoffGuidance:
    """计算不绕圈的制动式定距跟随输出。"""

    standoff = float(standoff_m)
    if not math.isfinite(standoff) or standoff < 0.0:
        raise ValueError("standoff_m 必须为非负有限数")
    deceleration = float(deceleration_mps2)
    if not math.isfinite(deceleration) or deceleration <= 0.0:
        raise ValueError("deceleration_mps2 必须为正的有限数")

    scout_position = _position(scout, "scout.position_m")
    target_position = _position(target_estimate, "target_estimate.position_m")
    scout_velocity = _position(scout.velocity_mps, "scout.velocity_mps")
    target_velocity = _position(target_estimate.velocity_mps, "target_estimate.velocity_mps")
    delta_position = target_position - scout_position
    distance = float(np.linalg.norm(delta_position))
    relative_velocity = scout_velocity - target_velocity
    if distance > _MACHINE_EPS:
        radial_unit = delta_position / distance
    else:
        relative_speed = float(np.linalg.norm(relative_velocity))
        if relative_speed > _MACHINE_EPS:
            radial_unit = -relative_velocity / relative_speed
        else:
            radial_unit = np.array([1.0, 0.0, 0.0], dtype=float)

    closing_speed = float(np.dot(relative_velocity, radial_unit))
    distance_error = distance - standoff
    braking_distance = max(closing_speed, 0.0) ** 2 / (2.0 * deceleration)
    if distance_error < 0.0:
        mode: ScoutStandoffMode = "retreat"
    elif distance_error > 0.0 and braking_distance >= distance_error:
        mode = "brake"
    elif distance_error > 0.0:
        mode = "approach"
    else:
        mode = "hold"

    allowed_radial_speed = math.copysign(
        math.sqrt(2.0 * deceleration * abs(distance_error)), distance_error
    ) if distance_error != 0.0 else 0.0
    desired_velocity = target_velocity + allowed_radial_speed * radial_unit
    desired_velocity = desired_velocity.copy()
    desired_velocity.setflags(write=False)
    return ScoutStandoffGuidance(
        mode=mode,
        desired_world_velocity_mps=desired_velocity,
        distance_m=distance,
        distance_error_m=distance_error,
        closing_speed_mps=closing_speed,
        braking_distance_m=braking_distance,
    )


__all__ = [
    "AssignmentState",
    "ScoutStandoffGuidance",
    "follow_guidance",
    "load_initial_assignments",
    "reassign_invalid_groups",
    "scout_standoff_guidance",
    "update_handoffs_and_primaries",
]
