"""第四章 Task 6：环境事件、碰撞应用和终止裁决。

本模块只处理隐藏真值通道中的环境结果：普通打击兵与敌方目标的
连续三维接触、侦察兵接触过滤、圆柱硬边界违规和运行终止判断。
事件结果不会回写规划、控制或任务分配输入。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from . import state_dynamics


_EPS = 1e-12
_GEOMETRY_TOLERANCE = 1e-10
_TERMINATIONS = {"success", "no_legal_pursuit", "timeout", "invalid"}
_DEFAULT_LEGAL_PURSUITS: dict[str, tuple[str, ...]] = {
    "uav": ("uav", "usv"),
    "usv": ("usv",),
}


def _finite_float(value: object, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _vector3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array.copy()


def _readonly_vector3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = _vector3(value, name)
    array.setflags(write=False)
    return array


def _value(item: object, name: str, default: object = None) -> object:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _required_value(item: object, name: str) -> object:
    value = _value(item, name, None)
    if value is None:
        raise ValueError(f"state is missing {name}")
    return value


def _state_mapping(states: object) -> Mapping[str, object]:
    if isinstance(states, state_dynamics.WorldState):
        return states.states
    if isinstance(states, Mapping):
        return states
    mapping = _value(states, "states", None)
    if isinstance(mapping, Mapping):
        return mapping
    raise TypeError("states must be a WorldState or a mapping of states")


def _position(state: object) -> np.ndarray:
    if isinstance(state, state_dynamics.TruthState):
        return _vector3(state_dynamics.world_position(state), f"{state.unit_id}.position")
    position = _value(state, "position_m", None)
    if position is not None:
        return _vector3(position, "state.position_m")
    uav_state = _value(state, "uav_state", None)
    if uav_state is not None:
        position = _value(uav_state, "position_w_m", None)
        if position is not None:
            return _vector3(position, "state.uav_state.position_w_m")
    usv_state = _value(state, "usv_state", None)
    if usv_state is not None:
        return np.array(
            [
                _finite_float(_required_value(usv_state, "x_m"), "state.usv_state.x_m"),
                _finite_float(_required_value(usv_state, "y_m"), "state.usv_state.y_m"),
                0.0,
            ],
            dtype=float,
        )
    raise ValueError("state is missing a world position")


def _unit_id(state: object, fallback: str | None = None) -> str:
    value = _value(state, "unit_id", fallback)
    if not isinstance(value, str) or not value:
        raise ValueError("state.unit_id must be a non-empty string")
    return value


def _is_alive(state: object) -> bool:
    value = _required_value(state, "alive")
    if not isinstance(value, bool):
        raise TypeError("state.alive must be bool")
    return value


def _time_of(state: object) -> float | None:
    value = _value(state, "time_s", None)
    if value is None:
        return None
    return _finite_float(value, "state.time_s")


def _interpolate(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    return start + fraction * (end - start)


@dataclass(frozen=True, slots=True)
class CollisionEvent:
    """一次通过侦察兵过滤的普通打击兵—敌方目标有效碰撞。"""

    friendly_id: str
    enemy_id: str
    contact_time_s: float
    contact_position_m: np.ndarray
    within_step_fraction: float

    def __post_init__(self) -> None:
        for name in ("friendly_id", "enemy_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        object.__setattr__(self, "contact_time_s", _finite_float(self.contact_time_s, "contact_time_s"))
        fraction = _finite_float(self.within_step_fraction, "within_step_fraction")
        if fraction < -_GEOMETRY_TOLERANCE or fraction > 1.0 + _GEOMETRY_TOLERANCE:
            raise ValueError("within_step_fraction must be in [0, 1]")
        object.__setattr__(self, "within_step_fraction", min(1.0, max(0.0, fraction)))
        object.__setattr__(
            self,
            "contact_position_m",
            _readonly_vector3(self.contact_position_m, "contact_position_m"),
        )


@dataclass(frozen=True, slots=True)
class InvalidRunEvent:
    """不能进入普通终止裁决的运行违规。"""

    time_s: float
    code: str
    unit_id: str
    details: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _finite_float(self.time_s, "time_s"))
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("code must be a non-empty string")
        if not isinstance(self.unit_id, str) or not self.unit_id:
            raise ValueError("unit_id must be a non-empty string")
        if not isinstance(self.details, str):
            object.__setattr__(self, "details", str(self.details))


@dataclass(frozen=True, slots=True)
class RunResult:
    """一次运行的结构化终止结果。"""

    termination: str
    end_time_s: float
    t_all_s: float | None
    remaining_targets: tuple[str, ...]
    exited_friendlies: tuple[str, ...]
    diagnostics: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.termination not in _TERMINATIONS:
            raise ValueError(f"unsupported termination: {self.termination!r}")
        object.__setattr__(self, "end_time_s", _finite_float(self.end_time_s, "end_time_s"))
        if self.t_all_s is not None:
            object.__setattr__(self, "t_all_s", _finite_float(self.t_all_s, "t_all_s"))
        object.__setattr__(self, "remaining_targets", tuple(str(item) for item in self.remaining_targets))
        object.__setattr__(self, "exited_friendlies", tuple(str(item) for item in self.exited_friendlies))
        if isinstance(self.diagnostics, str):
            diagnostics: tuple[Any, ...] = (self.diagnostics,)
        else:
            diagnostics = tuple(self.diagnostics)
        object.__setattr__(self, "diagnostics", diagnostics)


def first_point_contact(
    start_a: Sequence[float] | np.ndarray,
    end_a: Sequence[float] | np.ndarray,
    start_b: Sequence[float] | np.ndarray,
    end_b: Sequence[float] | np.ndarray,
    radius_m: float,
) -> float | None:
    """返回两条相对线段首次进入半径范围的步内比例。"""

    start_a_array = _vector3(start_a, "start_a")
    end_a_array = _vector3(end_a, "end_a")
    start_b_array = _vector3(start_b, "start_b")
    end_b_array = _vector3(end_b, "end_b")
    radius = _finite_float(radius_m, "radius_m")
    if radius < 0.0:
        raise ValueError("radius_m must be non-negative")

    relative_start = start_a_array - start_b_array
    relative_delta = (end_a_array - start_a_array) - (end_b_array - start_b_array)
    quadratic_a = float(np.dot(relative_delta, relative_delta))
    quadratic_b = 2.0 * float(np.dot(relative_start, relative_delta))
    quadratic_c = float(np.dot(relative_start, relative_start) - radius * radius)

    if quadratic_c <= _GEOMETRY_TOLERANCE:
        return 0.0
    if quadratic_a <= _EPS:
        return None

    discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c
    if discriminant < -_GEOMETRY_TOLERANCE:
        return None
    discriminant = max(0.0, discriminant)
    root = (-quadratic_b - math.sqrt(discriminant)) / (2.0 * quadratic_a)
    if root < -_GEOMETRY_TOLERANCE or root > 1.0 + _GEOMETRY_TOLERANCE:
        return None
    return min(1.0, max(0.0, float(root)))


def _collision_sort_key(event: CollisionEvent) -> tuple[float, str, str]:
    return (event.within_step_fraction, event.friendly_id, event.enemy_id)


def collect_enemy_collisions(
    previous_states: object,
    next_states: object,
    time_s: float,
    dt_s: float,
    collision_distance_m: float,
) -> tuple[CollisionEvent, ...]:
    """从相邻真值快照收集普通打击兵—目标有效碰撞候选。"""

    step_start = _finite_float(time_s, "time_s")
    dt = _finite_float(dt_s, "dt_s")
    if dt <= 0.0:
        raise ValueError("dt_s must be positive")
    distance = _finite_float(collision_distance_m, "collision_distance_m")
    if distance < 0.0:
        raise ValueError("collision_distance_m must be non-negative")
    previous = _state_mapping(previous_states)
    current = _state_mapping(next_states)
    candidates: list[CollisionEvent] = []

    for friendly_id in sorted(previous):
        previous_friendly = previous[friendly_id]
        next_friendly = current.get(friendly_id)
        if next_friendly is None:
            continue
        if (
            _value(previous_friendly, "side") != "friendly"
            or _value(previous_friendly, "role") != "striker"
            or _value(next_friendly, "side") != "friendly"
            or _value(next_friendly, "role") != "striker"
        ):
            # 侦察兵在这里直接被过滤；不会先生成候选再在应用层撤销。
            continue
        if not _is_alive(previous_friendly) or not _is_alive(next_friendly):
            continue
        start_friendly = _position(previous_friendly)
        end_friendly = _position(next_friendly)

        for enemy_id in sorted(previous):
            previous_enemy = previous[enemy_id]
            next_enemy = current.get(enemy_id)
            if next_enemy is None:
                continue
            if (
                _value(previous_enemy, "side") != "enemy"
                or _value(previous_enemy, "role") != "target"
                or _value(next_enemy, "side") != "enemy"
                or _value(next_enemy, "role") != "target"
            ):
                continue
            if not _is_alive(previous_enemy) or not _is_alive(next_enemy):
                continue
            start_enemy = _position(previous_enemy)
            end_enemy = _position(next_enemy)
            fraction = first_point_contact(
                start_friendly,
                end_friendly,
                start_enemy,
                end_enemy,
                distance,
            )
            if fraction is None:
                continue
            friendly_contact = _interpolate(start_friendly, end_friendly, fraction)
            enemy_contact = _interpolate(start_enemy, end_enemy, fraction)
            contact_position = 0.5 * (friendly_contact + enemy_contact)
            candidates.append(
                CollisionEvent(
                    friendly_id=_unit_id(previous_friendly, str(friendly_id)),
                    enemy_id=_unit_id(previous_enemy, str(enemy_id)),
                    contact_time_s=step_start + fraction * dt,
                    contact_position_m=contact_position,
                    within_step_fraction=fraction,
                )
            )

    return tuple(sorted(candidates, key=_collision_sort_key))


def _mark_not_alive(state: object) -> object:
    if isinstance(state, state_dynamics.TruthState):
        return replace(state, alive=False)
    if isinstance(state, Mapping):
        copied = dict(state)
        copied["alive"] = False
        return copied
    try:
        return replace(state, alive=False)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError("collision states must be dataclass-like objects or mappings") from exc


def apply_collision_events(
    states: object,
    events: Sequence[CollisionEvent],
) -> tuple[state_dynamics.WorldState, tuple[CollisionEvent, ...]]:
    """按稳定顺序应用事件；同一目标或打击兵失效后跳过后续候选。"""

    original = _state_mapping(states)
    updated: dict[str, object] = dict(original)
    applied: list[CollisionEvent] = []
    ordered = sorted(tuple(events), key=_collision_sort_key)
    for event in ordered:
        if not isinstance(event, CollisionEvent):
            raise TypeError("events must contain CollisionEvent values")
        friendly = updated.get(event.friendly_id)
        enemy = updated.get(event.enemy_id)
        if friendly is None or enemy is None:
            continue
        if (
            _value(friendly, "side") != "friendly"
            or _value(friendly, "role") != "striker"
            or _value(enemy, "side") != "enemy"
            or _value(enemy, "role") != "target"
        ):
            continue
        if not _is_alive(friendly) or not _is_alive(enemy):
            continue
        updated[event.friendly_id] = _mark_not_alive(friendly)
        updated[event.enemy_id] = _mark_not_alive(enemy)
        applied.append(event)
    return state_dynamics.WorldState(updated), tuple(applied)


def _config_value(config: object, name: str, default: object) -> object:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _obstacle_value(obstacle: object, name: str) -> object:
    if isinstance(obstacle, Mapping):
        return obstacle[name]
    return getattr(obstacle, name)


def _obstacle_geometry(obstacle: object) -> tuple[str, float, float, float, float, float]:
    obstacle_id = str(_obstacle_value(obstacle, "obstacle_id"))
    center = _vector3(
        (*tuple(_obstacle_value(obstacle, "center_xy_m")), 0.0),
        f"{obstacle_id}.center_xy_m",
    )
    radius = _finite_float(_obstacle_value(obstacle, "radius_m"), f"{obstacle_id}.radius_m")
    z_min = _finite_float(_obstacle_value(obstacle, "z_min_m"), f"{obstacle_id}.z_min_m")
    z_max = _finite_float(_obstacle_value(obstacle, "z_max_m"), f"{obstacle_id}.z_max_m")
    if radius < 0.0 or z_min > z_max:
        raise ValueError(f"invalid obstacle geometry: {obstacle_id}")
    return obstacle_id, float(center[0]), float(center[1]), radius, z_min, z_max


def _z_interval(
    start_z: float,
    delta_z: float,
    z_min: float,
    z_max: float,
) -> tuple[float, float] | None:
    if abs(delta_z) <= _EPS:
        if start_z < z_min - _GEOMETRY_TOLERANCE or start_z > z_max + _GEOMETRY_TOLERANCE:
            return None
        return 0.0, 1.0
    first = (z_min - start_z) / delta_z
    second = (z_max - start_z) / delta_z
    low = max(0.0, min(first, second))
    high = min(1.0, max(first, second))
    if low > high + _GEOMETRY_TOLERANCE:
        return None
    return min(1.0, max(0.0, low)), min(1.0, max(0.0, high))


def _first_intrusion_fraction(
    start: np.ndarray,
    end: np.ndarray,
    *,
    center_x: float,
    center_y: float,
    cylinder_radius_m: float,
    z_min: float,
    z_max: float,
) -> float | None:
    interval = _z_interval(float(start[2]), float(end[2] - start[2]), z_min, z_max)
    if interval is None:
        return None
    z_low, z_high = interval
    relative_start = np.array([float(start[0] - center_x), float(start[1] - center_y)])
    relative_delta = np.array([float(end[0] - start[0]), float(end[1] - start[1])])
    quadratic_a = float(np.dot(relative_delta, relative_delta))
    quadratic_b = 2.0 * float(np.dot(relative_start, relative_delta))
    quadratic_c = float(np.dot(relative_start, relative_start) - cylinder_radius_m * cylinder_radius_m)

    def signed_distance_squared(fraction: float) -> float:
        relative = relative_start + fraction * relative_delta
        return float(np.dot(relative, relative) - cylinder_radius_m * cylinder_radius_m)

    if signed_distance_squared(z_low) < -_GEOMETRY_TOLERANCE:
        return z_low
    if quadratic_a <= _EPS:
        return None
    discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c
    if discriminant < -_GEOMETRY_TOLERANCE:
        return None
    discriminant = max(0.0, discriminant)
    root_low = (-quadratic_b - math.sqrt(discriminant)) / (2.0 * quadratic_a)
    root_high = (-quadratic_b + math.sqrt(discriminant)) / (2.0 * quadratic_a)
    if root_low > root_high:
        root_low, root_high = root_high, root_low
    candidate = max(z_low, root_low)
    end_of_inside_interval = min(z_high, root_high)
    if candidate > end_of_inside_interval + _GEOMETRY_TOLERANCE:
        return None
    if end_of_inside_interval - candidate <= _GEOMETRY_TOLERANCE:
        return None
    probe = candidate + min(1e-7, 0.5 * (end_of_inside_interval - candidate))
    if signed_distance_squared(probe) < -_GEOMETRY_TOLERANCE:
        return max(z_low, min(z_high, candidate))
    return None


def _step_timing(previous: object, next_state: object, config: object) -> tuple[float, float]:
    previous_time = _time_of(previous)
    next_time = _time_of(next_state)
    configured_dt = _finite_float(_config_value(config, "dt_s", 0.1), "config.dt_s")
    if configured_dt <= 0.0:
        raise ValueError("config.dt_s must be positive")
    if previous_time is not None and next_time is not None and next_time >= previous_time:
        duration = next_time - previous_time
        if duration > _EPS:
            return previous_time, duration
        return previous_time, configured_dt
    if next_time is not None:
        return next_time - configured_dt, configured_dt
    return 0.0, configured_dt


def cylinder_intrusions(
    previous_states: object,
    next_states: object,
    config: object,
) -> tuple[InvalidRunEvent, ...]:
    """检测活跃单位相邻真值轨迹段是否真正侵入圆柱实体。"""

    obstacles = tuple(_config_value(config, "obstacles", ()))
    geometries = tuple(
        _obstacle_geometry(obstacle)
        for obstacle in sorted(obstacles, key=lambda item: str(_obstacle_value(item, "obstacle_id")))
    )
    previous = _state_mapping(previous_states)
    current = _state_mapping(next_states)
    records: list[tuple[float, str, str, InvalidRunEvent]] = []
    for unit_id in sorted(previous):
        previous_state = previous[unit_id]
        next_state = current.get(unit_id)
        if next_state is None:
            continue
        if not _is_alive(previous_state) or not _is_alive(next_state):
            continue
        start = _position(previous_state)
        end = _position(next_state)
        step_start, step_duration = _step_timing(previous_state, next_state, config)
        for obstacle_id, center_x, center_y, cylinder_radius_m, z_min, z_max in geometries:
            fraction = _first_intrusion_fraction(
                start,
                end,
                center_x=center_x,
                center_y=center_y,
                cylinder_radius_m=cylinder_radius_m,
                z_min=z_min,
                z_max=z_max,
            )
            if fraction is None:
                continue
            event_time = step_start + fraction * step_duration
            details = (
                f"{obstacle_id} cylinder entity intrusion: "
                f"radius={cylinder_radius_m:.12g} m, "
                f"within_step_fraction={fraction:.12g}"
            )
            event = InvalidRunEvent(
                time_s=event_time,
                code="cylinder_intrusion",
                unit_id=_unit_id(previous_state, str(unit_id)),
                details=details,
            )
            records.append((event_time, event.unit_id, obstacle_id, event))
    return tuple(item[3] for item in sorted(records, key=lambda item: item[:3]))


def _legal_pursuits(config: object) -> Mapping[str, Sequence[str]]:
    configured = _config_value(config, "legal_pursuits", None)
    if isinstance(configured, Mapping):
        return configured
    return _DEFAULT_LEGAL_PURSUITS


def _map_bounds(config: object) -> tuple[tuple[float, float], ...]:
    raw = _config_value(
        config,
        "map_bounds_m",
        ((-math.inf, math.inf), (-math.inf, math.inf), (-math.inf, math.inf)),
    )
    return tuple((float(axis[0]), float(axis[1])) for axis in raw)


def _result_lists(states: Mapping[str, object]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    remaining_targets = tuple(
        sorted(
            _unit_id(state, str(unit_id))
            for unit_id, state in states.items()
            if _value(state, "side") == "enemy"
            and _value(state, "role") == "target"
            and _is_alive(state)
        )
    )
    exited_friendlies = tuple(
        sorted(
            _unit_id(state, str(unit_id))
            for unit_id, state in states.items()
            if _value(state, "side") == "friendly" and not _is_alive(state)
        )
    )
    return remaining_targets, exited_friendlies


def _invalid_diagnostics(states: Mapping[str, object], config: object) -> tuple[str, ...]:
    diagnostics: list[str] = []
    bounds = _map_bounds(config)
    for key in sorted(states):
        state = states[key]
        try:
            if not _is_alive(state):
                continue
            position = _position(state)
            if any(
                position[index] < bounds[index][0] - _GEOMETRY_TOLERANCE
                or position[index] > bounds[index][1] + _GEOMETRY_TOLERANCE
                for index in range(3)
            ):
                diagnostics.append(f"{_unit_id(state, str(key))} is outside map bounds")
            if isinstance(state, state_dynamics.TruthState):
                diagnostics.extend(state_dynamics.state_contract_errors(state, config))
        except (TypeError, ValueError, AttributeError) as exc:
            diagnostics.append(f"{key} invalid state contract: {exc}")

    # 当前快照也要拒绝已经落入圆柱实体的活跃单位；跨步侵入由
    # cylinder_intrusions(previous, next, config) 精确记录。
    try:
        endpoint_intrusions = cylinder_intrusions(states, states, config)
    except (TypeError, ValueError, AttributeError) as exc:
        diagnostics.append(f"cylinder contract could not be checked: {exc}")
    else:
        diagnostics.extend(
            f"{event.code} {event.unit_id}: {event.details}"
            for event in endpoint_intrusions
        )
    return tuple(diagnostics)


def _has_legal_pursuit(states: Mapping[str, object], config: object) -> bool:
    legal = _legal_pursuits(config)
    targets = [
        state
        for state in states.values()
        if _value(state, "side") == "enemy"
        and _value(state, "role") == "target"
        and _is_alive(state)
    ]
    for friendly in states.values():
        if (
            _value(friendly, "side") != "friendly"
            or _value(friendly, "role") != "striker"
            or not _is_alive(friendly)
        ):
            continue
        friendly_platform = _value(friendly, "platform")
        target_platforms = tuple(legal.get(friendly_platform, ()))
        if any(_value(target, "platform") in target_platforms for target in targets):
            return True
    return False


def evaluate_termination(
    states: object,
    time_s: float,
    config: object,
) -> RunResult | None:
    """按 invalid → success → no_legal_pursuit → timeout 裁决当前快照。"""

    now = _finite_float(time_s, "time_s")
    mapping = _state_mapping(states)
    remaining_targets, exited_friendlies = _result_lists(mapping)
    diagnostics = _invalid_diagnostics(mapping, config)
    if diagnostics:
        return RunResult(
            termination="invalid",
            end_time_s=now,
            t_all_s=None,
            remaining_targets=remaining_targets,
            exited_friendlies=exited_friendlies,
            diagnostics=diagnostics,
        )
    if not remaining_targets:
        return RunResult(
            termination="success",
            end_time_s=now,
            t_all_s=now,
            remaining_targets=(),
            exited_friendlies=exited_friendlies,
        )
    if not _has_legal_pursuit(mapping, config):
        return RunResult(
            termination="no_legal_pursuit",
            end_time_s=now,
            t_all_s=None,
            remaining_targets=remaining_targets,
            exited_friendlies=exited_friendlies,
        )
    duration = _finite_float(_config_value(config, "duration_s", 600.0), "config.duration_s")
    if now >= duration:
        return RunResult(
            termination="timeout",
            end_time_s=now,
            t_all_s=None,
            remaining_targets=remaining_targets,
            exited_friendlies=exited_friendlies,
        )
    return None


__all__ = (
    "CollisionEvent",
    "InvalidRunEvent",
    "RunResult",
    "first_point_contact",
    "collect_enemy_collisions",
    "apply_collision_events",
    "cylinder_intrusions",
    "evaluate_termination",
)
