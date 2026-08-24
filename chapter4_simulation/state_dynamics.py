"""第四章真值状态、机体系限幅与跨介质连续运动。

本模块只负责把地图系制导方向转换为符合机体系能力包的真值运动。它不读取
滤波器状态，不做任务分配、路径规划或碰撞处理；这些职责由后续 Task 提供。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias

import numpy as np

from chapter3_trajectory_prototype import body_frame_kinematics as kinematics
from chapter3_trajectory_prototype.body_frame_kinematics import UavBodyState, UsvBodyState
from chapter4_simulation.scenario import (
    Medium,
    Platform,
    Role,
    ScenarioConfig,
    Side,
    UnitSpec,
    UavMotionLimits,
    UsvMotionLimits,
)


_EPS = 1e-10
_CROSSING_TOLERANCE_S = 1e-7
_DAMPING_GAIN = 2.25
_TAU_S = 1.0
_PLANAR_CONTRACT_MARGIN = 1e-5
Array3: TypeAlias = np.ndarray


def _finite_float(value: object, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _finite_vector(value: Sequence[object] | np.ndarray, length: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array.copy()


def _readonly_array(value: np.ndarray) -> np.ndarray:
    copied = np.asarray(value, dtype=float).copy()
    copied.setflags(write=False)
    return copied


def _freeze_uav_state(state: UavBodyState) -> UavBodyState:
    for name in (
        "position_w_m",
        "quaternion_wb",
        "velocity_b_mps",
        "omega_b_radps",
        "acceleration_b_mps2",
        "angular_acceleration_b_radps2",
    ):
        object.__setattr__(state, name, _readonly_array(getattr(state, name)))
    return state


@dataclass(frozen=True, slots=True)
class TruthState:
    """一个单位的隐藏真值状态；UAV／USV 状态恰有一个非空。"""

    unit_id: str
    side: Side
    platform: Platform
    role: Role
    group_id: str | None
    uav_state: UavBodyState | None
    usv_state: UsvBodyState | None
    alive: bool
    time_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.unit_id:
            raise ValueError("unit_id must not be empty")
        if self.side not in ("friendly", "enemy"):
            raise ValueError(f"unsupported side: {self.side!r}")
        if self.platform not in ("uav", "usv"):
            raise ValueError(f"unsupported platform: {self.platform!r}")
        if self.role not in ("scout", "striker", "target"):
            raise ValueError(f"unsupported role: {self.role!r}")
        if not isinstance(self.alive, bool):
            raise TypeError("alive must be bool")
        object.__setattr__(self, "time_s", _finite_float(self.time_s, "time_s"))
        if (self.uav_state is None) == (self.usv_state is None):
            raise ValueError("exactly one of uav_state and usv_state must be non-None")
        if self.platform == "uav" and self.uav_state is None:
            raise ValueError("UAV TruthState requires uav_state")
        if self.platform == "usv" and self.usv_state is None:
            raise ValueError("USV TruthState requires usv_state")
        if self.uav_state is not None:
            object.__setattr__(self, "uav_state", _freeze_uav_state(self.uav_state))


@dataclass(frozen=True, slots=True)
class WorldState:
    """不可变世界快照；事件更新应通过构造新对象完成。"""

    states: Mapping[str, TruthState]

    def __post_init__(self) -> None:
        copied = dict(self.states)
        for unit_id, state in copied.items():
            if unit_id != state.unit_id:
                raise ValueError("WorldState mapping key must match TruthState.unit_id")
        object.__setattr__(self, "states", MappingProxyType(copied))


@dataclass(frozen=True, slots=True)
class GuidanceCommand:
    """地图系期望方向和速度比例；方向允许为零向量以表示安全减速。"""

    desired_world_direction: tuple[float, float, float]
    desired_speed_fraction: float

    def __post_init__(self) -> None:
        direction = _finite_vector(self.desired_world_direction, 3, "desired_world_direction")
        fraction = _finite_float(self.desired_speed_fraction, "desired_speed_fraction")
        if fraction < 0.0 or fraction > 1.0:
            raise ValueError("desired_speed_fraction must be in [0, 1]")
        object.__setattr__(self, "desired_world_direction", tuple(float(v) for v in direction))
        object.__setattr__(self, "desired_speed_fraction", fraction)


def truth_state_from_unit_spec(unit: UnitSpec) -> TruthState:
    """由 Task 1 的固定单位描述创建零初始速度真值状态。"""

    if unit.platform == "uav":
        body = UavBodyState(
            position_w_m=np.asarray(unit.initial_position_m, dtype=float),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.asarray(unit.initial_velocity_mps, dtype=float),
            omega_b_radps=np.asarray(unit.initial_angular_velocity_radps, dtype=float),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        return TruthState(
            unit.unit_id,
            unit.side,
            unit.platform,
            unit.role,
            unit.initial_group_id,
            body,
            None,
            True,
        )
    body = UsvBodyState(
        x_m=unit.initial_position_m[0],
        y_m=unit.initial_position_m[1],
        psi_rad=0.0,
        u_mps=unit.initial_velocity_mps[0],
        r_radps=unit.initial_angular_velocity_radps[2],
        a_u_mps2=0.0,
        alpha_r_radps2=0.0,
    )
    return TruthState(
        unit.unit_id,
        unit.side,
        unit.platform,
        unit.role,
        unit.initial_group_id,
        None,
        body,
        True,
    )


def world_position(state: TruthState) -> np.ndarray:
    if state.uav_state is not None:
        return np.asarray(state.uav_state.position_w_m, dtype=float).copy()
    assert state.usv_state is not None
    return np.array([state.usv_state.x_m, state.usv_state.y_m, 0.0], dtype=float)


def world_velocity(state: TruthState) -> np.ndarray:
    if state.uav_state is not None:
        return kinematics.uav_world_velocity(state.uav_state)
    assert state.usv_state is not None
    horizontal = kinematics.usv_world_velocity(state.usv_state)
    return np.array([horizontal[0], horizontal[1], 0.0], dtype=float)


def medium_of(state: TruthState) -> Literal["air", "underwater", "surface"]:
    if state.platform == "usv":
        return "surface"
    z_m = float(world_position(state)[2])
    if z_m > _EPS:
        return "air"
    if z_m < -_EPS:
        return "underwater"
    return "surface"


def _normalised_direction(command: GuidanceCommand) -> np.ndarray:
    direction = np.asarray(command.desired_world_direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= _EPS:
        return np.zeros(3, dtype=float)
    return direction / norm


def _project_ellipse(u_mps: float, w_mps: float, u_max: float, w_max: float) -> tuple[float, float]:
    if u_max <= 0.0 or w_max <= 0.0:
        return (0.0, 0.0)
    scale = math.sqrt((u_mps / u_max) ** 2 + (w_mps / w_max) ** 2)
    if scale > 1.0:
        u_mps /= scale
        w_mps /= scale
    return (u_mps, w_mps)


def _project_norm_axes(values: np.ndarray, axis_limits: np.ndarray, norm_limit: float) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), -axis_limits, axis_limits)
    norm = float(np.linalg.norm(clipped))
    if norm > norm_limit > 0.0:
        clipped = clipped * (norm_limit / norm)
    elif norm_limit <= 0.0:
        clipped = np.zeros_like(clipped)
    return clipped


def _limit_angular_step_to_rate_ellipse(
    omega_b_radps: np.ndarray,
    angular_acceleration_b_radps2: np.ndarray,
    limits: UavMotionLimits,
    dt_s: float,
) -> np.ndarray:
    """限制本步角速度增量，使下一状态落在 q/r 共享椭圆内。"""

    current = np.asarray(omega_b_radps[1:3], dtype=float)
    delta = np.asarray(angular_acceleration_b_radps2[1:3], dtype=float) * dt_s
    q_limit = limits.q_abs_max_radps
    r_limit = limits.r_abs_max_radps
    current_budget = math.hypot(float(current[0] / q_limit), float(current[1] / r_limit))
    candidate = current + delta
    candidate_budget = math.hypot(float(candidate[0] / q_limit), float(candidate[1] / r_limit))
    if candidate_budget <= 1.0 + 1e-12 or current_budget > 1.0 + 1e-12:
        return angular_acceleration_b_radps2
    scaled_delta_q = float(delta[0] / q_limit)
    scaled_delta_r = float(delta[1] / r_limit)
    scaled_current_q = float(current[0] / q_limit)
    scaled_current_r = float(current[1] / r_limit)
    a = scaled_delta_q**2 + scaled_delta_r**2
    b = 2.0 * (scaled_current_q * scaled_delta_q + scaled_current_r * scaled_delta_r)
    c = current_budget**2 - 1.0
    if a <= _EPS:
        return angular_acceleration_b_radps2
    discriminant = max(0.0, b * b - 4.0 * a * c)
    beta = (-b + math.sqrt(discriminant)) / (2.0 * a)
    beta = float(np.clip(beta, 0.0, 1.0))
    limited = np.asarray(angular_acceleration_b_radps2, dtype=float).copy()
    limited[1:3] *= beta
    return limited


def _uav_acceleration_and_angular_acceleration(
    state: TruthState,
    guidance: GuidanceCommand,
    limits: UavMotionLimits,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    assert state.uav_state is not None
    body = state.uav_state
    direction_w = _normalised_direction(guidance)
    fraction = guidance.desired_speed_fraction
    if float(np.linalg.norm(direction_w)) <= _EPS or fraction <= _EPS:
        u_target, w_target = 0.0, 0.0
    else:
        direction_b = kinematics.rotation_matrix_wb(body.quaternion_wb).T @ direction_w
        forward = max(float(direction_b[0]), 0.0)
        u_target, w_target = _project_ellipse(
            limits.u_max_mps * fraction * forward,
            limits.w_abs_max_mps * fraction * float(direction_b[2]),
            limits.u_max_mps,
            limits.w_abs_max_mps,
        )
        horizontal_norm = math.hypot(float(direction_b[0]), float(direction_b[1]))
        yaw_error = math.atan2(float(direction_b[1]), float(direction_b[0]))
        if float(direction_b[0]) < 0.0 and abs(float(direction_b[1])) <= _EPS:
            yaw_error = math.pi
        pitch_error = math.atan2(float(direction_b[2]), max(horizontal_norm, _EPS))
    if float(np.linalg.norm(direction_w)) <= _EPS or fraction <= _EPS:
        yaw_error = 0.0
        pitch_error = 0.0
    q_target = float(np.clip(pitch_error / _TAU_S, -limits.q_abs_max_radps, limits.q_abs_max_radps))
    r_target = float(np.clip(yaw_error / _TAU_S, -limits.r_abs_max_radps, limits.r_abs_max_radps))
    if direction_w[0] < -_EPS and abs(direction_w[1]) <= _EPS and abs(direction_w[2]) <= _EPS:
        r_target = limits.r_abs_max_radps
    q_target, r_target = _project_ellipse(
        q_target,
        r_target,
        limits.q_abs_max_radps,
        limits.r_abs_max_radps,
    )

    current_u, _, current_w = body.velocity_b_mps
    target_velocity = np.array([u_target, 0.0, w_target], dtype=float)
    desired_acceleration = (target_velocity - body.velocity_b_mps) / dt_s
    acceleration = _project_norm_axes(
        desired_acceleration,
        np.array([limits.u_acceleration_max_mps2, 0.0, limits.w_acceleration_max_mps2]),
        limits.linear_acceleration_max_mps2,
    )
    acceleration[1] = 0.0
    alpha_target = np.array(
        [0.0, q_target, r_target],
        dtype=float,
    )
    desired_alpha = (alpha_target - body.omega_b_radps) / dt_s
    angular_acceleration = _project_norm_axes(
        desired_alpha,
        np.array([0.0, limits.q_angular_acceleration_abs_max_radps2, limits.r_angular_acceleration_abs_max_radps2]),
        limits.angular_acceleration_max_radps2,
    )
    angular_acceleration[0] = 0.0
    angular_acceleration = _limit_angular_step_to_rate_ellipse(
        body.omega_b_radps,
        angular_acceleration,
        limits,
        dt_s,
    )
    # Valid inputs are never driven through u=0 into reverse flight.
    if current_u >= 0.0 and current_u + acceleration[0] * dt_s < 0.0:
        acceleration[0] = -current_u / dt_s
    return acceleration, angular_acceleration


def _uav_step(
    state: TruthState,
    guidance: GuidanceCommand,
    limits: UavMotionLimits,
    dt_s: float,
    *,
    allow_water_damping: bool,
) -> TruthState:
    assert state.uav_state is not None
    acceleration, angular_acceleration = _uav_acceleration_and_angular_acceleration(
        state, guidance, limits, dt_s
    )
    if allow_water_damping:
        u, _, w = state.uav_state.velocity_b_mps
        rho = math.sqrt((u / limits.u_max_mps) ** 2 + (w / limits.w_abs_max_mps) ** 2)
        if rho > 1.0 + _EPS and math.hypot(float(u), float(w)) > _EPS:
            damping = _DAMPING_GAIN * limits.linear_acceleration_max_mps2 * rho**2
            direction = np.array([float(u), float(w)], dtype=float)
            direction /= float(np.linalg.norm(direction))
            # 超出水下包络时，平方阻尼是该步的主制动力；不再叠加普通
            # 目标跟踪加速度，才能保持首版纯水平工况约 2.96 s 的锚点。
            acceleration = np.zeros(3, dtype=float)
            acceleration[0] = -damping * direction[0]
            acceleration[2] = -damping * direction[1]
            # 平方阻尼在包络边缘可能一步越过 rho=1。越过边缘的最后一个
            # 数值步不再允许留下“已回到包络内但加速度仍超常规上限”的状态；
            # 这里只降低该步阻尼，不瞬间截断速度，也不改变前面的阻尼规律。
            predicted_velocity = np.array(
                [float(u) + acceleration[0] * dt_s, float(w) + acceleration[2] * dt_s],
                dtype=float,
            )
            predicted_rho = math.sqrt(
                (predicted_velocity[0] / limits.u_max_mps) ** 2
                + (predicted_velocity[1] / limits.w_abs_max_mps) ** 2
            )
            acceleration_norm = float(np.linalg.norm(acceleration))
            if predicted_rho <= 1.0 + _EPS and acceleration_norm > limits.linear_acceleration_max_mps2:
                acceleration *= limits.linear_acceleration_max_mps2 / acceleration_norm
            if u >= 0.0 and u + acceleration[0] * dt_s < 0.0:
                acceleration[0] = -u / dt_s
    body_next = kinematics.propagate_uav_body_state(
        UavBodyState(
            position_w_m=np.asarray(state.uav_state.position_w_m),
            quaternion_wb=np.asarray(state.uav_state.quaternion_wb),
            velocity_b_mps=np.asarray(state.uav_state.velocity_b_mps),
            omega_b_radps=np.asarray(state.uav_state.omega_b_radps),
            acceleration_b_mps2=acceleration,
            angular_acceleration_b_radps2=angular_acceleration,
        ),
        dt_s=dt_s,
    )
    return TruthState(
        state.unit_id,
        state.side,
        state.platform,
        state.role,
        state.group_id,
        body_next,
        None,
        state.alive,
        state.time_s,
    )


def _usv_step(
    state: TruthState,
    guidance: GuidanceCommand,
    limits: UsvMotionLimits,
    dt_s: float,
) -> TruthState:
    assert state.usv_state is not None
    body = state.usv_state
    direction = _normalised_direction(guidance)
    horizontal_norm = math.hypot(float(direction[0]), float(direction[1]))
    if horizontal_norm <= _EPS or guidance.desired_speed_fraction <= _EPS:
        target_u = 0.0
        heading_error = 0.0
    else:
        desired_heading = math.atan2(float(direction[1]), float(direction[0]))
        heading_error = kinematics.wrap_angle(desired_heading - body.psi_rad)
        target_u = limits.u_max_mps * guidance.desired_speed_fraction * max(math.cos(heading_error), 0.0)
    target_r = float(np.clip(heading_error / _TAU_S, -limits.r_abs_max_radps, limits.r_abs_max_radps))
    a_u = float(np.clip((target_u - body.u_mps) / dt_s, -limits.linear_acceleration_max_mps2, limits.linear_acceleration_max_mps2))
    next_u = max(body.u_mps + a_u * dt_s, 0.0)
    max_r_by_lateral = limits.planar_acceleration_max_mps2 / max(next_u, _EPS)
    target_r = float(np.clip(target_r, -max_r_by_lateral, max_r_by_lateral))
    alpha = float(np.clip((target_r - body.r_radps) / dt_s, -limits.angular_acceleration_max_radps2, limits.angular_acceleration_max_radps2))
    next_r = body.r_radps + alpha * dt_s
    lateral = next_u * next_r
    planar_norm = math.hypot(a_u, lateral)
    planar_limit = max(limits.planar_acceleration_max_mps2 - _PLANAR_CONTRACT_MARGIN, 0.0)
    for _ in range(64):
        next_u = max(body.u_mps + a_u * dt_s, 0.0)
        lateral = next_u * next_r
        planar_norm = math.hypot(a_u, lateral)
        if planar_norm <= planar_limit + 1e-12:
            break
        if planar_limit <= 0.0:
            a_u = 0.0
            break
        a_u *= planar_limit / planar_norm
    next_u = max(body.u_mps + a_u * dt_s, 0.0)
    lateral = next_u * next_r
    if abs(lateral) > planar_limit:
        next_r = math.copysign(planar_limit / max(next_u, _EPS), next_r)
        alpha = float(np.clip((next_r - body.r_radps) / dt_s, -limits.angular_acceleration_max_radps2, limits.angular_acceleration_max_radps2))
    body_next = kinematics.propagate_usv_body_state(
        UsvBodyState(
            x_m=body.x_m,
            y_m=body.y_m,
            psi_rad=body.psi_rad,
            u_mps=body.u_mps,
            r_radps=body.r_radps,
            a_u_mps2=a_u,
            alpha_r_radps2=alpha,
        ),
        dt_s=dt_s,
    )
    return TruthState(
        state.unit_id,
        state.side,
        state.platform,
        state.role,
        state.group_id,
        None,
        body_next,
        state.alive,
        state.time_s,
    )


def body_limited_command(
    state: TruthState,
    guidance: GuidanceCommand,
    limits: UavMotionLimits | UsvMotionLimits,
    dt_s: float,
) -> TruthState:
    """执行一个不跨介质的受限机体系运动步。"""

    dt = _finite_float(dt_s, "dt_s")
    if dt <= 0.0:
        raise ValueError("dt_s must be positive")
    if state.platform == "uav":
        if not isinstance(limits, UavMotionLimits):
            raise TypeError("UAV requires UavMotionLimits")
        return dataclass_replace_time(
            _uav_step(state, guidance, limits, dt, allow_water_damping=False),
            state.time_s + dt,
        )
    if not isinstance(limits, UsvMotionLimits):
        raise TypeError("USV requires UsvMotionLimits")
    return dataclass_replace_time(_usv_step(state, guidance, limits, dt), state.time_s + dt)


def _uav_medium(state: TruthState) -> Literal["air", "underwater"]:
    medium = medium_of(state)
    if medium == "underwater":
        return "underwater"
    if medium == "air":
        return "air"
    return "underwater" if world_velocity(state)[2] < 0.0 else "air"


def _uav_limits(config: ScenarioConfig, state: TruthState, medium: Literal["air", "underwater"]) -> UavMotionLimits:
    return config.uav_motion_limits[(state.side, medium)]


def _uav_step_for_medium(
    state: TruthState,
    guidance: GuidanceCommand,
    config: ScenarioConfig,
    medium: Literal["air", "underwater"],
    dt_s: float,
    *,
    allow_water_damping: bool,
) -> TruthState:
    return _uav_step(
        state,
        guidance,
        _uav_limits(config, state, medium),
        dt_s,
        allow_water_damping=allow_water_damping and medium == "underwater",
    )


def _crosses_surface(z0: float, z1: float) -> bool:
    return (z0 > _EPS and z1 < -_EPS) or (z0 < -_EPS and z1 > _EPS)


def _find_surface_time(
    state: TruthState,
    guidance: GuidanceCommand,
    config: ScenarioConfig,
    medium: Literal["air", "underwater"],
    dt_s: float,
) -> float:
    low, high = 0.0, dt_s
    z_low = float(world_position(state)[2])
    z_high = float(world_position(_uav_step_for_medium(state, guidance, config, medium, dt_s, allow_water_damping=False))[2])
    if abs(z_low) <= _EPS:
        return 0.0
    for _ in range(60):
        if high - low <= _CROSSING_TOLERANCE_S:
            break
        middle = 0.5 * (low + high)
        z_middle = float(world_position(_uav_step_for_medium(state, guidance, config, medium, middle, allow_water_damping=False))[2])
        if (z_low > 0.0 and z_middle >= 0.0) or (z_low < 0.0 and z_middle <= 0.0):
            low = middle
            z_low = z_middle
        else:
            high = middle
            z_high = z_middle
    return 0.5 * (low + high)


def propagate_truth_state(
    state: TruthState,
    guidance: GuidanceCommand,
    config: ScenarioConfig,
    dt_s: float,
) -> TruthState:
    """传播一个时间步；无人机穿越水面时拆成界面前后两个子步。"""

    dt = _finite_float(dt_s, "dt_s")
    if dt <= 0.0:
        raise ValueError("dt_s must be positive")
    if not state.alive:
        return dataclass_replace_time(state, state.time_s + dt)
    if state.platform == "usv":
        next_state = _usv_step(state, guidance, config.usv_motion_limits[state.side], dt)
        return dataclass_replace_time(next_state, state.time_s + dt)

    medium = _uav_medium(state)
    predicted = _uav_step_for_medium(state, guidance, config, medium, dt, allow_water_damping=True)
    z0 = float(world_position(state)[2])
    z1 = float(world_position(predicted)[2])
    starts_on_surface = abs(z0) <= _EPS
    enters_water_from_surface = starts_on_surface and z1 < -_EPS
    leaves_water_from_surface = starts_on_surface and z1 > _EPS and medium == "underwater"
    if not _crosses_surface(z0, z1) and not enters_water_from_surface and not leaves_water_from_surface:
        return dataclass_replace_time(predicted, state.time_s + dt)

    if starts_on_surface:
        next_medium: Literal["air", "underwater"] = "underwater" if z1 < 0.0 else "air"
        surface_state = _uav_step_for_medium(
            state,
            guidance,
            config,
            next_medium,
            dt,
            allow_water_damping=True,
        )
        return dataclass_replace_time(surface_state, state.time_s + dt)

    crossing_dt = _find_surface_time(state, guidance, config, medium, dt)
    if crossing_dt <= _EPS or dt - crossing_dt <= _EPS:
        return dataclass_replace_time(predicted, state.time_s + dt)
    at_surface = _uav_step_for_medium(state, guidance, config, medium, crossing_dt, allow_water_damping=False)
    surface_body = np.asarray(at_surface.uav_state.position_w_m, dtype=float).copy()
    surface_body[2] = 0.0
    at_surface = dataclass_replace(
        at_surface,
        uav_state=UavBodyState(
            position_w_m=surface_body,
            quaternion_wb=np.asarray(at_surface.uav_state.quaternion_wb),
            velocity_b_mps=np.asarray(at_surface.uav_state.velocity_b_mps),
            omega_b_radps=np.asarray(at_surface.uav_state.omega_b_radps),
            acceleration_b_mps2=np.asarray(at_surface.uav_state.acceleration_b_mps2),
            angular_acceleration_b_radps2=np.asarray(at_surface.uav_state.angular_acceleration_b_radps2),
        ),
    )
    next_medium: Literal["air", "underwater"] = "underwater" if z1 < 0.0 else "air"
    remaining = dt - crossing_dt
    final_state = _uav_step_for_medium(
        at_surface,
        guidance,
        config,
        next_medium,
        remaining,
        allow_water_damping=True,
    )
    return dataclass_replace_time(final_state, state.time_s + dt)


def dataclass_replace(state: TruthState, **changes: object) -> TruthState:
    """集中封装 TruthState 的替换，避免事件模块直接修改旧快照。"""

    from dataclasses import replace

    return replace(state, **changes)


def dataclass_replace_time(state: TruthState, time_s: float) -> TruthState:
    return dataclass_replace(state, time_s=time_s)


def _uav_contract_errors(state: TruthState, config: ScenarioConfig) -> list[str]:
    assert state.uav_state is not None
    body = state.uav_state
    errors: list[str] = []
    arrays = (
        ("position", body.position_w_m),
        ("quaternion", body.quaternion_wb),
        ("velocity", body.velocity_b_mps),
        ("omega", body.omega_b_radps),
        ("acceleration", body.acceleration_b_mps2),
        ("angular_acceleration", body.angular_acceleration_b_radps2),
    )
    for name, array in arrays:
        if not np.all(np.isfinite(array)):
            errors.append(f"{state.unit_id}.{name} contains non-finite values")
    q_norm = float(np.linalg.norm(body.quaternion_wb))
    if abs(q_norm - 1.0) > 1e-9:
        errors.append(f"{state.unit_id}.quaternion is not normalized")
    medium = _uav_medium(state)
    limits = _uav_limits(config, state, medium)
    u, v, w = body.velocity_b_mps
    speed_budget = (u / limits.u_max_mps) ** 2 + (w / limits.w_abs_max_mps) ** 2
    if u < -1e-9:
        errors.append(f"{state.unit_id}.u is negative")
    if abs(v) > 1e-9 or abs(body.omega_b_radps[0]) > 1e-9:
        errors.append(f"{state.unit_id} violates fixed v=p=0")
    damping_active = (
        medium == "underwater"
        and speed_budget > 1.0 + 1e-9
        and float(np.dot(body.velocity_b_mps[[0, 2]], body.acceleration_b_mps2[[0, 2]])) < -1e-9
    )
    if speed_budget > 1.0 + 1e-9 and not damping_active:
        errors.append(f"{state.unit_id} exceeds {medium} shared speed budget")
    acceleration_norm = float(np.linalg.norm(body.acceleration_b_mps2))
    allowed_acceleration = limits.linear_acceleration_max_mps2
    if medium == "underwater" and speed_budget > 1.0 + 1e-9:
        allowed_acceleration = _DAMPING_GAIN * limits.linear_acceleration_max_mps2 * speed_budget
    if not damping_active and acceleration_norm > allowed_acceleration + 1e-9:
        errors.append(f"{state.unit_id} exceeds linear acceleration contract")
    if not damping_active and np.any(
        np.abs(body.acceleration_b_mps2[[0, 2]])
        > np.array([limits.u_acceleration_max_mps2, limits.w_acceleration_max_mps2]) + 1e-9
    ):
        errors.append(f"{state.unit_id} exceeds linear axis acceleration contract")
    q, r = body.omega_b_radps[1], body.omega_b_radps[2]
    if abs(q) > limits.q_abs_max_radps + 1e-9 or abs(r) > limits.r_abs_max_radps + 1e-9:
        errors.append(f"{state.unit_id} exceeds angular-rate contract")
    if math.hypot(float(q / limits.q_abs_max_radps), float(r / limits.r_abs_max_radps)) > 1.0 + 1e-9:
        errors.append(f"{state.unit_id} exceeds shared angular-rate budget")
    alpha = body.angular_acceleration_b_radps2
    alpha_norm = float(np.linalg.norm(alpha))
    if alpha_norm > limits.angular_acceleration_max_radps2 + 1e-9:
        errors.append(f"{state.unit_id} exceeds angular acceleration contract")
    if abs(alpha[1]) > limits.q_angular_acceleration_abs_max_radps2 + 1e-9 or abs(alpha[2]) > limits.r_angular_acceleration_abs_max_radps2 + 1e-9:
        errors.append(f"{state.unit_id} exceeds angular axis acceleration contract")
    return errors


def _usv_contract_errors(state: TruthState, config: ScenarioConfig) -> list[str]:
    assert state.usv_state is not None
    body = state.usv_state
    limits = config.usv_motion_limits[state.side]
    errors: list[str] = []
    if body.u_mps < -1e-9:
        errors.append(f"{state.unit_id}.u is negative")
    if abs(body.u_mps) > limits.u_max_mps + 1e-9 or abs(body.r_radps) > limits.r_abs_max_radps + 1e-9:
        errors.append(f"{state.unit_id} exceeds USV speed or yaw-rate contract")
    if math.hypot(body.a_u_mps2, body.u_mps * body.r_radps) > limits.planar_acceleration_max_mps2 + 1e-9:
        errors.append(f"{state.unit_id} exceeds USV planar acceleration contract")
    if abs(body.alpha_r_radps2) > limits.angular_acceleration_max_radps2 + 1e-9:
        errors.append(f"{state.unit_id} exceeds USV angular acceleration contract")
    return errors


def state_contract_errors(state: TruthState, config: ScenarioConfig) -> tuple[str, ...]:
    """只报告已产生的非法状态；绝不在这里裁剪、修正或替换状态。"""

    errors: list[str] = []
    position = world_position(state)
    if not np.all(np.isfinite(position)):
        errors.append(f"{state.unit_id} world position is non-finite")
    if state.platform == "uav":
        errors.extend(_uav_contract_errors(state, config))
    else:
        errors.extend(_usv_contract_errors(state, config))
    return tuple(errors)


__all__ = [
    "TruthState",
    "WorldState",
    "GuidanceCommand",
    "truth_state_from_unit_spec",
    "body_limited_command",
    "propagate_truth_state",
    "world_position",
    "world_velocity",
    "medium_of",
    "state_contract_errors",
]
