"""第三章预实验所用的敌方目标真值运动学模型。

本文件只负责生成连续真值轨迹和记录约束核验信息；不包含量测噪声或任何滤波器。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


EPSILON = 1e-10


@dataclass(frozen=True)
class UavLimits:
    """敌方多旋翼预实验的暂定运动学边界。"""

    max_horizontal_speed: float = 22.0
    max_climb_speed: float = 7.0
    max_descent_speed: float = 6.0
    max_total_acceleration: float = 5.0
    max_chi_rate: float = math.radians(12.0)


@dataclass(frozen=True)
class UavState:
    """无人机真值状态：位置、速度大小、水平航迹角和航迹倾角。"""

    x: float
    y: float
    z: float
    speed: float
    chi: float
    gamma: float


@dataclass(frozen=True)
class UavControl:
    """无人机请求控制：沿航迹加速度、水平转弯率、航迹倾角变化率。"""

    acceleration: float
    chi_rate: float
    gamma_rate: float


@dataclass(frozen=True)
class UsvLimits:
    """敌方无人船预实验的暂定运动学边界。"""

    max_forward_speed: float = 20.0
    max_total_acceleration: float = 2.0
    max_turn_rate: float = 0.10


@dataclass(frozen=True)
class UsvState:
    """无人船真值状态：平面位置、正向速度大小和船体航向。"""

    x: float
    y: float
    speed: float
    psi: float


@dataclass(frozen=True)
class UsvControl:
    """无人船请求控制：前向加速度和连续转弯率。"""

    acceleration: float
    turn_rate: float


def wrap_angle(angle: float) -> float:
    """将角度归一化到 [-pi, pi)。"""

    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def uav_velocity(state: UavState) -> np.ndarray:
    """将无人机的速度大小和航迹方向换算为世界坐标系速度。"""

    horizontal_speed = state.speed * math.cos(state.gamma)
    return np.array(
        [
            horizontal_speed * math.cos(state.chi),
            horizontal_speed * math.sin(state.chi),
            state.speed * math.sin(state.gamma),
        ],
        dtype=float,
    )


def usv_velocity(state: UsvState) -> np.ndarray:
    """将无人船正向速度和航向换算为世界坐标系二维速度。"""

    return np.array(
        [state.speed * math.cos(state.psi), state.speed * math.sin(state.psi)],
        dtype=float,
    )


def _project_uav_velocity(velocity: np.ndarray, limits: UavLimits) -> np.ndarray:
    """把速度投影到水平、爬升和下降速度的允许集合。"""

    projected = np.asarray(velocity, dtype=float).copy()
    horizontal_norm = float(np.linalg.norm(projected[:2]))
    if horizontal_norm > limits.max_horizontal_speed:
        projected[:2] *= limits.max_horizontal_speed / horizontal_norm
    projected[2] = _clip(
        float(projected[2]), -limits.max_descent_speed, limits.max_climb_speed
    )
    return projected


def _uav_control_acceleration(
    state: UavState, acceleration: float, chi_rate: float, gamma_rate: float
) -> float:
    """计算三项控制共同产生的瞬时三维加速度大小。"""

    horizontal_speed = state.speed * math.cos(state.gamma)
    return math.sqrt(
        acceleration**2
        + (state.speed * gamma_rate) ** 2
        + (horizontal_speed * chi_rate) ** 2
    )


def _uav_velocity_derivative(
    state: UavState, acceleration: float, chi_rate: float, gamma_rate: float
) -> np.ndarray:
    """依据局部运动学关系得到世界系速度变化率。"""

    cos_gamma = math.cos(state.gamma)
    sin_gamma = math.sin(state.gamma)
    cos_chi = math.cos(state.chi)
    sin_chi = math.sin(state.chi)

    along_track = np.array(
        [cos_gamma * cos_chi, cos_gamma * sin_chi, sin_gamma], dtype=float
    )
    gamma_direction = np.array(
        [-sin_gamma * cos_chi, -sin_gamma * sin_chi, cos_gamma], dtype=float
    )
    chi_direction = np.array([-sin_chi, cos_chi, 0.0], dtype=float)

    return (
        acceleration * along_track
        + state.speed * gamma_rate * gamma_direction
        + state.speed * cos_gamma * chi_rate * chi_direction
    )


def _uav_candidate_velocity(
    state: UavState,
    acceleration: float,
    chi_rate: float,
    gamma_rate: float,
    dt: float,
    limits: UavLimits,
) -> np.ndarray:
    current_velocity = uav_velocity(state)
    candidate_velocity = current_velocity + _uav_velocity_derivative(
        state, acceleration, chi_rate, gamma_rate
    ) * dt
    return _project_uav_velocity(candidate_velocity, limits)


def _uav_state_from_velocity(
    x: float, y: float, z: float, velocity: np.ndarray
) -> UavState:
    horizontal_speed = float(np.linalg.norm(velocity[:2]))
    speed = float(np.linalg.norm(velocity))
    gamma = math.atan2(float(velocity[2]), horizontal_speed) if speed > EPSILON else 0.0
    chi = (
        math.atan2(float(velocity[1]), float(velocity[0]))
        if horizontal_speed > EPSILON
        else 0.0
    )
    return UavState(x, y, z, speed, wrap_angle(chi), gamma)


def advance_uav(
    state: UavState,
    request: UavControl,
    dt: float,
    limits: UavLimits = UavLimits(),
) -> tuple[UavState, dict[str, float | bool]]:
    """推进一个时间步，并按共同机动预算缩放实际执行控制。"""

    bounded_chi_rate = _clip(request.chi_rate, -limits.max_chi_rate, limits.max_chi_rate)
    control_acceleration = _uav_control_acceleration(
        state, request.acceleration, bounded_chi_rate, request.gamma_rate
    )
    control_scale = (
        min(1.0, limits.max_total_acceleration / control_acceleration)
        if control_acceleration > EPSILON
        else 1.0
    )
    executed_acceleration = request.acceleration * control_scale
    executed_chi_rate = bounded_chi_rate * control_scale
    executed_gamma_rate = request.gamma_rate * control_scale

    current_velocity = uav_velocity(state)
    next_velocity = _uav_candidate_velocity(
        state,
        executed_acceleration,
        executed_chi_rate,
        executed_gamma_rate,
        dt,
        limits,
    )
    world_acceleration = float(np.linalg.norm(next_velocity - current_velocity) / dt)

    # 数值积分与速度投影叠加时，最后用统一缩放保证有限差分加速度也不越界。
    world_scale = 1.0
    if world_acceleration > limits.max_total_acceleration + EPSILON:
        lower, upper = 0.0, 1.0
        for _ in range(60):
            middle = (lower + upper) / 2.0
            candidate = _uav_candidate_velocity(
                state,
                executed_acceleration * middle,
                executed_chi_rate * middle,
                executed_gamma_rate * middle,
                dt,
                limits,
            )
            candidate_acceleration = float(
                np.linalg.norm(candidate - current_velocity) / dt
            )
            if candidate_acceleration <= limits.max_total_acceleration:
                lower = middle
            else:
                upper = middle
        world_scale = lower
        executed_acceleration *= world_scale
        executed_chi_rate *= world_scale
        executed_gamma_rate *= world_scale
        next_velocity = _uav_candidate_velocity(
            state,
            executed_acceleration,
            executed_chi_rate,
            executed_gamma_rate,
            dt,
            limits,
        )
        world_acceleration = float(np.linalg.norm(next_velocity - current_velocity) / dt)

    next_x = state.x + float(next_velocity[0]) * dt
    next_y = state.y + float(next_velocity[1]) * dt
    next_z = state.z + float(next_velocity[2]) * dt
    next_state = _uav_state_from_velocity(next_x, next_y, next_z, next_velocity)

    horizontal_speed = float(np.linalg.norm(next_velocity[:2]))
    climb_speed = max(float(next_velocity[2]), 0.0)
    descent_speed = max(-float(next_velocity[2]), 0.0)
    executed_control_acceleration = _uav_control_acceleration(
        state, executed_acceleration, executed_chi_rate, executed_gamma_rate
    )
    horizontal_speed_ok = horizontal_speed <= limits.max_horizontal_speed + EPSILON
    climb_speed_ok = climb_speed <= limits.max_climb_speed + EPSILON
    descent_speed_ok = descent_speed <= limits.max_descent_speed + EPSILON
    turn_rate_ok = abs(executed_chi_rate) <= limits.max_chi_rate + EPSILON
    control_acceleration_ok = (
        executed_control_acceleration <= limits.max_total_acceleration + EPSILON
    )
    world_acceleration_ok = world_acceleration <= limits.max_total_acceleration + EPSILON
    all_constraints_ok = all(
        (
            horizontal_speed_ok,
            climb_speed_ok,
            descent_speed_ok,
            turn_rate_ok,
            control_acceleration_ok,
            world_acceleration_ok,
        )
    )

    return next_state, {
        "requested_acceleration_mps2": request.acceleration,
        "requested_chi_rate_radps": request.chi_rate,
        "requested_gamma_rate_radps": request.gamma_rate,
        "executed_acceleration_mps2": executed_acceleration,
        "executed_chi_rate_radps": executed_chi_rate,
        "executed_gamma_rate_radps": executed_gamma_rate,
        "requested_control_accel_mps2": control_acceleration,
        "executed_control_accel_mps2": executed_control_acceleration,
        "world_accel_mps2": world_acceleration,
        "horizontal_speed_mps": horizontal_speed,
        "climb_speed_mps": climb_speed,
        "descent_speed_mps": descent_speed,
        "vx_mps": float(next_velocity[0]),
        "vy_mps": float(next_velocity[1]),
        "vz_mps": float(next_velocity[2]),
        "control_scale": control_scale * world_scale,
        "horizontal_speed_ok": horizontal_speed_ok,
        "climb_speed_ok": climb_speed_ok,
        "descent_speed_ok": descent_speed_ok,
        "turn_rate_ok": turn_rate_ok,
        "control_acceleration_ok": control_acceleration_ok,
        "world_acceleration_ok": world_acceleration_ok,
        "all_constraints_ok": all_constraints_ok,
    }


def _usv_control_acceleration(
    state: UsvState, acceleration: float, turn_rate: float
) -> float:
    """计算前向加速和连续转弯共同产生的平面加速度。"""

    return math.hypot(acceleration, state.speed * turn_rate)


def _usv_candidate(
    state: UsvState,
    acceleration: float,
    turn_rate: float,
    dt: float,
    limits: UsvLimits,
) -> tuple[float, float, np.ndarray]:
    next_speed = _clip(
        state.speed + acceleration * dt, 0.0, limits.max_forward_speed
    )
    next_psi = wrap_angle(state.psi + turn_rate * dt)
    next_velocity = np.array(
        [next_speed * math.cos(next_psi), next_speed * math.sin(next_psi)],
        dtype=float,
    )
    return next_speed, next_psi, next_velocity


def advance_usv(
    state: UsvState,
    request: UsvControl,
    dt: float,
    limits: UsvLimits = UsvLimits(),
) -> tuple[UsvState, dict[str, float | bool]]:
    """推进一个无人船时间步，并共享前向加速与转弯的机动预算。"""

    bounded_turn_rate = _clip(
        request.turn_rate, -limits.max_turn_rate, limits.max_turn_rate
    )
    requested_control_acceleration = _usv_control_acceleration(
        state, request.acceleration, bounded_turn_rate
    )
    control_scale = (
        min(1.0, limits.max_total_acceleration / requested_control_acceleration)
        if requested_control_acceleration > EPSILON
        else 1.0
    )
    executed_acceleration = request.acceleration * control_scale
    executed_turn_rate = bounded_turn_rate * control_scale

    current_velocity = usv_velocity(state)
    next_speed, next_psi, next_velocity = _usv_candidate(
        state, executed_acceleration, executed_turn_rate, dt, limits
    )
    world_acceleration = float(np.linalg.norm(next_velocity - current_velocity) / dt)

    # 与无人机相同，确保离散步长下的世界系有限差分加速度也不越界。
    world_scale = 1.0
    if world_acceleration > limits.max_total_acceleration + EPSILON:
        lower, upper = 0.0, 1.0
        for _ in range(60):
            middle = (lower + upper) / 2.0
            _speed, _psi, candidate_velocity = _usv_candidate(
                state,
                executed_acceleration * middle,
                executed_turn_rate * middle,
                dt,
                limits,
            )
            candidate_acceleration = float(
                np.linalg.norm(candidate_velocity - current_velocity) / dt
            )
            if candidate_acceleration <= limits.max_total_acceleration:
                lower = middle
            else:
                upper = middle
        world_scale = lower
        executed_acceleration *= world_scale
        executed_turn_rate *= world_scale
        next_speed, next_psi, next_velocity = _usv_candidate(
            state, executed_acceleration, executed_turn_rate, dt, limits
        )
        world_acceleration = float(np.linalg.norm(next_velocity - current_velocity) / dt)

    next_state = UsvState(
        state.x + float(next_velocity[0]) * dt,
        state.y + float(next_velocity[1]) * dt,
        next_speed,
        next_psi,
    )
    executed_control_acceleration = _usv_control_acceleration(
        state, executed_acceleration, executed_turn_rate
    )
    speed_ok = 0.0 <= next_speed <= limits.max_forward_speed + EPSILON
    forward_motion_ok = next_speed >= 0.0
    turn_rate_ok = abs(executed_turn_rate) <= limits.max_turn_rate + EPSILON
    control_acceleration_ok = (
        executed_control_acceleration <= limits.max_total_acceleration + EPSILON
    )
    world_acceleration_ok = world_acceleration <= limits.max_total_acceleration + EPSILON
    all_constraints_ok = all(
        (
            speed_ok,
            forward_motion_ok,
            turn_rate_ok,
            control_acceleration_ok,
            world_acceleration_ok,
        )
    )

    return next_state, {
        "requested_acceleration_mps2": request.acceleration,
        "requested_turn_rate_radps": request.turn_rate,
        "executed_acceleration_mps2": executed_acceleration,
        "executed_turn_rate_radps": executed_turn_rate,
        "requested_control_accel_mps2": requested_control_acceleration,
        "executed_control_accel_mps2": executed_control_acceleration,
        "world_accel_mps2": world_acceleration,
        "speed_mps": next_speed,
        "vx_mps": float(next_velocity[0]),
        "vy_mps": float(next_velocity[1]),
        "control_scale": control_scale * world_scale,
        "speed_ok": speed_ok,
        "forward_motion_ok": forward_motion_ok,
        "turn_rate_ok": turn_rate_ok,
        "control_acceleration_ok": control_acceleration_ok,
        "world_acceleration_ok": world_acceleration_ok,
        "all_constraints_ok": all_constraints_ok,
    }
