"""第三章机体系真值运动学基础。

本模块只负责生成和核验隐藏真值：无人机采用 FLU（前、左、上）机体系与
标量在前的四元数；无人船是零侧滑的二维特例。这里的约束报告只指出越界，
绝不对状态或控制量做裁剪。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np


_VECTOR_TOLERANCE = 1e-12
_CONSTRAINT_COMPARISON_TOLERANCE = 1e-10


def _vector(value: np.ndarray | list[float] | tuple[float, ...], length: int, name: str) -> np.ndarray:
    """返回独立的有限浮点向量，防止外部数组在传播后被意外修改。"""

    array = np.asarray(value, dtype=float)
    if array.shape != (length,):
        raise ValueError(f"{name} 必须是长度为 {length} 的一维向量")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 不能包含非有限数值")
    return array.copy()


def _positive_dt(dt_s: float) -> float:
    dt = float(dt_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt_s 必须是有限正数")
    return dt


def _within_limits(value: float, lower: float, upper: float) -> bool:
    """只抵消积分舍入误差，不改变真值状态或控制量。"""

    return lower - _CONSTRAINT_COMPARISON_TOLERANCE <= value <= upper + _CONSTRAINT_COMPARISON_TOLERANCE


def _abs_within_limit(value: float, limit: float) -> bool:
    return abs(value) <= limit + _CONSTRAINT_COMPARISON_TOLERANCE


@dataclass(frozen=True)
class UavBodyState:
    """无人机的机体系运动学真值状态。"""

    position_w_m: np.ndarray
    quaternion_wb: np.ndarray
    velocity_b_mps: np.ndarray
    omega_b_radps: np.ndarray
    acceleration_b_mps2: np.ndarray
    angular_acceleration_b_radps2: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_w_m", _vector(self.position_w_m, 3, "position_w_m"))
        object.__setattr__(self, "quaternion_wb", _vector(self.quaternion_wb, 4, "quaternion_wb"))
        object.__setattr__(self, "velocity_b_mps", _vector(self.velocity_b_mps, 3, "velocity_b_mps"))
        object.__setattr__(self, "omega_b_radps", _vector(self.omega_b_radps, 3, "omega_b_radps"))
        object.__setattr__(
            self, "acceleration_b_mps2", _vector(self.acceleration_b_mps2, 3, "acceleration_b_mps2")
        )
        object.__setattr__(
            self,
            "angular_acceleration_b_radps2",
            _vector(self.angular_acceleration_b_radps2, 3, "angular_acceleration_b_radps2"),
        )


@dataclass(frozen=True)
class UsvBodyState:
    """零侧滑无人船的二维机体系运动学真值状态。"""

    x_m: float
    y_m: float
    psi_rad: float
    u_mps: float
    r_radps: float
    a_u_mps2: float
    alpha_r_radps2: float

    def __post_init__(self) -> None:
        for name in (
            "x_m",
            "y_m",
            "psi_rad",
            "u_mps",
            "r_radps",
            "a_u_mps2",
            "alpha_r_radps2",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} 必须是有限数值")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class UavBodyLimits:
    """无人机真值端的机体系核验边界，不是滤波器参数。"""

    u_min_mps: float = 0.0
    u_max_mps: float = 20.0
    v_abs_max_mps: float = _VECTOR_TOLERANCE
    w_min_mps: float = -4.0
    w_max_mps: float = 4.0
    speed_norm_max_mps: float = 21.0
    acceleration_axis_abs_max_mps2: float = 1.5
    acceleration_norm_max_mps2: float = 1.5
    p_abs_max_radps: float = _VECTOR_TOLERANCE
    q_abs_max_radps: float = math.radians(3.0)
    r_abs_max_radps: float = math.radians(9.0)
    omega_norm_max_radps: float = math.radians(9.0)
    alpha_p_abs_max_radps2: float = _VECTOR_TOLERANCE
    alpha_q_abs_max_radps2: float = math.radians(0.4)
    alpha_r_abs_max_radps2: float = math.radians(1.2)
    alpha_norm_max_radps2: float = math.radians(1.2)


@dataclass(frozen=True)
class UsvBodyLimits:
    """无人船真值端的机体系核验边界，不是滤波器参数。"""

    u_min_mps: float = 0.0
    u_max_mps: float = 20.0
    r_abs_max_radps: float = 0.10
    planar_acceleration_norm_max_mps2: float = 2.0
    alpha_r_abs_max_radps2: float = 0.020


@dataclass(frozen=True)
class ConstraintReport:
    """真值约束的只读核验结果。"""

    all_constraints_ok: bool
    checks: Mapping[str, bool]
    values: Mapping[str, float]


def normalize_quaternion(quaternion: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """将标量在前的四元数归一化；零范数输入没有物理意义，直接报错。"""

    q = _vector(quaternion, 4, "quaternion")
    norm = float(np.linalg.norm(q))
    if norm <= _VECTOR_TOLERANCE:
        raise ValueError("quaternion 不能是零向量")
    return q / norm


def quaternion_multiply(
    first: np.ndarray | list[float] | tuple[float, ...],
    second: np.ndarray | list[float] | tuple[float, ...],
) -> np.ndarray:
    """返回 Hamilton 积 ``first ⊗ second``，四元数分量顺序为 ``[w, x, y, z]``。"""

    q1 = _vector(first, 4, "first quaternion")
    q2 = _vector(second, 4, "second quaternion")
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def rotation_vector_to_quaternion(
    rotation_vector_rad: np.ndarray | list[float] | tuple[float, ...],
) -> np.ndarray:
    """将三维旋转向量转换为单位四元数，适合小姿态增量和任意有限转角。"""

    rotation_vector = _vector(rotation_vector_rad, 3, "rotation_vector_rad")
    angle = float(np.linalg.norm(rotation_vector))
    if angle <= 1e-10:
        # 小角度泰勒近似避免归一化时的除零，同时保持一阶角增量。
        return normalize_quaternion(
            np.array([1.0, 0.5 * rotation_vector[0], 0.5 * rotation_vector[1], 0.5 * rotation_vector[2]])
        )
    axis = rotation_vector / angle
    half_angle = 0.5 * angle
    return np.concatenate(([math.cos(half_angle)], axis * math.sin(half_angle)))


def rotation_matrix_wb(quaternion_wb: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """返回把机体系 FLU 向量转到世界系的 3×3 旋转矩阵。"""

    qw, qx, qy, qz = normalize_quaternion(quaternion_wb)
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )


def skew_symmetric(vector: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """返回满足 ``skew_symmetric(a) @ b == a × b`` 的矩阵。"""

    x, y, z = _vector(vector, 3, "vector")
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def wrap_angle(angle_rad: float) -> float:
    """把航向角规范到 ``[-π, π)``。"""

    angle = float(angle_rad)
    if not math.isfinite(angle):
        raise ValueError("angle_rad 必须是有限数值")
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def uav_world_velocity(state: UavBodyState) -> np.ndarray:
    """将无人机内部机体系速度转换为第三章对外使用的世界系线速度。"""

    return rotation_matrix_wb(state.quaternion_wb) @ state.velocity_b_mps


def usv_world_velocity(state: UsvBodyState) -> np.ndarray:
    """返回无人船在世界水平面的二维线速度。"""

    return np.array(
        [state.u_mps * math.cos(state.psi_rad), state.u_mps * math.sin(state.psi_rad)],
        dtype=float,
    )


def propagate_uav_body_state(state: UavBodyState, *, dt_s: float) -> UavBodyState:
    """按确认的简化机体系方程传播一个周期，不含 ``-ω×v`` 耦合项。"""

    dt = _positive_dt(dt_s)
    omega_mid = state.omega_b_radps + 0.5 * state.angular_acceleration_b_radps2 * dt
    midpoint_rotation_vector = (
        0.5 * state.omega_b_radps * dt
        + 0.125 * state.angular_acceleration_b_radps2 * dt**2
    )
    q_mid = normalize_quaternion(
        quaternion_multiply(
            state.quaternion_wb,
            rotation_vector_to_quaternion(midpoint_rotation_vector),
        )
    )
    displacement_b = state.velocity_b_mps * dt + 0.5 * state.acceleration_b_mps2 * dt**2
    q_next = normalize_quaternion(
        quaternion_multiply(
            state.quaternion_wb,
            rotation_vector_to_quaternion(omega_mid * dt),
        )
    )
    return UavBodyState(
        position_w_m=state.position_w_m + rotation_matrix_wb(q_mid) @ displacement_b,
        quaternion_wb=q_next,
        velocity_b_mps=state.velocity_b_mps + state.acceleration_b_mps2 * dt,
        omega_b_radps=state.omega_b_radps + state.angular_acceleration_b_radps2 * dt,
        acceleration_b_mps2=state.acceleration_b_mps2,
        angular_acceleration_b_radps2=state.angular_acceleration_b_radps2,
    )


def propagate_usv_body_state(state: UsvBodyState, *, dt_s: float) -> UsvBodyState:
    """按零侧滑无人船的中点速度、中点航向公式传播一个周期。"""

    dt = _positive_dt(dt_s)
    u_mid = state.u_mps + 0.5 * state.a_u_mps2 * dt
    psi_mid = state.psi_rad + 0.5 * state.r_radps * dt + 0.125 * state.alpha_r_radps2 * dt**2
    return UsvBodyState(
        x_m=state.x_m + u_mid * math.cos(psi_mid) * dt,
        y_m=state.y_m + u_mid * math.sin(psi_mid) * dt,
        psi_rad=wrap_angle(state.psi_rad + state.r_radps * dt + 0.5 * state.alpha_r_radps2 * dt**2),
        u_mps=state.u_mps + state.a_u_mps2 * dt,
        r_radps=state.r_radps + state.alpha_r_radps2 * dt,
        a_u_mps2=state.a_u_mps2,
        alpha_r_radps2=state.alpha_r_radps2,
    )


def uav_constraint_report(state: UavBodyState, limits: UavBodyLimits) -> ConstraintReport:
    """只核验无人机机体系真值边界；不改动 ``state`` 的任何字段。"""

    u, v, w = state.velocity_b_mps
    p, q, r = state.omega_b_radps
    a_u, a_v, a_w = state.acceleration_b_mps2
    alpha_p, alpha_q, alpha_r = state.angular_acceleration_b_radps2
    speed_norm = float(np.linalg.norm(state.velocity_b_mps))
    acceleration_norm = float(np.linalg.norm(state.acceleration_b_mps2))
    omega_norm = float(np.linalg.norm(state.omega_b_radps))
    alpha_norm = float(np.linalg.norm(state.angular_acceleration_b_radps2))
    checks = {
        "u_range": _within_limits(u, limits.u_min_mps, limits.u_max_mps),
        "v_zero": _abs_within_limit(v, limits.v_abs_max_mps),
        "w_range": _within_limits(w, limits.w_min_mps, limits.w_max_mps),
        "speed_norm": _abs_within_limit(speed_norm, limits.speed_norm_max_mps),
        "acceleration_axes": bool(
            np.all(
                np.abs(state.acceleration_b_mps2)
                <= limits.acceleration_axis_abs_max_mps2 + _CONSTRAINT_COMPARISON_TOLERANCE
            )
        ),
        "acceleration_norm": _abs_within_limit(
            acceleration_norm, limits.acceleration_norm_max_mps2
        ),
        "p_zero": _abs_within_limit(p, limits.p_abs_max_radps),
        "q_range": _abs_within_limit(q, limits.q_abs_max_radps),
        "r_range": _abs_within_limit(r, limits.r_abs_max_radps),
        "omega_norm": _abs_within_limit(omega_norm, limits.omega_norm_max_radps),
        "alpha_p_zero": _abs_within_limit(alpha_p, limits.alpha_p_abs_max_radps2),
        "alpha_q_range": _abs_within_limit(alpha_q, limits.alpha_q_abs_max_radps2),
        "alpha_r_range": _abs_within_limit(alpha_r, limits.alpha_r_abs_max_radps2),
        "alpha_norm": _abs_within_limit(alpha_norm, limits.alpha_norm_max_radps2),
    }
    values = {
        "u_mps": float(u),
        "v_mps": float(v),
        "w_mps": float(w),
        "speed_norm_mps": speed_norm,
        "a_u_mps2": float(a_u),
        "a_v_mps2": float(a_v),
        "a_w_mps2": float(a_w),
        "acceleration_norm_mps2": acceleration_norm,
        "p_radps": float(p),
        "q_radps": float(q),
        "r_radps": float(r),
        "omega_norm_radps": omega_norm,
        "alpha_p_radps2": float(alpha_p),
        "alpha_q_radps2": float(alpha_q),
        "alpha_r_radps2": float(alpha_r),
        "alpha_norm_radps2": alpha_norm,
    }
    return ConstraintReport(all_constraints_ok=all(checks.values()), checks=checks, values=values)


def usv_constraint_report(state: UsvBodyState, limits: UsvBodyLimits) -> ConstraintReport:
    """只核验无人船机体系真值边界；不改动 ``state`` 的任何字段。"""

    planar_acceleration = math.hypot(state.a_u_mps2, state.u_mps * state.r_radps)
    checks = {
        "u_range": _within_limits(state.u_mps, limits.u_min_mps, limits.u_max_mps),
        "r_range": _abs_within_limit(state.r_radps, limits.r_abs_max_radps),
        "planar_acceleration_norm": _abs_within_limit(
            planar_acceleration, limits.planar_acceleration_norm_max_mps2
        ),
        "alpha_r_range": _abs_within_limit(
            state.alpha_r_radps2, limits.alpha_r_abs_max_radps2
        ),
    }
    values = {
        "u_mps": state.u_mps,
        "r_radps": state.r_radps,
        "a_u_mps2": state.a_u_mps2,
        "alpha_r_radps2": state.alpha_r_radps2,
        "planar_acceleration_norm_mps2": planar_acceleration,
    }
    return ConstraintReport(all_constraints_ok=all(checks.values()), checks=checks, values=values)
