"""第三章普通 KF 与 position-only EKF。

每个估计器只接收上一时刻的内部状态、协方差和当前带噪位置。真值速度、控制量、
机动阶段标签均不属于本模块的输入。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from measurement_pipeline import Initialization


POSITION_SIGMA_M = 1.5
INITIAL_SPEED_SIGMA_MPS = 4.0
INITIAL_DIRECTION_SIGMA_RAD = math.radians(45.0)
EKF_POSITION_RW_SIGMA_M_PER_SQRT_S = 0.10
EKF_SPEED_RW_SIGMA_MPS_PER_SQRT_S = 1.20
EKF_DIRECTION_RW_SIGMA_RAD_PER_SQRT_S = math.radians(15.0)
INITIALIZATION_SPEED_FLOOR_MPS = 0.1
DIRECTION_VALID_SPEED_MPS = 0.2
EPSILON = 1e-12


EkfProcessNoiseProfile = Literal["reference", "tuned"]

# ``reference`` 保留师兄二维示例及其三维同类扩展；``tuned`` 是依据当前三轨迹、
# 五种子诊断冻结的工程参数档。两档都可复现，不能在一次滤波运行中随时间或轨迹
# 阶段切换；该冻结不表示 ``tuned`` 对其他场景普遍优于 ``reference``。
UAV_EKF_PROCESS_NOISE_SIGMAS: dict[EkfProcessNoiseProfile, tuple[float, ...]] = {
    "reference": (
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_SPEED_RW_SIGMA_MPS_PER_SQRT_S,
        EKF_DIRECTION_RW_SIGMA_RAD_PER_SQRT_S,
        EKF_DIRECTION_RW_SIGMA_RAD_PER_SQRT_S,
    ),
    "tuned": (
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        0.80,
        math.radians(5.0),
        math.radians(2.0),
    ),
}

USV_EKF_PROCESS_NOISE_SIGMAS: dict[EkfProcessNoiseProfile, tuple[float, ...]] = {
    "reference": (
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_SPEED_RW_SIGMA_MPS_PER_SQRT_S,
        EKF_DIRECTION_RW_SIGMA_RAD_PER_SQRT_S,
    ),
    "tuned": (
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        EKF_POSITION_RW_SIGMA_M_PER_SQRT_S,
        0.38,
        math.radians(4.7),
    ),
}


def _process_covariance_from_profile(
    profiles: dict[EkfProcessNoiseProfile, tuple[float, ...]],
    profile: EkfProcessNoiseProfile,
    *,
    dt_s: float,
) -> np.ndarray:
    try:
        sigmas = profiles[profile]
    except KeyError as error:
        allowed_profiles = "、".join(profiles)
        raise ValueError(f"未知的 EKF 过程噪声档：{profile}；可选：{allowed_profiles}") from error
    return np.diag(np.square(np.asarray(sigmas, dtype=float))) * dt_s


@dataclass(frozen=True)
class CurrentEstimate:
    """对外可用的本时刻校正结果。"""

    position_m: np.ndarray
    velocity_mps: np.ndarray
    direction_valid: bool


def wrap_angle(angle_rad: float) -> float:
    """把水平航迹角归一化到 [-pi, pi)。"""

    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _as_vector(values: np.ndarray | list[float], dimension: int, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (dimension,):
        raise ValueError(f"{name} 必须是长度为 {dimension} 的向量")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 不能包含非有限数值")
    return vector.copy()


def _symmetrize(covariance: np.ndarray) -> np.ndarray:
    return 0.5 * (covariance + covariance.T)


def _joseph_covariance_update(
    predicted_covariance: np.ndarray,
    measurement_matrix: np.ndarray,
    gain: np.ndarray,
    measurement_covariance: np.ndarray,
) -> np.ndarray:
    """使用 Joseph 形式更新协方差，降低数值误差造成的非对称风险。"""

    identity = np.eye(predicted_covariance.shape[0])
    residual_transform = identity - gain @ measurement_matrix
    return _symmetrize(
        residual_transform @ predicted_covariance @ residual_transform.T
        + gain @ measurement_covariance @ gain.T
    )


def _position_measurement_update(
    predicted_state: np.ndarray,
    predicted_covariance: np.ndarray,
    measurement_matrix: np.ndarray,
    measurement_covariance: np.ndarray,
    measurement_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    innovation = measurement_m - measurement_matrix @ predicted_state
    innovation_covariance = (
        measurement_matrix @ predicted_covariance @ measurement_matrix.T
        + measurement_covariance
    )
    gain = np.linalg.solve(
        innovation_covariance, measurement_matrix @ predicted_covariance
    ).T
    corrected_state = predicted_state + gain @ innovation
    corrected_covariance = _joseph_covariance_update(
        predicted_covariance, measurement_matrix, gain, measurement_covariance
    )
    return corrected_state, corrected_covariance


def constant_velocity_q(dimension: int, dt_s: float, q: float) -> np.ndarray:
    """构造状态顺序为 [位置, 世界系速度] 的离散近似匀速 Q。"""

    if dimension not in (2, 3):
        raise ValueError("dimension 只能为 2 或 3")
    if dt_s <= 0.0:
        raise ValueError("dt_s 必须为正数")
    if q < 0.0:
        raise ValueError("q 不能为负数")

    identity = np.eye(dimension)
    return q * np.block(
        [
            [(dt_s**4 / 4.0) * identity, (dt_s**3 / 2.0) * identity],
            [(dt_s**3 / 2.0) * identity, (dt_s**2) * identity],
        ]
    )


def _usv_speed_and_direction(velocity_mps: np.ndarray) -> tuple[float, float]:
    speed = float(np.linalg.norm(velocity_mps))
    chi = math.atan2(float(velocity_mps[1]), float(velocity_mps[0])) if speed > EPSILON else 0.0
    return speed, wrap_angle(chi)


def _uav_speed_and_directions(velocity_mps: np.ndarray) -> tuple[float, float, float]:
    horizontal_speed = float(np.linalg.norm(velocity_mps[:2]))
    speed = float(np.linalg.norm(velocity_mps))
    chi = (
        math.atan2(float(velocity_mps[1]), float(velocity_mps[0]))
        if horizontal_speed > EPSILON
        else 0.0
    )
    gamma = math.atan2(float(velocity_mps[2]), horizontal_speed) if speed > EPSILON else 0.0
    return speed, wrap_angle(chi), gamma


def _usv_velocity_covariance(velocity_mps: np.ndarray) -> np.ndarray:
    speed, chi = _usv_speed_and_direction(velocity_mps)
    speed_for_jacobian = max(speed, INITIALIZATION_SPEED_FLOOR_MPS)
    jacobian = np.array(
        [
            [math.cos(chi), -speed_for_jacobian * math.sin(chi)],
            [math.sin(chi), speed_for_jacobian * math.cos(chi)],
        ]
    )
    parameter_covariance = np.diag(
        [INITIAL_SPEED_SIGMA_MPS**2, INITIAL_DIRECTION_SIGMA_RAD**2]
    )
    return _symmetrize(jacobian @ parameter_covariance @ jacobian.T)


def _uav_velocity_covariance(velocity_mps: np.ndarray) -> np.ndarray:
    speed, chi, gamma = _uav_speed_and_directions(velocity_mps)
    speed_for_jacobian = max(speed, INITIALIZATION_SPEED_FLOOR_MPS)
    cos_chi, sin_chi = math.cos(chi), math.sin(chi)
    cos_gamma, sin_gamma = math.cos(gamma), math.sin(gamma)
    jacobian = np.array(
        [
            [
                cos_gamma * cos_chi,
                -speed_for_jacobian * cos_gamma * sin_chi,
                -speed_for_jacobian * sin_gamma * cos_chi,
            ],
            [
                cos_gamma * sin_chi,
                speed_for_jacobian * cos_gamma * cos_chi,
                -speed_for_jacobian * sin_gamma * sin_chi,
            ],
            [sin_gamma, 0.0, speed_for_jacobian * cos_gamma],
        ]
    )
    parameter_covariance = np.diag(
        [
            INITIAL_SPEED_SIGMA_MPS**2,
            INITIAL_DIRECTION_SIGMA_RAD**2,
            INITIAL_DIRECTION_SIGMA_RAD**2,
        ]
    )
    return _symmetrize(jacobian @ parameter_covariance @ jacobian.T)


class LinearKalmanFilter:
    """位置-only 的线性近似匀速卡尔曼滤波器。"""

    def __init__(
        self,
        initialization: Initialization,
        *,
        dt_s: float,
        dimension: int,
        q: float,
        velocity_covariance: np.ndarray,
    ) -> None:
        position = _as_vector(initialization.position_m, dimension, "初始位置")
        velocity = _as_vector(initialization.velocity_mps, dimension, "初始速度")
        velocity_covariance = np.asarray(velocity_covariance, dtype=float)
        if velocity_covariance.shape != (dimension, dimension):
            raise ValueError("速度初始协方差维数不匹配")

        self.dimension = dimension
        self.dt_s = dt_s
        self.x = np.concatenate((position, velocity))
        identity = np.eye(dimension)
        zero = np.zeros((dimension, dimension))
        self.F = np.block([[identity, dt_s * identity], [zero, identity]])
        self.H = np.hstack((identity, np.zeros((dimension, dimension))))
        self.Q = constant_velocity_q(dimension, dt_s, q)
        self.R = POSITION_SIGMA_M**2 * identity
        self.P = np.block(
            [
                [POSITION_SIGMA_M**2 * identity, zero],
                [zero, _symmetrize(velocity_covariance)],
            ]
        )

    @classmethod
    def for_uav(cls, initialization: Initialization, *, dt_s: float = 0.1) -> "LinearKalmanFilter":
        velocity = _as_vector(initialization.velocity_mps, 3, "初始速度")
        return cls(
            initialization,
            dt_s=dt_s,
            dimension=3,
            q=9.0,
            velocity_covariance=_uav_velocity_covariance(velocity),
        )

    @classmethod
    def for_usv(cls, initialization: Initialization, *, dt_s: float = 0.1) -> "LinearKalmanFilter":
        velocity = _as_vector(initialization.velocity_mps, 2, "初始速度")
        return cls(
            initialization,
            dt_s=dt_s,
            dimension=2,
            q=1.0,
            velocity_covariance=_usv_velocity_covariance(velocity),
        )

    def current_estimate(self) -> CurrentEstimate:
        velocity = self.x[self.dimension :].copy()
        return CurrentEstimate(
            position_m=self.x[: self.dimension].copy(),
            velocity_mps=velocity,
            direction_valid=float(np.linalg.norm(velocity)) >= DIRECTION_VALID_SPEED_MPS,
        )

    def step(self, position_measurement_m: np.ndarray | list[float]) -> CurrentEstimate:
        """先预测到本时刻，再用本时刻位置校正并返回当前校正结果。"""

        measurement = _as_vector(position_measurement_m, self.dimension, "位置量测")
        predicted_state = self.F @ self.x
        predicted_covariance = _symmetrize(self.F @ self.P @ self.F.T + self.Q)
        self.x, self.P = _position_measurement_update(
            predicted_state, predicted_covariance, self.H, self.R, measurement
        )
        return self.current_estimate()


class _PositionOnlyEkf:
    """共享 position-only EKF 的预测—位置校正骨架。"""

    position_dimension: int

    def __init__(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        process_covariance: np.ndarray,
        measurement_covariance: np.ndarray,
        *,
        dt_s: float,
    ) -> None:
        self.x = np.asarray(state, dtype=float).copy()
        self.P = _symmetrize(np.asarray(covariance, dtype=float))
        self.Q = _symmetrize(np.asarray(process_covariance, dtype=float))
        self.R = _symmetrize(np.asarray(measurement_covariance, dtype=float))
        self.dt_s = dt_s
        state_dimension = self.x.shape[0]
        self.H = np.hstack(
            (
                np.eye(self.position_dimension),
                np.zeros((self.position_dimension, state_dimension - self.position_dimension)),
            )
        )

    def _transition(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _transition_jacobian(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _normalize_state_and_covariance(
        self, state: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _velocity_from_state(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def current_estimate(self) -> CurrentEstimate:
        velocity = self._velocity_from_state(self.x)
        return CurrentEstimate(
            position_m=self.x[: self.position_dimension].copy(),
            velocity_mps=velocity,
            direction_valid=float(np.linalg.norm(velocity)) >= DIRECTION_VALID_SPEED_MPS,
        )

    def step(self, position_measurement_m: np.ndarray | list[float]) -> CurrentEstimate:
        measurement = _as_vector(position_measurement_m, self.position_dimension, "位置量测")
        transition_jacobian = self._transition_jacobian(self.x)
        predicted_state = self._transition(self.x)
        predicted_covariance = _symmetrize(
            transition_jacobian @ self.P @ transition_jacobian.T + self.Q
        )
        corrected_state, corrected_covariance = _position_measurement_update(
            predicted_state, predicted_covariance, self.H, self.R, measurement
        )
        self.x, self.P = self._normalize_state_and_covariance(
            corrected_state, corrected_covariance
        )
        return self.current_estimate()


class UavPositionOnlyEkf(_PositionOnlyEkf):
    """三维 [x,y,z,v,chi,gamma] position-only EKF。"""

    position_dimension = 3

    @classmethod
    def from_initialization(
        cls,
        initialization: Initialization,
        *,
        dt_s: float = 0.1,
        process_noise_profile: EkfProcessNoiseProfile = "reference",
    ) -> "UavPositionOnlyEkf":
        position = _as_vector(initialization.position_m, 3, "初始位置")
        velocity = _as_vector(initialization.velocity_mps, 3, "初始速度")
        speed, chi, gamma = _uav_speed_and_directions(velocity)
        initial_state = np.array(
            [*position, max(speed, INITIALIZATION_SPEED_FLOOR_MPS), chi, gamma]
        )
        covariance = np.diag(
            [
                POSITION_SIGMA_M**2,
                POSITION_SIGMA_M**2,
                POSITION_SIGMA_M**2,
                INITIAL_SPEED_SIGMA_MPS**2,
                INITIAL_DIRECTION_SIGMA_RAD**2,
                INITIAL_DIRECTION_SIGMA_RAD**2,
            ]
        )
        process_covariance = _process_covariance_from_profile(
            UAV_EKF_PROCESS_NOISE_SIGMAS, process_noise_profile, dt_s=dt_s
        )
        return cls(
            initial_state,
            covariance,
            process_covariance,
            POSITION_SIGMA_M**2 * np.eye(3),
            dt_s=dt_s,
        )

    def _transition(self, state: np.ndarray) -> np.ndarray:
        x, y, z, speed, chi, gamma = state
        cos_gamma = math.cos(gamma)
        return np.array(
            [
                x + self.dt_s * speed * cos_gamma * math.cos(chi),
                y + self.dt_s * speed * cos_gamma * math.sin(chi),
                z + self.dt_s * speed * math.sin(gamma),
                speed,
                wrap_angle(chi),
                gamma,
            ]
        )

    def _transition_jacobian(self, state: np.ndarray) -> np.ndarray:
        _x, _y, _z, speed, chi, gamma = state
        cos_chi, sin_chi = math.cos(chi), math.sin(chi)
        cos_gamma, sin_gamma = math.cos(gamma), math.sin(gamma)
        jacobian = np.eye(6)
        jacobian[0, 3] = self.dt_s * cos_gamma * cos_chi
        jacobian[0, 4] = -self.dt_s * speed * cos_gamma * sin_chi
        jacobian[0, 5] = -self.dt_s * speed * sin_gamma * cos_chi
        jacobian[1, 3] = self.dt_s * cos_gamma * sin_chi
        jacobian[1, 4] = self.dt_s * speed * cos_gamma * cos_chi
        jacobian[1, 5] = -self.dt_s * speed * sin_gamma * sin_chi
        jacobian[2, 3] = self.dt_s * sin_gamma
        jacobian[2, 5] = self.dt_s * speed * cos_gamma
        return jacobian

    def _normalize_state_and_covariance(
        self, state: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        normalized = state.copy()
        coordinate_transform = np.eye(6)
        if normalized[3] < 0.0:
            # 负速度用等价的正速度表示；不读取真值，也不裁剪世界系速度输出。
            normalized[3] = -normalized[3]
            normalized[4] += math.pi
            normalized[5] = -normalized[5]
            coordinate_transform[3, 3] = -1.0
            coordinate_transform[5, 5] = -1.0
        normalized[4] = wrap_angle(float(normalized[4]))
        return normalized, _symmetrize(
            coordinate_transform @ covariance @ coordinate_transform.T
        )

    def _velocity_from_state(self, state: np.ndarray) -> np.ndarray:
        _x, _y, _z, speed, chi, gamma = state
        horizontal_speed = speed * math.cos(gamma)
        return np.array(
            [
                horizontal_speed * math.cos(chi),
                horizontal_speed * math.sin(chi),
                speed * math.sin(gamma),
            ]
        )


class UsvPositionOnlyEkf(_PositionOnlyEkf):
    """二维 [x,y,s,chi] position-only EKF。"""

    position_dimension = 2

    @classmethod
    def from_initialization(
        cls,
        initialization: Initialization,
        *,
        dt_s: float = 0.1,
        process_noise_profile: EkfProcessNoiseProfile = "reference",
    ) -> "UsvPositionOnlyEkf":
        position = _as_vector(initialization.position_m, 2, "初始位置")
        velocity = _as_vector(initialization.velocity_mps, 2, "初始速度")
        speed, chi = _usv_speed_and_direction(velocity)
        initial_state = np.array([*position, max(speed, INITIALIZATION_SPEED_FLOOR_MPS), chi])
        covariance = np.diag(
            [
                POSITION_SIGMA_M**2,
                POSITION_SIGMA_M**2,
                INITIAL_SPEED_SIGMA_MPS**2,
                INITIAL_DIRECTION_SIGMA_RAD**2,
            ]
        )
        process_covariance = _process_covariance_from_profile(
            USV_EKF_PROCESS_NOISE_SIGMAS, process_noise_profile, dt_s=dt_s
        )
        return cls(
            initial_state,
            covariance,
            process_covariance,
            POSITION_SIGMA_M**2 * np.eye(2),
            dt_s=dt_s,
        )

    def _transition(self, state: np.ndarray) -> np.ndarray:
        x, y, speed, chi = state
        return np.array(
            [
                x + self.dt_s * speed * math.cos(chi),
                y + self.dt_s * speed * math.sin(chi),
                speed,
                wrap_angle(chi),
            ]
        )

    def _transition_jacobian(self, state: np.ndarray) -> np.ndarray:
        _x, _y, speed, chi = state
        jacobian = np.eye(4)
        jacobian[0, 2] = self.dt_s * math.cos(chi)
        jacobian[0, 3] = -self.dt_s * speed * math.sin(chi)
        jacobian[1, 2] = self.dt_s * math.sin(chi)
        jacobian[1, 3] = self.dt_s * speed * math.cos(chi)
        return jacobian

    def _normalize_state_and_covariance(
        self, state: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        normalized = state.copy()
        coordinate_transform = np.eye(4)
        if normalized[2] < 0.0:
            normalized[2] = -normalized[2]
            normalized[3] += math.pi
            coordinate_transform[2, 2] = -1.0
        normalized[3] = wrap_angle(float(normalized[3]))
        return normalized, _symmetrize(
            coordinate_transform @ covariance @ coordinate_transform.T
        )

    def _velocity_from_state(self, state: np.ndarray) -> np.ndarray:
        _x, _y, speed, chi = state
        return np.array([speed * math.cos(chi), speed * math.sin(chi)])
