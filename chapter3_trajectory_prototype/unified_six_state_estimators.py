"""无人机／无人船统一六维 position-only KF 与 EKF。

普通 KF 始终使用 ``[x, y, z, u, v, w]``，EKF 始终使用
``[x, y, z, s, chi, gamma]``。无人船虽保留六维接口，但 ``z``、
``w``／``gamma`` 是显式固定零量，不作为位置量测，也不参与估计。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from measurement_pipeline import Initialization
from state_estimators import (
    DIRECTION_VALID_SPEED_MPS,
    INITIAL_DIRECTION_SIGMA_RAD,
    INITIAL_SPEED_SIGMA_MPS,
    INITIALIZATION_SPEED_FLOOR_MPS,
    POSITION_SIGMA_M,
    UAV_EKF_PROCESS_NOISE_SIGMAS,
    USV_EKF_PROCESS_NOISE_SIGMAS,
    EkfProcessNoiseProfile,
    _position_measurement_update,
    _process_covariance_from_profile,
    _symmetrize,
    _uav_speed_and_directions,
    _uav_velocity_covariance,
    _usv_speed_and_direction,
    _usv_velocity_covariance,
    constant_velocity_q,
    wrap_angle,
)


@dataclass(frozen=True)
class UnifiedEstimate:
    """两类目标共用的三维位置、世界系速度与方向输出。"""

    position_m: np.ndarray
    velocity_mps: np.ndarray
    speed_mps: float
    chi_rad: float
    gamma_rad: float
    chi_valid: bool
    gamma_valid: bool


def _as_vector(values: np.ndarray | list[float], dimension: int, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (dimension,):
        raise ValueError(f"{name} 必须是长度为 {dimension} 的向量")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 不能包含非有限数值")
    return vector.copy()


def _as_usv_planar_vector(values: np.ndarray | list[float], name: str) -> np.ndarray:
    """接受二维或三维初始化，但只返回无人船可估计的 x/y 分量。"""

    vector = np.asarray(values, dtype=float)
    if vector.shape not in ((2,), (3,)):
        raise ValueError(f"{name} 必须是长度为 2 或 3 的向量")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 不能包含非有限数值")
    return vector[:2].copy()


def _validate_dt(dt_s: float) -> None:
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s 必须为正有限数")


def _direction_output(velocity_mps: np.ndarray, *, is_usv: bool) -> tuple[float, float, float, bool, bool]:
    """由有限世界系速度生成角度和独立有效性标记。"""

    if is_usv:
        speed = float(np.linalg.norm(velocity_mps[:2]))
        chi = (
            wrap_angle(math.atan2(float(velocity_mps[1]), float(velocity_mps[0])))
            if speed > 0.0
            else 0.0
        )
        valid = speed >= DIRECTION_VALID_SPEED_MPS
        return speed, chi, 0.0, valid, valid

    horizontal_speed = float(np.linalg.norm(velocity_mps[:2]))
    speed = float(np.linalg.norm(velocity_mps))
    chi = (
        wrap_angle(math.atan2(float(velocity_mps[1]), float(velocity_mps[0])))
        if horizontal_speed > 0.0
        else 0.0
    )
    gamma = (
        math.atan2(float(velocity_mps[2]), horizontal_speed) if speed > 0.0 else 0.0
    )
    gamma_valid = speed >= DIRECTION_VALID_SPEED_MPS
    chi_valid = gamma_valid and horizontal_speed >= DIRECTION_VALID_SPEED_MPS
    return speed, chi, gamma, chi_valid, gamma_valid


def _embed_active_matrix(active_matrix: np.ndarray, active_indices: tuple[int, ...]) -> np.ndarray:
    embedded = np.zeros((6, 6), dtype=float)
    embedded[np.ix_(active_indices, active_indices)] = active_matrix
    return embedded


class UnifiedLinearKalmanFilter:
    """统一六维 ``[x,y,z,u,v,w]`` 位置量测普通 KF。"""

    def __init__(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        process_covariance: np.ndarray,
        measurement_matrix: np.ndarray,
        *,
        dt_s: float,
        is_usv: bool,
    ) -> None:
        _validate_dt(dt_s)
        self.dt_s = dt_s
        self.is_usv = is_usv
        self.x = _as_vector(state, 6, "初始状态")
        self.P = _symmetrize(np.asarray(covariance, dtype=float))
        self.Q = _symmetrize(np.asarray(process_covariance, dtype=float))
        self.H = np.asarray(measurement_matrix, dtype=float).copy()
        self.R = POSITION_SIGMA_M**2 * np.eye(self.H.shape[0])
        self.F = np.eye(6)
        self.F[0, 3] = dt_s
        self.F[1, 4] = dt_s
        self.F[2, 5] = dt_s
        self._enforce_usv_fixed_zeros()

    @classmethod
    def for_uav(
        cls, initialization: Initialization, *, dt_s: float = 0.1
    ) -> "UnifiedLinearKalmanFilter":
        _validate_dt(dt_s)
        position = _as_vector(initialization.position_m, 3, "初始位置")
        velocity = _as_vector(initialization.velocity_mps, 3, "初始速度")
        zero = np.zeros((3, 3))
        covariance = np.block(
            [
                [POSITION_SIGMA_M**2 * np.eye(3), zero],
                [zero, _uav_velocity_covariance(velocity)],
            ]
        )
        return cls(
            np.concatenate((position, velocity)),
            covariance,
            constant_velocity_q(3, dt_s, 9.0),
            np.hstack((np.eye(3), np.zeros((3, 3)))),
            dt_s=dt_s,
            is_usv=False,
        )

    @classmethod
    def for_usv(
        cls, initialization: Initialization, *, dt_s: float = 0.1
    ) -> "UnifiedLinearKalmanFilter":
        _validate_dt(dt_s)
        position = _as_usv_planar_vector(initialization.position_m, "初始位置")
        velocity = _as_usv_planar_vector(initialization.velocity_mps, "初始速度")
        active_indices = (0, 1, 3, 4)
        active_covariance = np.block(
            [
                [POSITION_SIGMA_M**2 * np.eye(2), np.zeros((2, 2))],
                [np.zeros((2, 2)), _usv_velocity_covariance(velocity)],
            ]
        )
        return cls(
            np.array([position[0], position[1], 0.0, velocity[0], velocity[1], 0.0]),
            _embed_active_matrix(active_covariance, active_indices),
            _embed_active_matrix(constant_velocity_q(2, dt_s, 1.0), active_indices),
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            dt_s=dt_s,
            is_usv=True,
        )

    def _enforce_usv_fixed_zeros(self) -> None:
        if not self.is_usv:
            return
        self.x[[2, 5]] = 0.0
        self.P[[2, 5], :] = 0.0
        self.P[:, [2, 5]] = 0.0
        self.Q[[2, 5], :] = 0.0
        self.Q[:, [2, 5]] = 0.0

    def current_estimate(self) -> UnifiedEstimate:
        velocity = self.x[3:6].copy()
        speed, chi, gamma, chi_valid, gamma_valid = _direction_output(
            velocity, is_usv=self.is_usv
        )
        return UnifiedEstimate(
            position_m=self.x[:3].copy(),
            velocity_mps=velocity,
            speed_mps=speed,
            chi_rad=chi,
            gamma_rad=gamma,
            chi_valid=chi_valid,
            gamma_valid=gamma_valid,
        )

    def step(self, position_measurement_m: np.ndarray | list[float]) -> UnifiedEstimate:
        measurement_dimension = 2 if self.is_usv else 3
        measurement = _as_vector(
            position_measurement_m, measurement_dimension, "位置量测"
        )
        predicted_state = self.F @ self.x
        predicted_covariance = _symmetrize(self.F @ self.P @ self.F.T + self.Q)
        self.x, self.P = _position_measurement_update(
            predicted_state, predicted_covariance, self.H, self.R, measurement
        )
        self._enforce_usv_fixed_zeros()
        return self.current_estimate()


class UnifiedPositionOnlyEkf:
    """统一六维 ``[x,y,z,s,chi,gamma]`` 位置量测 EKF。"""

    def __init__(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        process_covariance: np.ndarray,
        measurement_matrix: np.ndarray,
        *,
        dt_s: float,
        is_usv: bool,
    ) -> None:
        _validate_dt(dt_s)
        self.dt_s = dt_s
        self.is_usv = is_usv
        self.x = _as_vector(state, 6, "初始状态")
        self.P = _symmetrize(np.asarray(covariance, dtype=float))
        self.Q = _symmetrize(np.asarray(process_covariance, dtype=float))
        self.H = np.asarray(measurement_matrix, dtype=float).copy()
        self.R = POSITION_SIGMA_M**2 * np.eye(self.H.shape[0])
        self._enforce_usv_fixed_zeros()

    @classmethod
    def for_uav(
        cls,
        initialization: Initialization,
        *,
        dt_s: float = 0.1,
        process_noise_profile: EkfProcessNoiseProfile = "reference",
    ) -> "UnifiedPositionOnlyEkf":
        _validate_dt(dt_s)
        position = _as_vector(initialization.position_m, 3, "初始位置")
        velocity = _as_vector(initialization.velocity_mps, 3, "初始速度")
        speed, chi, gamma = _uav_speed_and_directions(velocity)
        state = np.array(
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
        return cls(
            state,
            covariance,
            _process_covariance_from_profile(
                UAV_EKF_PROCESS_NOISE_SIGMAS, process_noise_profile, dt_s=dt_s
            ),
            np.hstack((np.eye(3), np.zeros((3, 3)))),
            dt_s=dt_s,
            is_usv=False,
        )

    @classmethod
    def for_usv(
        cls,
        initialization: Initialization,
        *,
        dt_s: float = 0.1,
        process_noise_profile: EkfProcessNoiseProfile = "reference",
    ) -> "UnifiedPositionOnlyEkf":
        _validate_dt(dt_s)
        position = _as_usv_planar_vector(initialization.position_m, "初始位置")
        velocity = _as_usv_planar_vector(initialization.velocity_mps, "初始速度")
        speed, chi = _usv_speed_and_direction(velocity)
        active_indices = (0, 1, 3, 4)
        active_covariance = np.diag(
            [
                POSITION_SIGMA_M**2,
                POSITION_SIGMA_M**2,
                INITIAL_SPEED_SIGMA_MPS**2,
                INITIAL_DIRECTION_SIGMA_RAD**2,
            ]
        )
        active_process_covariance = _process_covariance_from_profile(
            USV_EKF_PROCESS_NOISE_SIGMAS, process_noise_profile, dt_s=dt_s
        )
        return cls(
            np.array(
                [
                    position[0],
                    position[1],
                    0.0,
                    max(speed, INITIALIZATION_SPEED_FLOOR_MPS),
                    chi,
                    0.0,
                ]
            ),
            _embed_active_matrix(active_covariance, active_indices),
            _embed_active_matrix(active_process_covariance, active_indices),
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            dt_s=dt_s,
            is_usv=True,
        )

    def _enforce_usv_fixed_zeros(self) -> None:
        if not self.is_usv:
            return
        self.x[[2, 5]] = 0.0
        self.P[[2, 5], :] = 0.0
        self.P[:, [2, 5]] = 0.0
        self.Q[[2, 5], :] = 0.0
        self.Q[:, [2, 5]] = 0.0

    def _transition(self, state: np.ndarray) -> np.ndarray:
        x, y, z, speed, chi, gamma = state
        cos_gamma = math.cos(gamma)
        transitioned = np.array(
            [
                x + self.dt_s * speed * cos_gamma * math.cos(chi),
                y + self.dt_s * speed * cos_gamma * math.sin(chi),
                z + self.dt_s * speed * math.sin(gamma),
                speed,
                wrap_angle(chi),
                gamma,
            ]
        )
        if self.is_usv:
            transitioned[[2, 5]] = 0.0
        return transitioned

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
        if self.is_usv:
            jacobian[[2, 5], :] = 0.0
            jacobian[:, [2, 5]] = 0.0
        return jacobian

    def _normalize_state_and_covariance(
        self, state: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        normalized = state.copy()
        coordinate_transform = np.eye(6)
        if normalized[3] < 0.0:
            normalized[3] = -normalized[3]
            normalized[4] += math.pi
            coordinate_transform[3, 3] = -1.0
            if not self.is_usv:
                normalized[5] = -normalized[5]
                coordinate_transform[5, 5] = -1.0
        normalized[4] = wrap_angle(float(normalized[4]))
        normalized_covariance = _symmetrize(
            coordinate_transform @ covariance @ coordinate_transform.T
        )
        if self.is_usv:
            normalized[[2, 5]] = 0.0
            normalized_covariance[[2, 5], :] = 0.0
            normalized_covariance[:, [2, 5]] = 0.0
        return normalized, normalized_covariance

    def _velocity_from_state(self) -> np.ndarray:
        _x, _y, _z, speed, chi, gamma = self.x
        if self.is_usv:
            return np.array([speed * math.cos(chi), speed * math.sin(chi), 0.0])
        horizontal_speed = speed * math.cos(gamma)
        return np.array(
            [
                horizontal_speed * math.cos(chi),
                horizontal_speed * math.sin(chi),
                speed * math.sin(gamma),
            ]
        )

    def current_estimate(self) -> UnifiedEstimate:
        velocity = self._velocity_from_state()
        speed, chi, gamma, chi_valid, gamma_valid = _direction_output(
            velocity, is_usv=self.is_usv
        )
        return UnifiedEstimate(
            position_m=self.x[:3].copy(),
            velocity_mps=velocity,
            speed_mps=speed,
            chi_rad=chi,
            gamma_rad=gamma,
            chi_valid=chi_valid,
            gamma_valid=gamma_valid,
        )

    def step(self, position_measurement_m: np.ndarray | list[float]) -> UnifiedEstimate:
        measurement_dimension = 2 if self.is_usv else 3
        measurement = _as_vector(
            position_measurement_m, measurement_dimension, "位置量测"
        )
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
        self._enforce_usv_fixed_zeros()
        return self.current_estimate()
