"""A* 连续参考的独立位置 P、速度 PI 与方向 PID 串级控制器。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from chapter3_trajectory_prototype.body_frame_kinematics import rotation_matrix_wb
from chapter4_simulation.state_dynamics import (
    TruthState,
    UavBodyControl,
    propagate_uav_body_control,
    state_contract_errors,
    world_position,
)

from waypoint_tracking_validation.profile import (
    CascadeGains,
    TrackingProfile,
    default_profile,
    frozen_direction_pid_gains,
)
from waypoint_tracking_validation.reference import ReferencePath
from waypoint_tracking_validation.vendor.pid_validation.controller import DirectionPid, PidGains


_EPS = 1e-12
_MODEL_FORWARD_STATE_TOLERANCE_MPS = 1e-9


@dataclass(frozen=True)
class ReferenceTarget:
    position_w_m: np.ndarray
    velocity_direction_w: np.ndarray
    speed_mps: float

    def __post_init__(self) -> None:
        position = np.asarray(self.position_w_m, dtype=float)
        direction = np.asarray(self.velocity_direction_w, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_w_m 必须是长度为 3 的有限向量")
        if direction.shape != (3,) or not np.all(np.isfinite(direction)):
            raise ValueError("velocity_direction_w 必须是长度为 3 的有限向量")
        speed = float(self.speed_mps)
        if not math.isfinite(speed) or speed < 0.0:
            raise ValueError("speed_mps 必须是有限非负数")
        direction_norm = float(np.linalg.norm(direction))
        if speed > _EPS and direction_norm <= _EPS:
            raise ValueError("非零参考速度需要非零方向")
        object.__setattr__(self, "position_w_m", position.copy())
        object.__setattr__(self, "velocity_direction_w", direction.copy())
        object.__setattr__(self, "speed_mps", speed)


def reference_target(value: ReferenceTarget | tuple[object, object, object]) -> ReferenceTarget:
    if isinstance(value, ReferenceTarget):
        return value
    if isinstance(value, ReferencePath):
        raise TypeError("request 需要 ReferencePath.sample(distance_m) 的单步结果")
    try:
        position, direction, speed = value
    except (TypeError, ValueError) as exc:
        raise TypeError("reference 必须是 ReferenceTarget 或 (position, direction, speed)") from exc
    return ReferenceTarget(position, direction, speed)


def _unit_direction(value: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm > _EPS:
        return value / norm
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm <= _EPS:
        raise ValueError("参考方向和回退方向都不能为零")
    return fallback / fallback_norm


def _project_body_uw(target_body: np.ndarray, limits: object) -> np.ndarray:
    u_max = float(limits.u_max_mps)
    w_max = float(limits.w_abs_max_mps)
    if u_max <= 0.0 or w_max <= 0.0:
        raise ValueError("UAV 速度包络必须为正")
    u_target = max(float(target_body[0]), 0.0)
    w_target = float(target_body[2])
    budget = math.hypot(u_target / u_max, w_target / w_max)
    if budget > 1.0:
        u_target /= budget
        w_target /= budget
    return np.array([u_target, 0.0, w_target], dtype=float)


def _shape_forward_acceleration(requested_a_u_mps2: float, current_u_mps: float, dt_s: float) -> float:
    """在请求端限制前向制动，保证预测 ``u_next`` 不继续倒飞。

    原模型的状态审计对前向速度使用 ``u < -1e-9 m/s`` 才报告非法；这里
    不修改真值状态，而是对包括该数值容差内的负零状态也做请求端整形。
    """

    requested = float(requested_a_u_mps2)
    current = float(current_u_mps)
    dt = float(dt_s)
    predicted = current + requested * dt
    if predicted < 0.0:
        return -current / dt
    return requested


class CascadeController:
    """显式 request -> 一次传播 -> observe_applied 控制合同。"""

    def __init__(
        self,
        config: object,
        gains: CascadeGains,
        *,
        profile: TrackingProfile | None = None,
        cross_medium: bool = False,
    ) -> None:
        if not isinstance(gains, CascadeGains):
            raise TypeError("gains 必须是 CascadeGains")
        self.config = config
        self.cross_medium = cross_medium
        self.gains = gains
        self.profile = profile if profile is not None else default_profile()
        pid_gains = PidGains(**frozen_direction_pid_gains())
        self.direction_pid = DirectionPid(pid_gains, config, cross_medium=cross_medium)
        self.integral_uw = np.zeros(2, dtype=float)
        self._pending: dict[str, object] | None = None
        self._last_direction_w = np.array([1.0, 0.0, 0.0], dtype=float)
        self.last_direction_w = self._last_direction_w.copy()
        self.last_velocity_desired_world_mps = np.zeros(3, dtype=float)
        self.last_velocity_desired_body_mps = np.zeros(3, dtype=float)
        self.last_velocity_error_uw = np.zeros(2, dtype=float)
        self.last_raw_acceleration_uw = np.zeros(2, dtype=float)
        self.last_unshaped_acceleration_uw = np.zeros(2, dtype=float)
        self.last_shaped_acceleration_uw = np.zeros(2, dtype=float)
        self.last_requested_control = UavBodyControl(0.0, 0.0, 0.0, 0.0)
        self.last_applied_control: UavBodyControl | None = None

    def _validate_step(self, state: TruthState, dt_s: float) -> float:
        if not isinstance(state, TruthState) or state.uav_state is None:
            raise TypeError("串级控制器需要 UAV TruthState")
        if state.side != "friendly" or state.platform != "uav" or not state.alive:
            raise ValueError("串级控制器需要存活的友方 UAV")
        dt = float(dt_s)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_s 必须是有限正数")
        if abs(dt - self.profile.dt_s) > 1e-12:
            raise ValueError("控制 dt_s 必须与冻结实验 profile 一致")
        errors = state_contract_errors(state, self.config)
        if errors:
            raise ValueError("当前状态违反原模型合同: " + "; ".join(errors))
        return dt

    def request(
        self,
        state: TruthState,
        reference: ReferenceTarget | tuple[object, object, object],
        dt_s: float,
    ) -> UavBodyControl:
        if self._pending is not None:
            raise RuntimeError("previous request needs applied feedback")
        dt = self._validate_step(state, dt_s)
        target = reference_target(reference)
        assert state.uav_state is not None
        body = state.uav_state
        rotation = rotation_matrix_wb(body.quaternion_wb)
        actual_position = world_position(state)
        direction_w = _unit_direction(target.velocity_direction_w, self._last_direction_w)
        velocity_reference_w = direction_w * target.speed_mps
        position_error_w = target.position_w_m - actual_position
        velocity_desired_w = velocity_reference_w + self.gains.position_kp * position_error_w
        if float(np.linalg.norm(velocity_desired_w)) > _EPS:
            direction_for_pid = _unit_direction(velocity_desired_w, self._last_direction_w)
        else:
            direction_for_pid = self._last_direction_w.copy()
        from chapter4_simulation.state_dynamics import _uav_medium
        medium = _uav_medium(state) if self.cross_medium else "air"
        velocity_desired_body = _project_body_uw(rotation.T @ velocity_desired_w, self.config.uav_motion_limits["friendly", medium])
        actual_body = np.asarray(body.velocity_b_mps, dtype=float)
        velocity_error_uw = np.array(
            [velocity_desired_body[0] - actual_body[0], velocity_desired_body[2] - actual_body[2]],
            dtype=float,
        )
        unshaped_acceleration_uw = self.gains.velocity_kp * velocity_error_uw + self.integral_uw
        shaped_acceleration_uw = unshaped_acceleration_uw.copy()
        shaped_acceleration_uw[0] = _shape_forward_acceleration(
            shaped_acceleration_uw[0],
            actual_body[0],
            dt,
        )
        direction_control = self.direction_pid.request(state, direction_for_pid, dt)
        requested = UavBodyControl(
            float(shaped_acceleration_uw[0]),
            float(shaped_acceleration_uw[1]),
            direction_control.alpha_q_radps2,
            direction_control.alpha_r_radps2,
        )
        self._pending = {
            "error_uw": velocity_error_uw.copy(),
            "unshaped_acceleration_uw": unshaped_acceleration_uw.copy(),
            "shaped_acceleration_uw": shaped_acceleration_uw.copy(),
            "dt_s": dt,
        }
        self._last_direction_w = direction_for_pid.copy()
        self.last_direction_w = self._last_direction_w.copy()
        self.last_velocity_desired_world_mps = velocity_desired_w.copy()
        self.last_velocity_desired_body_mps = velocity_desired_body.copy()
        self.last_velocity_error_uw = velocity_error_uw.copy()
        self.last_raw_acceleration_uw = unshaped_acceleration_uw.copy()
        self.last_unshaped_acceleration_uw = unshaped_acceleration_uw.copy()
        self.last_shaped_acceleration_uw = shaped_acceleration_uw.copy()
        self.last_requested_control = requested
        return requested

    def observe_applied(self, applied: UavBodyControl, dt_s: float) -> None:
        if self._pending is None:
            raise RuntimeError("applied feedback needs a preceding request")
        if not isinstance(applied, UavBodyControl):
            raise TypeError("applied 必须是 UavBodyControl")
        dt = float(dt_s)
        pending_dt = float(self._pending["dt_s"])
        if not math.isfinite(dt) or abs(dt - pending_dt) > 1e-12:
            raise ValueError("observe_applied 的 dt_s 必须匹配 request")
        error_uw = np.asarray(self._pending["error_uw"], dtype=float)
        unshaped_acceleration_uw = np.asarray(self._pending["unshaped_acceleration_uw"], dtype=float)
        shaped_acceleration_uw = np.asarray(self._pending["shaped_acceleration_uw"], dtype=float)
        self.direction_pid.observe_applied(applied)
        if self.gains.velocity_ki <= 0.0:
            self.integral_uw[:] = 0.0
        else:
            applied_uw = np.array([applied.a_u_mps2, applied.a_w_mps2], dtype=float)
            internal_shape_error = shaped_acceleration_uw - unshaped_acceleration_uw
            actuator_error = applied_uw - shaped_acceleration_uw
            increment = self.gains.velocity_ki * error_uw + self.gains.antiwindup * (
                internal_shape_error + actuator_error
            )
            candidate = self.integral_uw + dt * increment
            self.integral_uw = np.clip(candidate, -self.gains.integral_limit, self.gains.integral_limit)
        if not np.all(np.isfinite(self.integral_uw)):
            raise FloatingPointError("速度 PI 积分出现非有限数值")
        self.last_applied_control = applied
        self._pending = None

    def step(
        self,
        state: TruthState,
        reference: ReferenceTarget | tuple[object, object, object],
        dt_s: float,
        *,
        guidance=None,
    ) -> tuple[TruthState, UavBodyControl, UavBodyControl]:
        """执行且只执行一次原模型传播，再以最终 applied 控制回授。"""

        requested = self.request(state, reference, dt_s)
        if self.cross_medium:
            from chapter4_simulation.state_dynamics import GuidanceCommand, propagate_truth_state
            if guidance is None:
                target = reference_target(reference)
                guidance = GuidanceCommand(tuple(target.velocity_direction_w), 1. if target.speed_mps > 0. else 0.)
            next_state = propagate_truth_state(state, guidance, self.config, dt_s, body_control=requested)
            # 分步跨介质后的等效实际输入；角速度与机体系速度均连续积分。
            dv = (next_state.uav_state.velocity_b_mps-state.uav_state.velocity_b_mps)/dt_s
            dw = (next_state.uav_state.omega_b_radps-state.uav_state.omega_b_radps)/dt_s
            applied = UavBodyControl(float(dv[0]),float(dv[2]),float(dw[1]),float(dw[2]))
        else:
            limits = self.config.uav_motion_limits["friendly", "air"]
            next_state, applied = propagate_uav_body_control(state, requested, limits, dt_s)
        self.observe_applied(applied, dt_s)
        return next_state, requested, applied


__all__ = ["CascadeController", "ReferenceTarget", "reference_target"]
