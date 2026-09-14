"""FLU +X 机头方向几何 PID；只请求角加速度，不写入真值状态。"""
from dataclasses import dataclass
import math
import numpy as np
from chapter3_trajectory_prototype.body_frame_kinematics import rotation_matrix_wb
from chapter4_simulation.state_dynamics import TruthState, UavBodyControl, state_contract_errors
from chapter4_simulation.scenario import build_fixed_scenario


@dataclass(frozen=True)
class PidGains:
    kp: float = 0.08
    kd: float = 0.6
    ki: float = 0.002
    antiwindup: float = 0.3
    integral_limit: float = 0.003

    def __post_init__(self):
        for name in ('kp', 'kd', 'ki', 'antiwindup', 'integral_limit'):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.kp <= 0 or self.kd <= 0:
            raise ValueError('kp and kd must be positive')


def unit_direction(direction):
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all():
        raise ValueError('direction must contain three finite numbers')
    # Scale first to avoid overflow for a finite but very large vector.
    scale = np.max(np.abs(d))
    if scale == 0:
        raise ValueError('direction must be nonzero')
    d = d / scale
    return d / np.linalg.norm(d)


class DirectionPid:
    """One request -> one propagation -> one applied feedback per control step.

    Integral is an angular-acceleration contribution in WORLD coordinates.
    Its projection to the current body yz plane avoids silently adding errors
    expressed in differently rotated body frames. No Euler angles are used.
    """
    def __init__(self, gains: PidGains, config=None, *, cross_medium=False):
        self.gains = gains
        self.cross_medium = cross_medium
        self.config = config if config is not None else build_fixed_scenario(20260824)
        self.limits = self.config.uav_motion_limits['friendly','air']
        self.integral_world = np.zeros(3)
        self.raw_control = None
        self._last_axis_world = None
        self._pending = None

    def request(self, state: TruthState, direction, dt_s: float) -> UavBodyControl:
        if self._pending is not None:
            raise RuntimeError('previous request needs applied feedback')
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError('dt_s must be positive and finite')
        if not isinstance(state, TruthState) or state.uav_state is None:
            raise ValueError('friendly airborne UAV state required')
        body = state.uav_state
        if state.side != 'friendly' or (not self.cross_medium and body.position_w_m[2] <= 0):
            raise ValueError('friendly airborne UAV state required')
        if self.cross_medium:
            from chapter4_simulation.state_dynamics import _uav_medium
            self.limits = self.config.uav_motion_limits['friendly', _uav_medium(state)]
        if not state.alive or state_contract_errors(state, self.config):
            raise ValueError('initial/current state violates original live-state contract')
        if abs(body.omega_b_radps[0]) > 1e-9 or abs(body.velocity_b_mps[1]) > 1e-9:
            raise ValueError('requires v=p=0')
        d = unit_direction(direction)
        rotation = rotation_matrix_wb(body.quaternion_wb)
        target_b = rotation.T @ d
        cross = np.array([0., -target_b[2], target_b[1]])
        sine = np.linalg.norm(cross)
        cosine = float(np.clip(target_b[0], -1, 1))
        angle = math.atan2(sine, cosine)
        if sine > 1e-8:
            axis = cross / sine
        elif cosine < 0:
            # Antipodal direction has no unique shortest rotation axis.
            # Prefer existing angular momentum, then a transported prior axis.
            axis = np.array(body.omega_b_radps, copy=True)
            if np.linalg.norm(axis) < 1e-8 and self._last_axis_world is not None:
                axis = rotation.T @ self._last_axis_world
            axis[0] = 0
            if np.linalg.norm(axis) < 1e-8:
                axis = np.array([0., 0., 1.])
            axis /= np.linalg.norm(axis)
        else:
            axis = np.zeros(3)
        if angle > 1e-8:
            self._last_axis_world = rotation @ axis
        error = angle * axis
        integral_b = rotation.T @ self.integral_world
        integral_b[0] = 0
        self.integral_world = rotation @ integral_b
        raw = self.gains.kp * error + integral_b - self.gains.kd * body.omega_b_radps
        raw[0] = 0
        # Shape the equivalent desired rate into the ORIGINAL rate ellipse.
        # The resulting acceleration points along a chord into the convex
        # feasible rate set. Uniform scaling preserves this inward direction;
        # independently clipping axes here could recreate boundary lock-up.
        desired_rate = (self.gains.kp * error + integral_b) / self.gains.kd
        limits = self.limits
        budget = math.hypot(desired_rate[1]/limits.q_abs_max_radps,
                            desired_rate[2]/limits.r_abs_max_radps)
        desired_rate /= max(1., budget)
        shaped = self.gains.kd * (desired_rate-body.omega_b_radps)
        scale = max(1., abs(shaped[1])/limits.q_angular_acceleration_abs_max_radps2,
                    abs(shaped[2])/limits.r_angular_acceleration_abs_max_radps2,
                    np.linalg.norm(shaped)/limits.angular_acceleration_max_radps2,
                    self.gains.kd*dt_s)
        shaped /= scale
        self.raw_control = UavBodyControl(0.,0.,float(raw[1]),float(raw[2]))
        # Feedback compares final applied control with the unconstrained PID,
        # therefore both internal shaping and adapter clipping are accounted.
        self._pending = (rotation, error, raw, dt_s)
        return UavBodyControl(0., 0., float(shaped[1]), float(shaped[2]))

    def observe_applied(self, applied: UavBodyControl):
        if self._pending is None:
            raise RuntimeError('applied feedback needs a preceding request')
        if not isinstance(applied, UavBodyControl):
            raise TypeError('applied must be UavBodyControl')
        rotation, error, raw, dt = self._pending
        actual = np.array([0., applied.alpha_q_radps2, applied.alpha_r_radps2])
        if self.gains.ki == 0:
            self.integral_world[:] = 0
        else:
            increment = self.gains.ki * error + self.gains.antiwindup * (actual - raw)
            candidate = self.integral_world + rotation @ increment * dt
            norm = np.linalg.norm(candidate)
            if norm > self.gains.integral_limit:
                candidate *= self.gains.integral_limit / norm
            self.integral_world = candidate
        self._pending = None
