"""第三章敌方目标轨迹预实验的代表性分段控制表。

这些轨迹只用于检查运动学模型和暂定能力边界能否生成连续、可读的真值；
它们不是正式三档轨迹库，也不向滤波器泄露控制或真值速度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from trajectory_models import (
    UavControl,
    UavState,
    UsvControl,
    UsvState,
    advance_uav,
    advance_usv,
    uav_velocity,
    usv_velocity,
)


@dataclass(frozen=True)
class UavSegment:
    """无人机一段持续时间固定的控制指令。"""

    label: str
    duration_s: float
    control: UavControl


@dataclass(frozen=True)
class UsvSegment:
    """无人船一段持续时间固定的控制指令。"""

    label: str
    duration_s: float
    control: UsvControl


@dataclass(frozen=True)
class UavProfile:
    initial_state: UavState
    segments: tuple[UavSegment, ...]


@dataclass(frozen=True)
class UsvProfile:
    initial_state: UsvState
    segments: tuple[UsvSegment, ...]


def _validate_duration(duration_s: float, dt: float) -> int:
    if dt <= 0.0:
        raise ValueError("dt 必须为正数")
    step_count = round(duration_s / dt)
    if step_count <= 0 or not math.isclose(step_count * dt, duration_s, abs_tol=1e-9):
        raise ValueError("每段持续时间必须是 dt 的正整数倍")
    return step_count


def build_uav_profile(dt: float) -> UavProfile:
    """构造一条含加速、水平转弯、爬升和下降的三维代表性无人机轨迹。"""

    segments = (
        UavSegment("平稳加速", 8.0, UavControl(0.75, 0.0, 0.0)),
        UavSegment(
            "左转爬升", 10.0, UavControl(0.0, math.radians(8.0), math.radians(1.4))
        ),
        UavSegment(
            "减速反向转弯", 7.0, UavControl(-0.8, math.radians(-5.0), 0.0)
        ),
        UavSegment(
            "右转下降", 10.0, UavControl(0.4, math.radians(-6.0), math.radians(-2.5))
        ),
        UavSegment("直飞调整", 6.0, UavControl(-0.4, 0.0, math.radians(1.5))),
    )
    for segment in segments:
        _validate_duration(segment.duration_s, dt)
    return UavProfile(UavState(0.0, 0.0, 100.0, 10.0, 0.0, 0.0), segments)


def build_usv_profile(dt: float) -> UsvProfile:
    """构造一条含变速和连续左、右转弯的二维代表性无人船轨迹。"""

    segments = (
        UsvSegment("平稳加速", 8.0, UsvControl(0.5, 0.0)),
        UsvSegment("连续左转", 12.0, UsvControl(0.2, 0.06)),
        UsvSegment("减速右转", 10.0, UsvControl(-0.6, -0.06)),
        UsvSegment("加速左转", 12.0, UsvControl(0.4, 0.075)),
        UsvSegment("直航调整", 6.0, UsvControl(-0.3, 0.0)),
    )
    for segment in segments:
        _validate_duration(segment.duration_s, dt)
    return UsvProfile(UsvState(0.0, 0.0, 8.0, math.radians(10.0)), segments)


def _uav_initial_row(state: UavState) -> dict[str, float | bool | str]:
    velocity = uav_velocity(state)
    horizontal_speed = float(math.hypot(velocity[0], velocity[1]))
    return {
        "time_s": 0.0,
        "segment_label": "初始状态",
        "x_m": state.x,
        "y_m": state.y,
        "z_m": state.z,
        "speed_mps": state.speed,
        "chi_rad": state.chi,
        "gamma_rad": state.gamma,
        "vx_mps": float(velocity[0]),
        "vy_mps": float(velocity[1]),
        "vz_mps": float(velocity[2]),
        "requested_acceleration_mps2": 0.0,
        "requested_chi_rate_radps": 0.0,
        "requested_gamma_rate_radps": 0.0,
        "executed_acceleration_mps2": 0.0,
        "executed_chi_rate_radps": 0.0,
        "executed_gamma_rate_radps": 0.0,
        "requested_control_accel_mps2": 0.0,
        "executed_control_accel_mps2": 0.0,
        "world_accel_mps2": 0.0,
        "horizontal_speed_mps": horizontal_speed,
        "climb_speed_mps": max(float(velocity[2]), 0.0),
        "descent_speed_mps": max(-float(velocity[2]), 0.0),
        "control_scale": 1.0,
        "horizontal_speed_ok": True,
        "climb_speed_ok": True,
        "descent_speed_ok": True,
        "turn_rate_ok": True,
        "control_acceleration_ok": True,
        "world_acceleration_ok": True,
        "all_constraints_ok": True,
    }


def _usv_initial_row(state: UsvState) -> dict[str, float | bool | str]:
    velocity = usv_velocity(state)
    return {
        "time_s": 0.0,
        "segment_label": "初始状态",
        "x_m": state.x,
        "y_m": state.y,
        "speed_mps": state.speed,
        "psi_rad": state.psi,
        "vx_mps": float(velocity[0]),
        "vy_mps": float(velocity[1]),
        "requested_acceleration_mps2": 0.0,
        "requested_turn_rate_radps": 0.0,
        "executed_acceleration_mps2": 0.0,
        "executed_turn_rate_radps": 0.0,
        "requested_control_accel_mps2": 0.0,
        "executed_control_accel_mps2": 0.0,
        "world_accel_mps2": 0.0,
        "control_scale": 1.0,
        "speed_ok": True,
        "forward_motion_ok": True,
        "turn_rate_ok": True,
        "control_acceleration_ok": True,
        "world_acceleration_ok": True,
        "all_constraints_ok": True,
    }


def simulate_uav_profile(profile: UavProfile, dt: float) -> list[dict[str, float | bool | str]]:
    """将无人机分段控制表展开为连续的真实状态样本。"""

    state = profile.initial_state
    rows = [_uav_initial_row(state)]
    time_s = 0.0
    for segment in profile.segments:
        for _ in range(_validate_duration(segment.duration_s, dt)):
            state, diagnostics = advance_uav(state, segment.control, dt)
            if not diagnostics["all_constraints_ok"]:
                raise RuntimeError(f"无人机段“{segment.label}”出现约束越界")
            time_s += dt
            rows.append(
                {
                    "time_s": time_s,
                    "segment_label": segment.label,
                    "x_m": state.x,
                    "y_m": state.y,
                    "z_m": state.z,
                    "speed_mps": state.speed,
                    "chi_rad": state.chi,
                    "gamma_rad": state.gamma,
                    **diagnostics,
                }
            )
    return rows


def simulate_usv_profile(profile: UsvProfile, dt: float) -> list[dict[str, float | bool | str]]:
    """将无人船分段控制表展开为连续的真实状态样本。"""

    state = profile.initial_state
    rows = [_usv_initial_row(state)]
    time_s = 0.0
    for segment in profile.segments:
        for _ in range(_validate_duration(segment.duration_s, dt)):
            state, diagnostics = advance_usv(state, segment.control, dt)
            if not diagnostics["all_constraints_ok"]:
                raise RuntimeError(f"无人船段“{segment.label}”出现约束越界")
            time_s += dt
            rows.append(
                {
                    "time_s": time_s,
                    "segment_label": segment.label,
                    "x_m": state.x,
                    "y_m": state.y,
                    "speed_mps": state.speed,
                    "psi_rad": state.psi,
                    **diagnostics,
                }
            )
    return rows
