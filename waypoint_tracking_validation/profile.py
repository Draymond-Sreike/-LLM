"""本实验的冻结时钟、几何合同和首轮控制候选。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _positive(value: float, name: str) -> float:
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} 必须是有限正数")
    return converted


def _nonnegative(value: float, name: str) -> float:
    converted = float(value)
    if not math.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} 必须是有限非负数")
    return converted


@dataclass(frozen=True)
class CascadeGains:
    """位置 P 与机体系可执行速度 PI 的工程候选增益。"""

    position_kp: float = 0.8
    velocity_kp: float = 1.2
    velocity_ki: float = 0.18
    antiwindup: float = 0.8
    integral_limit: float = 0.8

    def __post_init__(self) -> None:
        _positive(self.position_kp, "position_kp")
        _positive(self.velocity_kp, "velocity_kp")
        _nonnegative(self.velocity_ki, "velocity_ki")
        _nonnegative(self.antiwindup, "antiwindup")
        _positive(self.integral_limit, "integral_limit")


@dataclass(frozen=True)
class TrackingProfile:
    """A* 航点连续跟踪实验的运行合同。"""

    dt_s: float = 0.01
    waypoint_radius_m: float = 5.0
    cruise_mps: float = 5.0
    max_duration_s: float = 240.0
    terminal_position_tolerance_m: float = 2.0
    terminal_speed_tolerance_mps: float = 0.25
    terminal_hold_s: float = 5.0
    minimum_middle_pass_speed_mps: float = 0.50
    reference_minimum_speed_mps: float = 0.50
    gains: CascadeGains = field(default_factory=CascadeGains)

    def __post_init__(self) -> None:
        _positive(self.dt_s, "dt_s")
        _positive(self.waypoint_radius_m, "waypoint_radius_m")
        _positive(self.cruise_mps, "cruise_mps")
        _positive(self.max_duration_s, "max_duration_s")
        _positive(self.terminal_position_tolerance_m, "terminal_position_tolerance_m")
        _positive(self.terminal_speed_tolerance_mps, "terminal_speed_tolerance_mps")
        _positive(self.terminal_hold_s, "terminal_hold_s")
        _nonnegative(self.minimum_middle_pass_speed_mps, "minimum_middle_pass_speed_mps")
        _nonnegative(self.reference_minimum_speed_mps, "reference_minimum_speed_mps")
        if self.minimum_middle_pass_speed_mps > self.cruise_mps:
            raise ValueError("minimum_middle_pass_speed_mps 不能高于 cruise_mps")
        if self.reference_minimum_speed_mps > self.cruise_mps:
            raise ValueError("reference_minimum_speed_mps 不能高于 cruise_mps")
        if not isinstance(self.gains, CascadeGains):
            raise TypeError("gains 必须是 CascadeGains")


def default_profile() -> TrackingProfile:
    return TrackingProfile()


def frozen_direction_pid_gains() -> dict[str, float]:
    """从本地字节快照读取 stop2_v1 的已选方向 PID 增益。"""

    selected_path = Path(__file__).resolve().parent / "vendor" / "pid_validation" / "stop2_calibration" / "selected.json"
    with selected_path.open("r", encoding="utf-8") as handle:
        payload: Any = json.load(handle)
    gains = payload.get("gains") if isinstance(payload, dict) else None
    if not isinstance(gains, dict):
        raise ValueError("PID 快照缺少 gains")
    required = ("kp", "kd", "ki", "antiwindup", "integral_limit")
    result: dict[str, float] = {}
    for name in required:
        if name not in gains:
            raise ValueError(f"PID 快照缺少 {name}")
        result[name] = float(gains[name])
        if not math.isfinite(result[name]):
            raise ValueError(f"PID 快照中的 {name} 非有限")
    return result


__all__ = ["CascadeGains", "TrackingProfile", "default_profile", "frozen_direction_pid_gains"]
