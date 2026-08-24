"""第四章固定 B′ 场景、参数和不可变纯数据合同。

本模块只描述场景，不执行动力学、滤波、分配、规划、碰撞或可视化。
敌方逃逸距离阈值是首版暂定工程候选，必须在 Task 8 预实验中复核。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias


Platform: TypeAlias = Literal["uav", "usv"]
Side: TypeAlias = Literal["friendly", "enemy"]
Role: TypeAlias = Literal["scout", "striker", "target"]
Medium: TypeAlias = Literal["air", "underwater", "surface"]
Vector2: TypeAlias = tuple[float, float]
Vector3: TypeAlias = tuple[float, float, float]

_MAP_BOUNDS: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (0.0, 3000.0),
    (0.0, 3000.0),
    (-200.0, 300.0),
)
_FULL_HEIGHT = (-200.0, 300.0)
_FRIENDLY_GROUPS = (
    "FUAV-G1",
    "FUAV-G2",
    "FUAV-G3",
    "FUSV-G1",
    "FUSV-G2",
    "FUSV-G3",
)


def _finite_number(value: object, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _vector(value: Sequence[object], length: int, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} numbers")
    return tuple(_finite_number(item, f"{name}[{index}]") for index, item in enumerate(value))


def _vector2(value: Sequence[object], name: str) -> Vector2:
    x, y = _vector(value, 2, name)
    return (x, y)


def _vector3(value: Sequence[object], name: str) -> Vector3:
    x, y, z = _vector(value, 3, name)
    return (x, y, z)


def _readonly_mapping(value: Mapping[object, object]) -> MappingProxyType:
    return MappingProxyType(dict(value))


@dataclass(frozen=True, slots=True)
class UnitSpec:
    """一个运动单位的静态身份、初始位置和零初始运动状态。"""

    unit_id: str
    side: Side
    platform: Platform
    role: Role
    initial_group_id: str | None
    initial_position_m: Vector3
    initial_medium: Medium
    initial_velocity_mps: Vector3 = (0.0, 0.0, 0.0)
    initial_angular_velocity_radps: Vector3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not self.unit_id:
            raise ValueError("unit_id must not be empty")
        if self.side not in ("friendly", "enemy"):
            raise ValueError(f"unsupported side: {self.side!r}")
        if self.platform not in ("uav", "usv"):
            raise ValueError(f"unsupported platform: {self.platform!r}")
        if self.role not in ("scout", "striker", "target"):
            raise ValueError(f"unsupported role: {self.role!r}")
        if self.initial_medium not in ("air", "underwater", "surface"):
            raise ValueError(f"unsupported medium: {self.initial_medium!r}")
        object.__setattr__(self, "initial_position_m", _vector3(self.initial_position_m, "initial_position_m"))
        object.__setattr__(self, "initial_velocity_mps", _vector3(self.initial_velocity_mps, "initial_velocity_mps"))
        object.__setattr__(
            self,
            "initial_angular_velocity_radps",
            _vector3(self.initial_angular_velocity_radps, "initial_angular_velocity_radps"),
        )


@dataclass(frozen=True, slots=True)
class CylinderObstacle:
    """贯穿地图全高度的圆柱障碍物。"""

    obstacle_id: str
    center_xy_m: Vector2
    radius_m: float
    z_min_m: float
    z_max_m: float

    def __post_init__(self) -> None:
        if not self.obstacle_id:
            raise ValueError("obstacle_id must not be empty")
        object.__setattr__(self, "center_xy_m", _vector2(self.center_xy_m, "center_xy_m"))
        object.__setattr__(self, "radius_m", _finite_number(self.radius_m, "radius_m"))
        object.__setattr__(self, "z_min_m", _finite_number(self.z_min_m, "z_min_m"))
        object.__setattr__(self, "z_max_m", _finite_number(self.z_max_m, "z_max_m"))


@dataclass(frozen=True, slots=True)
class UavMotionLimits:
    """跨介质无人机的机体系首轮运动能力包（SI 单位）。"""

    u_max_mps: float
    w_abs_max_mps: float
    linear_acceleration_max_mps2: float
    q_abs_max_radps: float
    r_abs_max_radps: float
    angular_acceleration_max_radps2: float
    u_acceleration_abs_max_mps2: float | None = None
    w_acceleration_abs_max_mps2: float | None = None
    q_angular_acceleration_abs_radps2: float | None = None
    r_angular_acceleration_abs_radps2: float | None = None
    v_fixed_mps: float = 0.0
    p_fixed_radps: float = 0.0

    def __post_init__(self) -> None:
        numeric_names = (
            "u_max_mps",
            "w_abs_max_mps",
            "linear_acceleration_max_mps2",
            "q_abs_max_radps",
            "r_abs_max_radps",
            "angular_acceleration_max_radps2",
            "v_fixed_mps",
            "p_fixed_radps",
        )
        for name in numeric_names:
            value = _finite_number(getattr(self, name), name)
            if name not in ("v_fixed_mps", "p_fixed_radps") and value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        individual = {
            "u_acceleration_abs_max_mps2": self.u_acceleration_abs_max_mps2,
            "w_acceleration_abs_max_mps2": self.w_acceleration_abs_max_mps2,
            "q_angular_acceleration_abs_radps2": self.q_angular_acceleration_abs_radps2,
            "r_angular_acceleration_abs_radps2": self.r_angular_acceleration_abs_radps2,
        }
        for name, value in individual.items():
            if value is None:
                value = getattr(
                    self,
                    "linear_acceleration_max_mps2"
                    if name in ("u_acceleration_abs_max_mps2", "w_acceleration_abs_max_mps2")
                    else "angular_acceleration_max_radps2",
                )
            value = _finite_number(value, name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)

    @property
    def u_acceleration_max_mps2(self) -> float:
        return self.u_acceleration_abs_max_mps2  # type: ignore[return-value]

    @property
    def w_acceleration_max_mps2(self) -> float:
        return self.w_acceleration_abs_max_mps2  # type: ignore[return-value]

    @property
    def q_angular_acceleration_abs_max_radps2(self) -> float:
        return self.q_angular_acceleration_abs_radps2  # type: ignore[return-value]

    @property
    def r_angular_acceleration_abs_max_radps2(self) -> float:
        return self.r_angular_acceleration_abs_radps2  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class UsvMotionLimits:
    """无人船的船体系首轮平面运动能力包（SI 单位）。"""

    u_max_mps: float
    linear_acceleration_max_mps2: float
    r_abs_max_radps: float
    angular_acceleration_max_radps2: float
    planar_acceleration_max_mps2: float
    v_fixed_mps: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "u_max_mps",
            "linear_acceleration_max_mps2",
            "r_abs_max_radps",
            "angular_acceleration_max_radps2",
            "planar_acceleration_max_mps2",
            "v_fixed_mps",
        ):
            value = _finite_number(getattr(self, name), name)
            if name != "v_fixed_mps" and value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)

    @property
    def u_acceleration_max_mps2(self) -> float:
        return self.linear_acceleration_max_mps2

    @property
    def a_u_max_mps2(self) -> float:
        return self.linear_acceleration_max_mps2


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """第四章 Task 1 的完整、不可变场景配置。"""

    random_seed: int
    map_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    water_surface_z_m: float
    friendly_units: tuple[UnitSpec, ...]
    enemy_targets: tuple[UnitSpec, ...]
    obstacles: tuple[CylinderObstacle, ...]
    initial_group_targets: Mapping[str, str]
    target_noise_seeds: Mapping[str, int]
    uav_motion_limits: Mapping[tuple[Side, str], UavMotionLimits]
    usv_motion_limits: Mapping[Side, UsvMotionLimits]
    dt_s: float
    duration_s: float
    collision_distance_m: float
    hard_clearance_m: float
    repulsion_range_m: float
    repulsion_split_m: float
    repulsion_gain: float
    repulsion_weight_cap: float
    voxel_size_m: float
    waypoint_radius_m: float
    replan_period_s: float
    replan_target_displacement_m: float
    uav_detection_range_m: float
    usv_detection_range_m: float
    uav_follow_soft_limit_m: float
    usv_follow_soft_limit_m: float
    uav_scout_standoff_m: float
    usv_scout_standoff_m: float
    position_noise_sigma_m: float
    enemy_escape_near_m: float
    enemy_escape_far_m: float
    enemy_escape_threshold_status: str

    def __post_init__(self) -> None:
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise TypeError("random_seed must be an int")
        bounds = tuple(tuple(_finite_number(v, "map_bounds_m") for v in axis) for axis in self.map_bounds_m)
        if len(bounds) != 3 or any(len(axis) != 2 or axis[0] > axis[1] for axis in bounds):
            raise ValueError("map_bounds_m must contain three ordered min/max pairs")
        object.__setattr__(self, "map_bounds_m", bounds)
        object.__setattr__(self, "water_surface_z_m", _finite_number(self.water_surface_z_m, "water_surface_z_m"))
        object.__setattr__(self, "friendly_units", tuple(self.friendly_units))
        object.__setattr__(self, "enemy_targets", tuple(self.enemy_targets))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        object.__setattr__(self, "initial_group_targets", _readonly_mapping(self.initial_group_targets))
        object.__setattr__(self, "target_noise_seeds", _readonly_mapping(self.target_noise_seeds))
        object.__setattr__(self, "uav_motion_limits", _readonly_mapping(self.uav_motion_limits))
        object.__setattr__(self, "usv_motion_limits", _readonly_mapping(self.usv_motion_limits))
        for name in (
            "dt_s",
            "duration_s",
            "collision_distance_m",
            "hard_clearance_m",
            "repulsion_range_m",
            "repulsion_split_m",
            "repulsion_gain",
            "repulsion_weight_cap",
            "voxel_size_m",
            "waypoint_radius_m",
            "replan_period_s",
            "replan_target_displacement_m",
            "uav_detection_range_m",
            "usv_detection_range_m",
            "uav_follow_soft_limit_m",
            "usv_follow_soft_limit_m",
            "uav_scout_standoff_m",
            "usv_scout_standoff_m",
            "position_noise_sigma_m",
            "enemy_escape_near_m",
            "enemy_escape_far_m",
        ):
            value = _finite_number(getattr(self, name), name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)


def derive_target_seed(random_seed: int, target_id: str) -> int:
    """由总种子和稳定目标编号派生可跨进程复现的 64 位子种子。"""

    payload = f"chapter4|{int(random_seed)}|{target_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def _friendly_group(group_id: str, platform: Platform, medium: Medium, positions: tuple[Vector3, Vector3, Vector3, Vector3]) -> tuple[UnitSpec, ...]:
    prefix = group_id
    roles = ("scout", "striker", "striker", "striker")
    suffixes = ("SC", "ST1", "ST2", "ST3")
    return tuple(
        UnitSpec(
            unit_id=f"{prefix}-{suffix}",
            side="friendly",
            platform=platform,
            role=role,  # type: ignore[arg-type]
            initial_group_id=group_id,
            initial_position_m=position,
            initial_medium=medium,
        )
        for suffix, role, position in zip(suffixes, roles, positions)
    )


def _target(unit_id: str, platform: Platform, position: Vector3, medium: Medium) -> UnitSpec:
    return UnitSpec(
        unit_id=unit_id,
        side="enemy",
        platform=platform,
        role="target",
        initial_group_id=None,
        initial_position_m=position,
        initial_medium=medium,
    )


def _uav_limits(
    *,
    u_max: float,
    w_max: float,
    linear_acc: float,
    q_max_deg: float,
    r_max_deg: float,
    angular_acc_deg: float,
    u_acc: float,
    w_acc: float,
    q_acc_deg: float,
    r_acc_deg: float,
) -> UavMotionLimits:
    return UavMotionLimits(
        u_max_mps=u_max,
        w_abs_max_mps=w_max,
        linear_acceleration_max_mps2=linear_acc,
        q_abs_max_radps=math.radians(q_max_deg),
        r_abs_max_radps=math.radians(r_max_deg),
        angular_acceleration_max_radps2=math.radians(angular_acc_deg),
        u_acceleration_abs_max_mps2=u_acc,
        w_acceleration_abs_max_mps2=w_acc,
        q_angular_acceleration_abs_radps2=math.radians(q_acc_deg),
        r_angular_acceleration_abs_radps2=math.radians(r_acc_deg),
    )


def build_fixed_scenario(random_seed: int) -> ScenarioConfig:
    """构造唯一固定 B′ 场景；`random_seed` 只影响目标量测噪声子种子。"""

    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("random_seed must be an int")

    friendly_units = (
        *_friendly_group(
            "FUAV-G1",
            "uav",
            "air",
            ((350.0, 350.0, 120.0), (290.0, 300.0, 120.0), (250.0, 360.0, 120.0), (320.0, 240.0, 120.0)),
        ),
        *_friendly_group(
            "FUAV-G2",
            "uav",
            "air",
            ((520.0, 850.0, 180.0), (460.0, 800.0, 180.0), (420.0, 860.0, 180.0), (490.0, 740.0, 180.0)),
        ),
        *_friendly_group(
            "FUAV-G3",
            "uav",
            "underwater",
            ((800.0, 450.0, -90.0), (740.0, 400.0, -90.0), (700.0, 460.0, -90.0), (770.0, 340.0, -90.0)),
        ),
        *_friendly_group(
            "FUSV-G1",
            "usv",
            "surface",
            ((300.0, 650.0, 0.0), (240.0, 600.0, 0.0), (200.0, 660.0, 0.0), (270.0, 540.0, 0.0)),
        ),
        *_friendly_group(
            "FUSV-G2",
            "usv",
            "surface",
            ((650.0, 300.0, 0.0), (590.0, 250.0, 0.0), (550.0, 310.0, 0.0), (620.0, 190.0, 0.0)),
        ),
        *_friendly_group(
            "FUSV-G3",
            "usv",
            "surface",
            ((350.0, 1050.0, 0.0), (290.0, 1000.0, 0.0), (250.0, 1060.0, 0.0), (320.0, 940.0, 0.0)),
        ),
    )
    enemy_targets = (
        _target("EUAV-T1", "uav", (2200.0, 2000.0, 160.0), "air"),
        _target("EUAV-T2", "uav", (2700.0, 2600.0, 220.0), "air"),
        _target("EUAV-T3", "uav", (2700.0, 950.0, -100.0), "underwater"),
        _target("EUAV-T4", "uav", (2450.0, 1350.0, -140.0), "underwater"),
        _target("EUSV-T1", "usv", (2200.0, 2100.0, 0.0), "surface"),
        _target("EUSV-T2", "usv", (1950.0, 2050.0, 0.0), "surface"),
        _target("EUSV-T3", "usv", (2800.0, 950.0, 0.0), "surface"),
        _target("EUSV-T4", "usv", (2800.0, 2750.0, 0.0), "surface"),
    )
    obstacles = tuple(
        CylinderObstacle(obstacle_id, center, radius, *_FULL_HEIGHT)
        for obstacle_id, center, radius in (
            ("CYL-1", (900.0, 850.0), 120.0),
            ("CYL-2", (1350.0, 1300.0), 150.0),
            ("CYL-3", (1650.0, 700.0), 90.0),
            ("CYL-4", (1900.0, 1600.0), 170.0),
            ("CYL-5", (2250.0, 1000.0), 100.0),
            ("CYL-6", (2500.0, 1800.0), 140.0),
            ("CYL-7", (1450.0, 2100.0), 110.0),
            ("CYL-8", (2050.0, 2450.0), 160.0),
        )
    )
    target_ids = tuple(unit.unit_id for unit in enemy_targets)
    config = ScenarioConfig(
        random_seed=random_seed,
        map_bounds_m=_MAP_BOUNDS,
        water_surface_z_m=0.0,
        friendly_units=friendly_units,
        enemy_targets=enemy_targets,
        obstacles=obstacles,
        initial_group_targets={
            "FUAV-G1": "EUAV-T3",
            "FUAV-G2": "EUAV-T1",
            "FUAV-G3": "EUAV-T4",
            "FUSV-G1": "EUSV-T1",
            "FUSV-G2": "EUSV-T3",
            "FUSV-G3": "EUSV-T2",
        },
        target_noise_seeds={target_id: derive_target_seed(random_seed, target_id) for target_id in target_ids},
        uav_motion_limits={
            ("enemy", "air"): _uav_limits(
                u_max=20.0, w_max=4.0, linear_acc=1.5, q_max_deg=3.0, r_max_deg=9.0,
                angular_acc_deg=1.2, u_acc=1.5, w_acc=1.5, q_acc_deg=0.4, r_acc_deg=1.2,
            ),
            ("friendly", "air"): _uav_limits(
                u_max=30.0, w_max=6.0, linear_acc=2.25, q_max_deg=4.5, r_max_deg=13.5,
                angular_acc_deg=1.8, u_acc=2.25, w_acc=2.25, q_acc_deg=0.6, r_acc_deg=1.8,
            ),
            ("enemy", "underwater"): _uav_limits(
                u_max=10.0, w_max=2.0, linear_acc=0.75, q_max_deg=1.5, r_max_deg=4.5,
                angular_acc_deg=0.6, u_acc=0.75, w_acc=0.75, q_acc_deg=0.2, r_acc_deg=0.6,
            ),
            ("friendly", "underwater"): _uav_limits(
                u_max=15.0, w_max=3.0, linear_acc=1.125, q_max_deg=2.25, r_max_deg=6.75,
                angular_acc_deg=0.9, u_acc=1.125, w_acc=1.125, q_acc_deg=0.3, r_acc_deg=0.9,
            ),
        },
        usv_motion_limits={
            "enemy": UsvMotionLimits(15.0, 2.0, 0.10, 0.020, 2.0),
            "friendly": UsvMotionLimits(22.5, 3.0, 0.15, 0.030, 3.0),
        },
        dt_s=0.1,
        duration_s=600.0,
        collision_distance_m=1.0,
        hard_clearance_m=10.0,
        repulsion_range_m=200.0,
        repulsion_split_m=50.0,
        repulsion_gain=40.0,
        repulsion_weight_cap=1.0,
        voxel_size_m=25.0,
        waypoint_radius_m=5.0,
        replan_period_s=5.0,
        replan_target_displacement_m=50.0,
        uav_detection_range_m=450.0,
        usv_detection_range_m=350.0,
        uav_follow_soft_limit_m=250.0,
        usv_follow_soft_limit_m=200.0,
        uav_scout_standoff_m=150.0,
        usv_scout_standoff_m=100.0,
        position_noise_sigma_m=1.5,
        enemy_escape_near_m=300.0,
        enemy_escape_far_m=1000.0,
        enemy_escape_threshold_status=(
            "首版暂定工程候选；等待实现效果，并在 Task 8 固定场景预实验复核，"
            "不得写成最终论文定值"
        ),
    )
    validate_scenario(config)
    return config


def _check_finite_parameters(config: ScenarioConfig, errors: list[str]) -> None:
    positive_names = (
        "dt_s", "duration_s", "collision_distance_m", "hard_clearance_m", "repulsion_range_m",
        "repulsion_split_m", "repulsion_gain", "voxel_size_m", "waypoint_radius_m",
        "replan_period_s", "replan_target_displacement_m", "uav_detection_range_m",
        "usv_detection_range_m", "uav_follow_soft_limit_m", "usv_follow_soft_limit_m",
        "uav_scout_standoff_m", "usv_scout_standoff_m", "position_noise_sigma_m",
    )
    for name in positive_names:
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0.0:
            errors.append(f"{name} must be positive and finite")
    if not math.isfinite(config.repulsion_weight_cap) or not 0.0 < config.repulsion_weight_cap <= 1.0:
        errors.append("repulsion_weight_cap must be in (0, 1]")
    if config.enemy_escape_near_m <= 0.0 or config.enemy_escape_far_m <= config.enemy_escape_near_m:
        errors.append("enemy escape thresholds must satisfy 0 < near < far")
    if "首版暂定工程候选" not in config.enemy_escape_threshold_status or "Task 8" not in config.enemy_escape_threshold_status:
        errors.append("enemy escape thresholds must remain marked as Task 8 engineering candidates")


def _check_motion_limits(config: ScenarioConfig, errors: list[str]) -> None:
    expected_uav_keys = {
        ("enemy", "air"),
        ("friendly", "air"),
        ("enemy", "underwater"),
        ("friendly", "underwater"),
    }
    if set(config.uav_motion_limits) != expected_uav_keys:
        errors.append("uav_motion_limits must contain exactly both sides in air and underwater")
    if set(config.usv_motion_limits) != {"enemy", "friendly"}:
        errors.append("usv_motion_limits must contain exactly enemy and friendly")
    for key, limits in config.uav_motion_limits.items():
        for name in (
            "u_max_mps", "w_abs_max_mps", "linear_acceleration_max_mps2", "q_abs_max_radps",
            "r_abs_max_radps", "angular_acceleration_max_radps2", "u_acceleration_abs_max_mps2",
            "w_acceleration_abs_max_mps2", "q_angular_acceleration_abs_radps2",
            "r_angular_acceleration_abs_radps2",
        ):
            value = getattr(limits, name)
            if not math.isfinite(value) or value < 0.0:
                errors.append(f"invalid UAV limit {key!r}.{name}")
        if limits.v_fixed_mps != 0.0 or limits.p_fixed_radps != 0.0:
            errors.append(f"UAV {key!r} must keep v=p=0")
    for key, limits in config.usv_motion_limits.items():
        for name in (
            "u_max_mps", "linear_acceleration_max_mps2", "r_abs_max_radps",
            "angular_acceleration_max_radps2", "planar_acceleration_max_mps2",
        ):
            value = getattr(limits, name)
            if not math.isfinite(value) or value < 0.0:
                errors.append(f"invalid USV limit {key!r}.{name}")
        if limits.v_fixed_mps != 0.0:
            errors.append(f"USV {key!r} must keep v=0")


def validate_scenario(config: ScenarioConfig) -> None:
    """校验 Task 1 的固定场景和纯数据边界；失败时抛出 ``ValueError``。"""

    errors: list[str] = []
    if not isinstance(config, ScenarioConfig):
        raise TypeError("config must be a ScenarioConfig")
    if config.map_bounds_m != _MAP_BOUNDS:
        errors.append("map_bounds_m must be the fixed 3 km by 3 km B′ bounds")
    if config.water_surface_z_m != 0.0:
        errors.append("water_surface_z_m must be 0")
    if len(config.friendly_units) != 24:
        errors.append("there must be 24 friendly units")
    if len(config.enemy_targets) != 8:
        errors.append("there must be 8 enemy targets")
    if len(config.obstacles) != 8:
        errors.append("there must be 8 cylinder obstacles")

    all_units = (*config.friendly_units, *config.enemy_targets)
    all_ids = [unit.unit_id for unit in all_units]
    all_ids.extend(obstacle.obstacle_id for obstacle in config.obstacles)
    if len(all_ids) != len(set(all_ids)):
        errors.append("unit and obstacle IDs must be unique")

    for unit in all_units:
        x, y, z = unit.initial_position_m
        for value in (x, y, z, *unit.initial_velocity_mps, *unit.initial_angular_velocity_radps):
            if not math.isfinite(value):
                errors.append(f"unit {unit.unit_id} has a non-finite value")
        for coordinate, bounds, axis in zip((x, y, z), config.map_bounds_m, "xyz"):
            if not bounds[0] <= coordinate <= bounds[1]:
                errors.append(f"unit {unit.unit_id} coordinate {axis} is outside the map")
        if unit.platform == "usv" and unit.initial_medium != "surface":
            errors.append(f"USV {unit.unit_id} must start on the surface")
        if unit.platform == "uav" and unit.initial_medium not in ("air", "underwater"):
            errors.append(f"UAV {unit.unit_id} must start in air or underwater")
        if any(value != 0.0 for value in (*unit.initial_velocity_mps, *unit.initial_angular_velocity_radps)):
            errors.append(f"unit {unit.unit_id} must start at rest")
        if unit.side == "friendly":
            if unit.role not in ("scout", "striker") or unit.initial_group_id is None:
                errors.append(f"friendly unit {unit.unit_id} has invalid role or group")
        elif unit.role != "target" or unit.initial_group_id is not None:
            errors.append(f"enemy target {unit.unit_id} has invalid role or group")

    groups: dict[str, list[UnitSpec]] = {}
    for unit in config.friendly_units:
        if unit.initial_group_id is not None:
            groups.setdefault(unit.initial_group_id, []).append(unit)
    if set(groups) != set(_FRIENDLY_GROUPS):
        errors.append("friendly groups must be the six fixed FUAV/FUSV groups")
    for group_id, units in groups.items():
        if len(units) != 4:
            errors.append(f"group {group_id} must contain one scout and three strikers")
        if sum(unit.role == "scout" for unit in units) != 1 or sum(unit.role == "striker" for unit in units) != 3:
            errors.append(f"group {group_id} has an invalid role composition")
        if len({unit.platform for unit in units}) != 1:
            errors.append(f"group {group_id} must use one platform")

    targets = {unit.unit_id: unit for unit in config.enemy_targets}
    friendly_groups = {group_id: units[0].platform for group_id, units in groups.items() if units}
    if set(config.initial_group_targets) != set(_FRIENDLY_GROUPS):
        errors.append("initial_group_targets must contain all six fixed groups")
    assigned_targets: list[str] = []
    for group_id, target_id in config.initial_group_targets.items():
        target = targets.get(target_id)
        if target is None:
            errors.append(f"initial assignment {group_id}->{target_id} references a missing target")
            continue
        assigned_targets.append(target_id)
        platform = friendly_groups.get(group_id)
        if platform == "uav" and target.platform not in ("uav", "usv"):
            errors.append(f"UAV group {group_id} has an illegal target platform")
        if platform == "usv" and target.platform != "usv":
            errors.append(f"USV group {group_id} cannot pursue an UAV target")
    if len(assigned_targets) != len(set(assigned_targets)):
        errors.append("frozen initial assignments must cover distinct targets")

    points = [(unit.initial_position_m[0], unit.initial_position_m[1]) for unit in all_units]
    for index, point in enumerate(points):
        for other in points[index + 1 :]:
            if math.dist(point, other) < 50.0:
                errors.append("initial horizontal unit spacing must be at least 50 m")
                break
    for obstacle in config.obstacles:
        cx, cy = obstacle.center_xy_m
        if not math.isfinite(cx) or not math.isfinite(cy):
            errors.append(f"obstacle {obstacle.obstacle_id} has a non-finite center")
        if not config.map_bounds_m[0][0] <= cx <= config.map_bounds_m[0][1] or not config.map_bounds_m[1][0] <= cy <= config.map_bounds_m[1][1]:
            errors.append(f"obstacle {obstacle.obstacle_id} center is outside the map")
        if not 80.0 <= obstacle.radius_m <= 180.0:
            errors.append(f"obstacle {obstacle.obstacle_id} radius must be in [80, 180] m")
        if (obstacle.z_min_m, obstacle.z_max_m) != _FULL_HEIGHT:
            errors.append(f"obstacle {obstacle.obstacle_id} must span the full map height")
        for unit in all_units:
            distance = math.dist(unit.initial_position_m[:2], obstacle.center_xy_m)
            if distance < obstacle.radius_m + config.hard_clearance_m:
                errors.append(f"unit {unit.unit_id} starts inside the hard-expanded {obstacle.obstacle_id}")
    _check_finite_parameters(config, errors)
    _check_motion_limits(config, errors)

    target_ids = set(targets)
    if set(config.target_noise_seeds) != target_ids:
        errors.append("target_noise_seeds must contain exactly the eight target IDs")
    for target_id, seed in config.target_noise_seeds.items():
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            errors.append(f"target noise seed for {target_id} must be a non-negative int")
        elif seed != derive_target_seed(config.random_seed, target_id):
            errors.append(f"target noise seed for {target_id} does not match the stable derivation")
    if len(set(config.target_noise_seeds.values())) != len(config.target_noise_seeds):
        errors.append("target noise seeds must be independent")

    if errors:
        raise ValueError("invalid ScenarioConfig: " + "; ".join(errors))


__all__ = [
    "Platform",
    "Side",
    "Role",
    "Medium",
    "UnitSpec",
    "CylinderObstacle",
    "UavMotionLimits",
    "UsvMotionLimits",
    "ScenarioConfig",
    "build_fixed_scenario",
    "derive_target_seed",
    "validate_scenario",
]
