"""Task 3：第三章普通 KF 在线适配、独立量测流与规划真值隔离。

本模块的规划出口只有 :class:`EstimatedTargetState` 和
:class:`PlanningSnapshot`。敌方 ``TruthState``、滤波器对象、协方差及校正前
预测量均不属于这里的公开数据合同。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import sys
from threading import RLock
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from .scenario import CylinderObstacle, Medium, Platform, Role


_POSITION_DIMENSION = 3
_INITIALIZATION_POINT_COUNT = 8
_CHAPTER3_DIRECTORY = Path(__file__).resolve().parents[1] / "chapter3_trajectory_prototype"
_CHAPTER3_MODULE_NAMES = (
    "measurement_pipeline",
    "state_estimators",
    "unified_six_state_estimators",
)


def _readonly_vector(
    values: Sequence[float] | np.ndarray,
    *,
    name: str,
    allow_nonfinite: bool,
) -> np.ndarray:
    """复制长度为 3 的向量，并禁止调用方通过数组别名回写。"""

    vector = np.asarray(values, dtype=float)
    if vector.shape != (_POSITION_DIMENSION,):
        raise ValueError(f"{name} 必须是长度为 3 的向量")
    if not allow_nonfinite and not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 不能包含非有限数值")
    copied = vector.copy()
    copied.setflags(write=False)
    return copied


def _finite_time(value: float, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是有限数") from error
    if not math.isfinite(converted):
        raise ValueError(f"{name} 必须是有限数")
    return converted


def _readonly_mapping(values: Mapping[str, Any]) -> MappingProxyType:
    return MappingProxyType(dict(values))


@dataclass(frozen=True, slots=True)
class NoisyPositionMeasurement:
    """一个敌方目标在单个时刻的三维带噪位置量测。

    该对象允许暂存非有限原始量测，供适配器将其显式标记为无效并写入诊断；它
    本身不会进入规划快照。
    """

    target_id: str
    time_s: float
    position_m: np.ndarray

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ValueError("target_id 不能为空")
        object.__setattr__(self, "time_s", float(self.time_s))
        object.__setattr__(
            self,
            "position_m",
            _readonly_vector(
                self.position_m, name="position_m", allow_nonfinite=True
            ),
        )


@dataclass(frozen=True, slots=True)
class EstimatedTargetState:
    """规划可见的当前校正估计；数组始终有限、复制且只读。"""

    target_id: str
    time_s: float
    initialization_complete: bool
    position_m: np.ndarray
    velocity_mps: np.ndarray
    valid: bool

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ValueError("target_id 不能为空")
        object.__setattr__(self, "time_s", _finite_time(self.time_s, "time_s"))
        if not isinstance(self.initialization_complete, bool):
            raise TypeError("initialization_complete 必须是 bool")
        if not isinstance(self.valid, bool):
            raise TypeError("valid 必须是 bool")
        object.__setattr__(
            self,
            "position_m",
            _readonly_vector(
                self.position_m, name="position_m", allow_nonfinite=False
            ),
        )
        object.__setattr__(
            self,
            "velocity_mps",
            _readonly_vector(
                self.velocity_mps, name="velocity_mps", allow_nonfinite=False
            ),
        )


@dataclass(frozen=True, slots=True)
class FriendlyPlanningState:
    """规划可见的己方自身状态，不包含敌方真值或滤波器内部对象。"""

    unit_id: str
    platform: Platform
    role: Role
    group_id: str | None
    medium: Medium
    position_m: np.ndarray
    velocity_mps: np.ndarray
    alive: bool

    def __post_init__(self) -> None:
        if not self.unit_id:
            raise ValueError("unit_id 不能为空")
        if self.platform not in ("uav", "usv"):
            raise ValueError(f"不支持的平台: {self.platform!r}")
        if self.role not in ("scout", "striker"):
            raise ValueError(f"己方 role 不支持: {self.role!r}")
        if self.medium not in ("air", "underwater", "surface"):
            raise ValueError(f"不支持的介质: {self.medium!r}")
        if not isinstance(self.alive, bool):
            raise TypeError("alive 必须是 bool")
        object.__setattr__(
            self,
            "position_m",
            _readonly_vector(
                self.position_m, name="position_m", allow_nonfinite=False
            ),
        )
        object.__setattr__(
            self,
            "velocity_mps",
            _readonly_vector(
                self.velocity_mps, name="velocity_mps", allow_nonfinite=False
            ),
        )


def _copy_estimated_state(state: EstimatedTargetState) -> EstimatedTargetState:
    return EstimatedTargetState(
        target_id=state.target_id,
        time_s=state.time_s,
        initialization_complete=state.initialization_complete,
        position_m=state.position_m,
        velocity_mps=state.velocity_mps,
        valid=state.valid,
    )


def _copy_friendly_state(state: FriendlyPlanningState) -> FriendlyPlanningState:
    return FriendlyPlanningState(
        unit_id=state.unit_id,
        platform=state.platform,
        role=state.role,
        group_id=state.group_id,
        medium=state.medium,
        position_m=state.position_m,
        velocity_mps=state.velocity_mps,
        alive=state.alive,
    )


@dataclass(frozen=True, slots=True)
class PlanningSnapshot:
    """分配、规划与控制允许读取的不可变输入快照。"""

    target_estimates: Mapping[str, EstimatedTargetState]
    friendly_states: Mapping[str, FriendlyPlanningState]
    obstacles: tuple[CylinderObstacle, ...]
    legal_pursuits: Mapping[Platform, tuple[Platform, ...]]
    group_targets: Mapping[str, str]

    def __post_init__(self) -> None:
        estimates: dict[str, EstimatedTargetState] = {}
        for target_id, state in self.target_estimates.items():
            if target_id != state.target_id:
                raise ValueError("target_estimates 的键必须与 target_id 一致")
            if not state.valid:
                raise ValueError("valid=False 的目标估计不能进入 PlanningSnapshot")
            estimates[target_id] = _copy_estimated_state(state)

        friendlies: dict[str, FriendlyPlanningState] = {}
        for unit_id, state in self.friendly_states.items():
            if unit_id != state.unit_id:
                raise ValueError("friendly_states 的键必须与 unit_id 一致")
            friendlies[unit_id] = _copy_friendly_state(state)

        pursuits: dict[Platform, tuple[Platform, ...]] = {}
        for platform, targets in self.legal_pursuits.items():
            if platform not in ("uav", "usv"):
                raise ValueError(f"不支持的追击平台: {platform!r}")
            target_platforms = tuple(targets)
            if not target_platforms or any(
                target not in ("uav", "usv") for target in target_platforms
            ):
                raise ValueError("legal_pursuits 必须包含非空的合法平台序列")
            pursuits[platform] = target_platforms  # type: ignore[assignment]

        groups = {str(group_id): str(target_id) for group_id, target_id in self.group_targets.items()}
        object.__setattr__(self, "target_estimates", _readonly_mapping(estimates))
        object.__setattr__(self, "friendly_states", _readonly_mapping(friendlies))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        object.__setattr__(self, "legal_pursuits", _readonly_mapping(pursuits))
        object.__setattr__(self, "group_targets", _readonly_mapping(groups))


def build_planning_snapshot(
    *,
    target_estimates: Mapping[str, EstimatedTargetState],
    friendly_states: Mapping[str, FriendlyPlanningState],
    obstacles: Sequence[CylinderObstacle],
    legal_pursuits: Mapping[Platform, Sequence[Platform]],
    group_targets: Mapping[str, str],
) -> PlanningSnapshot:
    """只从允许的数据对象构造规划快照，不接收完整世界对象。"""

    return PlanningSnapshot(
        target_estimates=target_estimates,
        friendly_states=friendly_states,
        obstacles=tuple(obstacles),
        legal_pursuits={key: tuple(value) for key, value in legal_pursuits.items()},
        group_targets=group_targets,
    )


class EstimatorBackend(Protocol):
    """屏蔽第三章具体滤波器的最小在线适配合同。"""

    def current_estimate(self) -> Any:
        """返回当前校正状态。"""

    def step(self, position_measurement_m: np.ndarray) -> Any:
        """用一个位置量测执行一次预测—校正。"""


@dataclass(frozen=True, slots=True)
class _Chapter3Bindings:
    initialize_from_eight_positions: Any
    unified_linear_kalman_filter: Any
    unified_source_file: Path


_bindings_lock = RLock()
_bindings_cache: _Chapter3Bindings | None = None


def _verify_chapter3_module_source(module: Any, module_name: str) -> Path:
    source_text = getattr(module, "__file__", None)
    if not source_text:
        raise RuntimeError(f"第三章模块 {module_name} 没有可验证来源")
    source = Path(source_text).resolve()
    if source.parent != _CHAPTER3_DIRECTORY.resolve():
        raise RuntimeError(
            f"第三章模块 {module_name} 来源不正确: {source}；"
            f"期望目录: {_CHAPTER3_DIRECTORY.resolve()}"
        )
    return source


def _load_chapter3_bindings() -> _Chapter3Bindings:
    """受控加载第三章旧式本地导入模块，并在结束后恢复 ``sys.path``。"""

    global _bindings_cache
    with _bindings_lock:
        if _bindings_cache is not None:
            return _bindings_cache
        if not _CHAPTER3_DIRECTORY.is_dir():
            raise RuntimeError(f"第三章目录不存在: {_CHAPTER3_DIRECTORY}")

        original_path = tuple(sys.path)
        try:
            sys.path.insert(0, str(_CHAPTER3_DIRECTORY))
            modules: dict[str, Any] = {}
            for module_name in _CHAPTER3_MODULE_NAMES:
                existing = sys.modules.get(module_name)
                if existing is not None:
                    _verify_chapter3_module_source(existing, module_name)
                modules[module_name] = importlib.import_module(module_name)
                _verify_chapter3_module_source(modules[module_name], module_name)
        finally:
            sys.path[:] = original_path

        measurement_pipeline = modules["measurement_pipeline"]
        unified_module = modules["unified_six_state_estimators"]
        _bindings_cache = _Chapter3Bindings(
            initialize_from_eight_positions=measurement_pipeline.initialize_from_eight_positions,
            unified_linear_kalman_filter=unified_module.UnifiedLinearKalmanFilter,
            unified_source_file=_verify_chapter3_module_source(
                unified_module, "unified_six_state_estimators"
            ),
        )
        return _bindings_cache


def create_estimator_backend(platform: Platform, initialization: Any, dt_s: float) -> EstimatorBackend:
    """固定构造第三章统一六维普通 KF；不提供 EKF/CKF 选择入口。"""

    bindings = _load_chapter3_bindings()
    if platform == "uav":
        return bindings.unified_linear_kalman_filter.for_uav(initialization, dt_s=dt_s)
    if platform == "usv":
        return bindings.unified_linear_kalman_filter.for_usv(initialization, dt_s=dt_s)
    raise ValueError(f"不支持的平台: {platform}")


class TargetMeasurementStream:
    """一个目标独占一条确定性噪声流，调用顺序不会影响其他目标。"""

    def __init__(
        self,
        target_id: str,
        platform: Platform,
        target_seed: int,
        sigma_m: float = 1.5,
    ) -> None:
        if not target_id:
            raise ValueError("target_id 不能为空")
        if platform not in ("uav", "usv"):
            raise ValueError(f"不支持的平台: {platform!r}")
        if not math.isfinite(float(sigma_m)) or sigma_m < 0.0:
            raise ValueError("sigma_m 必须是非负有限数")
        self.target_id = target_id
        self.platform = platform
        self.target_seed = int(target_seed)
        self.sigma_m = float(sigma_m)
        self._rng = np.random.default_rng(self.target_seed)

    def measure(
        self, time_s: float, truth_position_m: Sequence[float] | np.ndarray
    ) -> NoisyPositionMeasurement:
        """由隐藏真值位置生成一份量测；无人船只量测 x/y 并显式发布 z=0。"""

        finite_time = _finite_time(time_s, "time_s")
        truth_position = _readonly_vector(
            truth_position_m, name="truth_position_m", allow_nonfinite=False
        )
        if self.platform == "uav":
            noisy_position = truth_position + self._rng.normal(
                loc=0.0, scale=self.sigma_m, size=3
            )
        else:
            noisy_xy = truth_position[:2] + self._rng.normal(
                loc=0.0, scale=self.sigma_m, size=2
            )
            noisy_position = np.array([noisy_xy[0], noisy_xy[1], 0.0], dtype=float)
        return NoisyPositionMeasurement(self.target_id, finite_time, noisy_position)


class TargetEstimatorAdapter:
    """把一个目标的逐点量测适配为第四章可见的当前校正状态。"""

    def __init__(self, target_id: str, platform: Platform, dt_s: float = 0.1) -> None:
        if not target_id:
            raise ValueError("target_id 不能为空")
        if platform not in ("uav", "usv"):
            raise ValueError(f"不支持的平台: {platform!r}")
        self.target_id = target_id
        self.platform = platform
        self.dt_s = _finite_time(dt_s, "dt_s")
        if self.dt_s <= 0.0:
            raise ValueError("dt_s 必须为正数")
        self._times_s: list[float] = []
        self._positions_m: list[np.ndarray] = []
        self._backend: EstimatorBackend | None = None
        self._bindings: _Chapter3Bindings | None = None
        self._diagnostics: list[str] = []
        self._backend_step_count = 0
        self._last_safe_position_m = np.zeros(3, dtype=float)
        self._last_safe_velocity_mps = np.zeros(3, dtype=float)
        self._last_safe_time_s = 0.0

    @property
    def diagnostics(self) -> tuple[str, ...]:
        """可审计的错误记录；诊断不属于规划快照。"""

        return tuple(self._diagnostics)

    @property
    def backend_class_name(self) -> str | None:
        return None if self._backend is None else type(self._backend).__name__

    @property
    def backend_step_count(self) -> int:
        """初始化后实际发起的 ``step`` 调用次数；抛出异常的调用也计数。"""

        return self._backend_step_count

    @property
    def backend_source_file(self) -> str:
        """返回已验证的第三章统一 KF 文件来源，便于验收复核。"""

        if self._bindings is None:
            return ""
        return str(self._bindings.unified_source_file)

    def _invalid_output(self, measurement: NoisyPositionMeasurement, reason: str) -> EstimatedTargetState:
        self._diagnostics.append(reason)
        output_time_s = (
            float(measurement.time_s)
            if math.isfinite(float(measurement.time_s))
            else self._last_safe_time_s
        )
        return EstimatedTargetState(
            target_id=self.target_id,
            time_s=output_time_s,
            initialization_complete=self._backend is not None,
            position_m=self._last_safe_position_m,
            velocity_mps=self._last_safe_velocity_mps,
            valid=False,
        )

    def _measurement_position_or_invalid(
        self, measurement: NoisyPositionMeasurement
    ) -> tuple[np.ndarray | None, str | None]:
        if measurement.target_id != self.target_id:
            return None, "量测 target_id 与适配器不一致"
        if not math.isfinite(float(measurement.time_s)):
            return None, "量测 time_s 包含非有限数值"
        position = np.asarray(measurement.position_m, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            return None, "量测 position_m 包含非有限数值或形状错误"
        if self._times_s and measurement.time_s <= self._times_s[-1]:
            return None, "初始化量测时间必须严格递增"
        safe_position = position.copy()
        if self.platform == "usv":
            safe_position[2] = 0.0
        return safe_position, None

    def _publish_current_estimate(self, estimate: Any, time_s: float) -> EstimatedTargetState:
        position = np.asarray(estimate.position_m, dtype=float)
        velocity = np.asarray(estimate.velocity_mps, dtype=float)
        if position.shape != (3,) or velocity.shape != (3,) or not (
            np.all(np.isfinite(position)) and np.all(np.isfinite(velocity))
        ):
            return self._invalid_output(
                NoisyPositionMeasurement(self.target_id, time_s, np.zeros(3)),
                "普通 KF 返回非有限当前校正状态",
            )
        if self.platform == "usv":
            position = position.copy()
            velocity = velocity.copy()
            position[2] = 0.0
            velocity[2] = 0.0
        self._last_safe_position_m = position.copy()
        self._last_safe_velocity_mps = velocity.copy()
        self._last_safe_time_s = time_s
        return EstimatedTargetState(
            target_id=self.target_id,
            time_s=time_s,
            initialization_complete=True,
            position_m=position,
            velocity_mps=velocity,
            valid=True,
        )

    def _initialize_backend(self, measurement: NoisyPositionMeasurement) -> EstimatedTargetState:
        try:
            self._bindings = _load_chapter3_bindings()
            positions = np.vstack(self._positions_m)
            initialization_positions = positions if self.platform == "uav" else positions[:, :2]
            initialization = self._bindings.initialize_from_eight_positions(
                np.asarray(self._times_s, dtype=float), initialization_positions
            )
            self._backend = create_estimator_backend(
                self.platform, initialization, self.dt_s
            )
            return self._publish_current_estimate(
                self._backend.current_estimate(), measurement.time_s
            )
        except (ImportError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            return self._invalid_output(measurement, f"普通 KF 初始化失败: {error}")

    def update(self, measurement: NoisyPositionMeasurement) -> EstimatedTargetState:
        """接收一个量测并严格遵守 1～7／8／9+ 点状态机。"""

        if not isinstance(measurement, NoisyPositionMeasurement):
            raise TypeError("measurement 必须是 NoisyPositionMeasurement")
        position, reason = self._measurement_position_or_invalid(measurement)
        if reason is not None or position is None:
            return self._invalid_output(measurement, reason or "无效量测")

        self._times_s.append(float(measurement.time_s))
        self._positions_m.append(position.copy())

        if len(self._times_s) < _INITIALIZATION_POINT_COUNT:
            self._last_safe_position_m = position.copy()
            self._last_safe_velocity_mps = np.zeros(3, dtype=float)
            self._last_safe_time_s = float(measurement.time_s)
            return EstimatedTargetState(
                target_id=self.target_id,
                time_s=measurement.time_s,
                initialization_complete=False,
                position_m=position,
                velocity_mps=np.zeros(3, dtype=float),
                valid=True,
            )
        if len(self._times_s) == _INITIALIZATION_POINT_COUNT:
            return self._initialize_backend(measurement)
        if self._backend is None:
            return self._invalid_output(measurement, "普通 KF 尚未成功初始化")

        try:
            active_measurement = position if self.platform == "uav" else position[:2]
            self._backend_step_count += 1
            estimate = self._backend.step(active_measurement)
        except (ValueError, np.linalg.LinAlgError) as error:
            return self._invalid_output(measurement, f"普通 KF 在线更新失败: {error}")
        return self._publish_current_estimate(estimate, measurement.time_s)


__all__ = (
    "EstimatorBackend",
    "EstimatedTargetState",
    "FriendlyPlanningState",
    "NoisyPositionMeasurement",
    "PlanningSnapshot",
    "TargetEstimatorAdapter",
    "TargetMeasurementStream",
    "build_planning_snapshot",
    "create_estimator_backend",
)
