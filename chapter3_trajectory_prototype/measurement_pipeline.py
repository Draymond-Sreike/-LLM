"""第三章位置量测生成与 8 点初始化。

本模块只处理真值轨迹中的位置列。滤波器得到的是带噪位置、采样时间和初始化
结果，不会从这里获取真值速度、控制指令或机动阶段标签。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


POSITION_COLUMNS = ("x_m", "y_m", "z_m")
INITIALIZATION_POINT_COUNT = 8


@dataclass(frozen=True)
class SampledPositions:
    """按量测周期抽取的位置及仅供离线评价的阶段标签。"""

    times_s: np.ndarray
    positions_m: np.ndarray
    stage_labels: tuple[str, ...]


@dataclass(frozen=True)
class Initialization:
    """由 8 个带噪位置拟合出的初始当前位置和世界系速度。"""

    position_m: np.ndarray
    velocity_mps: np.ndarray


def _as_position_matrix(positions_m: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    positions = np.asarray(positions_m, dtype=float)
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError("位置必须是形如 (样本数, 2) 或 (样本数, 3) 的数组")
    if not np.all(np.isfinite(positions)):
        raise ValueError("位置中不能包含非有限数值")
    return positions


def sample_truth_positions(
    truth_rows: Sequence[Mapping[str, object]],
    *,
    dimension: int,
    sample_dt_s: float,
) -> SampledPositions:
    """从内部真值样本抽取规定时刻的位置，不读取真值速度。

    ``stage_labels`` 仅供运行器离线计算分段 RMSE；调用滤波器时不会传递它。
    """

    if dimension not in (2, 3):
        raise ValueError("dimension 只能为 2 或 3")
    if sample_dt_s <= 0.0:
        raise ValueError("sample_dt_s 必须为正数")

    sampled_times: list[float] = []
    sampled_positions: list[list[float]] = []
    stage_labels: list[str] = []
    last_time_s = -math.inf
    required_columns = POSITION_COLUMNS[:dimension]

    for row in truth_rows:
        try:
            time_s = float(row["time_s"])
            position = [float(row[column]) for column in required_columns]
        except KeyError as error:
            raise ValueError(f"真值位置缺少必需字段: {error.args[0]}") from error

        if time_s <= last_time_s:
            raise ValueError("真值 time_s 必须严格递增")
        last_time_s = time_s

        nearest_index = round(time_s / sample_dt_s)
        if not math.isclose(
            time_s, nearest_index * sample_dt_s, rel_tol=0.0, abs_tol=1e-8
        ):
            continue

        sampled_times.append(time_s)
        sampled_positions.append(position)
        stage_labels.append(str(row.get("stage_label", "未标记")))

    if not sampled_times:
        raise ValueError("真值样本中没有与量测周期对齐的位置")

    return SampledPositions(
        times_s=np.asarray(sampled_times, dtype=float),
        positions_m=np.asarray(sampled_positions, dtype=float),
        stage_labels=tuple(stage_labels),
    )


def add_position_noise(
    positions_m: np.ndarray | Sequence[Sequence[float]], *, sigma_m: float, seed: int
) -> np.ndarray:
    """以固定随机种子向每个位置坐标独立加入零均值高斯误差。"""

    positions = _as_position_matrix(positions_m)
    if sigma_m < 0.0:
        raise ValueError("sigma_m 不能为负数")

    generator = np.random.default_rng(seed)
    return positions + generator.normal(loc=0.0, scale=sigma_m, size=positions.shape)


def initialize_from_eight_positions(
    times_s: np.ndarray | Sequence[float],
    positions_m: np.ndarray | Sequence[Sequence[float]],
) -> Initialization:
    """用恰好 8 个带噪位置的直线最小二乘斜率初始化世界系速度。"""

    times = np.asarray(times_s, dtype=float)
    positions = _as_position_matrix(positions_m)
    if times.ndim != 1 or times.shape[0] != INITIALIZATION_POINT_COUNT:
        raise ValueError("初始化必须恰好使用 8 个位置点")
    if positions.shape[0] != INITIALIZATION_POINT_COUNT:
        raise ValueError("初始化必须恰好使用 8 个位置点")
    if not np.all(np.isfinite(times)):
        raise ValueError("初始化时间中不能包含非有限数值")
    if not np.all(np.diff(times) > 0.0):
        raise ValueError("初始化时间必须严格递增")

    design_matrix = np.column_stack((times, np.ones_like(times)))
    coefficients, _residuals, _rank, _singular_values = np.linalg.lstsq(
        design_matrix, positions, rcond=None
    )
    return Initialization(
        position_m=positions[-1].copy(), velocity_mps=coefficients[0].copy()
    )
