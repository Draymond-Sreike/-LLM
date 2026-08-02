"""把无人机和无人船真值轨迹导出为统一空海交互播放器所需的显示数据。"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


UAV_REQUIRED_COLUMNS = (
    "time_s",
    "x_m",
    "y_m",
    "z_m",
    "speed_mps",
    "chi_rad",
    "gamma_rad",
    "vx_mps",
    "vy_mps",
    "vz_mps",
)
USV_REQUIRED_COLUMNS = (
    "time_s",
    "x_m",
    "y_m",
    "speed_mps",
    "psi_rad",
    "vx_mps",
    "vy_mps",
)

_TIME_TOLERANCE_S = 1e-8
_DIRECTION_EPSILON_MPS = 1e-9
_DEFAULT_CAMERA = {
    "eye": {"x": 1.65, "y": 1.65, "z": 1.20},
    "center": {"x": 0.0, "y": 0.0, "z": 0.0},
    "up": {"x": 0.0, "y": 0.0, "z": 1.0},
}


@dataclass(frozen=True)
class PlayerData:
    """播放器的只读显示层数据，不包含对原始 CSV 的任何修改。"""

    timeline_s: np.ndarray
    uav_raw_xyz: np.ndarray
    uav_display_xyz: np.ndarray
    usv_raw_xyz: np.ndarray
    uav_active: np.ndarray
    uav_row_index: np.ndarray
    usv_row_index: np.ndarray


def read_truth_csv(
    path: Path, required_columns: tuple[str, ...]
) -> list[dict[str, float | str]]:
    """读取一份真值 CSV，并把播放器需要的字段转换为浮点数。"""

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = tuple(reader.fieldnames or ())
        missing_columns = [name for name in required_columns if name not in fieldnames]
        if missing_columns:
            raise ValueError(f"缺少必需字段: {', '.join(missing_columns)}")

        rows: list[dict[str, float | str]] = []
        for row_number, source_row in enumerate(reader, start=2):
            row: dict[str, float | str] = dict(source_row)
            for column in required_columns:
                try:
                    row[column] = float(source_row[column])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"第 {row_number} 行字段 {column} 不是有效数值"
                    ) from error
            rows.append(row)

    if not rows:
        raise ValueError("真值 CSV 不能为空")
    return rows


def _as_float(row: dict[str, float | str], column: str) -> float:
    try:
        return float(row[column])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"数据行缺少或包含无效数值字段: {column}") from error


def _validate_and_get_dt(
    rows: list[dict[str, float | str]], label: str
) -> tuple[np.ndarray, float]:
    """验证从 0 s 开始的等步长时间序列，并返回时间数组和步长。"""

    if len(rows) < 2:
        raise ValueError(f"{label}至少需要 2 个时间样本")

    time_s = np.asarray([_as_float(row, "time_s") for row in rows], dtype=float)
    if not math.isclose(float(time_s[0]), 0.0, abs_tol=_TIME_TOLERANCE_S):
        raise ValueError(f"{label}的首个时间必须为 0 s")

    time_deltas = np.diff(time_s)
    if np.any(time_deltas <= 0.0):
        raise ValueError(f"{label}的时间必须严格递增")

    dt_s = float(time_deltas[0])
    if not np.allclose(time_deltas, dt_s, rtol=0.0, atol=_TIME_TOLERANCE_S):
        raise ValueError(f"{label}的采样间隔必须一致")
    return time_s, dt_s


def _row_indices_for_timeline(
    source_time_s: np.ndarray, timeline_s: np.ndarray
) -> np.ndarray:
    """为每个播放时刻找到最后一个已经到达的源样本。"""

    indices = np.searchsorted(
        source_time_s, timeline_s + _TIME_TOLERANCE_S, side="right"
    ) - 1
    return np.clip(indices, 0, len(source_time_s) - 1).astype(int)


def build_player_data(
    uav_rows: list[dict[str, float | str]],
    usv_rows: list[dict[str, float | str]],
    uav_visual_offset: tuple[float, float, float] = (0.0, -250.0, 0.0),
) -> PlayerData:
    """建立公共播放时间轴和仅供展示的三维坐标数组。"""

    uav_time_s, uav_dt_s = _validate_and_get_dt(uav_rows, "无人机轨迹")
    usv_time_s, usv_dt_s = _validate_and_get_dt(usv_rows, "无人船轨迹")
    if not math.isclose(uav_dt_s, usv_dt_s, rel_tol=0.0, abs_tol=_TIME_TOLERANCE_S):
        raise ValueError("无人机与无人船的采样间隔必须一致")

    end_time_s = max(float(uav_time_s[-1]), float(usv_time_s[-1]))
    sample_count = int(round(end_time_s / uav_dt_s)) + 1
    timeline_s = np.round(np.arange(sample_count, dtype=float) * uav_dt_s, decimals=10)
    if not math.isclose(float(timeline_s[-1]), end_time_s, abs_tol=_TIME_TOLERANCE_S):
        raise ValueError("轨迹终点与采样间隔不一致，无法建立公共时间轴")

    uav_raw_xyz = np.asarray(
        [
            (_as_float(row, "x_m"), _as_float(row, "y_m"), _as_float(row, "z_m"))
            for row in uav_rows
        ],
        dtype=float,
    )
    usv_raw_xyz = np.asarray(
        [(_as_float(row, "x_m"), _as_float(row, "y_m"), 0.0) for row in usv_rows],
        dtype=float,
    )
    uav_display_xyz = uav_raw_xyz + np.asarray(uav_visual_offset, dtype=float)

    uav_row_index = _row_indices_for_timeline(uav_time_s, timeline_s)
    usv_row_index = _row_indices_for_timeline(usv_time_s, timeline_s)
    uav_active = timeline_s <= float(uav_time_s[-1]) + _TIME_TOLERANCE_S

    return PlayerData(
        timeline_s=timeline_s,
        uav_raw_xyz=uav_raw_xyz,
        uav_display_xyz=uav_display_xyz,
        usv_raw_xyz=usv_raw_xyz,
        uav_active=uav_active,
        uav_row_index=uav_row_index,
        usv_row_index=usv_row_index,
    )


def _axis_range(minimum: float, maximum: float, minimum_padding: float) -> list[float]:
    """返回带留白的坐标范围，让起点不会贴在画面边缘。"""

    span = max(maximum - minimum, 1.0)
    padding = max(minimum_padding, span * 0.15)
    return [minimum - padding, maximum + padding]


def _scene_ranges(player_data: PlayerData) -> tuple[list[float], list[float], list[float], float]:
    """从两条显示轨迹计算地图和水体范围。"""

    all_points = np.vstack((player_data.uav_display_xyz, player_data.usv_raw_xyz))
    x_range = _axis_range(float(all_points[:, 0].min()), float(all_points[:, 0].max()), 35.0)
    y_range = _axis_range(float(all_points[:, 1].min()), float(all_points[:, 1].max()), 35.0)
    horizontal_span = max(x_range[1] - x_range[0], y_range[1] - y_range[0])
    water_depth = max(20.0, min(100.0, horizontal_span * 0.18))
    z_range = _axis_range(
        -water_depth,
        float(all_points[:, 2].max()),
        max(20.0, horizontal_span * 0.05),
    )
    return x_range, y_range, z_range, water_depth


def _direction_marker_length(player_data: PlayerData) -> float:
    """返回足够清晰且不压过整条轨迹的方向标记总长度。"""

    all_points = np.vstack((player_data.uav_display_xyz, player_data.usv_raw_xyz))
    horizontal_span = max(
        float(np.ptp(all_points[:, 0])), float(np.ptp(all_points[:, 1])), 1.0
    )
    return max(30.0, min(45.0, horizontal_span * 0.07))


def _normalised_arrow(
    velocity: tuple[float, float, float], arrow_length: float
) -> tuple[tuple[float, float, float], bool]:
    """把真实速度方向转为固定显示长度的箭头向量。"""

    vector = np.asarray(velocity, dtype=float)
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= _DIRECTION_EPSILON_MPS:
        return (0.0, 0.0, 0.0), False
    scaled = vector / magnitude * arrow_length
    return (float(scaled[0]), float(scaled[1]), float(scaled[2])), True


def _split_direction_marker(
    vector: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """把方向标记分成线段和末端的小箭头尖端。"""

    shaft = tuple(component * 0.65 for component in vector)
    head = tuple(component * 0.35 for component in vector)
    return shaft, head


def _uav_hover_text(
    row: dict[str, float | str], raw_xyz: np.ndarray, display_xyz: np.ndarray, sample_ended: bool
) -> str:
    """生成无人机当前位置的中文检查信息。"""

    chi_degrees = math.degrees(_as_float(row, "chi_rad"))
    gamma_degrees = math.degrees(_as_float(row, "gamma_rad"))
    ended_text = "<br>该轨迹样本已结束" if sample_ended else ""
    return (
        f"时间：{_as_float(row, 'time_s'):.1f} s"
        f"<br>原始位置：({_as_float(row, 'x_m'):.2f}, {_as_float(row, 'y_m'):.2f}, {_as_float(row, 'z_m'):.2f}) m"
        f"<br>显示位置：({display_xyz[0]:.2f}, {display_xyz[1]:.2f}, {display_xyz[2]:.2f}) m"
        f"<br>速度大小：{_as_float(row, 'speed_mps'):.2f} m/s"
        f"<br>Vx/Vy/Vz：({_as_float(row, 'vx_mps'):.2f}, {_as_float(row, 'vy_mps'):.2f}, {_as_float(row, 'vz_mps'):.2f}) m/s"
        f"<br>水平航迹角：{chi_degrees:.1f}°"
        f"<br>航迹倾角：{gamma_degrees:.1f}°"
        f"{ended_text}"
    )


def _usv_hover_text(row: dict[str, float | str], display_xyz: np.ndarray) -> str:
    """生成无人船当前位置的中文检查信息。"""

    psi_degrees = math.degrees(_as_float(row, "psi_rad"))
    return (
        f"时间：{_as_float(row, 'time_s'):.1f} s"
        f"<br>位置：({display_xyz[0]:.2f}, {display_xyz[1]:.2f}, 0.00) m"
        f"<br>速度大小：{_as_float(row, 'speed_mps'):.2f} m/s"
        f"<br>Vx/Vy：({_as_float(row, 'vx_mps'):.2f}, {_as_float(row, 'vy_mps'):.2f}) m/s"
        f"<br>航向角：{psi_degrees:.1f}°"
    )


def _dynamic_traces(
    player_data: PlayerData,
    uav_rows: list[dict[str, float | str]],
    usv_rows: list[dict[str, float | str]],
    frame_index: int,
    direction_marker_length: float,
) -> list[go.BaseTraceType]:
    """生成一个时刻的已走轨迹和短线段方向标记。"""

    uav_index = int(player_data.uav_row_index[frame_index])
    usv_index = int(player_data.usv_row_index[frame_index])
    uav_position = player_data.uav_display_xyz[uav_index]
    usv_position = player_data.usv_raw_xyz[usv_index]
    uav_sample_active = bool(player_data.uav_active[frame_index])

    uav_arrow, uav_has_direction = _normalised_arrow(
        (
            _as_float(uav_rows[uav_index], "vx_mps"),
            _as_float(uav_rows[uav_index], "vy_mps"),
            _as_float(uav_rows[uav_index], "vz_mps"),
        ),
        direction_marker_length,
    )
    usv_arrow, usv_has_direction = _normalised_arrow(
        (
            _as_float(usv_rows[usv_index], "vx_mps"),
            _as_float(usv_rows[usv_index], "vy_mps"),
            0.0,
        ),
        direction_marker_length,
    )
    uav_shaft, uav_head = _split_direction_marker(uav_arrow)
    usv_shaft, usv_head = _split_direction_marker(usv_arrow)
    uav_marker_start = uav_position + np.asarray(uav_arrow, dtype=float) * 0.20
    usv_marker_start = usv_position + np.asarray(usv_arrow, dtype=float) * 0.20
    uav_shaft_end = uav_marker_start + np.asarray(uav_shaft, dtype=float)
    usv_shaft_end = usv_marker_start + np.asarray(usv_shaft, dtype=float)
    uav_hover_text = _uav_hover_text(
        uav_rows[uav_index],
        player_data.uav_raw_xyz[uav_index],
        uav_position,
        not uav_sample_active,
    )
    usv_hover_text = _usv_hover_text(usv_rows[usv_index], usv_position)

    return [
        go.Scatter3d(
            name="无人机已走轨迹",
            x=player_data.uav_display_xyz[: uav_index + 1, 0],
            y=player_data.uav_display_xyz[: uav_index + 1, 1],
            z=player_data.uav_display_xyz[: uav_index + 1, 2],
            mode="lines",
            line={"color": "#e74c3c", "width": 6},
            hoverinfo="skip",
        ),
        go.Scatter3d(
            name="无人船已走轨迹",
            x=player_data.usv_raw_xyz[: usv_index + 1, 0],
            y=player_data.usv_raw_xyz[: usv_index + 1, 1],
            z=player_data.usv_raw_xyz[: usv_index + 1, 2],
            mode="lines",
            line={"color": "#185adb", "width": 6},
            hoverinfo="skip",
        ),
        go.Scatter3d(
            name="无人机速度方向线段",
            x=[uav_marker_start[0], uav_shaft_end[0]],
            y=[uav_marker_start[1], uav_shaft_end[1]],
            z=[uav_marker_start[2], uav_shaft_end[2]],
            mode="lines",
            line={"color": "#f39c12", "width": 7},
            text=[uav_hover_text, uav_hover_text],
            hovertemplate="%{text}<extra>敌方无人机</extra>",
            visible=uav_sample_active and uav_has_direction,
        ),
        go.Scatter3d(
            name="无人船航向/运动方向线段",
            x=[usv_marker_start[0], usv_shaft_end[0]],
            y=[usv_marker_start[1], usv_shaft_end[1]],
            z=[usv_marker_start[2], usv_shaft_end[2]],
            mode="lines",
            line={"color": "#2ecc71", "width": 7},
            text=[usv_hover_text, usv_hover_text],
            hovertemplate="%{text}<extra>敌方无人船</extra>",
            visible=usv_has_direction,
        ),
        go.Cone(
            name="无人机方向箭头尖端",
            x=[uav_shaft_end[0]],
            y=[uav_shaft_end[1]],
            z=[uav_shaft_end[2]],
            u=[uav_head[0]],
            v=[uav_head[1]],
            w=[uav_head[2]],
            anchor="tail",
            sizemode="raw",
            colorscale=[[0.0, "#f39c12"], [1.0, "#f39c12"]],
            showscale=False,
            hoverinfo="skip",
            visible=uav_sample_active and uav_has_direction,
        ),
        go.Cone(
            name="无人船方向箭头尖端",
            x=[usv_shaft_end[0]],
            y=[usv_shaft_end[1]],
            z=[usv_shaft_end[2]],
            u=[usv_head[0]],
            v=[usv_head[1]],
            w=[usv_head[2]],
            anchor="tail",
            sizemode="raw",
            colorscale=[[0.0, "#2ecc71"], [1.0, "#2ecc71"]],
            showscale=False,
            hoverinfo="skip",
            visible=usv_has_direction,
        ),
    ]


def _water_surface(x_range: list[float], y_range: list[float]) -> go.Mesh3d:
    return go.Mesh3d(
        name="水面",
        x=[x_range[0], x_range[1], x_range[1], x_range[0]],
        y=[y_range[0], y_range[0], y_range[1], y_range[1]],
        z=[0.0, 0.0, 0.0, 0.0],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="#5dade2",
        opacity=0.32,
        hoverinfo="skip",
        flatshading=True,
    )


def _water_volume(x_range: list[float], y_range: list[float], depth: float) -> go.Mesh3d:
    """建立水面下的浅蓝色透明长方体。"""

    return go.Mesh3d(
        name="浅蓝色水体",
        x=[x_range[0], x_range[1], x_range[1], x_range[0]] * 2,
        y=[y_range[0], y_range[0], y_range[1], y_range[1]] * 2,
        z=[0.0, 0.0, 0.0, 0.0, -depth, -depth, -depth, -depth],
        i=[0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3],
        j=[1, 2, 6, 7, 1, 5, 2, 6, 3, 7, 0, 4],
        k=[2, 3, 5, 6, 5, 4, 6, 5, 7, 6, 4, 7],
        color="#a8d8f0",
        opacity=0.16,
        hoverinfo="skip",
        flatshading=True,
    )


def _animation_options(
    frame_duration_ms: int,
    *,
    from_current: bool = False,
    redraw: bool = True,
) -> dict[str, object]:
    return {
        "frame": {"duration": frame_duration_ms, "redraw": redraw},
        "transition": {"duration": 0},
        "mode": "immediate",
        "fromcurrent": from_current,
    }


def build_player_figure(
    player_data: PlayerData,
    uav_rows: list[dict[str, float | str]],
    usv_rows: list[dict[str, float | str]],
) -> go.Figure:
    """构建支持播放、暂停、回溯和三维镜头拖动的 Plotly 图。"""

    x_range, y_range, z_range, water_depth = _scene_ranges(player_data)
    direction_marker_length = _direction_marker_length(player_data)
    initial_dynamic_traces = _dynamic_traces(
        player_data,
        uav_rows,
        usv_rows,
        frame_index=0,
        direction_marker_length=direction_marker_length,
    )

    figure = go.Figure(
        data=[
            go.Scatter3d(
                name="无人机完整参考轨迹",
                x=player_data.uav_display_xyz[:, 0],
                y=player_data.uav_display_xyz[:, 1],
                z=player_data.uav_display_xyz[:, 2],
                mode="lines",
                line={"color": "#f5b7b1", "width": 3},
                opacity=0.52,
                hoverinfo="skip",
            ),
            go.Scatter3d(
                name="无人船完整参考轨迹",
                x=player_data.usv_raw_xyz[:, 0],
                y=player_data.usv_raw_xyz[:, 1],
                z=player_data.usv_raw_xyz[:, 2],
                mode="lines",
                line={"color": "#85c1e9", "width": 3},
                opacity=0.56,
                hoverinfo="skip",
            ),
            _water_surface(x_range, y_range),
            _water_volume(x_range, y_range, water_depth),
            *initial_dynamic_traces,
        ],
        frames=[
            go.Frame(
                name=f"{time_s:.1f}",
                data=_dynamic_traces(
                    player_data,
                    uav_rows,
                    usv_rows,
                    frame_index=frame_index,
                    direction_marker_length=direction_marker_length,
                ),
                traces=[4, 5, 6, 7, 8, 9],
            )
            for frame_index, time_s in enumerate(player_data.timeline_s)
        ],
    )

    slider_steps = [
        {
            "label": f"{time_s:.1f}",
            "method": "animate",
            "args": [[f"{time_s:.1f}"], _animation_options(0)],
        }
        for time_s in player_data.timeline_s
    ]
    figure.update_layout(
        title="统一空海轨迹交互播放器（预实验真值展示）",
        height=760,
        margin={"l": 0, "r": 0, "b": 0, "t": 70},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        scene={
            "xaxis": {"title": "x / m", "range": x_range, "backgroundcolor": "#f9fcff"},
            "yaxis": {"title": "y / m", "range": y_range, "backgroundcolor": "#f9fcff"},
            "zaxis": {"title": "z / m", "range": z_range, "backgroundcolor": "#f9fcff"},
            "aspectmode": "data",
            "camera": _DEFAULT_CAMERA,
            "uirevision": "unified-air-sea-player-v1",
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "showactive": True,
                "active": -1,
                "x": 0.02,
                "y": 1.13,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "播放／暂停",
                        "method": "animate",
                        "args": [None, _animation_options(100, from_current=True)],
                        "args2": [[None], _animation_options(0, redraw=False)],
                    },
                    {
                        "label": "恢复默认视角",
                        "method": "relayout",
                        "args": [{"scene.camera": _DEFAULT_CAMERA}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.08,
                "len": 0.86,
                "y": 0.02,
                "currentvalue": {"prefix": "当前仿真时间：", "suffix": " s", "visible": True},
                "pad": {"t": 45, "b": 0},
                "steps": slider_steps,
            }
        ],
    )
    return figure


def write_player_html(output_path: Path, uav_csv: Path, usv_csv: Path) -> Path:
    """读取两份真值 CSV 并导出包含全部前端依赖的离线 HTML。"""

    uav_rows = read_truth_csv(uav_csv, UAV_REQUIRED_COLUMNS)
    usv_rows = read_truth_csv(usv_csv, USV_REQUIRED_COLUMNS)
    player_data = build_player_data(uav_rows, usv_rows)
    figure = build_player_figure(player_data, uav_rows, usv_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        output_path,
        include_plotlyjs=True,
        full_html=True,
        auto_open=False,
        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
    )
    return output_path


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把无人机与无人船真值轨迹导出为离线三维交互播放器。"
    )
    parser.add_argument("--uav-csv", required=True, type=Path, help="无人机真值 CSV 路径")
    parser.add_argument("--usv-csv", required=True, type=Path, help="无人船真值 CSV 路径")
    parser.add_argument(
        "--output-html", required=True, type=Path, help="要生成的离线 HTML 路径"
    )
    return parser.parse_args()


def main() -> None:
    """命令行入口：成功时仅输出最终 HTML 的绝对路径。"""

    arguments = _parse_arguments()
    output_path = write_player_html(
        arguments.output_html, arguments.uav_csv, arguments.usv_csv
    )
    print(output_path.resolve())


if __name__ == "__main__":
    main()
