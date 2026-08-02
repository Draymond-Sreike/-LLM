"""生成第三章敌方目标轨迹预实验的真值 CSV、图形和约束摘要。"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")


def configure_matplotlib() -> None:
    """为中文图题选择本机已验证可用的中文字体。"""

    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "Noto Sans SC",
        "SimHei",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


configure_matplotlib()
import matplotlib.pyplot as plt
import numpy as np

from representative_profiles import (
    build_uav_profile,
    build_usv_profile,
    simulate_uav_profile,
    simulate_usv_profile,
)


DT = 0.1


def _create_output_dir(base_output_dir: Path, timestamped: bool) -> Path:
    if not timestamped:
        base_output_dir.mkdir(parents=True, exist_ok=True)
        return base_output_dir

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base_output_dir / timestamp
    suffix = 1
    while candidate.exists():
        candidate = base_output_dir / f"{timestamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_csv(path: Path, rows: list[dict[str, float | bool | str]]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _series(rows: Iterable[dict[str, float | bool | str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=float)


def _plot_uav_trajectory(rows: list[dict[str, float | bool | str]], output_dir: Path) -> None:
    x, y, z = (_series(rows, name) for name in ("x_m", "y_m", "z_m"))
    figure = plt.figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111, projection="3d")
    axes.plot(x, y, z, color="#1f77b4", linewidth=1.8, label="无人机真值轨迹")
    axes.scatter(x[0], y[0], z[0], color="#2ca02c", s=36, label="起点")
    axes.scatter(x[-1], y[-1], z[-1], color="#d62728", s=36, label="终点")
    axes.set_xlabel("x / m")
    axes.set_ylabel("y / m")
    axes.set_zlabel("z / m")
    axes.set_title("敌方无人机三维代表性真值轨迹")
    axes.legend(loc="best")
    figure.savefig(output_dir / "uav_trajectory_3d.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(figsize=(7, 6), constrained_layout=True)
    axes.plot(x, y, color="#1f77b4", linewidth=1.8)
    axes.scatter(x[0], y[0], color="#2ca02c", s=36, label="起点")
    axes.scatter(x[-1], y[-1], color="#d62728", s=36, label="终点")
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("x / m")
    axes.set_ylabel("y / m")
    axes.set_title("敌方无人机水平投影")
    axes.grid(True, alpha=0.3)
    axes.legend(loc="best")
    figure.savefig(output_dir / "uav_horizontal_projection.png", dpi=180)
    plt.close(figure)


def _plot_uav_velocity_and_controls(
    rows: list[dict[str, float | bool | str]], output_dir: Path
) -> None:
    time_s = _series(rows, "time_s")
    figure, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for axis, column, label, color in zip(
        axes,
        ("vx_mps", "vy_mps", "vz_mps"),
        ("Vx", "Vy", "Vz"),
        ("#1f77b4", "#ff7f0e", "#2ca02c"),
    ):
        axis.plot(time_s, _series(rows, column), color=color, linewidth=1.4)
        axis.set_ylabel(f"{label} / (m/s)")
        axis.grid(True, alpha=0.3)
    axes[-1].set_xlabel("时间 / s")
    figure.suptitle("敌方无人机世界坐标系速度分量")
    figure.savefig(output_dir / "uav_velocity_components.png", dpi=180)
    plt.close(figure)

    control_pairs = (
        ("requested_acceleration_mps2", "executed_acceleration_mps2", "沿航迹加速度 / (m/s²)"),
        ("requested_chi_rate_radps", "executed_chi_rate_radps", "水平转弯率 / (rad/s)"),
        ("requested_gamma_rate_radps", "executed_gamma_rate_radps", "航迹倾角变化率 / (rad/s)"),
    )
    figure, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for axis, (request_column, executed_column, label) in zip(axes, control_pairs):
        axis.plot(time_s, _series(rows, request_column), "--", color="#7f7f7f", label="请求")
        axis.plot(time_s, _series(rows, executed_column), color="#d62728", label="实际执行")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
    axes[-1].set_xlabel("时间 / s")
    figure.suptitle("敌方无人机请求控制与实际执行控制")
    figure.savefig(output_dir / "uav_control_comparison.png", dpi=180)
    plt.close(figure)


def _plot_usv_trajectory(rows: list[dict[str, float | bool | str]], output_dir: Path) -> None:
    x, y = (_series(rows, name) for name in ("x_m", "y_m"))
    figure, axes = plt.subplots(figsize=(7, 6), constrained_layout=True)
    axes.plot(x, y, color="#9467bd", linewidth=1.8)
    axes.scatter(x[0], y[0], color="#2ca02c", s=36, label="起点")
    axes.scatter(x[-1], y[-1], color="#d62728", s=36, label="终点")
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("x / m")
    axes.set_ylabel("y / m")
    axes.set_title("敌方无人船二维代表性真值轨迹")
    axes.grid(True, alpha=0.3)
    axes.legend(loc="best")
    figure.savefig(output_dir / "usv_trajectory.png", dpi=180)
    plt.close(figure)


def _plot_usv_velocity_and_controls(
    rows: list[dict[str, float | bool | str]], output_dir: Path
) -> None:
    time_s = _series(rows, "time_s")
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, constrained_layout=True)
    for axis, column, label, color in zip(
        axes,
        ("vx_mps", "vy_mps"),
        ("Vx", "Vy"),
        ("#1f77b4", "#ff7f0e"),
    ):
        axis.plot(time_s, _series(rows, column), color=color, linewidth=1.4)
        axis.set_ylabel(f"{label} / (m/s)")
        axis.grid(True, alpha=0.3)
    axes[-1].set_xlabel("时间 / s")
    figure.suptitle("敌方无人船世界坐标系速度分量")
    figure.savefig(output_dir / "usv_velocity_components.png", dpi=180)
    plt.close(figure)

    control_pairs = (
        ("requested_acceleration_mps2", "executed_acceleration_mps2", "前向加速度 / (m/s²)"),
        ("requested_turn_rate_radps", "executed_turn_rate_radps", "转弯率 / (rad/s)"),
    )
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, constrained_layout=True)
    for axis, (request_column, executed_column, label) in zip(axes, control_pairs):
        axis.plot(time_s, _series(rows, request_column), "--", color="#7f7f7f", label="请求")
        axis.plot(time_s, _series(rows, executed_column), color="#d62728", label="实际执行")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
    axes[-1].set_xlabel("时间 / s")
    figure.suptitle("敌方无人船请求控制与实际执行控制")
    figure.savefig(output_dir / "usv_control_comparison.png", dpi=180)
    plt.close(figure)


def _uav_summary(rows: list[dict[str, float | bool | str]]) -> dict[str, float | int | bool]:
    return {
        "sample_count": len(rows),
        "duration_s": float(rows[-1]["time_s"]),
        "max_horizontal_speed_mps": float(max(row["horizontal_speed_mps"] for row in rows)),
        "max_climb_speed_mps": float(max(row["climb_speed_mps"] for row in rows)),
        "max_descent_speed_mps": float(max(row["descent_speed_mps"] for row in rows)),
        "max_world_accel_mps2": float(max(row["world_accel_mps2"] for row in rows)),
        "max_abs_chi_rate_radps": float(
            max(abs(float(row["executed_chi_rate_radps"])) for row in rows)
        ),
        "all_constraints_ok": all(bool(row["all_constraints_ok"]) for row in rows),
    }


def _usv_summary(rows: list[dict[str, float | bool | str]]) -> dict[str, float | int | bool]:
    return {
        "sample_count": len(rows),
        "duration_s": float(rows[-1]["time_s"]),
        "max_speed_mps": float(max(row["speed_mps"] for row in rows)),
        "max_world_accel_mps2": float(max(row["world_accel_mps2"] for row in rows)),
        "max_abs_turn_rate_radps": float(
            max(abs(float(row["executed_turn_rate_radps"])) for row in rows)
        ),
        "all_constraints_ok": all(bool(row["all_constraints_ok"]) for row in rows),
    }


def generate_all_outputs(base_output_dir: Path, timestamped: bool = True) -> Path:
    """生成一次完整的轨迹预实验输出，并返回实际写入目录。"""

    output_dir = _create_output_dir(base_output_dir, timestamped)
    uav_rows = simulate_uav_profile(build_uav_profile(DT), DT)
    usv_rows = simulate_usv_profile(build_usv_profile(DT), DT)

    _write_csv(output_dir / "uav_representative_truth.csv", uav_rows)
    _write_csv(output_dir / "usv_representative_truth.csv", usv_rows)
    _plot_uav_trajectory(uav_rows, output_dir)
    _plot_uav_velocity_and_controls(uav_rows, output_dir)
    _plot_usv_trajectory(usv_rows, output_dir)
    _plot_usv_velocity_and_controls(usv_rows, output_dir)

    summary = {"dt_s": DT, "uav": _uav_summary(uav_rows), "usv": _usv_summary(usv_rows)}
    (output_dir / "constraint_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_dir


def main() -> None:
    output_root = Path(__file__).resolve().parent / "output"
    output_dir = generate_all_outputs(output_root, timestamped=True)
    summary = json.loads((output_dir / "constraint_summary.json").read_text(encoding="utf-8"))
    print(f"已生成轨迹预实验输出：{output_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
