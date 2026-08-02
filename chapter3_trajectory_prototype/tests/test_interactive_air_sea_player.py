"""统一空海轨迹交互播放器的行为测试。"""

from __future__ import annotations

import csv
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _build_sample_rows() -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    uav_rows = [
        {
            "time_s": 0.0,
            "x_m": 0.0,
            "y_m": 0.0,
            "z_m": 100.0,
            "speed_mps": 10.0,
            "chi_rad": 0.0,
            "gamma_rad": 0.0,
            "vx_mps": 10.0,
            "vy_mps": 0.0,
            "vz_mps": 0.0,
        },
        {
            "time_s": 0.1,
            "x_m": 1.0,
            "y_m": 0.0,
            "z_m": 100.0,
            "speed_mps": 10.0,
            "chi_rad": 0.0,
            "gamma_rad": 0.0,
            "vx_mps": 10.0,
            "vy_mps": 0.0,
            "vz_mps": 0.0,
        },
        {
            "time_s": 0.2,
            "x_m": 2.0,
            "y_m": 0.0,
            "z_m": 100.0,
            "speed_mps": 10.0,
            "chi_rad": 0.0,
            "gamma_rad": 0.0,
            "vx_mps": 10.0,
            "vy_mps": 0.0,
            "vz_mps": 0.0,
        },
    ]
    usv_rows = [
        {
            "time_s": time_s,
            "x_m": 2.0 * time_s,
            "y_m": 1.0,
            "speed_mps": 2.0,
            "psi_rad": 0.0,
            "vx_mps": 2.0,
            "vy_mps": 0.0,
        }
        for time_s in (0.0, 0.1, 0.2, 0.3)
    ]
    return uav_rows, usv_rows


class InteractiveAirSeaPlayerDataTests(unittest.TestCase):
    """验证显示层绝不改写真值层，并正确处理两条不同长度的轨迹。"""

    def setUp(self) -> None:
        self.uav_rows, self.usv_rows = _build_sample_rows()

    def _module(self):
        """在缺少实现时报告清晰的失败，而不是把 ImportError 隐藏起来。"""

        try:
            return importlib.import_module("create_interactive_air_sea_player")
        except ModuleNotFoundError as error:
            self.fail(f"播放器模块尚不存在：{error}")

    def test_build_player_data_preserves_raw_values_and_offsets_only_uav(self):
        module = self._module()

        player = module.build_player_data(self.uav_rows, self.usv_rows)

        np.testing.assert_allclose(player.uav_raw_xyz[0], [0.0, 0.0, 100.0])
        np.testing.assert_allclose(player.uav_display_xyz[0], [0.0, -250.0, 100.0])
        np.testing.assert_allclose(player.usv_raw_xyz[0], [0.0, 1.0, 0.0])
        self.assertEqual(self.uav_rows[0]["y_m"], 0.0)

    def test_build_player_data_hides_uav_arrow_after_its_last_sample(self):
        module = self._module()

        player = module.build_player_data(self.uav_rows, self.usv_rows)

        np.testing.assert_allclose(player.timeline_s, [0.0, 0.1, 0.2, 0.3])
        self.assertTrue(player.uav_active[2])
        self.assertFalse(player.uav_active[3])
        self.assertEqual(player.uav_row_index[3], 2)
        self.assertEqual(player.usv_row_index[3], 3)

    def test_read_truth_csv_rejects_missing_required_column(self):
        module = self._module()

        with tempfile.TemporaryDirectory() as temporary_directory:
            bad_csv = Path(temporary_directory) / "bad_uav.csv"
            row_without_vz = dict(self.uav_rows[0])
            row_without_vz.pop("vz_mps")
            with bad_csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(row_without_vz))
                writer.writeheader()
                writer.writerow(row_without_vz)

            with self.assertRaisesRegex(ValueError, "缺少必需字段: vz_mps"):
                module.read_truth_csv(bad_csv, module.UAV_REQUIRED_COLUMNS)


class InteractiveAirSeaPlayerFigureTests(unittest.TestCase):
    """验证浏览器里可见的空海环境、控制项和结束规则。"""

    def setUp(self) -> None:
        self.uav_rows, self.usv_rows = _build_sample_rows()
        try:
            self.module = importlib.import_module("create_interactive_air_sea_player")
        except ModuleNotFoundError as error:
            self.fail(f"播放器模块尚不存在：{error}")
        self.player = self.module.build_player_data(self.uav_rows, self.usv_rows)

    def _figure(self):
        try:
            return self.module.build_player_figure(
                self.player, self.uav_rows, self.usv_rows
            )
        except AttributeError as error:
            self.fail(f"三维播放器图形尚未实现：{error}")

    def test_figure_contains_air_sea_environment_and_player_controls(self):
        figure = self._figure()

        trace_names = {trace.name for trace in figure.data}
        self.assertIn("水面", trace_names)
        self.assertIn("浅蓝色水体", trace_names)
        self.assertIn("无人机完整参考轨迹", trace_names)
        self.assertIn("无人船完整参考轨迹", trace_names)
        self.assertEqual(figure.layout.scene.uirevision, "unified-air-sea-player-v1")
        self.assertGreaterEqual(len(figure.layout.updatemenus), 1)
        button_labels = {
            button.label
            for menu in figure.layout.updatemenus
            for button in menu.buttons
        }
        self.assertTrue({"播放／暂停", "恢复默认视角"}.issubset(button_labels))
        self.assertNotIn("播放", button_labels)
        self.assertNotIn("暂停", button_labels)
        self.assertEqual(figure.layout.sliders[0].currentvalue.prefix, "当前仿真时间：")

    def test_figure_has_one_frame_per_common_time_and_hides_finished_uav_direction_marker(self):
        figure = self._figure()

        self.assertEqual([frame.name for frame in figure.frames], ["0.0", "0.1", "0.2", "0.3"])
        final_frame = figure.frames[-1]
        uav_direction_line = next(
            trace for trace in final_frame.data if trace.name == "无人机速度方向线段"
        )
        uav_arrow_head = next(
            trace for trace in final_frame.data if trace.name == "无人机方向箭头尖端"
        )
        self.assertFalse(uav_direction_line.visible)
        self.assertFalse(uav_arrow_head.visible)

    def test_play_pause_toggle_resumes_and_redraws_only_data_frames(self):
        """三维 WebGL 帧需要重绘才能前进，但不得向帧注入相机布局。"""

        figure = self._figure()
        play_pause_buttons = [
            button
            for menu in figure.layout.updatemenus
            for button in menu.buttons
            if button.label == "播放／暂停"
        ]

        self.assertEqual(len(play_pause_buttons), 1)
        self.assertTrue(figure.layout.updatemenus[0].showactive)
        self.assertEqual(
            figure.layout.updatemenus[0].active,
            -1,
            "页面初始时不能把暂停分支当成已激活状态",
        )
        play_pause_button = play_pause_buttons[0]
        play_options = play_pause_button.args[1]
        self.assertTrue(
            play_options.get("fromcurrent", False),
            "播放必须从暂停或滑条所在的当前帧继续",
        )
        self.assertTrue(
            play_options["frame"]["redraw"],
            "三维轨迹、标记和锥形箭头需要重绘才会随时间推进",
        )
        self.assertEqual(list(play_pause_button.args2[0]), [None])
        self.assertFalse(
            play_pause_button.args2[1]["frame"]["redraw"],
            "暂停也不能触发完整场景重绘",
        )
        for frame in figure.frames:
            self.assertNotIn(
                "scene",
                frame.layout.to_plotly_json(),
                "动画帧不能设置相机，手动镜头由 scene.uirevision 保留",
            )

    def test_direction_markers_use_larger_visible_attached_heads(self):
        """方向标记的尖端应足够醒目，同时仍保留前置线段。"""

        figure = self._figure()
        trace_names = {trace.name for trace in figure.data}
        self.assertNotIn("无人机当前位置", trace_names)
        self.assertNotIn("无人船当前位置", trace_names)

        uav_shaft = next(
            trace for trace in figure.data if trace.name == "无人机速度方向线段"
        )
        usv_shaft = next(
            trace
            for trace in figure.data
            if trace.name == "无人船航向/运动方向线段"
        )
        uav_head = next(
            trace for trace in figure.data if trace.name == "无人机方向箭头尖端"
        )
        usv_head = next(
            trace for trace in figure.data if trace.name == "无人船方向箭头尖端"
        )

        self.assertEqual(uav_shaft.mode, "lines")
        self.assertEqual(usv_shaft.mode, "lines")
        self.assertIn("敌方无人机", uav_shaft.hovertemplate)
        self.assertIn("敌方无人船", usv_shaft.hovertemplate)
        shaft_length = np.linalg.norm(
            [
                uav_shaft.x[1] - uav_shaft.x[0],
                uav_shaft.y[1] - uav_shaft.y[0],
                uav_shaft.z[1] - uav_shaft.z[0],
            ]
        )
        head_length = np.linalg.norm([uav_head.u[0], uav_head.v[0], uav_head.w[0]])
        forward_gap = np.linalg.norm(
            [
                uav_shaft.x[0] - self.player.uav_display_xyz[0, 0],
                uav_shaft.y[0] - self.player.uav_display_xyz[0, 1],
                uav_shaft.z[0] - self.player.uav_display_xyz[0, 2],
            ]
        )
        self.assertGreater(shaft_length, 18.0)
        self.assertLess(shaft_length, 21.0)
        self.assertGreater(head_length, 10.0)
        self.assertLess(head_length, 12.0)
        self.assertGreater(forward_gap, 5.0)
        self.assertLess(forward_gap, 7.0)
        self.assertAlmostEqual(uav_head.x[0], uav_shaft.x[1])
        self.assertAlmostEqual(uav_head.y[0], uav_shaft.y[1])
        self.assertAlmostEqual(uav_head.z[0], uav_shaft.z[1])
        self.assertAlmostEqual(usv_head.x[0], usv_shaft.x[1])
        self.assertAlmostEqual(usv_head.y[0], usv_shaft.y[1])
        self.assertAlmostEqual(usv_head.z[0], usv_shaft.z[1])


class InteractiveAirSeaPlayerExportTests(unittest.TestCase):
    """验证最终 HTML 自带 Plotly，且导出过程绝不写回输入 CSV。"""

    def setUp(self) -> None:
        self.uav_rows, self.usv_rows = _build_sample_rows()
        try:
            self.module = importlib.import_module("create_interactive_air_sea_player")
        except ModuleNotFoundError as error:
            self.fail(f"播放器模块尚不存在：{error}")
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temp_dir = Path(self.temporary_directory.name)
        self.uav_csv = self.temp_dir / "uav_truth.csv"
        self.usv_csv = self.temp_dir / "usv_truth.csv"
        self._write_csv(self.uav_csv, self.uav_rows)
        self._write_csv(self.usv_csv, self.usv_rows)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, float]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _write_player_html(self, output_path: Path) -> Path:
        try:
            return self.module.write_player_html(output_path, self.uav_csv, self.usv_csv)
        except AttributeError as error:
            self.fail(f"离线 HTML 导出尚未实现：{error}")

    def test_write_player_html_embeds_plotly_and_never_modifies_inputs(self):
        before_uav = self.uav_csv.read_bytes()
        before_usv = self.usv_csv.read_bytes()
        output_path = self.temp_dir / "air_sea_trajectory_player.html"

        result = self._write_player_html(output_path)

        self.assertEqual(result, output_path)
        self.assertTrue(output_path.is_file())
        html = output_path.read_text(encoding="utf-8")
        self.assertIn("Plotly.newPlot", html)
        self.assertIn("plotly.js", html.lower())
        self.assertGreater(len(html), 1_000_000)
        self.assertEqual(self.uav_csv.read_bytes(), before_uav)
        self.assertEqual(self.usv_csv.read_bytes(), before_usv)


if __name__ == "__main__":
    unittest.main()
