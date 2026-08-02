import math
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from trajectory_models import (
    UsvControl,
    UsvState,
    UavControl,
    UavState,
    advance_uav,
    advance_usv,
)
from representative_profiles import (
    build_uav_profile,
    build_usv_profile,
    simulate_uav_profile,
    simulate_usv_profile,
)
from generate_preliminary_trajectories import configure_matplotlib, generate_all_outputs


class UavTrajectoryModelTests(unittest.TestCase):
    def test_uav_scales_combined_control_and_preserves_all_limits(self):
        """若漏掉任一机动分量，组合控制会突破总加速度或速度边界。"""
        state = UavState(0.0, 0.0, 100.0, 20.0, 0.0, 0.0)
        request = UavControl(5.0, math.radians(30.0), 0.5)

        _next_state, info = advance_uav(state, request, 0.1)

        self.assertLessEqual(info["executed_control_accel_mps2"], 5.0 + 1e-9)
        self.assertLessEqual(info["world_accel_mps2"], 5.0 + 1e-9)
        self.assertLessEqual(info["horizontal_speed_mps"], 22.0 + 1e-9)
        self.assertLessEqual(info["climb_speed_mps"], 7.0 + 1e-9)
        self.assertLessEqual(info["descent_speed_mps"], 6.0 + 1e-9)
        self.assertLessEqual(
            abs(info["executed_chi_rate_radps"]), math.radians(12.0) + 1e-9
        )
        self.assertTrue(info["all_constraints_ok"])

    def test_uav_pure_vertical_truth_records_chi_as_zero(self):
        """纯垂直时若保留历史 chi，会把无意义的水平角当成真值。"""
        state = UavState(0.0, 0.0, 100.0, 6.0, 1.2, math.pi / 2.0)

        next_state, info = advance_uav(state, UavControl(0.0, 0.0, 0.0), 0.1)

        self.assertAlmostEqual(next_state.chi, 0.0, places=12)
        self.assertAlmostEqual(info["vx_mps"], 0.0, places=9)
        self.assertAlmostEqual(info["vy_mps"], 0.0, places=9)
        self.assertAlmostEqual(info["vz_mps"], 6.0, places=9)


class UsvTrajectoryModelTests(unittest.TestCase):
    def test_usv_scales_acceleration_and_turning_as_one_budget(self):
        """若分别饱和加速和转弯，高速船会突破平面总加速度限制。"""
        state = UsvState(0.0, 0.0, 20.0, 0.0)
        request = UsvControl(2.0, 0.10)

        next_state, info = advance_usv(state, request, 0.1)

        expected_requested_acceleration = math.hypot(
            request.acceleration, state.speed * request.turn_rate
        )
        expected_scale = 2.0 / expected_requested_acceleration
        self.assertAlmostEqual(
            info["requested_control_accel_mps2"],
            expected_requested_acceleration,
            places=12,
        )
        self.assertAlmostEqual(info["control_scale"], expected_scale, places=12)
        self.assertAlmostEqual(
            info["executed_acceleration_mps2"],
            request.acceleration * expected_scale,
            places=12,
        )
        self.assertAlmostEqual(
            info["executed_turn_rate_radps"],
            request.turn_rate * expected_scale,
            places=12,
        )
        self.assertGreaterEqual(next_state.speed, 0.0)
        self.assertLessEqual(next_state.speed, 20.0 + 1e-9)
        self.assertLessEqual(info["executed_control_accel_mps2"], 2.0 + 1e-9)
        self.assertLessEqual(info["world_accel_mps2"], 2.0 + 1e-9)
        self.assertLessEqual(abs(info["executed_turn_rate_radps"]), 0.10 + 1e-9)
        self.assertTrue(info["all_constraints_ok"])

    def test_usv_braking_never_creates_reverse_motion(self):
        """若减速穿过零速度，模型会错误地产生倒车运动。"""
        state = UsvState(0.0, 0.0, 0.05, 0.0)

        next_state, info = advance_usv(state, UsvControl(-10.0, 0.0), 0.1)

        self.assertGreaterEqual(next_state.speed, 0.0)
        self.assertTrue(info["forward_motion_ok"])


class RepresentativeProfileTests(unittest.TestCase):
    def test_representative_profiles_generate_continuous_samples(self):
        """若控制表没有真正积分，代表轨迹会退化成时间不连续的直线。"""
        uav = simulate_uav_profile(build_uav_profile(0.1), 0.1)
        usv = simulate_usv_profile(build_usv_profile(0.1), 0.1)

        self.assertGreater(len(uav), 100)
        self.assertGreater(len(usv), 100)
        self.assertTrue(
            all(next_row["time_s"] > row["time_s"] for row, next_row in zip(uav, uav[1:]))
        )
        self.assertTrue(
            all(next_row["time_s"] > row["time_s"] for row, next_row in zip(usv, usv[1:]))
        )
        self.assertGreater(
            max(abs(row["executed_chi_rate_radps"]) for row in uav), 0.0
        )
        self.assertGreater(
            max(abs(row["executed_turn_rate_radps"]) for row in usv), 0.0
        )


class OutputGenerationTests(unittest.TestCase):
    def test_export_writes_truth_csvs_and_constraint_summary(self):
        """若只画图或漏写核验，后续无法复用真值层并审计约束。"""
        test_root = PROJECT_DIR / "output" / ".test_tmp"
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temp_dir:
            output_dir = generate_all_outputs(Path(temp_dir), timestamped=False)

            self.assertTrue((output_dir / "uav_representative_truth.csv").is_file())
            self.assertTrue((output_dir / "usv_representative_truth.csv").is_file())
            summary = json.loads(
                (output_dir / "constraint_summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(summary["uav"]["all_constraints_ok"])
            self.assertTrue(summary["usv"]["all_constraints_ok"])

    def test_plot_configuration_renders_chinese_without_missing_glyph_warnings(self):
        """若回退到 DejaVu Sans，中文图题会显示为空框或缺字。"""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            configure_matplotlib()
            figure = plt.figure()
            figure.text(0.5, 0.5, "敌方无人机轨迹")
            figure.canvas.draw()
            plt.close(figure)

        glyph_warnings = [
            str(item.message) for item in caught if "Glyph" in str(item.message)
        ]
        self.assertEqual(glyph_warnings, [])


if __name__ == "__main__":
    unittest.main()
