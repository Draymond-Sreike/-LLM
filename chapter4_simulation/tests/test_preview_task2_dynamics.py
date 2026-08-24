import hashlib
import json
import re
import unittest
from pathlib import Path

import chapter4_simulation.preview_task2_dynamics as preview_task2_dynamics


class Task2DynamicsPreviewTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]
    task1_path = root / "preview_scene.html"

    def test_task2_preview_contains_real_controlled_dynamics_and_preserves_task1_snapshot(self):
        before_hash = hashlib.sha256(self.task1_path.read_bytes()).hexdigest()
        output_path = preview_task2_dynamics.write_task2_preview()
        after_hash = hashlib.sha256(self.task1_path.read_bytes()).hexdigest()
        self.assertEqual(before_hash, after_hash)
        self.assertEqual(output_path.name, "preview_task2_dynamics.html")
        html = output_path.read_text(encoding="utf-8")
        match = re.search(
            r'<script id="task2-dynamics-data" type="application/json">(.*?)</script>',
            html,
            flags=re.S,
        )
        self.assertIsNotNone(match)
        payload = json.loads(match.group(1))
        self.assertEqual(
            {scenario["id"] for scenario in payload["scenarios"]},
            {"uav_combined_attitude", "uav_cross_medium_damping", "usv_surface_turn"},
        )
        self.assertIn("不是完整多对多战斗仿真", payload["boundary_note"])

        combined = next(item for item in payload["scenarios"] if item["id"] == "uav_combined_attitude")
        combined_budgets = [frame["rate_budget"] for frame in combined["frames"]]
        self.assertTrue(any(budget > 0.0 for budget in combined_budgets))
        self.assertLessEqual(max(combined_budgets), 1.0 + 1e-9)
        self.assertTrue(all(not frame["contract_errors"] for frame in combined["frames"]))

        crossing = next(item for item in payload["scenarios"] if item["id"] == "uav_cross_medium_damping")
        media = {frame["medium"] for frame in crossing["frames"]}
        self.assertIn("air", media)
        self.assertIn("underwater", media)
        water_limit = crossing["water_u_max_mps"]
        water_frames = [frame for frame in crossing["frames"] if frame["medium"] == "underwater"]
        first_water = water_frames[0]
        self.assertGreater(first_water["u_mps"], water_limit + 1e-6)
        self.assertLessEqual(water_frames[-1]["u_mps"], water_limit + 1e-6)

        usv = next(item for item in payload["scenarios"] if item["id"] == "usv_surface_turn")
        self.assertTrue(all(abs(frame["position_m"][2]) <= 1e-12 for frame in usv["frames"]))
        self.assertTrue(all(frame["u_mps"] >= -1e-12 for frame in usv["frames"]))

        self.assertIn('id="scene-3d"', html)
        self.assertIn('id="view-xy"', html)
        self.assertIn('id="view-xz"', html)
        self.assertIn('id="play-pause"', html)
        self.assertIn('id="timeline"', html)
        self.assertGreaterEqual(html.count("timeline_s"), 3)
        self.assertNotRegex(html, r"https?://")


if __name__ == "__main__":
    unittest.main()
