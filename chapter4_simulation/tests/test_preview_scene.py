import json
import re
import unittest

from chapter4_simulation.scenario import build_fixed_scenario
from chapter4_simulation.preview_scene import build_preview_html


class PreviewSceneTests(unittest.TestCase):
    def test_preview_contains_three_views_and_all_fixed_scene_entities(self):
        html = build_preview_html(build_fixed_scenario(random_seed=20260824))

        self.assertIn('id="scene-3d"', html)
        self.assertIn('id="view-xy"', html)
        self.assertIn('id="view-xz"', html)
        self.assertIn("10 m 硬裕度", html)
        self.assertIn("200 m 软斥力范围", html)
        self.assertIn("FUAV-G1-SC", html)
        self.assertIn("EUSV-T4", html)
        self.assertIn("CYL-8", html)
        self.assertIn('"group_id":"FUAV-G1","scout_id":"FUAV-G1-SC","target_id":"EUAV-T3"', html)

    def test_preview_embeds_exact_scene_data_without_simulation_state(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))
        match = re.search(r'<script id="scene-data" type="application/json">(.*?)</script>', html, re.S)
        self.assertIsNotNone(match)
        payload = json.loads(match.group(1))
        self.assertEqual(len(payload["friendly_units"]), 24)
        self.assertEqual(len(payload["enemy_targets"]), 8)
        self.assertEqual(len(payload["obstacles"]), 8)
        self.assertEqual(payload["map_bounds_m"], [[0.0, 3000.0], [0.0, 3000.0], [-200.0, 300.0]])
        self.assertNotIn("truth_state", payload)
        self.assertNotIn("velocity_mps", payload["friendly_units"][0])

    def test_preview_uses_xy_fit_scale_for_map_and_all_obstacle_ranges(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))

        self.assertIn("function xyScale(width, height)", html)
        self.assertIn("const scale = xyScale(width, height);", html)
        self.assertIn("radius * scale", html)
        self.assertNotIn("radius * (width - 60) / 3000", html)
        self.assertIn("10 m 硬规划裕度（不可侵入）", html)
        self.assertIn("200 m 软斥力作用范围（可重叠）", html)

    def test_preview_allows_unbounded_pitch_rotation(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))

        self.assertIn("state.pitch += dy * .009;", html)
        self.assertNotIn("state.pitch = clamp(state.pitch + dy * .009, -1.25, 1.25);", html)

    def test_preview_uses_visual_camera_side_cues_without_orientation_hud(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))

        self.assertIn("function cameraVisualProfile()", html)
        self.assertIn("waterFill", html)
        self.assertIn("topCap", html)
        self.assertIn("bottomCap", html)
        self.assertIn("visual.waterFill", html)
        self.assertIn("visual.topCap", html)
        self.assertIn("visual.bottomCap", html)
        self.assertNotIn("function viewOrientation()", html)
        self.assertNotIn("视角：俯视", html)
        self.assertNotIn("视角：水平", html)
        self.assertNotIn("视角：仰视", html)
        self.assertNotIn("相机位于水面上方", html)
        self.assertNotIn("相机接近水面", html)
        self.assertNotIn("相机位于水面下方", html)

    def test_preview_adds_static_underwater_visual_layer(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))

        self.assertIn("function underwaterVisualProfile()", html)
        self.assertIn("function drawUnderwaterLayer(ctx, width, height)", html)
        self.assertIn("underwaterVisualProfile()", html)
        self.assertIn("drawUnderwaterLayer(ctx, width, height)", html)
        self.assertIn("createLinearGradient", html)
        self.assertNotIn("requestAnimationFrame", html)

    def test_preview_draws_a_fixed_water_volume_below_the_surface(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))

        self.assertIn("function drawWaterVolume3d(ctx, width, height)", html)
        self.assertIn("const zMin = data.map_bounds_m[2][0]", html)
        self.assertIn("const surfaceZ = 0", html)
        self.assertIn("waterVolume", html)
        self.assertIn("drawWaterVolume3d(ctx, width, height)", html)

    def test_preview_uses_strong_enough_water_contrast_for_air_and_underwater_views(self):
        html = build_preview_html(build_fixed_scenario(random_seed=11))

        self.assertIn("const volumeAlpha = .32", html)
        self.assertIn(".18 * visual.immersion", html)
        self.assertIn(".48 * visual.immersion", html)


if __name__ == "__main__":
    unittest.main()
