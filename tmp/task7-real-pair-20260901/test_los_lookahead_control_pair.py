"""Q 前视点真实参与一对一控制的行为回归。"""

from __future__ import annotations

from dataclasses import fields
import inspect
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from chapter4_simulation import planning, state_dynamics


PAIR_FRIENDLY_ID = "FUAV-G2-ST1"
PAIR_ENEMY_ID = "EUAV-T1"
LOOKAHEAD_M = 100.0
TEST_ARTIFACT_ROOT = EXPERIMENT_ROOT / "los_lookahead_control_runs" / "test_artifacts"
ORIGINAL_CONFIG = (
    EXPERIMENT_ROOT
    / "smooth_cross_medium_handoff_runs"
    / "20260912-124315-605800"
    / "chapter4-20260824-75e98758186b"
    / "config.json"
)


def _target_module():
    try:
        import run_los_lookahead_control_pair as module
    except ModuleNotFoundError as exc:
        if exc.name == "run_los_lookahead_control_pair":
            raise AssertionError("run_los_lookahead_control_pair 尚未实现") from exc
        raise
    return module


def _route(points: object) -> planning.RouteState:
    return planning.RouteState(
        owner_id=PAIR_FRIENDLY_ID,
        target_id=PAIR_ENEMY_ID,
        planned_target_position_m=np.asarray(points, dtype=float)[-1],
        waypoints_m=np.asarray(points, dtype=float),
        waypoint_index=0,
        planned_at_s=0.0,
        trigger="los_lookahead_control_test",
        terminal_mode=False,
        progress_window=(),
    )


class LosLookaheadControlPairTests(unittest.TestCase):
    def setUp(self) -> None:
        TEST_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    def _prepared_engine(self, module, *, duration_s: float = 0.2):
        temp_dir = tempfile.TemporaryDirectory(dir=TEST_ARTIFACT_ROOT)
        self.addCleanup(temp_dir.cleanup)
        engine = module.LosLookaheadControlPairEngine(
            module.build_original_pair_config(duration_s=duration_s),
            Path(temp_dir.name),
            lookahead_m=LOOKAHEAD_M,
            mode_handoff=True,
        )
        engine._initialize_runtime()
        return engine

    def test_project_and_lookahead_uses_true_3d_arc_length(self) -> None:
        module = _target_module()
        geometry = module.project_and_lookahead(
            np.array([10.0, 5.0, 0.0]),
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [20.0, 0.0, 0.0],
                    [20.0, 0.0, 100.0],
                    [80.0, 0.0, 100.0],
                ]
            ),
            lookahead_m=100.0,
        )

        np.testing.assert_allclose(geometry.projection_point_m, [10.0, 0.0, 0.0])
        np.testing.assert_allclose(geometry.lookahead_point_m, [20.0, 0.0, 90.0])
        self.assertAlmostEqual(geometry.cross_track_distance_m, 5.0)
        self.assertAlmostEqual(geometry.realized_lookahead_m, 100.0)
        self.assertEqual(geometry.projection_segment_index, 0)

    def test_config_is_the_original_same_height_baseline(self) -> None:
        module = _target_module()
        self.assertTrue(ORIGINAL_CONFIG.is_file(), ORIGINAL_CONFIG)
        expected = json.loads(ORIGINAL_CONFIG.read_text(encoding="utf-8"))
        actual = module.config_payload(module.build_original_pair_config(duration_s=120.0))
        self.assertEqual(actual, expected)

    def test_enemy_maneuver_parity_keeps_only_translational_speed_limits_lower(self) -> None:
        """若误改敌机速度或漏同步任一加速度／角运动字段，本测试必须失败。"""

        module = _target_module()
        self.assertTrue(
            hasattr(module, "build_enemy_maneuver_parity_pair_config"),
            "敌机同加速度／同角机动配置尚未实现",
        )
        config = module.build_enemy_maneuver_parity_pair_config(duration_s=120.0)
        expected_speed_limits = {
            "air": (20.0, 4.0),
            "underwater": (10.0, 2.0),
        }
        expected_linear_acceleration = {
            "air": 2.25,
            "underwater": 1.125,
        }
        expected_angular_limits_deg = {
            "air": (120.0, 180.0, 360.0, 720.0, 720.0),
            "underwater": (60.0, 90.0, 180.0, 360.0, 360.0),
        }

        for medium in ("air", "underwater"):
            enemy = config.uav_motion_limits[("enemy", medium)]
            friendly = config.uav_motion_limits[("friendly", medium)]
            self.assertEqual(
                (enemy.u_max_mps, enemy.w_abs_max_mps),
                expected_speed_limits[medium],
            )
            self.assertLess(enemy.u_max_mps, friendly.u_max_mps)
            self.assertLess(enemy.w_abs_max_mps, friendly.w_abs_max_mps)
            self.assertEqual(
                (
                    enemy.linear_acceleration_max_mps2,
                    enemy.u_acceleration_abs_max_mps2,
                    enemy.w_acceleration_abs_max_mps2,
                ),
                (expected_linear_acceleration[medium],) * 3,
            )
            actual_angular_deg = tuple(
                math.degrees(value)
                for value in (
                    enemy.q_abs_max_radps,
                    enemy.r_abs_max_radps,
                    enemy.q_angular_acceleration_abs_max_radps2,
                    enemy.r_angular_acceleration_abs_max_radps2,
                    enemy.angular_acceleration_max_radps2,
                )
            )
            for actual, expected in zip(actual_angular_deg, expected_angular_limits_deg[medium]):
                self.assertAlmostEqual(actual, expected, places=12)
            differing_fields = {
                field.name
                for field in fields(enemy)
                if getattr(enemy, field.name) != getattr(friendly, field.name)
            }
            self.assertEqual(differing_fields, {"u_max_mps", "w_abs_max_mps"})

    def test_enemy_half_attitude_keeps_lower_speed_equal_linear_acceleration(self) -> None:
        """敌机姿态能力取我方 50%，但速度与线加速度口径不得被连带改变。"""

        module = _target_module()
        self.assertTrue(
            hasattr(module, "build_enemy_half_attitude_pair_config"),
            "敌机 50% 姿态能力配置尚未实现",
        )
        config = module.build_enemy_half_attitude_pair_config(duration_s=120.0)
        expected_speed_limits = {
            "air": (20.0, 4.0),
            "underwater": (10.0, 2.0),
        }
        expected_linear_acceleration = {
            "air": 2.25,
            "underwater": 1.125,
        }
        expected_angular_limits_deg = {
            "air": (60.0, 90.0, 180.0, 360.0, 360.0),
            "underwater": (30.0, 45.0, 90.0, 180.0, 180.0),
        }
        angular_fields = (
            "q_abs_max_radps",
            "r_abs_max_radps",
            "q_angular_acceleration_abs_radps2",
            "r_angular_acceleration_abs_radps2",
            "angular_acceleration_max_radps2",
        )

        for medium in ("air", "underwater"):
            enemy = config.uav_motion_limits[("enemy", medium)]
            friendly = config.uav_motion_limits[("friendly", medium)]
            self.assertEqual(
                (enemy.u_max_mps, enemy.w_abs_max_mps),
                expected_speed_limits[medium],
            )
            self.assertEqual(
                (
                    enemy.linear_acceleration_max_mps2,
                    enemy.u_acceleration_abs_max_mps2,
                    enemy.w_acceleration_abs_max_mps2,
                ),
                (expected_linear_acceleration[medium],) * 3,
            )
            actual_angular_deg = tuple(
                math.degrees(getattr(enemy, field_name))
                for field_name in angular_fields
            )
            for actual, expected in zip(actual_angular_deg, expected_angular_limits_deg[medium]):
                self.assertAlmostEqual(actual, expected, places=12)
            for field_name in angular_fields:
                self.assertAlmostEqual(
                    getattr(enemy, field_name),
                    0.5 * getattr(friendly, field_name),
                    places=12,
                )

    def test_corner_escape_state_holds_two_stage_inward_corridor_until_release(self) -> None:
        """双边界角区必须保持脱困通道，不能每 0.1 s 回到原生逃逸重选。"""

        module = _target_module()
        self.assertTrue(
            hasattr(module, "EnemyCornerEscapeController"),
            "有记忆的角点脱困状态尚未实现",
        )
        config = module.build_enemy_half_attitude_pair_config(duration_s=120.0)
        controller = module.EnemyCornerEscapeController()
        enemy_position = np.array([2850.0, 2860.0, -20.0])
        enemy = SimpleNamespace(
            position_m=enemy_position,
            velocity_mps=np.array([4.0, 3.0, -1.0]),
            medium="underwater",
        )
        threat = SimpleNamespace(
            position_m=np.array([2500.0, 2800.0, 20.0]),
            velocity_mps=np.zeros(3),
        )
        fallback = state_dynamics.GuidanceCommand((1.0, 1.0, 0.0), 1.0)

        entered = controller.update(enemy, threat, fallback, config, time_s=10.0)
        self.assertTrue(entered.active)
        self.assertEqual(entered.phase, "primary_exit")
        self.assertEqual(entered.event, "entered")
        self.assertIn(entered.primary_axis, (0, 1))
        entered_direction = np.asarray(entered.command.desired_world_direction)
        self.assertLess(entered_direction[entered.primary_axis], 0.0)
        self.assertLessEqual(entered_direction[1 - entered.primary_axis], 0.0)
        self.assertLess(entered_direction[2], 0.0)

        held = controller.update(enemy, threat, fallback, config, time_s=10.1)
        self.assertTrue(held.active)
        self.assertIsNone(held.event)
        self.assertEqual(held.primary_axis, entered.primary_axis)
        np.testing.assert_allclose(held.target_m, entered.target_m)
        np.testing.assert_allclose(
            held.command.desired_world_direction,
            entered.command.desired_world_direction,
        )

        primary_cleared_position = enemy_position.copy()
        primary_cleared_position[entered.primary_axis] = 2690.0
        primary_cleared = SimpleNamespace(
            position_m=primary_cleared_position,
            velocity_mps=enemy.velocity_mps,
            medium="underwater",
        )
        advanced = controller.update(
            primary_cleared,
            threat,
            fallback,
            config,
            time_s=20.0,
        )
        self.assertTrue(advanced.active)
        self.assertEqual(advanced.phase, "secondary_exit")
        self.assertEqual(advanced.event, "phase_changed")
        advanced_direction = np.asarray(advanced.command.desired_world_direction)
        self.assertLess(advanced_direction[1 - entered.primary_axis], 0.0)

        released_enemy = SimpleNamespace(
            position_m=np.array([2690.0, 2690.0, -100.0]),
            velocity_mps=np.array([-3.0, -3.0, -1.0]),
            medium="underwater",
        )
        released = controller.update(
            released_enemy,
            threat,
            fallback,
            config,
            time_s=30.0,
        )
        self.assertFalse(released.active)
        self.assertEqual(released.phase, "inactive")
        self.assertEqual(released.event, "exited")
        np.testing.assert_allclose(
            released.command.desired_world_direction,
            fallback.desired_world_direction,
        )

    def test_guidance_uses_q_as_real_reference_position(self) -> None:
        module = _target_module()
        engine = self._prepared_engine(module)
        friend = engine.world_state.states[PAIR_FRIENDLY_ID]
        actual = state_dynamics.world_position(friend)
        points = np.array(
            [
                actual + [0.0, 0.0, 0.0],
                actual + [100.0, 0.0, 0.0],
                actual + [100.0, 0.0, 100.0],
                actual + [200.0, 0.0, 100.0],
            ],
            dtype=float,
        )
        engine.routes[PAIR_FRIENDLY_ID] = _route(points)

        with module.original_runtime_scopes():
            engine._guidance_dynamics()

        pending = engine._pending_reference
        assert pending is not None
        reference = pending["reference_meta"]
        np.testing.assert_allclose(reference["projection_point_m"], actual)
        np.testing.assert_allclose(reference["lookahead_point_m"], points[1])
        np.testing.assert_allclose(reference["reference_position_m"], points[1])
        np.testing.assert_allclose(reference["position_error_for_p_m"], [100.0, 0.0, 0.0])
        np.testing.assert_allclose(pending["target"].position_w_m, actual)
        self.assertEqual(reference["reference_mode"], "los_projected_fixed_lookahead_q")
        self.assertTrue(reference["q_controls_guidance"])
        self.assertEqual(reference["requested_lookahead_m"], LOOKAHEAD_M)
        self.assertEqual(engine._safety_calls_this_step, 2)

    def test_projection_passes_waypoint_without_requiring_five_meter_hit(self) -> None:
        module = _target_module()
        engine = self._prepared_engine(module)
        points = np.array(
            [
                [0.0, 0.0, 180.0],
                [25.0, 0.0, 180.0],
                [50.0, 0.0, 180.0],
                [100.0, 0.0, 180.0],
            ],
            dtype=float,
        )
        route = _route(points)
        route = planning.RouteState(
            route.owner_id,
            route.target_id,
            route.planned_target_position_m,
            route.waypoints_m,
            1,
            route.planned_at_s,
            route.trigger,
            False,
            route.progress_window,
        )
        engine.routes[PAIR_FRIENDLY_ID] = route
        position = np.array([40.0, 20.0, 180.0])
        snapshot = SimpleNamespace(
            friendly_states={
                PAIR_FRIENDLY_ID: SimpleNamespace(
                    unit_id=PAIR_FRIENDLY_ID,
                    position_m=position,
                    alive=True,
                )
            }
        )

        engine._refresh_route_progress(snapshot)

        self.assertEqual(engine.routes[PAIR_FRIENDLY_ID].waypoint_index, 2)
        np.testing.assert_allclose(engine._route_arrivals[PAIR_FRIENDLY_ID], points[1])
        event = engine.pair_waypoint_arrivals[-1]
        self.assertEqual(event["progress_rule"], "projection_passed")
        self.assertGreater(event["distance_to_locked_waypoint_m"], engine.config.waypoint_radius_m)

    def test_generated_control_overlay_reads_current_frame_function_at_runtime(self) -> None:
        module = _target_module()
        from inject_los_lookahead_demo import inject_los_lookahead_demo

        source_html = """<!doctype html>
<html><head><style></style></head><body>
<button id="toggle-waypoints" type="button" aria-pressed="true">隐藏航点</button>
<div class="legend-row">A* 原始路线／真实轨迹</div>
<script>
  (() => {
    "use strict";
    const frames = [{time_s:4.0,units:[{unit_id:"FUAV-G2-ST1",side:"friendly",position_m:[4,5,6]}]}];
    let frameIndex = 0, selectedUnitId = null;
    const route = {waypoint_index:0,waypoints_m:[[0,0,0],[20,0,0]]};
    function currentFrame() { return frames[frameIndex]; }
    function unitList(frame = currentFrame()) { return frame.units || []; }
    function routeFor() { return route; }
    function routePoints(value) { return value.waypoints_m; }
    function projector() { return point => ({x:point[0],y:point[1]}); }
    function history(unitId) { return []; }
    function draw3d() { drawTrailsAndRoutes(ctx,scene3d,"3d");drawEstimates(ctx,scene3d,"3d");drawWaypointMarkers(ctx,scene3d,"3d"); }
    function drawXY() { drawTrailsAndRoutes(ctx,canvasXY,"xy");drawEstimates(ctx,canvasXY,"xy");drawWaypointMarkers(ctx,canvasXY,"xy"); }
    function drawXZ() { drawTrailsAndRoutes(ctx,canvasXZ,"xz");drawEstimates(ctx,canvasXZ,"xz");drawWaypointMarkers(ctx,canvasXZ,"xz"); }
    function drawAll() {}
    const waypointToggle = null;
    if(waypointToggle)waypointToggle.addEventListener("click", () => {});
    globalThis.__losProbe = () => losDemoState();
})();
</script></body></html>"""
        records = [{
            "time_s": 4.0,
            "dt_s": 0.1,
            "reference": {
                "q_controls_guidance": True,
                "projection_point_m": [1.0, 2.0, 3.0],
                "lookahead_point_m": [11.0, 12.0, 13.0],
                "cross_track_distance_m": 5.0,
                "projection_segment_index": 0,
                "path_progress_m": 7.0,
                "requested_lookahead_m": 100.0,
                "realized_lookahead_m": 100.0,
            },
        }]

        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACT_ROOT) as temp_dir:
            root = Path(temp_dir)
            source = root / "source.html"
            rendered = root / "rendered.html"
            source.write_text(source_html, encoding="utf-8")
            inject_los_lookahead_demo(source, rendered)
            module._promote_overlay_to_actual_control(rendered, records)

            html = rendered.read_text(encoding="utf-8")
            scripts = re.findall(r"<script(?: [^>]*)?>(.*?)</script>", html, re.DOTALL)
            main_script = next(script for script in scripts if "globalThis.__losProbe" in script)
            record_payload = next(
                script for script in scripts if '"valid_until_s"' in script
            )
            harness = root / "probe.cjs"
            harness.write_text(
                "const elements = {\n"
                + f"  'los-q-control-records': {{textContent:{json.dumps(record_payload)}}},\n"
                + "  'toggle-current-waypoint': {checked:true,addEventListener(){}},\n"
                + "  'toggle-projection-point': {checked:true,addEventListener(){}},\n"
                + "  'toggle-lookahead-point': {checked:true,addEventListener(){}},\n"
                + "  'los-lookahead-distance': {value:'100',addEventListener(){}},\n"
                + "  'los-lookahead-readout': {textContent:''},\n"
                + "  'toggle-labels': {getAttribute(){return 'true';}},\n"
                + "};\n"
                + "globalThis.document = {getElementById(id){return elements[id] || null;}};\n"
                + main_script
                + "\nconst state = globalThis.__losProbe();\n"
                + "if (!state) process.exit(2);\n"
                + "process.stdout.write(JSON.stringify(state.geometry));\n",
                encoding="utf-8",
            )
            completed = subprocess.run(
                ["node", str(harness)],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        geometry = json.loads(completed.stdout)
        self.assertEqual(geometry["projectionPointM"], [1.0, 2.0, 3.0])
        self.assertEqual(geometry["lookaheadPointM"], [11.0, 12.0, 13.0])

    def test_short_run_writes_actual_pq_overlay_without_changing_start_positions(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACT_ROOT) as temp_dir:
            summary = module.run_experiment(duration_s=0.2, output_parent=Path(temp_dir))

            self.assertEqual(summary["record_count"], 2)
            output_dir = Path(summary["output_dir"])
            report = json.loads((output_dir / "los_lookahead_control_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["control_contract"]["lookahead_distance_m"], LOOKAHEAD_M)
            self.assertEqual(report["control_contract"]["reference_mode"], "los_projected_fixed_lookahead_q")
            self.assertEqual(report["parameter_audit"]["full_config_json_equal"], True)
            self.assertEqual(report["parameter_audit"]["start_positions_equal"], True)
            html = (output_dir / "chapter4_replay_los_q_control.html").read_text(encoding="utf-8")
            self.assertIn("Q 前视点（真实控制目标）", html)
            self.assertIn("Q 已参与真实控制", html)
            self.assertNotIn("解释性覆盖层，不改变本次真实轨迹", html)
            self.assertIn('id="los-q-control-records"', html)
            self.assertIn('"valid_until_s"', html)
            self.assertIn("frame.time_s>=record.valid_until_s-1e-7", html)
            combined_path = Path(summary["replay_html"])
            self.assertEqual(
                combined_path.name,
                "chapter4_replay_los_q_control_speed_layout.html",
            )
            combined_html = combined_path.read_text(encoding="utf-8")
            self.assertIn('id="los-q-control-records"', combined_html)
            self.assertIn("Q 前视点（真实控制目标）", combined_html)
            self.assertIn('id="toggle-current-waypoint" type="checkbox" checked', combined_html)
            self.assertIn('id="toggle-projection-point" type="checkbox" checked', combined_html)
            self.assertIn('id="toggle-lookahead-point" type="checkbox" checked', combined_html)
            self.assertNotIn('id="toggle-los-lookahead"', combined_html)
            self.assertIn('id="task7-motion-series"', combined_html)
            self.assertIn('data-motion-key="cross_track_distance"', combined_html)
            self.assertEqual(
                report["artifacts"]["q_control_replay_html"],
                str((output_dir / "chapter4_replay_los_q_control.html").resolve()),
            )
            manifest = json.loads(
                (output_dir / "los_lookahead_control_manifest.json").read_text(encoding="utf-8")
            )
            self.assertIn(combined_path.name, manifest["files"])

    def test_short_run_writes_enemy_maneuver_parity_config_into_real_artifacts(self) -> None:
        """若实验仍用旧敌机能力或误改速度，真实产物检查必须失败。"""

        module = _target_module()
        self.assertIn(
            "enemy_maneuver_parity",
            inspect.signature(module.run_experiment).parameters,
            "真实 Q 前视运行入口尚未接收敌机机动能力对照开关",
        )
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACT_ROOT) as temp_dir:
            summary = module.run_experiment(
                duration_s=0.2,
                output_parent=Path(temp_dir),
                enemy_maneuver_parity=True,
            )

            output_dir = Path(summary["output_dir"])
            config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            air = config["uav_motion_limits"]["('enemy', 'air')"]
            underwater = config["uav_motion_limits"]["('enemy', 'underwater')"]
            self.assertEqual((air["u_max_mps"], air["w_abs_max_mps"]), (20.0, 4.0))
            self.assertEqual(air["linear_acceleration_max_mps2"], 2.25)
            self.assertAlmostEqual(math.degrees(air["q_abs_max_radps"]), 120.0, places=12)
            self.assertAlmostEqual(math.degrees(air["r_abs_max_radps"]), 180.0, places=12)
            self.assertEqual((underwater["u_max_mps"], underwater["w_abs_max_mps"]), (10.0, 2.0))
            self.assertEqual(underwater["linear_acceleration_max_mps2"], 1.125)
            report = json.loads(
                (output_dir / "los_lookahead_control_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["experiment"], "enemy_maneuver_parity_with_real_los_q_control")
            self.assertFalse(report["parameter_audit"]["full_config_json_equal"])
            self.assertTrue(report["parameter_audit"]["start_positions_equal"])
            parity = report["parameter_audit"]["enemy_maneuver_parity"]
            self.assertTrue(parity["enabled"])
            self.assertTrue(parity["only_translational_speed_limits_differ"])
            self.assertEqual(
                parity["differing_fields_by_medium"],
                {
                    "air": ["u_max_mps", "w_abs_max_mps"],
                    "underwater": ["u_max_mps", "w_abs_max_mps"],
                },
            )
            self.assertTrue(summary["enemy_maneuver_parity"])

    def test_short_run_writes_half_attitude_and_corner_escape_audit(self) -> None:
        """新实验产物必须明确记录 50% 姿态口径与角点脱困开关。"""

        module = _target_module()
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACT_ROOT) as temp_dir:
            summary = module.run_experiment(
                duration_s=0.2,
                output_parent=Path(temp_dir),
                enemy_half_attitude=True,
                enemy_corner_escape=True,
            )

            output_dir = Path(summary["output_dir"])
            config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            air = config["uav_motion_limits"]["('enemy', 'air')"]
            underwater = config["uav_motion_limits"]["('enemy', 'underwater')"]
            self.assertEqual((air["u_max_mps"], air["w_abs_max_mps"]), (20.0, 4.0))
            self.assertEqual(air["linear_acceleration_max_mps2"], 2.25)
            self.assertAlmostEqual(math.degrees(air["q_abs_max_radps"]), 60.0, places=12)
            self.assertAlmostEqual(math.degrees(air["r_abs_max_radps"]), 90.0, places=12)
            self.assertEqual((underwater["u_max_mps"], underwater["w_abs_max_mps"]), (10.0, 2.0))
            self.assertEqual(underwater["linear_acceleration_max_mps2"], 1.125)
            self.assertAlmostEqual(math.degrees(underwater["q_abs_max_radps"]), 30.0, places=12)
            self.assertAlmostEqual(math.degrees(underwater["r_abs_max_radps"]), 45.0, places=12)

            report = json.loads(
                (output_dir / "los_lookahead_control_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                report["experiment"],
                "enemy_half_attitude_corner_escape_with_real_los_q_control",
            )
            half = report["parameter_audit"]["enemy_half_attitude"]
            self.assertTrue(half["enabled"])
            self.assertEqual(half["friendly_attitude_ratio"], 0.5)
            self.assertTrue(half["linear_acceleration_matches_friendly"])
            corner = report["enemy_corner_escape"]
            self.assertTrue(corner["enabled"])
            self.assertEqual(corner["warning_range_m"], 200.0)
            self.assertEqual(corner["release_range_m"], 300.0)
            self.assertEqual(corner["events"], [])
            self.assertTrue(summary["enemy_half_attitude"])
            self.assertTrue(summary["enemy_corner_escape"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
