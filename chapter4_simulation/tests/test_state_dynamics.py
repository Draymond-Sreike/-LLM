import dataclasses
import math
import unittest

import numpy as np

from chapter4_simulation import scenario
import chapter4_simulation.state_dynamics as dynamics
from chapter3_trajectory_prototype.body_frame_kinematics import UavBodyState, UsvBodyState


class StateDynamicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = scenario.build_fixed_scenario(20260824)

    def _unit(self, unit_id):
        return next(
            unit
            for unit in (*self.config.friendly_units, *self.config.enemy_targets)
            if unit.unit_id == unit_id
        )

    def _truth(self, unit_id):
        return dynamics.truth_state_from_unit_spec(self._unit(unit_id))

    def test_truth_state_requires_exactly_one_platform_state_and_world_is_read_only(self):
        state = self._truth("FUAV-G1-SC")
        self.assertIsNotNone(state.uav_state)
        self.assertIsNone(state.usv_state)
        self.assertEqual(dynamics.state_contract_errors(state, self.config), ())
        world = dynamics.WorldState({state.unit_id: state})
        with self.assertRaises(TypeError):
            world.states[state.unit_id] = state
        with self.assertRaises(dataclasses.FrozenInstanceError):
            state.alive = False

    def test_uav_shared_speed_budget_prevents_u_and_w_both_reaching_max(self):
        next_state = dynamics.propagate_truth_state(
            self._truth("FUAV-G1-SC"),
            dynamics.GuidanceCommand((1.0, 0.0, 1.0), 1.0),
            self.config,
            20.0,
        )
        u, v, w = next_state.uav_state.velocity_b_mps
        limits = self.config.uav_motion_limits[("friendly", "air")]
        self.assertEqual(v, 0.0)
        self.assertLessEqual((u / limits.u_max_mps) ** 2 + (w / limits.w_abs_max_mps) ** 2, 1.0 + 1e-10)
        self.assertEqual(next_state.uav_state.omega_b_radps[0], 0.0)

    def test_uav_combined_pitch_and_yaw_stay_inside_shared_rate_budget(self):
        state = self._truth("FUAV-G1-SC")
        command = dynamics.GuidanceCommand((0.0, 1.0, 1.0), 1.0)
        limits = self.config.uav_motion_limits[("friendly", "air")]

        for _ in range(200):
            state = dynamics.propagate_truth_state(state, command, self.config, 0.1)
            q, r = state.uav_state.omega_b_radps[1:]
            shared_budget = math.hypot(
                float(q / limits.q_abs_max_radps),
                float(r / limits.r_abs_max_radps),
            )
            self.assertLessEqual(shared_budget, 1.0 + 1e-9)
            self.assertEqual(dynamics.state_contract_errors(state, self.config), ())

    def test_uav_does_not_reverse_when_goal_is_behind(self):
        initial = self._truth("FUAV-G1-SC")
        body = UavBodyState(
            position_w_m=np.array(initial.uav_state.position_w_m),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([10.0, 0.0, 0.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        forward = dataclasses.replace(initial, uav_state=body)
        next_state = dynamics.propagate_truth_state(
            forward,
            dynamics.GuidanceCommand((-1.0, 0.0, 0.0), 1.0),
            self.config,
            0.1,
        )
        self.assertGreaterEqual(next_state.uav_state.velocity_b_mps[0], 0.0)
        self.assertNotEqual(next_state.uav_state.omega_b_radps[2], 0.0)

    def test_air_to_water_crossing_keeps_position_attitude_and_velocity_continuous(self):
        initial = self._truth("FUAV-G1-SC")
        body = UavBodyState(
            position_w_m=np.array([350.0, 350.0, 0.05]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([10.0, 0.0, -1.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        before = dataclasses.replace(initial, uav_state=body)
        after = dynamics.propagate_truth_state(
            before,
            dynamics.GuidanceCommand((1.0, 0.0, -0.1), 1.0),
            self.config,
            0.1,
        )
        self.assertLess(after.uav_state.position_w_m[2], 0.0)
        self.assertLess(np.linalg.norm(after.uav_state.velocity_b_mps - before.uav_state.velocity_b_mps), 2.0)
        self.assertAlmostEqual(np.linalg.norm(after.uav_state.quaternion_wb), 1.0, places=10)

    def test_starting_at_surface_uses_water_substep_when_descending(self):
        initial = self._truth("FUAV-G1-SC")
        body = UavBodyState(
            position_w_m=np.array([350.0, 350.0, 0.0]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([30.0, 0.0, -1.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        before = dataclasses.replace(initial, uav_state=body)
        after = dynamics.propagate_truth_state(
            before,
            dynamics.GuidanceCommand((1.0, 0.0, -0.1), 1.0),
            self.config,
            0.1,
        )
        self.assertLess(after.uav_state.position_w_m[2], 0.0)
        self.assertLess(after.uav_state.velocity_b_mps[0], 30.0)

    def test_underwater_square_damping_reduces_speed_without_instant_truncation(self):
        initial = self._truth("FUAV-G3-SC")
        body = UavBodyState(
            position_w_m=np.array([800.0, 450.0, -90.0]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([30.0, 0.0, 0.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        before = dataclasses.replace(initial, uav_state=body)
        after = dynamics.propagate_truth_state(
            before,
            dynamics.GuidanceCommand((1.0, 0.0, 0.0), 1.0),
            self.config,
            0.1,
        )
        speed = after.uav_state.velocity_b_mps[0]
        self.assertLess(speed, 30.0)
        self.assertGreater(speed, 15.0)
        self.assertEqual(dynamics.state_contract_errors(after, self.config), ())

    def test_underwater_horizontal_damping_reaches_water_envelope_in_about_three_seconds(self):
        initial = self._truth("FUAV-G3-SC")
        body = UavBodyState(
            position_w_m=np.array([800.0, 450.0, -90.0]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([30.0, 0.0, 0.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        state = dataclasses.replace(initial, uav_state=body)
        elapsed = 0.0
        while state.uav_state.velocity_b_mps[0] > 15.0 and elapsed < 5.0:
            state = dynamics.propagate_truth_state(
                state,
                dynamics.GuidanceCommand((1.0, 0.0, 0.0), 1.0),
                self.config,
                0.01,
            )
            elapsed += 0.01
        self.assertLess(elapsed, 3.1)
        self.assertGreater(elapsed, 2.8)

    def test_water_damping_transition_keeps_reported_contract_valid(self):
        initial = self._truth("FUAV-G1-SC")
        body = UavBodyState(
            position_w_m=np.array([350.0, 350.0, 0.5]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([29.0, 0.0, -1.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        state = dataclasses.replace(initial, uav_state=body)
        command = dynamics.GuidanceCommand((1.0, 0.0, -0.1), 1.0)
        for _ in range(61):
            self.assertEqual(dynamics.state_contract_errors(state, self.config), ())
            state = dynamics.propagate_truth_state(state, command, self.config, 0.1)

    def test_usv_turning_keeps_reported_planar_contract_valid(self):
        state = self._truth("FUSV-G1-SC")
        command = dynamics.GuidanceCommand((1.0, 1.0, 0.0), 1.0)
        for _ in range(61):
            self.assertEqual(dynamics.state_contract_errors(state, self.config), ())
            state = dynamics.propagate_truth_state(state, command, self.config, 0.1)

    def test_rho_at_or_below_one_does_not_add_water_damping(self):
        initial = self._truth("FUAV-G3-SC")
        body = UavBodyState(
            position_w_m=np.array([800.0, 450.0, -90.0]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([15.0, 0.0, 0.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        before = dataclasses.replace(initial, uav_state=body)
        after = dynamics.propagate_truth_state(
            before,
            dynamics.GuidanceCommand((1.0, 0.0, 0.0), 1.0),
            self.config,
            0.1,
        )
        self.assertGreaterEqual(after.uav_state.velocity_b_mps[0], 15.0 - 1e-10)

    def test_exit_to_air_does_not_use_underwater_damping(self):
        initial = self._truth("FUAV-G3-SC")
        body = UavBodyState(
            position_w_m=np.array([800.0, 450.0, -0.05]),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([10.0, 0.0, 1.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        before = dataclasses.replace(initial, uav_state=body)
        after = dynamics.propagate_truth_state(
            before,
            dynamics.GuidanceCommand((1.0, 0.0, 1.0), 1.0),
            self.config,
            0.1,
        )
        self.assertGreater(after.uav_state.position_w_m[2], 0.0)
        self.assertGreater(after.uav_state.velocity_b_mps[0], 10.0 - 1e-10)

    def test_usv_stays_on_surface_and_does_not_reverse(self):
        initial = self._truth("FUSV-G1-SC")
        body = UsvBodyState(300.0, 650.0, 0.0, 10.0, 0.0, 0.0, 0.0)
        before = dataclasses.replace(initial, usv_state=body)
        after = dynamics.propagate_truth_state(
            before,
            dynamics.GuidanceCommand((-1.0, 0.0, 0.0), 1.0),
            self.config,
            0.1,
        )
        self.assertGreaterEqual(after.usv_state.u_mps, 0.0)
        self.assertEqual(dynamics.world_position(after)[2], 0.0)
        self.assertEqual(dynamics.world_velocity(after)[2], 0.0)

    def test_invalid_usv_reverse_state_is_reported_not_clipped(self):
        initial = self._truth("FUSV-G1-SC")
        invalid_body = UsvBodyState(300.0, 650.0, 0.0, -1.0, 0.0, 0.0, 0.0)
        invalid = dataclasses.replace(initial, usv_state=invalid_body)
        after = dynamics.propagate_truth_state(
            invalid,
            dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0),
            self.config,
            0.1,
        )
        self.assertLess(after.usv_state.u_mps, 0.0)
        self.assertTrue(dynamics.state_contract_errors(after, self.config))

    def test_medium_and_world_conversions_are_three_dimensional(self):
        uav = self._truth("FUAV-G1-SC")
        usv = self._truth("FUSV-G1-SC")
        self.assertEqual(dynamics.medium_of(uav), "air")
        self.assertEqual(dynamics.medium_of(usv), "surface")
        self.assertEqual(dynamics.world_position(usv)[2], 0.0)
        self.assertEqual(dynamics.world_velocity(usv)[2], 0.0)

    def test_nonfinite_guidance_is_rejected(self):
        with self.assertRaises(ValueError):
            dynamics.GuidanceCommand((math.nan, 0.0, 0.0), 1.0)
        with self.assertRaises(ValueError):
            dynamics.GuidanceCommand((1.0, 0.0, 0.0), 1.1)

    def test_contract_check_reports_invalid_state_without_clipping(self):
        initial = self._truth("FUAV-G1-SC")
        body = UavBodyState(
            position_w_m=np.array(initial.uav_state.position_w_m),
            quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
            velocity_b_mps=np.array([31.0, 2.0, 0.0]),
            omega_b_radps=np.zeros(3),
            acceleration_b_mps2=np.zeros(3),
            angular_acceleration_b_radps2=np.zeros(3),
        )
        invalid = dataclasses.replace(initial, uav_state=body)
        errors = dynamics.state_contract_errors(invalid, self.config)
        self.assertTrue(errors)
        self.assertEqual(invalid.uav_state.velocity_b_mps[0], 31.0)


if __name__ == "__main__":
    unittest.main()
