import dataclasses
import math
import unittest

from chapter4_simulation import scenario


class FixedScenarioTests(unittest.TestCase):
    def test_fixed_scene_has_frozen_counts_bounds_and_full_height_cylinders(self):
        config = scenario.build_fixed_scenario(random_seed=20260824)

        self.assertEqual(len(config.friendly_units), 24)
        self.assertEqual(len(config.enemy_targets), 8)
        self.assertEqual(len(config.obstacles), 8)
        self.assertEqual(
            config.map_bounds_m,
            ((0.0, 3000.0), (0.0, 3000.0), (-200.0, 300.0)),
        )
        self.assertEqual(config.water_surface_z_m, 0.0)
        self.assertTrue(
            all(o.z_min_m == -200.0 and o.z_max_m == 300.0 for o in config.obstacles)
        )
        self.assertEqual(
            tuple((o.obstacle_id, o.center_xy_m, o.radius_m) for o in config.obstacles),
            (
                ("CYL-1", (900.0, 850.0), 120.0),
                ("CYL-2", (1350.0, 1300.0), 150.0),
                ("CYL-3", (1650.0, 700.0), 90.0),
                ("CYL-4", (1900.0, 1600.0), 170.0),
                ("CYL-5", (2250.0, 1000.0), 100.0),
                ("CYL-6", (2500.0, 1800.0), 140.0),
                ("CYL-7", (1450.0, 2100.0), 110.0),
                ("CYL-8", (2050.0, 2450.0), 160.0),
            ),
        )

    def test_fixed_scene_has_the_frozen_unit_ids_coordinates_and_media(self):
        config = scenario.build_fixed_scenario(random_seed=20260824)
        friendly = {unit.unit_id: unit for unit in config.friendly_units}
        targets = {unit.unit_id: unit for unit in config.enemy_targets}

        self.assertEqual(
            friendly["FUAV-G1-SC"].initial_position_m,
            (350.0, 350.0, 120.0),
        )
        self.assertEqual(
            friendly["FUAV-G3-ST3"].initial_position_m,
            (770.0, 340.0, -90.0),
        )
        self.assertEqual(
            friendly["FUSV-G3-ST2"].initial_position_m,
            (250.0, 1060.0, 0.0),
        )
        self.assertEqual(targets["EUAV-T1"].initial_position_m, (2200.0, 2000.0, 160.0))
        self.assertEqual(targets["EUAV-T3"].initial_medium, "underwater")
        self.assertEqual(targets["EUSV-T4"].initial_position_m, (2800.0, 2750.0, 0.0))
        self.assertTrue(all(u.initial_velocity_mps == (0.0, 0.0, 0.0) for u in (*config.friendly_units, *config.enemy_targets)))
        self.assertTrue(all(u.initial_angular_velocity_radps == (0.0, 0.0, 0.0) for u in (*config.friendly_units, *config.enemy_targets)))
        self.assertTrue(all(u.initial_group_id for u in config.friendly_units))
        self.assertTrue(all(u.initial_group_id is None for u in config.enemy_targets))

    def test_initial_assignments_match_the_frozen_b_prime_table(self):
        config = scenario.build_fixed_scenario(random_seed=7)

        self.assertEqual(
            config.initial_group_targets,
            {
                "FUAV-G1": "EUAV-T3",
                "FUAV-G2": "EUAV-T1",
                "FUAV-G3": "EUAV-T4",
                "FUSV-G1": "EUSV-T1",
                "FUSV-G2": "EUSV-T3",
                "FUSV-G3": "EUSV-T2",
            },
        )
        self.assertNotIn("EUAV-T2", config.initial_group_targets.values())
        self.assertNotIn("EUSV-T4", config.initial_group_targets.values())

    def test_seed_changes_only_target_noise_subseeds(self):
        first = scenario.build_fixed_scenario(random_seed=11)
        second = scenario.build_fixed_scenario(random_seed=12)

        self.assertEqual(
            dataclasses.replace(
                first,
                random_seed=12,
                target_noise_seeds=second.target_noise_seeds,
            ),
            second,
        )
        self.assertNotEqual(first.target_noise_seeds, second.target_noise_seeds)
        self.assertEqual(len(first.target_noise_seeds), 8)
        self.assertEqual(len(set(first.target_noise_seeds.values())), 8)
        self.assertEqual(
            first.target_noise_seeds["EUAV-T1"],
            scenario.derive_target_seed(11, "EUAV-T1"),
        )
        self.assertNotEqual(
            first.target_noise_seeds["EUAV-T1"],
            first.target_noise_seeds["EUAV-T2"],
        )

    def test_parameter_contract_matches_the_confirmed_first_round_values(self):
        config = scenario.build_fixed_scenario(random_seed=0)

        self.assertAlmostEqual(config.dt_s, 0.1)
        self.assertAlmostEqual(config.duration_s, 600.0)
        self.assertAlmostEqual(config.collision_distance_m, 1.0)
        self.assertAlmostEqual(config.hard_clearance_m, 10.0)
        self.assertAlmostEqual(config.repulsion_range_m, 200.0)
        self.assertAlmostEqual(config.repulsion_split_m, 50.0)
        self.assertAlmostEqual(config.repulsion_gain, 40.0)
        self.assertAlmostEqual(config.repulsion_weight_cap, 1.0)
        self.assertAlmostEqual(config.voxel_size_m, 25.0)
        self.assertAlmostEqual(config.waypoint_radius_m, 5.0)
        self.assertAlmostEqual(config.replan_period_s, 5.0)
        self.assertAlmostEqual(config.replan_target_displacement_m, 50.0)
        self.assertAlmostEqual(config.uav_detection_range_m, 450.0)
        self.assertAlmostEqual(config.usv_detection_range_m, 350.0)
        self.assertAlmostEqual(config.uav_follow_soft_limit_m, 250.0)
        self.assertAlmostEqual(config.usv_follow_soft_limit_m, 200.0)
        self.assertAlmostEqual(config.uav_scout_standoff_m, 150.0)
        self.assertAlmostEqual(config.usv_scout_standoff_m, 100.0)
        self.assertAlmostEqual(config.position_noise_sigma_m, 1.5)
        self.assertAlmostEqual(config.enemy_escape_near_m, 300.0)
        self.assertAlmostEqual(config.enemy_escape_far_m, 1000.0)
        self.assertIn("首版暂定工程候选", config.enemy_escape_threshold_status)
        self.assertIn("Task 8", config.enemy_escape_threshold_status)

        air_enemy = config.uav_motion_limits[("enemy", "air")]
        air_friendly = config.uav_motion_limits[("friendly", "air")]
        water_enemy = config.uav_motion_limits[("enemy", "underwater")]
        water_friendly = config.uav_motion_limits[("friendly", "underwater")]
        self.assertEqual(
            (air_enemy.u_max_mps, air_enemy.w_abs_max_mps, air_enemy.linear_acceleration_max_mps2,
             air_enemy.q_abs_max_radps, air_enemy.r_abs_max_radps, air_enemy.angular_acceleration_max_radps2),
            (20.0, 4.0, 1.5, math.radians(3.0), math.radians(9.0), math.radians(1.2)),
        )
        self.assertEqual(
            (air_friendly.u_max_mps, air_friendly.w_abs_max_mps, air_friendly.linear_acceleration_max_mps2,
             air_friendly.q_abs_max_radps, air_friendly.r_abs_max_radps, air_friendly.angular_acceleration_max_radps2),
            (30.0, 6.0, 2.25, math.radians(4.5), math.radians(13.5), math.radians(1.8)),
        )
        self.assertEqual(
            (water_enemy.u_max_mps, water_enemy.w_abs_max_mps, water_enemy.linear_acceleration_max_mps2,
             water_enemy.q_abs_max_radps, water_enemy.r_abs_max_radps, water_enemy.angular_acceleration_max_radps2),
            (10.0, 2.0, 0.75, math.radians(1.5), math.radians(4.5), math.radians(0.6)),
        )
        self.assertEqual(
            (water_friendly.u_max_mps, water_friendly.w_abs_max_mps, water_friendly.linear_acceleration_max_mps2,
             water_friendly.q_abs_max_radps, water_friendly.r_abs_max_radps, water_friendly.angular_acceleration_max_radps2),
            (15.0, 3.0, 1.125, math.radians(2.25), math.radians(6.75), math.radians(0.9)),
        )
        self.assertEqual(
            (config.usv_motion_limits["enemy"].u_max_mps,
             config.usv_motion_limits["enemy"].linear_acceleration_max_mps2,
             config.usv_motion_limits["enemy"].r_abs_max_radps,
             config.usv_motion_limits["enemy"].angular_acceleration_max_radps2),
            (15.0, 2.0, 0.10, 0.020),
        )
        self.assertEqual(
            (config.usv_motion_limits["friendly"].u_max_mps,
             config.usv_motion_limits["friendly"].linear_acceleration_max_mps2,
             config.usv_motion_limits["friendly"].r_abs_max_radps,
             config.usv_motion_limits["friendly"].angular_acceleration_max_radps2),
            (22.5, 3.0, 0.15, 0.030),
        )

    def test_groups_have_one_scout_and_three_strikers_on_one_platform(self):
        config = scenario.build_fixed_scenario(random_seed=0)
        groups = {}
        for unit in config.friendly_units:
            groups.setdefault(unit.initial_group_id, []).append(unit)

        self.assertEqual(set(groups), {"FUAV-G1", "FUAV-G2", "FUAV-G3", "FUSV-G1", "FUSV-G2", "FUSV-G3"})
        for group_id, units in groups.items():
            self.assertEqual(len(units), 4)
            self.assertEqual(sum(u.role == "scout" for u in units), 1)
            self.assertEqual(sum(u.role == "striker" for u in units), 3)
            self.assertEqual(len({u.platform for u in units}), 1)
            self.assertTrue(all(u.initial_group_id == group_id for u in units))

    def test_dataclasses_and_nested_mappings_are_immutable(self):
        config = scenario.build_fixed_scenario(random_seed=1)

        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.random_seed = 2
        with self.assertRaises(TypeError):
            config.initial_group_targets["FUAV-G1"] = "EUAV-T2"
        with self.assertRaises(TypeError):
            config.target_noise_seeds["EUAV-T1"] = 1
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.friendly_units[0].unit_id = "mutated"

    def test_stable_seed_derivation_is_not_python_hash(self):
        expected = int.from_bytes(
            __import__("hashlib").sha256(b"chapter4|11|EUAV-T1").digest()[:8],
            "big",
            signed=False,
        )
        self.assertEqual(scenario.derive_target_seed(11, "EUAV-T1"), expected)

    def test_validate_scenario_rejects_nonzero_initial_velocity(self):
        config = scenario.build_fixed_scenario(random_seed=1)
        changed = dataclasses.replace(
            config,
            friendly_units=(
                dataclasses.replace(config.friendly_units[0], initial_velocity_mps=(1.0, 0.0, 0.0)),
                *config.friendly_units[1:],
            ),
        )
        with self.assertRaises(ValueError):
            scenario.validate_scenario(changed)


if __name__ == "__main__":
    unittest.main()
