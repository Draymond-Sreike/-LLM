from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import tempfile
import unittest


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
for path in (EXPERIMENT_ROOT, WORKSPACE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


GROUP_ID = "FUAV-G2"
SCOUT_ID = "FUAV-G2-SC"
STRIKER_IDS = ("FUAV-G2-ST1", "FUAV-G2-ST2", "FUAV-G2-ST3")
ENEMY_ID = "EUAV-T1"
EXPECTED_IDS = {SCOUT_ID, *STRIKER_IDS, ENEMY_ID}


def _target_module():
    try:
        return importlib.import_module("run_los_lookahead_control_group")
    except ModuleNotFoundError as error:
        if error.name == "run_los_lookahead_control_group":
            raise AssertionError(
                "单组追击入口尚未实现：run_los_lookahead_control_group.py"
            ) from error
        raise


class LosLookaheadControlGroupTests(unittest.TestCase):
    def test_runtime_selects_exact_group_and_reuses_frozen_enemy(self) -> None:
        """若夹具留下其他单位或另造敌机，本测试必须失败。"""

        module = _target_module()
        pair_module = importlib.import_module("run_los_lookahead_control_pair")
        group_config = module.build_group_config(duration_s=0.2)
        pair_config = pair_module.build_enemy_half_attitude_pair_config(duration_s=0.2)

        self.assertEqual(group_config.dt_s, 0.1)
        self.assertEqual(group_config.duration_s, 0.2)
        group_enemy = next(unit for unit in group_config.enemy_targets if unit.unit_id == ENEMY_ID)
        pair_enemy = next(unit for unit in pair_config.enemy_targets if unit.unit_id == ENEMY_ID)
        self.assertEqual(group_enemy, pair_enemy)
        for medium in ("air", "underwater"):
            self.assertEqual(
                group_config.uav_motion_limits[("enemy", medium)],
                pair_config.uav_motion_limits[("enemy", medium)],
            )

        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupLosLookaheadEngine(group_config, Path(temp_dir))
            engine._initialize_runtime()

        self.assertEqual(set(engine.world_state.states), EXPECTED_IDS)
        self.assertEqual(set(engine.measurement_streams), {ENEMY_ID})
        self.assertEqual(set(engine.estimator_adapters), {ENEMY_ID})
        self.assertEqual(dict(engine.assignment_state.group_targets), {GROUP_ID: ENEMY_ID})
        self.assertEqual(
            dict(engine.assignment_state.striker_groups),
            {striker_id: GROUP_ID for striker_id in STRIKER_IDS},
        )
        self.assertEqual(engine.assignment_state.handed_off_targets, frozenset())
        self.assertEqual(dict(engine.assignment_state.primary_strikers), {})
        self.assertEqual(set(engine.controllers), {SCOUT_ID, *STRIKER_IDS})
        self.assertEqual(len({id(controller) for controller in engine.controllers.values()}), 4)

    def test_short_run_has_real_scout_q_and_no_follower_pq(self) -> None:
        """若跟随打击兵借用了侦察兵 P/Q，或 Q 没有参与控制，本测试必须失败。"""

        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            config = module.build_group_config(duration_s=0.3)
            with module.group_runtime_scopes():
                engine = module.SingleGroupLosLookaheadEngine(config, Path(temp_dir))
                completed = engine.run()

        self.assertNotEqual(completed.result.termination, "invalid")
        by_unit: dict[str, list[dict[str, object]]] = {}
        for record in engine.control_records:
            by_unit.setdefault(str(record["unit_id"]), []).append(record)
        self.assertEqual(set(by_unit), {SCOUT_ID, *STRIKER_IDS})
        self.assertTrue(
            any(record["reference"]["q_controls_guidance"] for record in by_unit[SCOUT_ID])
        )
        for striker_id in STRIKER_IDS:
            self.assertTrue(
                all(record["reference"]["role_mode"] == "follow_scout" for record in by_unit[striker_id])
            )
            self.assertTrue(
                all(record["reference"]["projection_point_m"] is None for record in by_unit[striker_id])
            )
            self.assertTrue(
                all(record["reference"]["lookahead_point_m"] is None for record in by_unit[striker_id])
            )
        self.assertEqual(engine.enemy_threat_history[0]["threat_ids"], list(STRIKER_IDS))
        self.assertNotIn(SCOUT_ID, engine.enemy_threat_history[0]["threat_ids"])

    def test_enemy_attitude_is_half_friendly_but_speed_stays_lower(self) -> None:
        """若迁移时恢复了旧敌机参数或把速度也改成相同，本测试必须失败。"""

        module = _target_module()
        config = module.build_group_config(duration_s=0.2)
        for medium in ("air", "underwater"):
            friendly = config.uav_motion_limits[("friendly", medium)]
            enemy = config.uav_motion_limits[("enemy", medium)]
            self.assertLess(enemy.u_max_mps, friendly.u_max_mps)
            self.assertLess(enemy.w_abs_max_mps, friendly.w_abs_max_mps)
            self.assertEqual(enemy.linear_acceleration_max_mps2, friendly.linear_acceleration_max_mps2)
            self.assertTrue(math.isclose(enemy.q_abs_max_radps, 0.5 * friendly.q_abs_max_radps))
            self.assertTrue(math.isclose(enemy.r_abs_max_radps, 0.5 * friendly.r_abs_max_radps))
            self.assertTrue(
                math.isclose(
                    enemy.angular_acceleration_max_radps2,
                    0.5 * friendly.angular_acceleration_max_radps2,
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
