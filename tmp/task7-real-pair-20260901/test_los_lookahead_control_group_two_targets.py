"""Task 1 双目标独立运行链路的行为契约测试。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from chapter4_simulation import events, planning, state_dynamics


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


def _target_module():
    try:
        return import_module("run_los_lookahead_control_group_two_targets")
    except ModuleNotFoundError as exc:
        if exc.name == "run_los_lookahead_control_group_two_targets":
            raise AssertionError(
                "Task 1 双目标 runner 尚未实现：运行时隔离、双测量/估计流与动态重分配均缺失"
            ) from exc
        raise


def _overlay_module():
    try:
        return import_module("group_two_target_replay_overlay")
    except ModuleNotFoundError as exc:
        if exc.name == "group_two_target_replay_overlay":
            raise AssertionError("Task 1 双目标回放覆盖层尚未实现") from exc
        raise


def _route(owner_id: str, target_id: str) -> planning.RouteState:
    return planning.RouteState(
        owner_id=owner_id,
        target_id=target_id,
        planned_target_position_m=np.array([2200.0, 2000.0, 160.0]),
        waypoints_m=np.array([[500.0, 800.0, 180.0], [2200.0, 2000.0, 160.0]]),
        waypoint_index=0,
        planned_at_s=0.0,
        trigger="task1_stale_metadata_test",
        terminal_mode=False,
        progress_window=(),
    )


@dataclass(frozen=True)
class _EventState:
    unit_id: str
    side: str
    role: str
    alive: bool
    position_m: np.ndarray


class TwoTargetRunnerRedContractTests(unittest.TestCase):
    def test_runtime_isolation_keeps_both_targets_and_reassignment_surface(self) -> None:
        module = _target_module()
        self.assertEqual(
            module.RUNTIME_IDS,
            frozenset(
                {
                    "FUAV-G2-SC",
                    "FUAV-G2-ST1",
                    "FUAV-G2-ST2",
                    "FUAV-G2-ST3",
                    "EUAV-T1",
                    "EUAV-T2",
                }
            ),
        )
        self.assertEqual(module.TARGET_IDS, ("EUAV-T1", "EUAV-T2"))
        self.assertEqual(module.INITIAL_TARGET_POSITIONS["EUAV-T1"], (2200.0, 2000.0, 160.0))
        self.assertEqual(module.INITIAL_TARGET_POSITIONS["EUAV-T2"], (2700.0, 2600.0, 220.0))
        config = module.build_group_config(duration_s=0.1)
        self.assertTrue({"EUAV-T1", "EUAV-T2"}.issubset({unit.unit_id for unit in config.enemy_targets}))
        self.assertEqual(config.collision_distance_m, 1.0)
        self.assertEqual(module.group_assignment().group_targets, {"FUAV-G2": "EUAV-T1"})
        self.assertTrue(hasattr(module, "reassign_after_target_exit"))

    def test_runtime_keeps_both_measurement_and_estimator_streams(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            self.assertEqual(set(engine.world_state.states), module.RUNTIME_IDS)
            self.assertEqual(set(engine.measurement_streams), set(module.TARGET_IDS))
            self.assertEqual(set(engine.estimator_adapters), set(module.TARGET_IDS))
            engine._measure_targets()
            engine._update_estimates()
            self.assertEqual(set(engine.measurements), set(module.TARGET_IDS))
            self.assertEqual(set(engine.estimates), set(module.TARGET_IDS))
            snapshot = engine._build_planning_snapshot()
            self.assertEqual(set(snapshot.target_estimates), set(module.TARGET_IDS))

    def test_t1_exit_reassigns_whole_group_and_clears_stale_control_state(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            engine._measure_targets()
            engine._update_estimates()
            engine.assignment_state = module.coordination.AssignmentState(
                group_targets={module.GROUP_ID: "EUAV-T1"},
                striker_groups={unit_id: module.GROUP_ID for unit_id in module.STRIKER_IDS},
                handed_off_targets=frozenset({"EUAV-T1"}),
                primary_strikers={"EUAV-T1": "FUAV-G2-ST1"},
            )
            engine.routes["FUAV-G2-SC"] = _route("FUAV-G2-SC", "EUAV-T1")
            engine._pending_tails["FUAV-G2-SC"] = object()
            engine._q_geometry_by_owner["FUAV-G2-SC"] = object()
            engine._plan_decisions["FUAV-G2-SC"] = object()
            dead_t1 = replace(engine.world_state.states["EUAV-T1"], alive=False)
            engine.world_state = state_dynamics.WorldState(
                {**engine.world_state.states, "EUAV-T1": dead_t1}
            )

            engine._exit_and_reassign()

            self.assertEqual(engine.assignment_state.group_targets, {module.GROUP_ID: "EUAV-T2"})
            self.assertEqual(
                dict(engine.assignment_state.striker_groups),
                {unit_id: module.GROUP_ID for unit_id in module.STRIKER_IDS},
            )
            self.assertNotIn("EUAV-T1", engine.assignment_state.handed_off_targets)
            self.assertNotIn("EUAV-T1", engine.assignment_state.primary_strikers)
            self.assertEqual(engine.routes, {})
            self.assertEqual(engine._pending_tails, {})
            self.assertEqual(engine._q_geometry_by_owner, {})
            self.assertEqual(engine._plan_decisions, {})
            self.assertEqual(len(engine.reassignment_events), 1)
            self.assertEqual(
                engine.reassignment_events[0],
                {
                    "time_s": 0.0,
                    "group_id": module.GROUP_ID,
                    "from_target": "EUAV-T1",
                    "to_target": "EUAV-T2",
                },
            )

    def test_parent_step_collision_cleans_then_next_batch_is_t2_only(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.2), Path(temp_dir)
            )
            engine._initialize_runtime()
            engine.assignment_state = module.coordination.AssignmentState(
                group_targets={module.GROUP_ID: "EUAV-T1"},
                striker_groups={unit_id: module.GROUP_ID for unit_id in module.STRIKER_IDS},
                handed_off_targets=frozenset({"EUAV-T1"}),
                primary_strikers={"EUAV-T1": "FUAV-G2-ST1"},
            )
            plan_calls: list[dict[str, object]] = []

            def fast_plan(*, owner_id, start_m, goal_m, platform, snapshot):
                del platform, snapshot
                target_id = next(
                    request.decision.target_id
                    for request in engine._plan_requests
                    if request.decision.owner_id == owner_id
                )
                plan_calls.append({
                    "owner_id": owner_id,
                    "target_id": target_id,
                    "goal_m": np.asarray(goal_m, dtype=float).copy(),
                })
                start = np.asarray(start_m, dtype=float)
                goal = np.asarray(goal_m, dtype=float)
                return planning.PlanResult(
                    True,
                    np.asarray([start, (start + goal) / 2.0, goal], dtype=float),
                    "integration_test_plan",
                    1,
                    0.0,
                    100.0,
                )

            engine._compute_astar_plan = fast_plan
            real_truth_propagation = engine._truth_propagation
            collision_injected = False

            def collide_t1_once():
                nonlocal collision_injected
                previous, current = real_truth_propagation()
                if not collision_injected:
                    target = current.states["EUAV-T1"]
                    striker = current.states["FUAV-G2-ST1"]
                    assert target.uav_state is not None
                    assert striker.uav_state is not None
                    striker = replace(
                        striker,
                        uav_state=replace(
                            striker.uav_state,
                            position_w_m=np.asarray(target.uav_state.position_w_m, dtype=float).copy(),
                        ),
                    )
                    current = state_dynamics.WorldState({
                        **current.states,
                        "FUAV-G2-ST1": striker,
                    })
                    engine.world_state = current
                    collision_injected = True
                return previous, engine.world_state

            engine._truth_propagation = collide_t1_once
            engine._run_one_step()

            collision_events = [
                event for event in engine.event_records
                if event.code == "collision" and event.effective
            ]
            self.assertEqual(
                [(event.friendly_id, event.enemy_id) for event in collision_events],
                [("FUAV-G2-ST1", "EUAV-T1")],
            )
            self.assertFalse(engine.world_state.states["FUAV-G2-ST1"].alive)
            self.assertFalse(engine.world_state.states["EUAV-T1"].alive)
            self.assertEqual(
                engine.assignment_state.group_targets,
                {module.GROUP_ID: "EUAV-T2"},
            )
            self.assertEqual(engine.routes, {})
            self.assertEqual(engine._pending_tails, {})
            self.assertEqual(engine._plan_decisions, {})
            self.assertEqual(engine._q_geometry_by_owner, {})
            first_step_plan_count = len(plan_calls)
            first_step_route_count = len(engine.route_records)
            first_step_control_count = len(engine.control_records)
            self.assertGreater(first_step_plan_count, 0)
            self.assertTrue(
                all(call["target_id"] == "EUAV-T1" for call in plan_calls)
            )

            engine._run_one_step()

            next_plan_calls = plan_calls[first_step_plan_count:]
            self.assertTrue(next_plan_calls)
            self.assertTrue(
                all(call["target_id"] == "EUAV-T2" for call in next_plan_calls)
            )
            self.assertTrue(
                all(
                    route.target_id == "EUAV-T2"
                    for route in engine.route_records[first_step_route_count:]
                )
            )
            next_controls = engine.control_records[first_step_control_count:]
            self.assertTrue(next_controls)
            self.assertTrue(
                all(record["target_id"] == "EUAV-T2" for record in next_controls)
            )
            next_q_controls = [
                record for record in next_controls
                if bool(record["reference"].get("q_controls_guidance"))
            ]
            self.assertTrue(next_q_controls)
            self.assertTrue(
                all(record["target_id"] == "EUAV-T2" for record in next_q_controls)
            )
            self.assertTrue(engine._plan_decisions)
            self.assertTrue(
                all(
                    decision.target_id == "EUAV-T2"
                    for decision in engine._plan_decisions.values()
                )
            )
            self.assertTrue(
                all(
                    record["target_id"] == "EUAV-T2"
                    and record["source"] == "corrected_estimate"
                    and not record["target_truth_read_by_planner"]
                    for record in engine.planning_input_records[first_step_plan_count:]
                )
            )

    def test_t2_planning_records_corrected_estimate_not_target_truth(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            engine._measure_targets()
            engine._update_estimates()
            estimate = engine.estimates["EUAV-T2"]
            truth_before = state_dynamics.world_position(engine.world_state.states["EUAV-T2"])
            self.assertFalse(np.allclose(estimate.position_m, truth_before, atol=0.0, rtol=0.0))
            altered_truth = replace(
                engine.world_state.states["EUAV-T2"],
                uav_state=replace(
                    engine.world_state.states["EUAV-T2"].uav_state,
                    position_w_m=np.array([2990.0, 2990.0, 290.0]),
                ),
            )
            engine.world_state = state_dynamics.WorldState(
                {**engine.world_state.states, "EUAV-T2": altered_truth}
            )
            engine.assignment_state = module.coordination.AssignmentState(
                group_targets={module.GROUP_ID: "EUAV-T2"},
                striker_groups={unit_id: module.GROUP_ID for unit_id in module.STRIKER_IDS},
                handed_off_targets=frozenset(),
                primary_strikers={},
            )
            engine._assignment_changed_pending = True
            snapshot = engine._build_planning_snapshot()
            captured_goals: list[np.ndarray] = []

            def fake_plan(*, start_m, goal_m, **kwargs):
                del kwargs
                captured_goals.append(np.asarray(goal_m, dtype=float).copy())
                return planning.PlanResult(
                    True,
                    np.asarray([start_m, goal_m], dtype=float),
                    "test_plan",
                    1,
                    0.0,
                    100.0,
                )

            engine._compute_astar_plan = fake_plan
            engine._planning_snapshot = snapshot
            requests = engine._collect_plan_decisions(snapshot)
            engine._plan_batch(requests)
            engine._apply_plan_batch()

            t2_routes = [
                route for route in engine.route_records if route.target_id == "EUAV-T2"
            ]
            self.assertTrue(t2_routes)
            self.assertTrue(captured_goals)
            self.assertTrue(
                all(
                    np.allclose(route.planned_target_position_m, estimate.position_m)
                    for route in t2_routes
                )
            )
            self.assertTrue(
                all(not np.allclose(goal, altered_truth.uav_state.position_w_m) for goal in captured_goals)
            )

    def test_one_primary_per_target_and_mutual_destruction_ignores_scout_contact(self) -> None:
        module = _target_module()
        previous = {
            "FUAV-G2-SC": _EventState(
                "FUAV-G2-SC", "friendly", "scout", True, np.array([0.0, 0.0, 0.0])
            ),
            "FUAV-G2-ST1": _EventState(
                "FUAV-G2-ST1", "friendly", "striker", True, np.array([0.0, 0.0, 0.0])
            ),
            "EUAV-T1": _EventState(
                "EUAV-T1", "enemy", "target", True, np.array([2.0, 0.0, 0.0])
            ),
        }
        current = {
            key: replace(value, position_m=np.array([2.0, 0.0, 0.0]))
            for key, value in previous.items()
        }
        current["EUAV-T1"] = replace(
            previous["EUAV-T1"], position_m=np.array([0.0, 0.0, 0.0])
        )
        candidates = events.collect_enemy_collisions(previous, current, 0.0, 0.1, 1.0)
        self.assertEqual([(item.friendly_id, item.enemy_id) for item in candidates], [("FUAV-G2-ST1", "EUAV-T1")])
        updated, applied = events.apply_collision_events(current, candidates)
        self.assertEqual(len(applied), 1)
        self.assertFalse(updated.states["FUAV-G2-ST1"].alive)
        self.assertFalse(updated.states["EUAV-T1"].alive)
        self.assertTrue(updated.states["FUAV-G2-SC"].alive)
        self.assertEqual(module.COLLISION_DISTANCE_M, 1.0)
        self.assertEqual(module.PRIMARY_LIMIT_PER_TARGET, 1)

    def test_short_run_has_current_target_reassignment_audit_replay_and_valid_hashes(self) -> None:
        module = _target_module()
        overlay = _overlay_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            summary = module.run_experiment(duration_s=0.1, output_parent=Path(temp_dir))
            output_dir = Path(summary["output_dir"])
            report_path = output_dir / "single_group_vs_two_targets_report.json"
            manifest_path = output_dir / "single_group_vs_two_targets_manifest.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(report["runtime_unit_ids"]), set(module.RUNTIME_IDS))
            self.assertEqual(report["initial_assignment"]["target_id"], "EUAV-T1")
            self.assertEqual(report["initial_assignment"]["unassigned_target_id"], "EUAV-T2")
            self.assertIn("target_assignment_history", report["metrics"])
            self.assertIn("reassignment_events", report["metrics"])
            self.assertIn("primary_history_by_target", report["metrics"])
            self.assertLessEqual(report["metrics"]["max_simultaneous_primary_count"], 1)
            self.assertEqual(report["metrics"]["collision_contract"]["distance_m"], 1.0)
            self.assertEqual(report["metrics"]["measurement_stream_ids"], list(module.TARGET_IDS))
            self.assertEqual(report["metrics"]["estimator_stream_ids"], list(module.TARGET_IDS))

            replay_path = Path(summary["replay_html"])
            html = replay_path.read_text(encoding="utf-8")
            dom = overlay.validate_dom_ids(html)
            self.assertTrue(dom["valid"], dom)
            self.assertIn('id="two-target-current-target"', html)
            self.assertIn('id="two-target-reassignment-time"', html)
            self.assertIn('id="task7-motion-series"', html)
            self.assertIn('id="toggle-projection-point"', html)
            self.assertIn('id="toggle-lookahead-point"', html)
            for filename, expected in manifest["sha256"].items():
                actual = hashlib.sha256((output_dir / filename).read_bytes()).hexdigest()
                self.assertEqual(actual, expected, filename)

    def test_replay_rejects_mutated_payload_duplicate_ids_and_invalid_hashes(self) -> None:
        overlay = _overlay_module()
        with self.assertRaises(ValueError):
            overlay.validate_dom_ids('<div id="duplicate"></div><span id="duplicate"></span>')
        with self.assertRaises(ValueError):
            overlay.validate_dom_ids('<div id="bad id"></div>')
        with self.assertRaises(ValueError):
            overlay.validate_manifest({"files": ["x"], "sha256": {"x": "bad"}}, Path("."))


if __name__ == "__main__":
    unittest.main(verbosity=2)
