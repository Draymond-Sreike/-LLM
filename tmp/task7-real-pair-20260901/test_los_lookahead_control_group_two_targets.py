"""Task 1 双目标独立运行链路的行为契约测试。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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


def _truth_with_position(truth: state_dynamics.TruthState, position: np.ndarray) -> state_dynamics.TruthState:
    if truth.uav_state is not None:
        return replace(
            truth,
            uav_state=replace(
                truth.uav_state,
                position_w_m=np.asarray(position, dtype=float).copy(),
            ),
        )
    if truth.usv_state is not None:
        return replace(
            truth,
            usv_state=replace(
                truth.usv_state,
                position_m=np.asarray(position, dtype=float).copy(),
            ),
        )
    raise AssertionError(f"{truth.unit_id} has no supported vehicle state")


def _assign_group_to_target(engine: object, module: object, target_id: str) -> None:
    engine.assignment_state = module.coordination.AssignmentState(
        group_targets={module.GROUP_ID: target_id},
        striker_groups={
            striker_id: module.GROUP_ID for striker_id in module.STRIKER_IDS
        },
        handed_off_targets=frozenset(),
        primary_strikers={},
    )


def _json_script(html: str, script_id: str) -> object:
    match = re.search(
        rf'<script id="{re.escape(script_id)}"[^>]*>(.*?)</script>',
        html,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError(f"missing JSON script: {script_id}")
    return json.loads(match.group(1))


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
        self.assertEqual(config.collision_distance_m, 5.0)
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

    def test_runtime_initialization_uses_parent_world_and_stream_reset(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            self.assertEqual(set(engine.world_state.states), module.RUNTIME_IDS)
            self.assertEqual(set(engine.measurement_streams), set(module.TARGET_IDS))
            self.assertEqual(set(engine.estimator_adapters), set(module.TARGET_IDS))
            self.assertEqual(engine.simulation_time_s, 0.0)
            self.assertEqual(engine.routes, {})
            self.assertEqual(engine._pending_tails, {})
            self.assertEqual(engine._current_route_modes, {})
            self.assertEqual(engine._last_plan_attempt_s, {})
            self.assertEqual(engine._route_progress_refreshed, set())
            self.assertEqual(engine._route_arrivals, {})
            self.assertTrue(engine._assignment_changed_pending)

    def test_runtime_initialization_keeps_dynamic_parent_private_contract(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            parent_contract: dict[str, object] = {}
            parent_template = module.SimulationEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir) / "parent"
            )
            parent_field_names = set(parent_template.__dict__)
            original_initialize = module.SimulationEngine._initialize_runtime

            def instrumented_parent_initialize(parent_engine: object) -> None:
                original_initialize(parent_engine)
                instance_dict = getattr(parent_engine, "__dict__")
                for name in tuple(instance_dict):
                    if name not in parent_field_names or not name.startswith("_"):
                        continue
                    marker = object()
                    setattr(parent_engine, name, marker)
                    parent_contract[name] = marker
                dynamic_name = f"_parent_runtime_contract_probe_{len(parent_contract)}"
                marker = object()
                setattr(parent_engine, dynamic_name, marker)
                parent_contract[dynamic_name] = marker

            with patch.object(
                module.SimulationEngine,
                "_initialize_runtime",
                instrumented_parent_initialize,
            ):
                engine = module.SingleGroupTwoTargetEngine(
                    module.build_group_config(duration_s=0.1), Path(temp_dir)
                )
                engine._initialize_runtime()

            self.assertTrue(parent_contract)
            for name, marker in parent_contract.items():
                self.assertIs(getattr(engine, name), marker, name)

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
            engine._plan_requests = ("stale-request",)
            engine._plan_results = {"stale-request": object()}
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
            self.assertEqual(engine._plan_requests, ())
            self.assertEqual(engine._plan_results, {})
            self.assertEqual(len(engine.reassignment_events), 1)
            self.assertTrue(
                {
                    "_plan_requests",
                    "_plan_results",
                }.issubset(set(engine.metadata_clear_events[0]["cleared"]))
            )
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
                    and record["planning_input_source"] == "planning_snapshot.corrected_estimate"
                    and record["planning_snapshot_used"]
                    and record["estimate_identity_matches_snapshot"]
                    for record in engine.planning_input_records[first_step_plan_count:]
                )
            )

    def test_only_assigned_target_uses_predictive_and_corner_escape(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            bounds = np.asarray(engine.config.map_bounds_m, dtype=float)
            t1_position = np.array([bounds[0, 0] + 1.0, bounds[1, 0] + 1.0, 100.0])
            t2_position = np.array([bounds[0, 1] - 1.0, bounds[1, 1] - 1.0, 100.0])
            states = dict(engine.world_state.states)
            states[module.TARGET_IDS[0]] = _truth_with_position(
                states[module.TARGET_IDS[0]], t1_position
            )
            states[module.TARGET_IDS[1]] = _truth_with_position(
                states[module.TARGET_IDS[1]], t2_position
            )
            states["FUAV-G2-ST1"] = _truth_with_position(
                states["FUAV-G2-ST1"], t1_position + np.array([2.0, 0.0, 0.0])
            )
            states["FUAV-G2-ST2"] = _truth_with_position(
                states["FUAV-G2-ST2"], t2_position + np.array([-2.0, 0.0, 0.0])
            )
            states["FUAV-G2-ST3"] = _truth_with_position(
                states["FUAV-G2-ST3"], np.array([1500.0, 1500.0, 100.0])
            )
            states[module.SCOUT_ID] = _truth_with_position(
                states[module.SCOUT_ID], np.array([1500.0, 1500.0, 100.0])
            )
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            engine._guidance_dynamics()

            self.assertEqual(
                getattr(engine, "enemy_escape_call_counts", None),
                {target_id: 1 for target_id in module.TARGET_IDS},
            )
            escape_by_target = {
                record["target_id"]: record
                for record in getattr(engine, "enemy_escape_call_records", ())
            }
            assigned_record = escape_by_target["EUAV-T1"]
            self.assertGreater(assigned_record["predictive_flag_reads"], 0)
            self.assertEqual(
                assigned_record["predictive_config_type"],
                "_PredictiveEnemyEscapeConfig",
            )
            self.assertTrue(assigned_record["predictive_flag_values"])
            self.assertTrue(
                all(bool(value) for value in assigned_record["predictive_flag_values"])
            )
            unassigned_record = escape_by_target["EUAV-T2"]
            self.assertEqual(
                unassigned_record["escape_mode"],
                "unassigned_inner_patrol",
            )
            self.assertEqual(unassigned_record["selected_threat_ids"], [])
            self.assertEqual(unassigned_record["predictive_flag_reads"], 0)
            self.assertEqual(
                getattr(engine, "enemy_corner_escape_call_counts", None),
                {"EUAV-T1": 1, "EUAV-T2": 0},
            )
            self.assertIsNot(
                getattr(engine, "enemy_corner_escape_controllers", {}).get(module.TARGET_IDS[0]),
                getattr(engine, "enemy_corner_escape_controllers", {}).get(module.TARGET_IDS[1]),
            )
            corner_by_target = {
                record["target_id"]: record
                for record in getattr(engine, "enemy_corner_escape_call_records", ())
            }
            self.assertEqual(corner_by_target.get("EUAV-T1", {}).get("corner_sides"), (-1, -1))
            self.assertNotIn("EUAV-T2", corner_by_target)
            self.assertTrue(corner_by_target and all(record["active"] for record in corner_by_target.values()))

    def test_predictive_escape_inner_command_is_recorded_only_for_assigned_target(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            states = dict(engine.world_state.states)
            positions = {
                "EUAV-T1": np.array([1000.0, 1000.0, 100.0]),
                "EUAV-T2": np.array([2000.0, 2000.0, 100.0]),
                "FUAV-G2-ST1": np.array([1020.0, 1000.0, 100.0]),
                "FUAV-G2-ST2": np.array([2020.0, 2000.0, 100.0]),
                "FUAV-G2-ST3": np.array([1500.0, 1500.0, 100.0]),
                "FUAV-G2-SC": np.array([1500.0, 1500.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            engine._guidance_dynamics()

            records = getattr(engine, "predictive_enemy_escape_call_records", ())
            self.assertEqual(
                {record["target_id"] for record in records},
                {"EUAV-T1"},
            )
            self.assertTrue(all(record["called"] for record in records))
            self.assertTrue(
                all(
                    record["returned_non_none"] and record["selected"]
                    for record in records
                )
            )

    def test_unassigned_target_beyond_1000m_uses_inner_patrol(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            states = dict(engine.world_state.states)
            positions = {
                "EUAV-T1": np.array([1800.0, 1500.0, 100.0]),
                "EUAV-T2": np.array([2500.0, 500.0, 100.0]),
                "FUAV-G2-ST1": np.array([300.0, 300.0, 100.0]),
                "FUAV-G2-ST2": np.array([350.0, 300.0, 100.0]),
                "FUAV-G2-ST3": np.array([400.0, 300.0, 100.0]),
                "FUAV-G2-SC": np.array([350.0, 350.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            commands = engine._guidance_dynamics()

            t2_record = next(
                record
                for record in engine.enemy_escape_call_records
                if record["target_id"] == "EUAV-T2"
            )
            self.assertEqual(t2_record.get("escape_mode"), "unassigned_inner_patrol")
            self.assertEqual(t2_record.get("local_threat_ids"), [])
            self.assertEqual(t2_record.get("selected_threat_ids"), [])
            self.assertEqual(engine.predictive_enemy_escape_call_counts["EUAV-T2"], 0)
            patrol_direction = np.asarray(
                commands["EUAV-T2"].desired_world_direction, dtype=float
            )
            toward_map_center = np.array([1500.0, 1500.0, 100.0]) - positions["EUAV-T2"]
            self.assertGreater(float(np.dot(patrol_direction, toward_map_center)), 0.0)

    def test_unassigned_target_inside_1000m_keeps_patrol_and_bypasses_escape_layers(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            states = dict(engine.world_state.states)
            positions = {
                "EUAV-T1": np.array([2200.0, 500.0, 100.0]),
                "EUAV-T2": np.array([2000.0, 2000.0, 100.0]),
                "FUAV-G2-ST1": np.array([1001.0, 2000.0, 100.0]),
                "FUAV-G2-ST2": np.array([300.0, 300.0, 100.0]),
                "FUAV-G2-ST3": np.array([400.0, 300.0, 100.0]),
                "FUAV-G2-SC": np.array([350.0, 350.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            target = states["EUAV-T2"]
            threat = states["FUAV-G2-ST1"]
            fallback = state_dynamics.GuidanceCommand((0.0, 1.0, 0.0), 0.8)
            engine.escape_maneuver_hold_controllers["EUAV-T2"].update(
                target,
                threat,
                fallback,
                engine.config,
                time_s=0.0,
                active=True,
            )
            engine.escape_heading_lock_controllers["EUAV-T2"].update(
                target,
                threat,
                fallback,
                engine.config,
                active=True,
            )
            engine.single_boundary_recovery_controllers["EUAV-T2"].update(
                _truth_with_position(target, np.array([2000.0, 2950.0, 100.0])),
                fallback,
                engine.config,
            )

            raw_patrol = module._unassigned_inner_patrol_intent(
                target,
                engine.config,
            )
            expected_safe = planning.apply_environment_safety(
                target,
                raw_patrol,
                engine.config,
            )
            with patch.object(
                planning,
                "apply_environment_safety",
                wraps=planning.apply_environment_safety,
            ) as safety:
                commands = engine._guidance_dynamics()

            t2_record = next(
                record
                for record in engine.enemy_escape_call_records
                if record["target_id"] == "EUAV-T2"
            )
            self.assertEqual(t2_record.get("escape_mode"), "unassigned_inner_patrol")
            self.assertEqual(t2_record.get("local_threat_ids"), ["FUAV-G2-ST1"])
            self.assertEqual(t2_record.get("selected_threat_ids"), [])
            self.assertEqual(engine.predictive_enemy_escape_call_counts["EUAV-T2"], 0)
            self.assertEqual(engine.enemy_corner_escape_call_counts["EUAV-T2"], 0)
            self.assertFalse(t2_record.get("single_boundary_recovery_active"))
            self.assertIsNone(t2_record.get("single_boundary_recovery_event"))
            self.assertFalse(t2_record.get("escape_maneuver_hold_active"))
            self.assertFalse(t2_record.get("escape_heading_lock_active"))
            t2_safety_calls = [
                call
                for call in safety.call_args_list
                if call.args and call.args[0].unit_id == "EUAV-T2"
            ]
            self.assertEqual(len(t2_safety_calls), 1)
            np.testing.assert_allclose(
                commands["EUAV-T2"].desired_world_direction,
                expected_safe.desired_world_direction,
                rtol=0.0,
                atol=1e-12,
            )
            self.assertAlmostEqual(
                commands["EUAV-T2"].desired_speed_fraction,
                expected_safe.desired_speed_fraction,
                places=12,
            )

    def test_unassigned_target_distance_never_switches_patrol_into_escape(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            config = module.build_group_config(duration_s=0.1)
            engine = module.SingleGroupTwoTargetEngine(
                config, Path(temp_dir)
            )
            engine._initialize_runtime()
            states = dict(engine.world_state.states)
            target = _truth_with_position(
                states["EUAV-T2"], np.array([1500.0, 300.0, 100.0])
            )
            assert target.uav_state is not None
            states["EUAV-T2"] = replace(
                target,
                uav_state=replace(
                    target.uav_state,
                    quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
                    velocity_b_mps=np.array([12.0, 0.0, 0.0]),
                ),
            )
            positions = {
                "EUAV-T1": np.array([2400.0, 500.0, 100.0]),
                "FUAV-G2-ST2": np.array([200.0, 200.0, 100.0]),
                "FUAV-G2-ST3": np.array([300.0, 200.0, 100.0]),
                "FUAV-G2-SC": np.array([250.0, 250.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            def t2_direction_at(threat_distance_m: float) -> np.ndarray:
                current_states = dict(engine.world_state.states)
                current_states["FUAV-G2-ST1"] = _truth_with_position(
                    current_states["FUAV-G2-ST1"],
                    np.array([1500.0, 300.0 + threat_distance_m, 100.0]),
                )
                engine.world_state = state_dynamics.WorldState(current_states)
                command = engine._guidance_dynamics()["EUAV-T2"]
                return np.asarray(command.desired_world_direction, dtype=float)

            directions = [
                t2_direction_at(distance_m)
                for distance_m in (1200.0, 1100.0, 1050.0, 1000.0, 999.9, 100.0)
            ]
            for direction in directions[1:]:
                np.testing.assert_allclose(
                    direction,
                    directions[0],
                    rtol=0.0,
                    atol=1e-12,
                )
            t2_records = [
                record
                for record in engine.enemy_escape_call_records
                if record["target_id"] == "EUAV-T2"
            ]
            self.assertEqual(len(t2_records), len(directions))
            self.assertTrue(
                all(
                    record["escape_mode"] == "unassigned_inner_patrol"
                    and record["selected_threat_ids"] == []
                    for record in t2_records
                )
            )
            self.assertEqual(engine.predictive_enemy_escape_call_counts["EUAV-T2"], 0)

    def test_escape_maneuver_hold_rejects_small_alternation_until_advantage_is_clear(self) -> None:
        """候选轻微交替时保持原机动，明显增加远离威胁分量后才切换。"""

        module = _target_module()
        controller_type = getattr(module, "EscapeManeuverHoldController", None)
        self.assertIsNotNone(
            controller_type,
            "双目标逃逸尚无逐目标短时机动保持控制器",
        )
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            target = _truth_with_position(
                engine.world_state.states["EUAV-T2"],
                np.array([1500.0, 1500.0, 100.0]),
            )
            threat = _truth_with_position(
                engine.world_state.states["FUAV-G2-ST1"],
                np.array([1400.0, 1500.0, 100.0]),
            )
            controller = controller_type()
            climb = state_dynamics.GuidanceCommand((0.8, 0.0, 0.6), 1.0)
            descend = state_dynamics.GuidanceCommand((0.8, 0.0, -0.6), 1.0)
            clearly_better = state_dynamics.GuidanceCommand((1.0, 0.0, 0.0), 1.0)

            selected = controller.update(
                target,
                threat,
                climb,
                engine.config,
                time_s=10.0,
                active=True,
            )
            within_hold = controller.update(
                target,
                threat,
                descend,
                engine.config,
                time_s=10.1,
                active=True,
            )
            after_hold_without_advantage = controller.update(
                target,
                threat,
                descend,
                engine.config,
                time_s=11.1,
                active=True,
            )
            switched = controller.update(
                target,
                threat,
                clearly_better,
                engine.config,
                time_s=11.2,
                active=True,
            )

            self.assertEqual(selected.event, "selected")
            np.testing.assert_allclose(
                selected.command.desired_world_direction,
                climb.desired_world_direction,
                rtol=0.0,
                atol=1e-12,
            )
            self.assertTrue(within_hold.held)
            self.assertTrue(after_hold_without_advantage.held)
            np.testing.assert_allclose(
                within_hold.command.desired_world_direction,
                climb.desired_world_direction,
                rtol=0.0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                after_hold_without_advantage.command.desired_world_direction,
                climb.desired_world_direction,
                rtol=0.0,
                atol=1e-12,
            )
            self.assertFalse(switched.held)
            self.assertEqual(switched.event, "advantage_switch")
            np.testing.assert_allclose(
                switched.command.desired_world_direction,
                clearly_better.desired_world_direction,
                rtol=0.0,
                atol=1e-12,
            )

    def test_escape_maneuver_hold_yields_immediately_when_held_direction_is_unsafe(self) -> None:
        """环境内向约束与原机动冲突时，不等待一秒便切换。"""

        module = _target_module()
        controller_type = getattr(module, "EscapeManeuverHoldController", None)
        self.assertIsNotNone(controller_type)
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            target = _truth_with_position(
                engine.world_state.states["EUAV-T2"],
                np.array([1500.0, 1500.0, 295.0]),
            )
            threat = _truth_with_position(
                engine.world_state.states["FUAV-G2-ST1"],
                np.array([1400.0, 1500.0, 295.0]),
            )
            controller = controller_type()
            climb = state_dynamics.GuidanceCommand((0.8, 0.0, 0.6), 1.0)
            descend = state_dynamics.GuidanceCommand((0.8, 0.0, -0.6), 1.0)
            controller.update(
                target,
                threat,
                climb,
                engine.config,
                time_s=20.0,
                active=True,
            )

            update = controller.update(
                target,
                threat,
                descend,
                engine.config,
                time_s=20.1,
                active=True,
                required_directions=(np.array([0.0, 0.0, -1.0]),),
            )

            self.assertFalse(update.held)
            self.assertEqual(update.event, "unsafe_switch")
            self.assertLess(update.command.desired_world_direction[2], 0.0)

    def test_engine_applies_per_target_maneuver_hold_before_heading_lock(self) -> None:
        """双目标正式链路必须实际使用保持器，而不只是提供一个孤立类。"""

        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            engine.assignment_state = module.coordination.AssignmentState(
                group_targets={module.GROUP_ID: "EUAV-T2"},
                striker_groups={
                    unit_id: module.GROUP_ID for unit_id in module.STRIKER_IDS
                },
                handed_off_targets=frozenset(),
                primary_strikers={},
            )
            states = dict(engine.world_state.states)
            target = _truth_with_position(
                states["EUAV-T2"], np.array([500.0, 1500.0, 100.0])
            )
            assert target.uav_state is not None
            states["EUAV-T2"] = replace(
                target,
                uav_state=replace(
                    target.uav_state,
                    quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
                    velocity_b_mps=np.array([12.0, 0.0, 0.0]),
                ),
            )
            positions = {
                "EUAV-T1": np.array([2700.0, 300.0, 100.0]),
                "FUAV-G2-ST1": np.array([400.0, 1500.0, 100.0]),
                "FUAV-G2-ST2": np.array([300.0, 300.0, 100.0]),
                "FUAV-G2-ST3": np.array([400.0, 300.0, 100.0]),
                "FUAV-G2-SC": np.array([350.0, 350.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            commands = iter(
                (
                    state_dynamics.GuidanceCommand((0.8, 0.0, 0.6), 1.0),
                    state_dynamics.GuidanceCommand((0.8, 0.0, -0.6), 1.0),
                )
            )

            def alternating_escape(*args, **kwargs):
                del args, kwargs
                return next(commands)

            with patch.object(planning, "enemy_escape_intent", alternating_escape):
                engine.simulation_time_s = 10.0
                engine._guidance_dynamics()
                engine.simulation_time_s = 10.1
                engine._guidance_dynamics()

            t2_records = [
                record
                for record in engine.enemy_escape_call_records
                if record["target_id"] == "EUAV-T2"
            ]
            self.assertEqual(len(t2_records), 2)
            first, second = t2_records
            self.assertEqual(first.get("escape_maneuver_hold_event"), "selected")
            self.assertFalse(first.get("escape_maneuver_hold_held"))
            self.assertTrue(second.get("escape_maneuver_hold_held"))
            np.testing.assert_allclose(
                second.get("escape_maneuver_hold_direction_w"),
                np.array([0.8, 0.0, 0.6]),
                rtol=0.0,
                atol=1e-12,
            )
            metrics = module._group_metrics(engine)
            self.assertIn("escape_maneuver_hold_held_steps_by_target", metrics)
            self.assertEqual(
                metrics["escape_maneuver_hold_held_steps_by_target"]["EUAV-T2"],
                1,
            )
            self.assertEqual(metrics["escape_maneuver_minimum_hold_s"], 1.0)
            self.assertEqual(
                metrics["escape_maneuver_switch_advantage_threshold"],
                0.10,
            )
            self.assertEqual(
                [event["event"] for event in metrics["escape_maneuver_hold_events"]],
                ["selected"],
            )

    def test_close_escape_stays_out_of_locked_entry_heading_rear_hemisphere(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            _assign_group_to_target(engine, module, "EUAV-T2")
            states = dict(engine.world_state.states)
            target_position = np.array([1500.0, 300.0, 100.0])
            target = _truth_with_position(states["EUAV-T2"], target_position)
            assert target.uav_state is not None
            target = replace(
                target,
                uav_state=replace(
                    target.uav_state,
                    quaternion_wb=np.array([0.0, 0.0, 0.0, 1.0]),
                    velocity_b_mps=np.array([12.0, 0.0, 0.0]),
                ),
            )
            entry_forward = np.array([-1.0, 0.0, 0.0])
            common_positions = {
                "EUAV-T1": np.array([2400.0, 500.0, 100.0]),
                "FUAV-G2-ST2": np.array([200.0, 200.0, 100.0]),
                "FUAV-G2-ST3": np.array([300.0, 200.0, 100.0]),
                "FUAV-G2-SC": np.array([250.0, 250.0, 100.0]),
            }
            states["EUAV-T2"] = target
            for unit_id, position in common_positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)

            states["FUAV-G2-ST1"] = _truth_with_position(
                states["FUAV-G2-ST1"], np.array([401.0, 300.0, 100.0])
            )
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()
            engine._guidance_dynamics()

            states = dict(engine.world_state.states)
            states["FUAV-G2-ST1"] = _truth_with_position(
                states["FUAV-G2-ST1"], np.array([500.0, 300.0, 100.0])
            )
            engine.world_state = state_dynamics.WorldState(states)
            command = engine._guidance_dynamics()["EUAV-T2"]

            direction = np.asarray(command.desired_world_direction, dtype=float)
            direction /= np.linalg.norm(direction)
            away_from_threat = np.array([1.0, 0.0, 0.0])
            self.assertGreaterEqual(float(np.dot(direction, entry_forward)), -1e-9)
            self.assertGreaterEqual(float(np.dot(direction, away_from_threat)), -1e-9)

    def test_single_boundary_safety_is_final_after_heading_lock_shapes_escape_intent(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            _assign_group_to_target(engine, module, "EUAV-T2")
            states = dict(engine.world_state.states)
            target_position = np.array([2161.91, 2800.56, 100.0])
            threat_position = np.array([2500.0, 2900.0, 100.0])
            entry_heading = np.array(
                [-0.9252389125669092, 0.3793849689589762, 0.0]
            )
            entry_yaw = float(np.arctan2(entry_heading[1], entry_heading[0]))
            target = _truth_with_position(states["EUAV-T2"], target_position)
            assert target.uav_state is not None
            states["EUAV-T2"] = replace(
                target,
                uav_state=replace(
                    target.uav_state,
                    quaternion_wb=np.array(
                        [
                            np.cos(0.5 * entry_yaw),
                            0.0,
                            0.0,
                            np.sin(0.5 * entry_yaw),
                        ]
                    ),
                    velocity_b_mps=np.array([12.0, 0.0, 0.0]),
                ),
            )
            positions = {
                "EUAV-T1": np.array([2400.0, 500.0, 100.0]),
                "FUAV-G2-ST1": np.array([300.0, 300.0, 100.0]),
                "FUAV-G2-ST2": threat_position,
                "FUAV-G2-ST3": np.array([400.0, 300.0, 100.0]),
                "FUAV-G2-SC": np.array([350.0, 350.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            command = engine._guidance_dynamics()["EUAV-T2"]
            final_direction = np.asarray(command.desired_world_direction, dtype=float)
            away_direction = target_position - threat_position
            away_direction /= np.linalg.norm(away_direction)
            escape_record = engine.enemy_escape_call_records[-1]
            intent_direction = np.asarray(
                escape_record["command_direction_w"], dtype=float
            )
            intent_direction /= np.linalg.norm(intent_direction)
            expected_safe = planning.apply_environment_safety(
                states["EUAV-T2"],
                state_dynamics.GuidanceCommand(
                    tuple(escape_record["command_direction_w"]),
                    float(escape_record["command_speed_fraction"]),
                ),
                engine.config,
            )

            self.assertLess(
                intent_direction[1],
                0.0,
                msg=(
                    f"intent_direction={intent_direction!r}, "
                    f"escape_record={escape_record!r}"
                ),
            )
            self.assertGreaterEqual(
                float(np.dot(intent_direction, entry_heading)), -1e-9
            )
            self.assertGreaterEqual(
                float(np.dot(intent_direction, away_direction)), -1e-9
            )
            np.testing.assert_allclose(
                final_direction,
                expected_safe.desired_world_direction,
                rtol=0.0,
                atol=1e-12,
            )
            self.assertIn(
                "map_boundary:y_high",
                escape_record.get("escape_heading_lock_safety_sources", []),
            )

    def test_heading_lock_yields_to_upper_map_boundary_when_constraints_conflict(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            _assign_group_to_target(engine, module, "EUAV-T2")

            entry_heading = np.array(
                [-0.9252389125669092, 0.3793849689589762, 0.0]
            )
            entry_yaw = float(np.arctan2(entry_heading[1], entry_heading[0]))
            entry_target = _truth_with_position(
                engine.world_state.states["EUAV-T2"],
                np.array([2121.0347386599356, 2642.5100477440756, 220.0]),
            )
            entry_threat = _truth_with_position(
                engine.world_state.states["FUAV-G2-ST2"],
                np.array([1459.3174222098155, 1765.6123916795145, 184.56900385276856]),
            )
            assert entry_target.uav_state is not None
            entry_target = replace(
                entry_target,
                uav_state=replace(
                    entry_target.uav_state,
                    quaternion_wb=np.array(
                        [
                            np.cos(0.5 * entry_yaw),
                            0.0,
                            0.0,
                            np.sin(0.5 * entry_yaw),
                        ]
                    ),
                    velocity_b_mps=np.array([11.960646359208147, 0.0, 0.0]),
                ),
            )
            engine.escape_heading_lock_controllers["EUAV-T2"].update(
                entry_target,
                entry_threat,
                state_dynamics.GuidanceCommand(tuple(entry_heading), 1.0),
                engine.config,
                active=True,
            )

            states = dict(engine.world_state.states)
            target_position = np.array(
                [2132.202039798622, 2815.1026647973035, 299.7324592330084]
            )
            target_velocity = np.array(
                [-3.4949617276410274, 0.00013605472074963232, 5.928561920927458]
            )
            target_yaw = float(np.arctan2(target_velocity[1], target_velocity[0]))
            target = _truth_with_position(states["EUAV-T2"], target_position)
            assert target.uav_state is not None
            states["EUAV-T2"] = replace(
                target,
                uav_state=replace(
                    target.uav_state,
                    quaternion_wb=np.array(
                        [
                            np.cos(0.5 * target_yaw),
                            0.0,
                            0.0,
                            np.sin(0.5 * target_yaw),
                        ]
                    ),
                    velocity_b_mps=np.array(
                        [
                            float(np.linalg.norm(target_velocity[:2])),
                            0.0,
                            target_velocity[2],
                        ]
                    ),
                ),
            )
            positions = {
                "EUAV-T1": np.array([2400.0, 500.0, 100.0]),
                "FUAV-G2-ST1": np.array(
                    [2015.767552121697, 2072.2372251691695, 186.2218709226232]
                ),
                "FUAV-G2-ST2": np.array(
                    [1975.767552121697, 2132.23722516917, 186.2218709226232]
                ),
                "FUAV-G2-ST3": np.array(
                    [2040.649997510899, 2021.4178774758013, 186.22111316386741]
                ),
                "FUAV-G2-SC": np.array([2000.0, 2050.0, 186.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            final_command = engine._guidance_dynamics()["EUAV-T2"]
            final_direction = np.asarray(
                final_command.desired_world_direction, dtype=float
            )
            escape_record = engine.enemy_escape_call_records[-1]
            pre_safety = state_dynamics.GuidanceCommand(
                tuple(escape_record["command_direction_w"]),
                float(escape_record["command_speed_fraction"]),
            )
            safe_command = planning.apply_environment_safety(
                states["EUAV-T2"], pre_safety, engine.config
            )
            safe_direction = np.asarray(
                safe_command.desired_world_direction, dtype=float
            )

            self.assertLess(safe_direction[2], 0.0)
            self.assertTrue(
                escape_record.get("escape_heading_lock_safety_override")
            )
            metrics = module._group_metrics(engine)
            self.assertEqual(
                metrics["escape_heading_lock_safety_override_count_by_target"],
                {"EUAV-T1": 0, "EUAV-T2": 1},
            )
            self.assertEqual(
                metrics["escape_heading_lock_safety_override_events"][0]["target_id"],
                "EUAV-T2",
            )
            self.assertLessEqual(
                final_direction[2],
                1e-9,
                msg=(
                    f"safe_direction={safe_direction!r}, "
                    f"final_direction={final_direction!r}, "
                    f"escape_record={escape_record!r}"
                ),
            )

    def test_runtime_scope_keeps_predictive_cylinder_safety_for_cyl6_160s_state(self) -> None:
        """真实运行作用域不得关闭侦察兵的高速圆柱预测保护。"""

        module = _target_module()
        config = module.build_group_config(duration_s=0.1)
        scout = SimpleNamespace(
            unit_id="FUAV-G2-SC",
            side="friendly",
            platform="uav",
            medium="air",
            position_m=np.array(
                [2646.9075589570793, 2039.4301884716137, 173.07661151072082]
            ),
            velocity_mps=np.array(
                [0.28379986844055705, -29.17576716213622, 6.927236691281082]
            ),
        )
        command = state_dynamics.GuidanceCommand(
            (
                0.007863861343036365,
                -0.9744624864231286,
                0.22441261604203855,
            ),
            1.0,
        )

        with module.group_runtime_scopes():
            safe_command = planning.apply_environment_safety(
                scout,
                command,
                config,
            )

        self.assertAlmostEqual(
            safe_command.desired_speed_fraction,
            0.8429951970776277,
            places=12,
        )
        cylinder_outward = np.array(
            [146.9075589570793, 239.4301884716137, 0.0],
            dtype=float,
        )
        self.assertGreater(
            float(
                np.dot(
                    np.asarray(safe_command.desired_world_direction, dtype=float),
                    cylinder_outward,
                )
            ),
            0.0,
        )

    def test_cyl7_safety_command_reaches_dynamics_without_post_safety_heading_rewrite(self) -> None:
        """CYL-7 的统一安全输出不能再被近距航向锁改写。"""

        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            _assign_group_to_target(engine, module, "EUAV-T2")
            engine.enemy_corner_escape_enabled = False

            cyl7 = next(
                obstacle
                for obstacle in engine.config.obstacles
                if obstacle.obstacle_id == "CYL-7"
            )
            cylinder_center_xy = np.asarray(cyl7.center_xy_m, dtype=float)
            target_position = np.array(
                [1550.217648923109, 2181.5387322790193, 120.4054752175906]
            )
            target_velocity = np.array(
                [-5.446994365550574, -12.931904902405254, 3.397552197976099]
            )
            outward_xy = target_position[:2] - cylinder_center_xy
            horizontal_distance = float(np.linalg.norm(outward_xy))
            self.assertGreater(horizontal_distance, float(cyl7.radius_m))
            self.assertLess(
                horizontal_distance - float(cyl7.radius_m),
                float(engine.config.repulsion_range_m),
            )
            outward_direction = np.array(
                [outward_xy[0] / horizontal_distance, outward_xy[1] / horizontal_distance, 0.0]
            )
            locked_entry_heading = -outward_direction

            states = dict(engine.world_state.states)
            target = _truth_with_position(states["EUAV-T2"], target_position)
            assert target.uav_state is not None
            target_yaw = float(np.arctan2(target_velocity[1], target_velocity[0]))
            target = replace(
                target,
                uav_state=replace(
                    target.uav_state,
                    quaternion_wb=np.array(
                        [
                            np.cos(0.5 * target_yaw),
                            0.0,
                            0.0,
                            np.sin(0.5 * target_yaw),
                        ]
                    ),
                    velocity_b_mps=np.array(
                        [float(np.linalg.norm(target_velocity[:2])), 0.0, target_velocity[2]]
                    ),
                ),
            )
            threat_position = target_position - 500.0 * locked_entry_heading
            threat = _truth_with_position(states["FUAV-G2-ST1"], threat_position)
            states["EUAV-T2"] = target
            states["EUAV-T1"] = _truth_with_position(
                states["EUAV-T1"], np.array([2600.0, 500.0, 100.0])
            )
            states["FUAV-G2-ST1"] = threat
            states["FUAV-G2-ST2"] = _truth_with_position(
                states["FUAV-G2-ST2"], np.array([300.0, 300.0, 100.0])
            )
            states["FUAV-G2-ST3"] = _truth_with_position(
                states["FUAV-G2-ST3"], np.array([400.0, 300.0, 100.0])
            )
            states["FUAV-G2-SC"] = _truth_with_position(
                states["FUAV-G2-SC"], np.array([350.0, 350.0, 100.0])
            )
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            engine.escape_heading_lock_controllers["EUAV-T2"].update(
                target,
                threat,
                state_dynamics.GuidanceCommand(tuple(locked_entry_heading), 1.0),
                engine.config,
                active=True,
            )
            raw_escape = state_dynamics.GuidanceCommand(
                tuple(locked_entry_heading), 1.0
            )
            with patch.object(planning, "enemy_escape_intent", return_value=raw_escape):
                final_command = engine._guidance_dynamics()["EUAV-T2"]

            escape_record = engine.enemy_escape_call_records[-1]
            pre_safety = state_dynamics.GuidanceCommand(
                tuple(escape_record["command_direction_w"]),
                float(escape_record["command_speed_fraction"]),
            )
            expected_safe = planning.apply_environment_safety(
                target, pre_safety, engine.config
            )
            expected_direction = np.asarray(
                expected_safe.desired_world_direction, dtype=float
            )
            final_direction = np.asarray(
                final_command.desired_world_direction, dtype=float
            )

            self.assertGreater(
                float(np.dot(expected_direction, outward_direction)),
                0.0,
                msg=f"CYL-7 fixture did not activate outward safety: {expected_direction!r}",
            )
            np.testing.assert_allclose(
                final_direction,
                expected_direction,
                rtol=0.0,
                atol=1e-12,
                err_msg=(
                    "the final command was rewritten after the single environment "
                    "safety layer"
                ),
            )
            self.assertAlmostEqual(
                final_command.desired_speed_fraction,
                expected_safe.desired_speed_fraction,
                places=12,
            )
            self.assertTrue(
                escape_record.get("escape_heading_lock_safety_override")
            )
            self.assertIn(
                "cylinder:CYL-7",
                escape_record.get("escape_heading_lock_safety_sources", []),
            )
            expected_reanchored_heading = (
                expected_direction / float(np.linalg.norm(expected_direction))
            )
            np.testing.assert_allclose(
                escape_record.get("escape_heading_lock_reanchored_heading_w"),
                expected_reanchored_heading,
                rtol=0.0,
                atol=1e-12,
            )
            next_update = engine.escape_heading_lock_controllers[
                "EUAV-T2"
            ].update(
                target,
                threat,
                raw_escape,
                engine.config,
                active=True,
            )
            np.testing.assert_allclose(
                next_update.entry_forward_w,
                expected_reanchored_heading,
                rtol=0.0,
                atol=1e-12,
            )
            metrics = module._group_metrics(engine)
            self.assertIn(
                "cylinder:CYL-7",
                metrics["escape_heading_lock_safety_override_events"][0][
                    "safety_sources"
                ],
            )

    def test_heading_lock_protects_upper_boundary_before_safe_command_turns_inward(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            target = _truth_with_position(
                engine.world_state.states["EUAV-T2"],
                np.array([1500.0, 1500.0, 295.0]),
            )
            still_outward_safe_command = state_dynamics.GuidanceCommand(
                (1.0, 0.0, 0.2),
                0.5,
            )

            required = module._active_environment_boundary_directions(
                target,
                still_outward_safe_command,
                engine.config,
            )

            self.assertTrue(
                any(
                    np.allclose(
                        direction,
                        np.array([0.0, 0.0, -1.0]),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    for direction in required
                ),
                msg=f"active boundary directions={required!r}",
            )

    def test_single_boundary_recovery_holds_inward_through_breakout_until_release(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            controller = module.SingleBoundaryRecoveryController()
            fallback = state_dynamics.GuidanceCommand((0.0, 1.0, 0.0), 0.8)
            target = engine.world_state.states["EUAV-T2"]

            entered = controller.update(
                _truth_with_position(target, np.array([1500.0, 2950.0, 100.0])),
                fallback,
                engine.config,
            )
            self.assertTrue(entered.active)
            self.assertEqual(entered.event, "entered")
            self.assertEqual((entered.boundary_axis, entered.boundary_side), (1, 1))
            self.assertLess(entered.command.desired_world_direction[1], 0.0)
            self.assertEqual(entered.command.desired_speed_fraction, 0.8)

            held = controller.update(
                _truth_with_position(target, np.array([1500.0, 2700.0, 100.0])),
                fallback,
                engine.config,
            )
            self.assertTrue(held.active)
            self.assertIsNone(held.event)
            self.assertLess(held.command.desired_world_direction[1], 0.0)

            breakout_started = controller.update(
                _truth_with_position(target, np.array([1500.0, 2640.0, 100.0])),
                fallback,
                engine.config,
            )
            self.assertTrue(breakout_started.active)
            self.assertEqual(breakout_started.event, "breakout_started")
            self.assertEqual(
                (breakout_started.boundary_axis, breakout_started.boundary_side),
                (1, 1),
            )
            self.assertLess(breakout_started.command.desired_world_direction[1], 0.0)

            breakout_held = controller.update(
                _truth_with_position(target, np.array([1500.0, 2550.0, 100.0])),
                fallback,
                engine.config,
            )
            self.assertTrue(breakout_held.active)
            self.assertIsNone(breakout_held.event)
            self.assertLess(breakout_held.command.desired_world_direction[1], 0.0)

            released = controller.update(
                _truth_with_position(target, np.array([1500.0, 2490.0, 100.0])),
                fallback,
                engine.config,
            )
            self.assertFalse(released.active)
            self.assertEqual(released.event, "exited")
            self.assertEqual(released.command, fallback)

    def test_engine_applies_single_boundary_recovery_to_assigned_target(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            states = dict(engine.world_state.states)
            positions = {
                "EUAV-T1": np.array([1500.0, 2950.0, 100.0]),
                "EUAV-T2": np.array([2500.0, 500.0, 100.0]),
                "FUAV-G2-ST1": np.array([1500.0, 2450.0, 100.0]),
                "FUAV-G2-ST2": np.array([300.0, 300.0, 100.0]),
                "FUAV-G2-ST3": np.array([400.0, 300.0, 100.0]),
                "FUAV-G2-SC": np.array([350.0, 350.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            def outward_escape(*args, **kwargs):
                del args, kwargs
                return state_dynamics.GuidanceCommand((0.0, 1.0, 0.0), 0.8)

            with patch.object(module.planning, "enemy_escape_intent", outward_escape):
                commands = engine._guidance_dynamics()

            t1_record = next(
                record
                for record in engine.enemy_escape_call_records
                if record["target_id"] == "EUAV-T1"
            )
            self.assertTrue(t1_record.get("single_boundary_recovery_active"))
            self.assertEqual(t1_record.get("single_boundary_recovery_event"), "entered")
            self.assertEqual(
                (
                    t1_record.get("single_boundary_recovery_axis"),
                    t1_record.get("single_boundary_recovery_side"),
                ),
                (1, 1),
            )
            self.assertLessEqual(
                commands["EUAV-T1"].desired_world_direction[1],
                1e-9,
            )

    def test_assigned_target_beyond_1000m_keeps_existing_predictive_escape(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            states = dict(engine.world_state.states)
            positions = {
                "EUAV-T1": np.array([2500.0, 500.0, 100.0]),
                "EUAV-T2": np.array([2300.0, 2300.0, 100.0]),
                "FUAV-G2-ST1": np.array([300.0, 300.0, 100.0]),
                "FUAV-G2-ST2": np.array([350.0, 300.0, 100.0]),
                "FUAV-G2-ST3": np.array([400.0, 300.0, 100.0]),
                "FUAV-G2-SC": np.array([350.0, 350.0, 100.0]),
            }
            for unit_id, position in positions.items():
                states[unit_id] = _truth_with_position(states[unit_id], position)
            engine.world_state = state_dynamics.WorldState(states)
            engine._measure_targets()
            engine._update_estimates()
            engine._planning_snapshot = engine._build_planning_snapshot()

            engine._guidance_dynamics()

            t1_record = next(
                record
                for record in engine.enemy_escape_call_records
                if record["target_id"] == "EUAV-T1"
            )
            self.assertEqual(t1_record.get("escape_mode"), "assigned_predictive_escape")
            self.assertEqual(
                t1_record.get("selected_threat_ids"),
                list(module.STRIKER_IDS),
            )
            self.assertEqual(engine.predictive_enemy_escape_call_counts["EUAV-T1"], 1)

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

    def test_planning_audit_is_derived_from_request_snapshot_identity(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            engine._measure_targets()
            engine._update_estimates()
            engine.assignment_state = module.coordination.AssignmentState(
                group_targets={module.GROUP_ID: "EUAV-T2"},
                striker_groups={unit_id: module.GROUP_ID for unit_id in module.STRIKER_IDS},
                handed_off_targets=frozenset(),
                primary_strikers={},
            )
            engine._assignment_changed_pending = True
            snapshot = engine._build_planning_snapshot()
            engine._planning_snapshot = snapshot

            def fake_plan(*, start_m, goal_m, **kwargs):
                del kwargs
                start = np.asarray(start_m, dtype=float)
                goal = np.asarray(goal_m, dtype=float)
                return planning.PlanResult(
                    True,
                    np.asarray([start, (start + goal) / 2.0, goal], dtype=float),
                    "audit_test_plan",
                    1,
                    0.0,
                    100.0,
                )

            engine._compute_astar_plan = fake_plan
            requests = engine._collect_plan_decisions(snapshot)
            engine._plan_batch(requests)

            self.assertTrue(engine.planning_input_records)
            for record in engine.planning_input_records:
                self.assertNotIn("target_truth_read_by_planner", record)
                self.assertEqual(
                    record["planning_input_source"],
                    "planning_snapshot.corrected_estimate",
                )
                self.assertTrue(record["planning_snapshot_used"])
                self.assertTrue(record["estimate_identity_matches_snapshot"])

    def test_following_striker_control_records_mark_inherited_scout_guidance(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            engine._run_one_step()

            follower_records = [
                record
                for record in engine.control_records
                if record["unit_id"] in module.STRIKER_IDS
                and record["reference"]["role_mode"] == "follow_scout"
            ]
            self.assertTrue(follower_records)
            self.assertTrue(
                all(
                    record["planning_input_source"] == "inherited_scout_guidance"
                    and not record["planning_snapshot_used"]
                    and not record["estimate_identity_matches_snapshot"]
                    for record in follower_records
                )
            )

    def test_five_metre_effective_strike_radius_accepts_inside_and_rejects_outside(self) -> None:
        module = _target_module()
        config = module.build_group_config(duration_s=0.1)
        striker = _EventState(
            "FUAV-G2-ST1", "friendly", "striker", True, np.array([0.0, 0.0, 0.0])
        )

        def collision_candidates(target_x_m: float) -> tuple[events.CollisionEvent, ...]:
            target = _EventState(
                "EUAV-T1",
                "enemy",
                "target",
                True,
                np.array([target_x_m, 0.0, 0.0]),
            )
            states = {striker.unit_id: striker, target.unit_id: target}
            return events.collect_enemy_collisions(
                states,
                states,
                0.0,
                config.dt_s,
                config.collision_distance_m,
            )

        self.assertEqual(len(collision_candidates(4.9)), 1)
        self.assertEqual(collision_candidates(5.1), ())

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
        self.assertEqual(module.COLLISION_DISTANCE_M, 5.0)
        self.assertEqual(module.PRIMARY_LIMIT_PER_TARGET, 1)

    def test_both_target_collisions_exit_distinct_strikers_and_ignore_scout_contact(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            engine = module.SingleGroupTwoTargetEngine(
                module.build_group_config(duration_s=0.1), Path(temp_dir)
            )
            engine._initialize_runtime()
            base_states = dict(engine.world_state.states)
            target_positions = {
                "EUAV-T1": np.array([1000.0, 1000.0, 100.0]),
                "EUAV-T2": np.array([2000.0, 2000.0, 200.0]),
            }
            for target_id, striker_id in (
                ("EUAV-T1", "FUAV-G2-ST1"),
                ("EUAV-T2", "FUAV-G2-ST2"),
            ):
                target_position = target_positions[target_id]
                previous_states = {}
                current_states = {}
                for unit_id, truth in base_states.items():
                    position = (
                        target_positions[unit_id]
                        if unit_id in target_positions
                        else np.array([100.0, 100.0, 50.0])
                    )
                    previous_states[unit_id] = _truth_with_position(truth, position)
                    current_states[unit_id] = _truth_with_position(truth, position)
                previous_states[striker_id] = _truth_with_position(
                    base_states[striker_id], target_position + np.array([2.0, 0.0, 0.0])
                )
                current_states[striker_id] = _truth_with_position(
                    base_states[striker_id], target_position
                )
                previous_states[module.SCOUT_ID] = _truth_with_position(
                    base_states[module.SCOUT_ID], target_position + np.array([2.0, 0.0, 0.0])
                )
                current_states[module.SCOUT_ID] = _truth_with_position(
                    base_states[module.SCOUT_ID], target_position
                )
                candidates = events.collect_enemy_collisions(
                    state_dynamics.WorldState(previous_states),
                    state_dynamics.WorldState(current_states),
                    0.0,
                    engine.config.dt_s,
                    module.COLLISION_DISTANCE_M,
                )
                self.assertEqual(
                    [(item.friendly_id, item.enemy_id) for item in candidates],
                    [(striker_id, target_id)],
                )
                updated, applied = events.apply_collision_events(
                    state_dynamics.WorldState(current_states), candidates
                )
                self.assertEqual(len(applied), 1)
                self.assertFalse(updated.states[striker_id].alive)
                self.assertFalse(updated.states[target_id].alive)
                self.assertTrue(updated.states[module.SCOUT_ID].alive)
                other_target = next(
                    candidate for candidate in module.TARGET_IDS if candidate != target_id
                )
                self.assertTrue(updated.states[other_target].alive)

    def test_report_escape_and_planning_audits_are_derived_from_runtime(self) -> None:
        module = _target_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            summary = module.run_experiment(duration_s=0.1, output_parent=Path(temp_dir))
            output_dir = Path(summary["output_dir"])
            report = json.loads(
                (output_dir / "single_group_vs_two_targets_report.json").read_text(
                    encoding="utf-8"
                )
            )
            metrics = report["metrics"]
            self.assertNotIn("both_use_current_enemy_escape", report["target_contract"])
            self.assertNotIn("both_use_corner_escape", report["target_contract"])
            self.assertNotIn("planning_source", report["target_contract"])
            outer_escape_calls = metrics[
                "predictive_enemy_escape_call_count_by_target"
            ]
            self.assertEqual(set(outer_escape_calls), set(module.TARGET_IDS))
            self.assertTrue(
                all(outer_escape_calls[target_id] > 0 for target_id in module.TARGET_IDS)
            )
            corner_escape_calls = metrics["corner_escape_call_count_by_target"]
            self.assertEqual(set(corner_escape_calls), set(module.TARGET_IDS))
            self.assertGreater(corner_escape_calls["EUAV-T1"], 0)
            self.assertEqual(corner_escape_calls["EUAV-T2"], 0)
            for key in (
                "predictive_enemy_escape_flag_read_count_by_target",
                "predictive_enemy_escape_inner_call_count_by_target",
                "predictive_enemy_escape_returned_non_none_by_target",
                "predictive_enemy_escape_selected_count_by_target",
            ):
                self.assertEqual(set(metrics[key]), set(module.TARGET_IDS))
                self.assertGreater(metrics[key]["EUAV-T1"], 0)
                self.assertEqual(metrics[key]["EUAV-T2"], 0)
            self.assertEqual(
                metrics["enemy_escape_mode_count_by_target"]["EUAV-T1"],
                {"assigned_predictive_escape": 1},
            )
            self.assertEqual(
                metrics["enemy_escape_mode_count_by_target"]["EUAV-T2"],
                {"unassigned_inner_patrol": 1},
            )
            self.assertEqual(
                metrics["single_boundary_recovery_active_steps_by_target"],
                {"EUAV-T1": 0, "EUAV-T2": 0},
            )
            self.assertEqual(metrics["single_boundary_recovery_events"], [])
            self.assertEqual(metrics["single_boundary_recovery_entry_range_m"], 200.0)
            self.assertEqual(
                metrics["single_boundary_recovery_breakout_start_range_m"],
                350.0,
            )
            self.assertEqual(metrics["single_boundary_recovery_release_range_m"], 500.0)
            controls = json.loads(
                (output_dir / "two_target_controls.json").read_text(encoding="utf-8")
            )
            self.assertTrue(controls)
            self.assertTrue(all(record["target_id"] in module.TARGET_IDS for record in controls))
            verified_controls = [
                record
                for record in controls
                if record["planning_input_source"] == "planning_snapshot.corrected_estimate"
            ]
            self.assertTrue(verified_controls)
            self.assertTrue(all(
                record["planning_snapshot_used"]
                and record["estimate_identity_matches_snapshot"]
                for record in verified_controls
            ))

    def test_standalone_q_replay_contains_parsed_assignment_audit(self) -> None:
        module = _target_module()
        overlay = _overlay_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            summary = module.run_experiment(duration_s=0.1, output_parent=Path(temp_dir))
            output_dir = Path(summary["output_dir"])
            report = json.loads(
                (output_dir / "single_group_vs_two_targets_report.json").read_text(
                    encoding="utf-8"
                )
            )
            html = Path(summary["q_control_replay_html"]).read_text(encoding="utf-8")
            audit = _json_script(html, "two-target-audit-data")
            payload = _json_script(html, "task7-replay-data")
            self.assertEqual(
                audit["reassignment_events"],
                report["metrics"]["reassignment_events"],
            )
            self.assertEqual(
                audit["assignment_history"],
                report["metrics"]["target_assignment_history"],
            )
            payload_targets = [
                frame["assignments"]["group_targets"].get(module.GROUP_ID)
                for frame in payload["frames"]
            ]
            audit_targets = [
                item["group_targets"].get(module.GROUP_ID)
                for item in audit["assignment_history"]
            ]
            self.assertEqual(payload_targets, audit_targets)

            explicit_history = [
                {
                    "time_s": 0.0,
                    "group_targets": {module.GROUP_ID: "EUAV-T1"},
                    "handed_off_targets": [],
                    "primary_strikers": {},
                },
                {
                    "time_s": 0.1,
                    "group_targets": {module.GROUP_ID: "EUAV-T2"},
                    "handed_off_targets": [],
                    "primary_strikers": {},
                },
            ]
            explicit_reassignment = [
                {
                    "time_s": 0.1,
                    "group_id": module.GROUP_ID,
                    "from_target": "EUAV-T1",
                    "to_target": "EUAV-T2",
                }
            ]
            explicit_q_path = output_dir / "explicit_assignment_audit_q.html"
            overlay.build_q_replay(
                output_dir / "chapter4_replay.html",
                explicit_q_path,
                json.loads(
                    (output_dir / "two_target_controls.json").read_text(encoding="utf-8")
                ),
                assignment_history=explicit_history,
                reassignment_events=explicit_reassignment,
            )
            explicit_html = explicit_q_path.read_text(encoding="utf-8")
            explicit_audit = _json_script(explicit_html, "two-target-audit-data")
            self.assertEqual(explicit_audit["assignment_history"], explicit_history)
            self.assertEqual(explicit_audit["reassignment_events"], explicit_reassignment)

    def test_standalone_q_replay_current_target_tracks_public_payload_timeline(self) -> None:
        module = _target_module()
        overlay = _overlay_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            temp_root = Path(temp_dir)
            summary = module.run_experiment(duration_s=0.1, output_parent=temp_root)
            output_dir = Path(summary["output_dir"])
            source = output_dir / "chapter4_replay.html"
            source_copy = temp_root / "source_with_public_timeline.html"
            source_html = source.read_text(encoding="utf-8")
            payload = _json_script(source_html, "task7-replay-data")
            self.assertIsInstance(payload, dict)
            frames = payload["frames"]
            if len(frames) < 2:
                frames.append(json.loads(json.dumps(frames[0])))
            for index, frame in enumerate(frames):
                frame["assignments"] = {
                    **dict(frame.get("assignments", {})),
                    "group_targets": {
                        module.GROUP_ID: "EUAV-T1" if index == 0 else "EUAV-T2"
                    },
                }
            payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            source_html, replacement_count = re.subn(
                r'(<script id="task7-replay-data"[^>]*>).*?(</script>)',
                lambda match: match.group(1) + payload_json + match.group(2),
                source_html,
                count=1,
                flags=re.DOTALL,
            )
            self.assertEqual(replacement_count, 1)
            source_copy.write_text(source_html, encoding="utf-8")

            q_path = temp_root / "public_timeline_q.html"
            overlay.build_q_replay(
                source_copy,
                q_path,
                json.loads(
                    (output_dir / "two_target_controls.json").read_text(
                        encoding="utf-8"
                    )
                ),
                assignment_history=(),
                reassignment_events=(),
            )
            output_html = q_path.read_text(encoding="utf-8")
            audit_subtitle = re.search(
                r'<h2>双目标任务审计</h2><span class="small">(.*?)</span>',
                output_html,
            )
            self.assertIsNotNone(audit_subtitle)
            self.assertEqual(
                audit_subtitle.group(1),
                "读取公开 task7-replay-data 与 timeline.value",
            )
            runtime_match = re.search(
                r'<script id="two-target-audit-runtime">(.*?)</script>',
                output_html,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(runtime_match)
            runtime_path = temp_root / "two_target_audit_runtime.js"
            runtime_path.write_text(runtime_match.group(1), encoding="utf-8")
            node_script = r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert/strict");

const html = fs.readFileSync(process.argv[1], "utf8");
const payloadMatch = html.match(/<script id="task7-replay-data"[^>]*>([\s\S]*?)<\/script>/);
assert.ok(payloadMatch, "public replay payload is present");
const payload = JSON.parse(payloadMatch[1]);
const runtime = fs.readFileSync(process.argv[2], "utf8");
const listeners = {};
const elements = {
  "task7-replay-data": {textContent: payloadMatch[1]},
  "two-target-audit-data": {textContent: ""},
  "two-target-current-target": {textContent: ""},
  "two-target-reassignment-time": {textContent: ""},
  "timeline": {
    value: "0",
    addEventListener(name, handler) { listeners[name] = handler; },
  },
};
elements["two-target-audit-data"].textContent = JSON.stringify({reassignment_events: []});
const document = {getElementById(identifier) { return elements[identifier] || null; }};
const context = {document, window: {setInterval() {}}, console};
vm.runInNewContext(runtime, context);
const initial = elements["two-target-current-target"].textContent;
assert.match(initial, /EUAV-T1/, "timeline index 0 reads T1 from public payload");
elements.timeline.value = "1";
assert.equal(typeof listeners.input, "function", "timeline input listener is installed");
listeners.input();
const afterDrag = elements["two-target-current-target"].textContent;
assert.match(afterDrag, /EUAV-T2/, "timeline index 1 reads T2 from public payload");
console.log(JSON.stringify({initial, afterDrag, frameCount: payload.frames.length}));
'''
            qa = subprocess.run(
                ["node", "-e", node_script, str(q_path), str(runtime_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(qa.returncode, 0, qa.stdout + qa.stderr)

    def test_runner_validates_written_manifest(self) -> None:
        module = _target_module()
        overlay = _overlay_module()
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            calls: list[tuple[dict[str, object], Path]] = []
            original_validate = overlay.validate_manifest

            def spy_validate(manifest, root):
                result = original_validate(manifest, root)
                calls.append((manifest, Path(root)))
                return result

            overlay.validate_manifest = spy_validate
            try:
                summary = module.run_experiment(
                    duration_s=0.1,
                    output_parent=Path(temp_dir),
                )
            finally:
                overlay.validate_manifest = original_validate
            self.assertEqual(len(calls), 1)
            manifest_path = Path(summary["output_dir"]) / "single_group_vs_two_targets_manifest.json"
            self.assertEqual(calls[0][0], json.loads(manifest_path.read_text(encoding="utf-8")))

    def test_artifact_completion_and_goal_status_distinguish_success_from_timeout(self) -> None:
        module = _target_module()
        status_builder = getattr(module, "_execution_status", None)
        self.assertTrue(callable(status_builder))

        success_status = status_builder(
            events.RunResult("success", 12.5, 12.5, (), ())
        )
        timeout_status = status_builder(
            events.RunResult("timeout", 0.1, None, ("EUAV-T1",), ())
        )
        self.assertEqual(success_status["artifact_status"], "complete")
        self.assertEqual(success_status["goal_status"], "success")
        self.assertTrue(success_status["goal_satisfied"])
        self.assertEqual(timeout_status["artifact_status"], "complete")
        self.assertEqual(timeout_status["goal_status"], "timeout")
        self.assertFalse(timeout_status["goal_satisfied"])

        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            summary = module.run_experiment(duration_s=0.1, output_parent=Path(temp_dir))
            output_dir = Path(summary["output_dir"])
            manifest = json.loads(
                (output_dir / "single_group_vs_two_targets_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(summary["termination"], "timeout")
            self.assertEqual(summary["exit_code"], 0)
            self.assertEqual(summary["artifact_status"], "complete")
            self.assertEqual(summary["goal_status"], "timeout")
            self.assertFalse(summary["goal_satisfied"])
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["artifact_status"], "complete")
            self.assertEqual(manifest["goal_status"], "timeout")
            self.assertFalse(manifest["goal_satisfied"])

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
            self.assertEqual(report["metrics"]["collision_contract"]["distance_m"], 5.0)
            self.assertEqual(report["metrics"]["measurement_stream_ids"], list(module.TARGET_IDS))
            self.assertEqual(report["metrics"]["estimator_stream_ids"], list(module.TARGET_IDS))

            replay_path = Path(summary["replay_html"])
            html = replay_path.read_text(encoding="utf-8")
            dom = overlay.validate_dom_ids(html)
            self.assertTrue(dom["valid"], dom)
            self.assertIn('id="two-target-current-target"', html)
            self.assertIn('id="two-target-reassignment-time"', html)
            self.assertIn('id="task7-motion-series"', html)
            self.assertIn('id="unit-select"', html)
            self.assertIn('id="motion-unit-select"', html)
            self.assertIn('id="toggle-projection-point"', html)
            self.assertIn('id="toggle-lookahead-point"', html)
            for identifier in (
                "play-pause",
                "timeline",
                "scene-3d",
                "view-xy",
                "view-xz",
                "toggle-labels",
                "toggle-safety",
                "toggle-waypoints",
                "toggle-current-waypoint",
                "toggle-projection-point",
                "toggle-lookahead-point",
                "motion-parameter-controls",
                "speed-chart",
            ):
                self.assertIn(f'id="{identifier}"', html)
            motion_series = _json_script(html, "task7-motion-series")
            self.assertTrue(motion_series["definitions"])
            self.assertTrue(motion_series["series"])
            expected_motion_units = [
                "FUAV-G2-SC",
                "FUAV-G2-ST1",
                "FUAV-G2-ST2",
                "FUAV-G2-ST3",
                "EUAV-T1",
                "EUAV-T2",
            ]
            self.assertEqual(
                [unit["unit_id"] for unit in motion_series["units"]],
                expected_motion_units,
            )
            pq_select = re.search(r'<select id="unit-select".*?</select>', html, re.DOTALL)
            motion_select = re.search(
                r'<select id="motion-unit-select".*?</select>',
                html,
                re.DOTALL,
            )
            self.assertIsNotNone(pq_select)
            self.assertIsNotNone(motion_select)
            option_pattern = re.compile(r'<option value="([^"]+)"')
            self.assertEqual(
                option_pattern.findall(pq_select.group(0)),
                expected_motion_units[:4],
            )
            self.assertEqual(
                option_pattern.findall(motion_select.group(0)),
                expected_motion_units,
            )
            enemy_world_keys = {"speed_norm", "world_vx", "world_vy", "world_vz"}
            for series in motion_series["series"]:
                if not series["unit_id"].startswith("EUAV-"):
                    continue
                if series["key"] in enemy_world_keys:
                    continue
                self.assertTrue(
                    all(point["value"] is None for point in series["points"]),
                    (series["unit_id"], series["key"]),
                )
            qa = subprocess.run(
                [
                    "node",
                    str(EXPERIMENT_ROOT / "qa_group_projection_controls.cjs"),
                    str(replay_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(qa.returncode, 0, qa.stdout + qa.stderr)
            q_html = Path(summary["q_control_replay_html"]).read_text(encoding="utf-8")
            q_audit = _json_script(q_html, "two-target-audit-data")
            self.assertEqual(
                q_audit["reassignment_events"],
                report["metrics"]["reassignment_events"],
            )
            for filename, expected in manifest["sha256"].items():
                actual = hashlib.sha256((output_dir / filename).read_bytes()).hexdigest()
                self.assertEqual(actual, expected, filename)

    def test_replay_rejects_mutated_payload_duplicate_ids_and_invalid_hashes(self) -> None:
        overlay = _overlay_module()
        with self.assertRaises(ValueError):
            overlay.validate_dom_ids('<div id="duplicate"></div><span id="duplicate"></span>')
        with self.assertRaises(ValueError):
            overlay.validate_dom_ids('<div id="bad id"></div>')
        legal = overlay.validate_dom_ids('<div id=legal_id></div>')
        self.assertEqual(legal["ids"], ["legal_id"])
        with self.assertRaises(ValueError):
            overlay.validate_manifest({"files": ["x"], "sha256": {"x": "bad"}}, Path("."))


if __name__ == "__main__":
    unittest.main(verbosity=2)
