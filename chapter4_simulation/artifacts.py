"""第四章 Task 7：运行记录、审计产物和离线同步 Canvas 回放。

本模块只负责把编排器产生的只读记录落盘，并把同一条时间轴绑定到三张
独立 Canvas。它不参与状态推进、任务分配或路径决策。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform as platform_module
import sys
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import uuid

import numpy as np


_FLOAT_DIGITS = 12
_REPLAY_PLAYBACK_RATES = (1, 4, 8, 16, 32, 60)
_REPLAY_DEFAULT_PLAYBACK_RATE = 16
_REQUIRED_FILES = (
    "config.json",
    "states.csv",
    "estimates.csv",
    "assignments.csv",
    "routes.json",
    "events.csv",
    "diagnostics.json",
    "result.json",
    "chapter4_replay.html",
)


def _finite(value: object, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _vector3(value: object, name: str) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return tuple(float(item) for item in array)


def _freeze(value: Any) -> Any:
    """复制记录中的容器，避免追加记录后被调用方回写。"""

    if isinstance(value, np.ndarray):
        copied = np.asarray(value).copy()
        copied.setflags(write=False)
        return copied
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class StepRecord:
    """一条仿真时间轴上的真值、估计、任务、路线和事件快照。"""

    time_s: float
    states: Mapping[str, Any]
    estimates: Mapping[str, Any] = MappingProxyType({})
    assignments: Mapping[str, Any] = MappingProxyType({})
    routes: Mapping[str, Any] = MappingProxyType({})
    events: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _finite(self.time_s, "time_s"))
        object.__setattr__(self, "states", _freeze(self.states))
        object.__setattr__(self, "estimates", _freeze(self.estimates))
        object.__setattr__(self, "assignments", _freeze(self.assignments))
        object.__setattr__(self, "routes", _freeze(self.routes))
        object.__setattr__(self, "events", tuple(_freeze(item) for item in self.events))


@dataclass(frozen=True, slots=True)
class RouteRecord:
    """一次路线候选及其应用结果；墙钟耗时只供诊断使用。"""

    owner_id: str
    target_id: str
    planned_at_s: float
    trigger: str
    mode: str
    disposition: str
    success: bool
    planned_target_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    waypoints_m: tuple[tuple[float, float, float], ...] = ()
    waypoint_index: int = 0
    minimum_clearance_m: float = math.inf
    expanded_nodes: int = 0
    planning_seconds: float = 0.0
    snapshot_id: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        for name in ("owner_id", "target_id", "trigger", "mode", "disposition"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        object.__setattr__(self, "planned_at_s", _finite(self.planned_at_s, "planned_at_s"))
        if not isinstance(self.success, bool):
            raise TypeError("success must be bool")
        object.__setattr__(self, "planned_target_position_m", _vector3(self.planned_target_position_m, "planned_target_position_m"))
        points = tuple(_vector3(point, "waypoints_m") for point in self.waypoints_m)
        object.__setattr__(self, "waypoints_m", points)
        if isinstance(self.waypoint_index, bool) or not isinstance(self.waypoint_index, int) or self.waypoint_index < 0:
            raise ValueError("waypoint_index must be a non-negative int")
        clearance = float(self.minimum_clearance_m)
        if math.isnan(clearance) or clearance < 0.0:
            raise ValueError("minimum_clearance_m must be non-negative or +inf")
        object.__setattr__(self, "minimum_clearance_m", clearance)
        if isinstance(self.expanded_nodes, bool) or not isinstance(self.expanded_nodes, int) or self.expanded_nodes < 0:
            raise ValueError("expanded_nodes must be a non-negative int")
        object.__setattr__(self, "planning_seconds", _finite(self.planning_seconds, "planning_seconds"))
        if self.planning_seconds < 0.0:
            raise ValueError("planning_seconds must be non-negative")
        if not isinstance(self.snapshot_id, str) or not isinstance(self.reason, str):
            raise TypeError("snapshot_id and reason must be strings")


@dataclass(frozen=True, slots=True)
class EventRecord:
    """一条事件审计记录；``effective`` 区分有效碰撞与侦察兵接触过滤。"""

    time_s: float
    code: str
    friendly_id: str = ""
    enemy_id: str = ""
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    effective: bool = True
    details: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _finite(self.time_s, "time_s"))
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("code must be a non-empty string")
        for name in ("friendly_id", "enemy_id", "details"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        object.__setattr__(self, "position_m", _vector3(self.position_m, "position_m"))
        if not isinstance(self.effective, bool):
            raise TypeError("effective must be bool")


@dataclass(frozen=True, slots=True)
class RunTrace:
    """只追加的运行轨迹集合。"""

    steps: tuple[StepRecord, ...]
    routes: tuple[RouteRecord, ...] = ()
    events: tuple[EventRecord, ...] = ()
    diagnostics: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if any(not isinstance(step, StepRecord) for step in self.steps):
            raise TypeError("steps must contain StepRecord values")
        if any(not isinstance(route, RouteRecord) for route in self.routes):
            raise TypeError("routes must contain RouteRecord values")
        if any(not isinstance(event, EventRecord) for event in self.events):
            raise TypeError("events must contain EventRecord values")
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "routes", tuple(self.routes))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "diagnostics", tuple(_freeze(item) for item in self.diagnostics))


def _field(value: object, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _state_position(value: object) -> tuple[float, float, float]:
    position = _field(value, "position_m", None)
    if position is not None:
        return _vector3(position, "state.position_m")
    try:
        from .state_dynamics import world_position

        return _vector3(world_position(value), "state.position")
    except (AttributeError, AssertionError, TypeError, ValueError) as exc:
        raise ValueError("state has no world position") from exc


def _state_velocity(value: object) -> tuple[float, float, float]:
    velocity = _field(value, "velocity_mps", None)
    if velocity is not None:
        return _vector3(velocity, "state.velocity_mps")
    try:
        from .state_dynamics import world_velocity

        return _vector3(world_velocity(value), "state.velocity")
    except (AttributeError, AssertionError, TypeError, ValueError) as exc:
        raise ValueError("state has no world velocity") from exc


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        converted = float(value)
        if math.isfinite(converted):
            return converted
        return "inf" if converted > 0 else "-inf"
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "unit_id") and hasattr(value, "alive"):
        return {
            "unit_id": str(_field(value, "unit_id", "")),
            "side": _field(value, "side", None),
            "platform": _field(value, "platform", None),
            "role": _field(value, "role", None),
            "group_id": _field(value, "group_id", None),
            "alive": bool(_field(value, "alive", False)),
            "position_m": list(_state_position(value)),
            "velocity_mps": list(_state_velocity(value)),
            "time_s": _field(value, "time_s", None),
        }
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if hasattr(value, "__dict__"):
        return {str(key): _jsonable(item) for key, item in vars(value).items()}
    return str(value)


def _record_state_row(time_s: float, unit_id: str, state: object) -> dict[str, Any]:
    position = _state_position(state)
    velocity = _state_velocity(state)
    return {
        "time_s": time_s,
        "unit_id": unit_id,
        "side": _field(state, "side", ""),
        "platform": _field(state, "platform", ""),
        "role": _field(state, "role", ""),
        "group_id": _field(state, "group_id", ""),
        "alive": _field(state, "alive", True),
        "x_m": position[0],
        "y_m": position[1],
        "z_m": position[2],
        "vx_mps": velocity[0],
        "vy_mps": velocity[1],
        "vz_mps": velocity[2],
    }


def _estimate_row(time_s: float, target_id: str, estimate: object) -> dict[str, Any]:
    position = _vector3(_field(estimate, "position_m"), "estimate.position_m")
    velocity = _vector3(_field(estimate, "velocity_mps"), "estimate.velocity_mps")
    return {
        "time_s": time_s,
        "target_id": target_id,
        "initialization_complete": _field(estimate, "initialization_complete", False),
        "valid": _field(estimate, "valid", True),
        "x_m": position[0],
        "y_m": position[1],
        "z_m": position[2],
        "vx_mps": velocity[0],
        "vy_mps": velocity[1],
        "vz_mps": velocity[2],
    }


def _assignment_rows(time_s: float, assignments: object) -> list[dict[str, Any]]:
    group_targets = _field(assignments, "group_targets", {}) or {}
    handed_off = set(_field(assignments, "handed_off_targets", ()) or ())
    primary = _field(assignments, "primary_strikers", {}) or {}
    rows: list[dict[str, Any]] = []
    for group_id, target_id in sorted(dict(group_targets).items()):
        rows.append({
            "time_s": time_s,
            "group_id": group_id,
            "target_id": target_id,
            "handed_off": target_id in handed_off,
            "primary_striker": primary.get(target_id, ""),
        })
    return rows


def _route_json(route: RouteRecord) -> dict[str, Any]:
    """路线文件不写墙钟耗时，保证数值摘要不受机器负载影响。"""

    return {
        "owner_id": route.owner_id,
        "target_id": route.target_id,
        "planned_at_s": route.planned_at_s,
        "trigger": route.trigger,
        "mode": route.mode,
        "disposition": route.disposition,
        "success": route.success,
        "planned_target_position_m": list(route.planned_target_position_m),
        "waypoints_m": [list(point) for point in route.waypoints_m],
        "waypoint_index": route.waypoint_index,
        "minimum_clearance_m": route.minimum_clearance_m,
        "expanded_nodes": route.expanded_nodes,
        "snapshot_id": route.snapshot_id,
        "reason": route.reason,
    }


def _event_row(event: EventRecord) -> dict[str, Any]:
    return {
        "time_s": event.time_s,
        "code": event.code,
        "friendly_id": event.friendly_id,
        "enemy_id": event.enemy_id,
        "x_m": event.position_m[0],
        "y_m": event.position_m[1],
        "z_m": event.position_m[2],
        "effective": event.effective,
        "details": event.details,
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def _config_json(config: object) -> dict[str, Any]:
    value = _jsonable(config)
    if not isinstance(value, dict):
        raise TypeError("config must serialize to a mapping")
    return value


def _result_json(result: object) -> dict[str, Any]:
    value = _jsonable(result)
    if not isinstance(value, dict):
        raise TypeError("result must serialize to a mapping")
    return value


def _diagnostics_json(trace: RunTrace, result: object) -> dict[str, Any]:
    diagnostics = [_jsonable(item) for item in trace.diagnostics]
    termination = _field(result, "termination", "invalid")
    return {
        "status": "complete" if termination in {"success", "no_legal_pursuit", "timeout"} else "invalid",
        "simulation_clock_definition": "5 s 是仿真时间重规划周期；规划墙钟耗时不计入 T_all",
        "deployment_realtime_verified": False,
        "planning_wall_clock_is_diagnostic_only": True,
        "planning_batches": diagnostics,
        "hardware": {
            "platform": platform_module.platform(),
            "python": sys.version,
        },
        "route_wall_clock_seconds": [
            {
                "owner_id": route.owner_id,
                "planned_at_s": route.planned_at_s,
                "planning_seconds": route.planning_seconds,
                "success": route.success,
                "snapshot_id": route.snapshot_id,
            }
            for route in trace.routes
        ],
        "result_diagnostics": _jsonable(_field(result, "diagnostics", ())),
    }


def _stable_run_name(config: object, trace: RunTrace) -> str:
    seed = _field(config, "random_seed", "unknown")
    payload = json.dumps(
        {"seed": seed, "steps": len(trace.steps), "routes": len(trace.routes), "events": len(trace.events)},
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return f"chapter4-{seed}-{digest}"


def _unique_final_dir(output_root: Path, preferred: str) -> Path:
    candidate = output_root / preferred
    if not candidate.exists():
        return candidate
    index = 2
    while True:
        candidate = output_root / f"{preferred}-{index}"
        if not candidate.exists():
            return candidate
        index += 1


def _create_staging_dir(output_root: Path) -> Path:
    """在正式输出目录下直接创建 staging 目录，以继承其 Windows ACL。"""

    for _ in range(32):
        candidate = output_root / f".chapter4-run-{uuid.uuid4().hex}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("无法创建唯一的 Task 7 staging 目录")


def write_run_artifacts(
    output_root: Path,
    config: object,
    trace: RunTrace,
    result: object,
) -> Path:
    """把一次运行先写入独立临时目录，再原子改名为正式目录。"""

    if not isinstance(output_root, Path):
        output_root = Path(output_root)
    if not isinstance(trace, RunTrace):
        raise TypeError("trace must be a RunTrace")
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = _create_staging_dir(output_root)
    success = False
    try:
        _write_json(temp_dir / "config.json", _config_json(config))

        state_rows: list[dict[str, Any]] = []
        estimate_rows: list[dict[str, Any]] = []
        assignment_rows: list[dict[str, Any]] = []
        for step in trace.steps:
            for unit_id, state in sorted(step.states.items()):
                state_rows.append(_record_state_row(step.time_s, str(unit_id), state))
            for target_id, estimate in sorted(step.estimates.items()):
                estimate_rows.append(_estimate_row(step.time_s, str(target_id), estimate))
            assignment_rows.extend(_assignment_rows(step.time_s, step.assignments))
        _write_csv(
            temp_dir / "states.csv",
            ("time_s", "unit_id", "side", "platform", "role", "group_id", "alive", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps"),
            state_rows,
        )
        _write_csv(
            temp_dir / "estimates.csv",
            ("time_s", "target_id", "initialization_complete", "valid", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps"),
            estimate_rows,
        )
        _write_csv(
            temp_dir / "assignments.csv",
            ("time_s", "group_id", "target_id", "handed_off", "primary_striker"),
            assignment_rows,
        )
        _write_json(temp_dir / "routes.json", [_route_json(route) for route in trace.routes])
        _write_csv(
            temp_dir / "events.csv",
            ("time_s", "code", "friendly_id", "enemy_id", "x_m", "y_m", "z_m", "effective", "details"),
            [_event_row(event) for event in trace.events],
        )
        _write_json(temp_dir / "diagnostics.json", _diagnostics_json(trace, result))
        _write_json(temp_dir / "result.json", _result_json(result))

        html = build_replay_html(config, trace, result)
        (temp_dir / "chapter4_replay.html").write_text(html, encoding="utf-8")
        with (temp_dir / "chapter4_replay.html").open("r+", encoding="utf-8") as handle:
            handle.flush()

        hashes = {
            filename: _sha256(temp_dir / filename)
            for filename in _REQUIRED_FILES
        }
        manifest = {
            "status": "complete" if _field(result, "termination", "invalid") != "invalid" else "invalid",
            "files": list(_REQUIRED_FILES),
            "sha256": hashes,
            "random_seed": _field(config, "random_seed", None),
            "run_contract": "同步、非墙钟实时；5 s 是仿真周期；规划墙钟只进入 diagnostics.json",
        }
        _write_json(temp_dir / "manifest.json", manifest)
        final_dir = _unique_final_dir(output_root, _stable_run_name(config, trace))
        os.replace(str(temp_dir), str(final_dir))
        success = True
        return final_dir
    finally:
        if not success and temp_dir.exists():
            failed_name = _unique_final_dir(output_root, f"{_stable_run_name(config, trace)}-failed")
            try:
                os.replace(str(temp_dir), str(failed_name))
            except OSError:
                pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Task 7 Canvas replay
# ---------------------------------------------------------------------------


def _medium_for_state(state: object, position: tuple[float, float, float]) -> str:
    medium = _field(state, "medium", None)
    if medium in {"air", "underwater", "surface"}:
        return str(medium)
    if _field(state, "platform", "") == "usv":
        return "surface"
    if position[2] > 1e-12:
        return "air"
    if position[2] < -1e-12:
        return "underwater"
    return "surface"


def _state_orientation_payload(state: object) -> dict[str, Any]:
    uav_state = _field(state, "uav_state", None)
    if uav_state is not None:
        quaternion = _field(uav_state, "quaternion_wb", None)
        if quaternion is not None:
            return {"quaternion_wb": [float(value) for value in np.asarray(quaternion, dtype=float)]}
    usv_state = _field(state, "usv_state", None)
    if usv_state is not None:
        psi = _field(usv_state, "psi_rad", None)
        if psi is not None:
            return {"psi_rad": float(psi)}
    return {}


def _replay_state_payload(unit_id: str, state: object) -> dict[str, Any]:
    position = _state_position(state)
    velocity = _state_velocity(state)
    return {
        "unit_id": unit_id,
        "side": _field(state, "side", ""),
        "platform": _field(state, "platform", ""),
        "role": _field(state, "role", ""),
        "group_id": _field(state, "group_id", None),
        "medium": _medium_for_state(state, position),
        "alive": bool(_field(state, "alive", True)),
        "position_m": list(position),
        "velocity_mps": list(velocity),
        "orientation": _state_orientation_payload(state),
    }


def _replay_estimate_payload(target_id: str, estimate: object) -> dict[str, Any]:
    return {
        "target_id": target_id,
        "initialization_complete": bool(_field(estimate, "initialization_complete", False)),
        "valid": bool(_field(estimate, "valid", True)),
        "position_m": list(_vector3(_field(estimate, "position_m"), "estimate.position_m")),
        "velocity_mps": list(_vector3(_field(estimate, "velocity_mps"), "estimate.velocity_mps")),
    }


def _replay_event_key(event: EventRecord) -> tuple[Any, ...]:
    return (
        round(float(event.time_s), _FLOAT_DIGITS),
        event.code,
        event.friendly_id,
        event.enemy_id,
        tuple(round(float(value), _FLOAT_DIGITS) for value in event.position_m),
        event.effective,
        event.details,
    )


def _replay_event_payload(event: EventRecord, frame_index: int) -> dict[str, Any]:
    return {
        "time_s": event.time_s,
        "frame_index": frame_index,
        "code": event.code,
        "friendly_id": event.friendly_id,
        "enemy_id": event.enemy_id,
        "position_m": list(event.position_m),
        "effective": event.effective,
        "details": event.details,
    }


def _replay_obstacle_payload(obstacle: object) -> dict[str, Any]:
    return {
        "id": str(_field(obstacle, "obstacle_id", _field(obstacle, "id", "obstacle"))),
        "center_xy_m": list(_field(obstacle, "center_xy_m")),
        "radius_m": float(_field(obstacle, "radius_m")),
        "z_min_m": float(_field(obstacle, "z_min_m")),
        "z_max_m": float(_field(obstacle, "z_max_m")),
    }


def _replay_snapshot_id(diagnostics: Sequence[Mapping[str, Any]], time_s: float) -> str:
    candidates = [
        item
        for item in diagnostics
        if abs(float(_field(item, "simulation_time_s", -math.inf)) - time_s) <= 1e-9
    ]
    if candidates:
        return str(_field(candidates[-1], "snapshot_id", ""))
    return ""


def _replay_payload(config: object, trace: RunTrace, result: object) -> dict[str, Any]:
    if not isinstance(trace, RunTrace):
        raise TypeError("trace must be a RunTrace")
    if not trace.steps:
        raise ValueError("trace must contain at least one StepRecord")

    steps = tuple(sorted(trace.steps, key=lambda item: item.time_s))
    diagnostics = tuple(_jsonable(item) for item in trace.diagnostics)
    event_by_key: dict[tuple[Any, ...], EventRecord] = {}
    event_frame_by_key: dict[tuple[Any, ...], int] = {}
    for event in trace.events:
        key = _replay_event_key(event)
        event_by_key[key] = event
    for frame_index, step in enumerate(steps):
        for event in step.events:
            if not isinstance(event, EventRecord):
                continue
            key = _replay_event_key(event)
            event_by_key[key] = event
            event_frame_by_key[key] = frame_index
    for key, event in event_by_key.items():
        if key in event_frame_by_key:
            continue
        event_frame_by_key[key] = next(
            (index for index, step in enumerate(steps) if step.time_s >= event.time_s - 1e-9),
            len(steps) - 1,
        )

    event_payloads = [
        _replay_event_payload(event, event_frame_by_key[key])
        for key, event in sorted(event_by_key.items(), key=lambda item: item[0])
    ]
    frame_payloads: list[dict[str, Any]] = []
    for frame_index, step in enumerate(steps):
        frame_events = [
            payload
            for payload in event_payloads
            if int(payload["frame_index"]) == frame_index
        ]
        frame_payloads.append({
            "frame_index": frame_index,
            "time_s": step.time_s,
            "timeline_s": step.time_s,
            "snapshot_id": _replay_snapshot_id(diagnostics, step.time_s),
            "units": [
                _replay_state_payload(str(unit_id), state)
                for unit_id, state in sorted(step.states.items())
            ],
            "estimates": {
                str(target_id): _replay_estimate_payload(str(target_id), estimate)
                for target_id, estimate in sorted(step.estimates.items())
            },
            "assignments": _jsonable(step.assignments),
            "routes": {
                str(owner_id): _jsonable(route)
                for owner_id, route in sorted(step.routes.items())
            },
            "events": frame_events,
        })

    bounds = _field(config, "map_bounds_m")
    result_payload = _result_json(result)
    return {
        "map_bounds_m": _jsonable(bounds),
        "water_surface_z_m": float(_field(config, "water_surface_z_m", 0.0)),
        "obstacles": [
            _replay_obstacle_payload(obstacle)
            for obstacle in sorted(
                tuple(_field(config, "obstacles", ())),
                key=lambda item: str(_field(item, "obstacle_id", _field(item, "id", ""))),
            )
        ],
        "hard_clearance_m": float(_field(config, "hard_clearance_m", 10.0)),
        "repulsion_range_m": float(_field(config, "repulsion_range_m", 200.0)),
        "frames": frame_payloads,
        "routes": [_jsonable(_route_json(route)) for route in trace.routes],
        "events": event_payloads,
        "diagnostics": diagnostics,
        "result": result_payload,
        "fade_frame_count": 8,
        "playback_rates": list(_REPLAY_PLAYBACK_RATES),
        "default_playback_rate": _REPLAY_DEFAULT_PLAYBACK_RATE,
        "replay_contract": "三张 Canvas 共用 currentFrame；同步、非墙钟；路线与事件只读产物",
    }


_CANVAS_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Task 7 · 第四章同步非墙钟实时回放</title>
  <style>
    :root { color-scheme: dark; --bg:#0b1220; --panel:#111b2e; --panel-2:#0f172a; --line:#293854; --text:#e7eefc; --muted:#9fb0ca; --cyan:#35d4d4; --blue:#60a5fa; --green:#5ee28c; --orange:#ffad5c; --red:#ff7186; --yellow:#f7d26a; }
    * { box-sizing: border-box; }
    body { margin:0; min-width:320px; background:radial-gradient(circle at 20% 0%,#182746 0%,var(--bg) 48%); color:var(--text); font:14px/1.45 "Segoe UI","Microsoft YaHei",sans-serif; }
    .app { max-width:1480px; margin:0 auto; padding:18px; }
    header { display:flex; align-items:flex-start; justify-content:space-between; gap:18px; margin-bottom:14px; }
    h1 { margin:0; font-size:22px; font-weight:600; letter-spacing:.02em; } h2 { margin:0; font-size:14px; font-weight:500; }
    .eyebrow { color:var(--cyan); font-size:12px; letter-spacing:.08em; font-weight:700; }
    .subtitle,.hint,.mini-note,.footer-note,.muted { color:var(--muted); } .subtitle { margin-top:4px; }
    .badges { display:flex; flex-wrap:wrap; justify-content:flex-end; gap:6px; } .badge { border:1px solid var(--line); border-radius:999px; padding:4px 9px; color:var(--muted); background:rgba(17,27,46,.7); white-space:nowrap; } .badge strong { color:var(--text); font-weight:500; }
    .toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:10px 12px; margin-bottom:14px; border:1px solid var(--line); border-radius:10px; background:rgba(17,27,46,.88); }
    .toolbar label { color:var(--muted); } button,select { border:1px solid #3a4c6d; border-radius:7px; padding:6px 10px; color:var(--text); background:#16243d; cursor:pointer; font:inherit; } button:hover,button:focus-visible,select:focus-visible { background:#203454; outline:2px solid rgba(96,165,250,.45); outline-offset:1px; } input[type=range] { min-width:240px; accent-color:var(--cyan); }
    .status-chip { border:1px solid #3d6a80; border-radius:999px; padding:5px 9px; color:var(--muted); background:#102d42; font-size:12px; } .status-chip.good { color:var(--green); }
    .layout { display:grid; grid-template-columns:minmax(0,1.7fr) minmax(300px,.8fr); gap:14px; align-items:start; }
    .panel { background:linear-gradient(145deg,rgba(17,27,46,.96),rgba(15,23,42,.96)); border:1px solid var(--line); border-radius:12px; overflow:hidden; box-shadow:0 12px 34px rgba(0,0,0,.18); }
    .panel-head { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:10px 12px; border-bottom:1px solid var(--line); } .panel-head .small { color:var(--muted); font-size:12px; }
    .canvas-wrap { position:relative; background:#09111f; } canvas { display:block; width:100%; height:100%; } #scene-3d { height:min(69vh,700px); min-height:460px; cursor:grab; touch-action:none; } #scene-3d.dragging { cursor:grabbing; } .mini-canvas { height:255px; }
    .hint,.mini-note { padding:8px 12px 10px; border-top:1px solid var(--line); font-size:12px; }
    aside { display:grid; gap:14px; } .legend { padding:10px 12px 12px; display:grid; gap:7px; } .legend-row { display:flex; align-items:center; gap:8px; color:var(--muted); } .swatch { width:11px; height:11px; border-radius:50%; flex:0 0 auto; } .swatch.square { border-radius:3px; }
    .selection { white-space:pre-wrap; margin:0 12px 12px; min-height:76px; padding:8px 10px; border:1px solid var(--line); border-radius:8px; color:var(--muted); background:rgba(7,14,27,.6); } .selection strong { color:var(--text); }
    details { border-top:1px solid var(--line); } summary { padding:10px 12px; cursor:pointer; color:var(--text); } pre { white-space:pre-wrap; word-break:break-word; max-height:250px; overflow:auto; margin:0 12px 12px; padding:9px; border:1px solid #19374b; border-radius:8px; background:#071522; color:#b9d4e4; font-size:11px; }
    .metric-grid { display:grid; grid-template-columns:1fr 1fr; gap:7px; padding:0 12px 12px; } .metric { background:#0a1b2a; border:1px solid #1d3b50; border-radius:7px; padding:7px; } .metric span { display:block; color:var(--muted); font-size:11px; } .metric strong { display:block; color:var(--text); font-size:13px; word-break:break-word; }
    .footer-note { margin-top:12px; font-size:12px; } code { color:#b9d4e4; }
    @media (max-width:900px) { header { display:block; } .badges { justify-content:flex-start; margin-top:10px; } .layout { grid-template-columns:1fr; } #scene-3d { height:58vh; min-height:390px; } }
    @media (max-width:520px) { .app { padding:10px; } h1 { font-size:18px; } input[type=range] { min-width:160px; flex:1 1 160px; } #scene-3d { min-height:330px; } }
  </style>
</head>
<body id="chapter4-replay">
  <main class="app task7-shell">
    <header>
      <div><div class="eyebrow">CHAPTER 4 · TASK 7 · OFFLINE SYNCHRONOUS REPLAY</div><h1>第四章同步非墙钟实时回放</h1><div class="subtitle">Task 1 风格动态地图：左侧大型 3D Canvas，右上 X-Y，右中 X-Z；三张画布读取同一个 <code>currentFrame</code>。</div></div>
      <div class="badges" aria-label="运行摘要"><div class="badge"><strong>Canvas</strong> 三视图</div><div class="badge"><strong>同步、非墙钟实时</strong></div><div class="badge"><strong>只读</strong> 运行产物</div></div>
    </header>
    <section class="toolbar" aria-label="Task 7 回放控制">
      <button id="play-pause" type="button">播放</button><label for="playback-rate">墙钟倍速</label><select id="playback-rate" value="16" aria-label="墙钟播放倍率"><option value="1">1×</option><option value="4">4×</option><option value="8">8×</option><option value="16" selected>16×</option><option value="32">32×</option><option value="60">60×</option></select><input id="timeline" type="range" min="0" max="0" value="0" step="1" aria-label="同步仿真时间轴"><span id="time-label" class="status-chip">t=0.0 s</span><span id="frame-label" class="status-chip">帧 1 / 1</span><button id="reset-camera" type="button">恢复视角</button><button id="toggle-labels" type="button" aria-pressed="true">隐藏编号</button><button id="toggle-safety" type="button" aria-pressed="true">隐藏安全范围</button><button id="toggle-waypoints" type="button" aria-pressed="true">隐藏航点</button><span id="status-line" class="status-chip good">产物状态读取中</span>
    </section>
    <div class="layout">
      <section class="panel">
        <div class="panel-head"><h2>可拖动 3D 主视图（Task 1 布局）</h2><span class="small">相机状态与仿真帧解耦</span></div>
        <div class="canvas-wrap"><canvas id="scene-3d" aria-label="Task 7 可拖动三维动态回放"></canvas></div>
        <div class="hint">拖动旋转、滚轮缩放；暂停后可操作相机，继续播放不会重置相机。点击单位查看 ID、阵营、角色、平台、介质、坐标、存活状态和当前路线摘要。</div>
      </section>
      <aside>
        <section class="panel"><div class="panel-head"><h2>同步 X-Y 俯视图</h2><span class="small">共享 currentFrame</span></div><div class="canvas-wrap"><canvas id="view-xy" class="mini-canvas" aria-label="Task 7 X-Y 俯视动态回放"></canvas></div><div class="mini-note">实体、实体外 10 m 硬规划边界和实体外 200 m 软斥力范围保持不同语义。</div></section>
        <section class="panel"><div class="panel-head"><h2>同步 X-Z 侧视图</h2><span class="small">共享 currentFrame</span></div><div class="canvas-wrap"><canvas id="view-xz" class="mini-canvas" aria-label="Task 7 X-Z 侧视动态回放"></canvas></div><div class="mini-note">真实比例显示圆柱贯穿高度、水面 z=0、路线和单位轨迹。</div></section>
        <section class="panel"><div class="panel-head"><h2>选择、图例与审计</h2><span id="snapshot-label" class="small">snapshot —</span></div>
          <div class="legend" aria-label="Task 7 动态图例"><div class="legend-row"><i class="swatch" style="background:#35d4d4"></i>我方侦察兵</div><div class="legend-row"><i class="swatch" style="background:#60a5fa"></i>我方 UAV 打击兵</div><div class="legend-row"><i class="swatch" style="background:#5ee28c"></i>我方 USV 打击兵</div><div class="legend-row"><i class="swatch" style="background:#ffad5c"></i>敌方 UAV 目标</div><div class="legend-row"><i class="swatch" style="background:#ff7186"></i>敌方 USV 目标</div><div class="legend-row"><i class="swatch square" style="background:rgba(247,210,106,.45);border:1px solid #f7d26a"></i>圆柱实体</div><div class="legend-row"><i class="swatch square" style="background:rgba(255,189,105,.16);border:1px dashed #ffbd69"></i>实体外 10 m 硬规划边界</div><div class="legend-row"><i class="swatch square" style="background:rgba(138,180,248,.08);border:1px dashed #8ab4f8"></i>实体外 200 m 软斥力范围</div><div class="legend-row"><i class="swatch" style="background:#60a5fa"></i>低多边形 UAV 机体（明暗分面）</div><div class="legend-row"><i class="swatch" style="background:#5ee28c"></i>低多边形 USV 船体（明暗分面）</div><div class="legend-row"><i class="swatch" style="background:#7ce3a1"></i>A* 原始路线／真实轨迹</div><div class="legend-row"><i class="swatch" style="background:#facc15"></i>普通打击兵—敌方目标有效碰撞／冲击波</div></div>
          <div id="selection" class="selection" aria-live="polite">点击 3D 画布中的单位查看当前帧信息。</div>
          <div class="metric-grid"><div class="metric"><span>终止状态（运行终止）</span><strong id="termination-label">—</strong></div><div class="metric"><span>当前事件</span><strong id="event-label">无</strong></div><div class="metric"><span>路线记录</span><strong id="route-count">—</strong></div><div class="metric"><span>事件记录</span><strong id="event-count">—</strong></div></div>
          <details open><summary>路线/轨迹审计（含当前航点）</summary><pre id="route-audit">—</pre></details><details><summary>同步与产物审计</summary><pre id="artifact-audit">—</pre></details>
        </section>
      </aside>
    </div>
    <div class="footer-note">同一仿真时刻冻结一次快照 → 同批路线完成 → 统一应用 → 推进 0.1 s；规划墙钟耗时只进入 diagnostics.json，不改变仿真时间或 <code>T_all</code>。页面仅观察真实 RunTrace/manifest 产物。</div>
  </main>
  <script id="task7-replay-data" type="application/json">__TASK7_DATA__</script>
  <script>
  (() => {
    "use strict";
    const data = JSON.parse(document.getElementById("task7-replay-data").textContent);
    const scene3d = document.getElementById("scene-3d"), canvasXY = document.getElementById("view-xy"), canvasXZ = document.getElementById("view-xz");
    const playButton = document.getElementById("play-pause"), playbackRate = document.getElementById("playback-rate"), timeline = document.getElementById("timeline"), timeLabel = document.getElementById("time-label"), frameLabel = document.getElementById("frame-label"), statusLine = document.getElementById("status-line");
    const selection = document.getElementById("selection"), routeAudit = document.getElementById("route-audit"), artifactAudit = document.getElementById("artifact-audit"), snapshotLabel = document.getElementById("snapshot-label"), waypointToggle = document.getElementById("toggle-waypoints");
    const terminationLabel = document.getElementById("termination-label"), eventLabel = document.getElementById("event-label"), routeCount = document.getElementById("route-count"), eventCount = document.getElementById("event-count");
    const mapBounds = data.map_bounds_m.map(axis => axis.map(Number)), MAP_PAD = 30, EPSILON = 1e-9;
    const colors = { friendlyScout:"#35d4d4", friendlyUav:"#60a5fa", friendlyUsv:"#5ee28c", enemyUav:"#ffad5c", enemyUsv:"#ff7186", obstacle:"#f7d26a", hard:"#ffbd69", soft:"#8ab4f8", route:"#7ce3a1", estimate:"#facc15", event:"#facc15", invalid:"#ff7186", grid:"#263854", axis:"#4d708c", text:"#dbe7fb", muted:"#8da2c2", water:"#2d78a6" };
    const collisionFadeFrames = Number(data.fade_frame_count || 8);
    const DIRECTION_DISPLAY_LENGTH_M = 110, VELOCITY_ARROW_DISPLAY_LENGTH_M = 140, VELOCITY_ARROW_MIN_SPEED_MPS = 0.05, VECTOR_ARROW_MIN_LENGTH_PX = 10, VECTOR_ARROW_MAX_LENGTH_PX = 34;
    const cameraState = { yaw:-0.72, pitch:-0.52, zoom:1, dragging:false };
    const DEFAULT_CAMERA = { yaw:-0.72, pitch:-0.52, zoom:1 };
    const playbackRates = Array.isArray(data.playback_rates) ? data.playback_rates.map(Number).filter(rate => Number.isFinite(rate) && rate > 0) : [];
    const allowedPlaybackRates = playbackRates.length ? playbackRates : [1,4,8,16,32,60];
    const defaultPlaybackRate = allowedPlaybackRates.includes(Number(data.default_playback_rate)) ? Number(data.default_playback_rate) : 16;
    let frameIndex = 0, selectedUnitId = null, playbackHandle = null, playbackAnchorWallMs = null, playbackAnchorSimulationS = 0, currentPlaybackRate = defaultPlaybackRate;

    function currentFrame() { return data.frames[frameIndex] || data.frames[0]; }
    function clamp(value, low, high) { return Math.max(low, Math.min(high, value)); }
    function rgba(hex, alpha) { const value = hex.replace("#", ""); return `rgba(${parseInt(value.slice(0,2),16)},${parseInt(value.slice(2,4),16)},${parseInt(value.slice(4,6),16)},${alpha})`; }
    function resizeCanvas(canvas) { const rect = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2), width = Math.max(1, Math.round(rect.width)), height = Math.max(1, Math.round(rect.height)); const physicalWidth = Math.max(1, Math.round(width * dpr)), physicalHeight = Math.max(1, Math.round(height * dpr)); if (canvas.width !== physicalWidth || canvas.height !== physicalHeight) { canvas.width = physicalWidth; canvas.height = physicalHeight; } const ctx = canvas.getContext("2d"); ctx.setTransform(dpr,0,0,dpr,0,0); return { ctx, width, height }; }
    function line(ctx, points, color, width = 1, dash = []) { if (points.length < 2) return; ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(points[0].x, points[0].y); points.slice(1).forEach(point => ctx.lineTo(point.x, point.y)); ctx.stroke(); ctx.restore(); }
    function polygon(ctx, points, fill, stroke = null, width = 1) { if (!points.length) return; ctx.save(); ctx.beginPath(); ctx.moveTo(points[0].x, points[0].y); points.slice(1).forEach(point => ctx.lineTo(point.x, point.y)); ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); } ctx.restore(); }
    function worldCenter() { return { x:(mapBounds[0][0]+mapBounds[0][1])/2, y:(mapBounds[1][0]+mapBounds[1][1])/2, z:(mapBounds[2][0]+mapBounds[2][1])/2 }; }
    function project3d(point, width, height) { const center = worldCenter(), x = Number(point[0]) - center.x, y = Number(point[1]) - center.y, z = Number(point[2]) - center.z, cy = Math.cos(cameraState.yaw), sy = Math.sin(cameraState.yaw), x1 = cy*x - sy*y, y1 = sy*x + cy*y, cp = Math.cos(cameraState.pitch), sp = Math.sin(cameraState.pitch), y2 = cp*y1 - sp*z, depth = sp*y1 + cp*z, scale = Math.min(width,height) * 0.00023 * cameraState.zoom; return { x:width/2+x1*scale, y:height/2-y2*scale, depth }; }
    function xyProject(point, width, height) { const spanX = mapBounds[0][1]-mapBounds[0][0], spanY = mapBounds[1][1]-mapBounds[1][0], scale = Math.min((width-MAP_PAD*2)/spanX,(height-MAP_PAD*2)/spanY); return { x:MAP_PAD+(Number(point[0])-mapBounds[0][0])*scale, y:height-MAP_PAD-(Number(point[1])-mapBounds[1][0])*scale }; }
    function xzProject(point, width, height) { const left=36, right=width-12, top=28, bottom=height-26, spanX=mapBounds[0][1]-mapBounds[0][0], spanZ=mapBounds[2][1]-mapBounds[2][0], scale=Math.min((right-left)/spanX,(bottom-top)/spanZ), plotW=spanX*scale, plotH=spanZ*scale, xOffset=(right-left-plotW)/2, yOffset=(bottom-top-plotH)/2; return { x:left+xOffset+(Number(point[0])-mapBounds[0][0])*scale, y:bottom-yOffset-(Number(point[1])-mapBounds[2][0])*scale }; }
    function projector(canvas, mode) { return mode === "3d" ? (point => project3d(point, canvas.clientWidth || canvas.width, canvas.clientHeight || canvas.height)) : mode === "xy" ? (point => xyProject(point, canvas.clientWidth || canvas.width, canvas.clientHeight || canvas.height)) : (point => xzProject(point, canvas.clientWidth || canvas.width, canvas.clientHeight || canvas.height)); }
    const UAV_MESH = {
      vertices: [[45,0,0],[15,22,12],[5,25,-8],[-35,18,-10],[-42,14,10],[15,-22,12],[5,-25,-8],[-35,-18,-10],[-42,-14,10],[-15,65,0],[-15,-65,0],[-32,0,38]],
      faces: [[0,1,2],[0,2,6],[0,6,5],[0,5,1],[1,4,3,2],[5,6,7,8],[1,5,8,4],[2,3,7,6],[9,1,3],[9,3,4],[10,5,6],[10,6,7],[4,8,11],[8,7,11],[7,3,11],[3,4,11]],
    };
    const USV_MESH = {
      vertices: [[48,0,0],[14,28,9],[-30,30,10],[-42,24,-10],[-20,12,-21],[24,0,-16],[14,-28,9],[-30,-30,10],[-42,-24,-10],[-20,-12,-21],[4,13,14],[-14,12,28],[-22,12,16],[4,-13,14],[-14,-12,28],[-22,-12,16]],
      faces: [[0,1,4,5],[0,5,9,6],[1,2,3,4],[6,9,8,7],[4,3,8,9],[1,6,7,2],[1,10,11,12,2],[6,7,15,14,13],[10,13,14,11],[12,11,14,15],[2,12,15,7],[1,2,7,6]],
    };
    const MESH_MIN_SCREEN_SIZE_PX = 9;
    const MESH_MAX_SCREEN_SCALE = 12;
    const MESH_LIGHT_DIRECTION = [0.45,-0.55,0.9];
    function normalize3(value) { const vector=value.map(Number), magnitude=Math.hypot(vector[0],vector[1],vector[2]); return vector.every(Number.isFinite)&&magnitude>EPSILON?vector.map(item=>item/magnitude):[0,0,1]; }
    function quaternion4(raw) { if(!Array.isArray(raw)||raw.length!==4)return [1,0,0,0]; const values=raw.map(Number), norm=Math.hypot(...values); return values.every(Number.isFinite)&&norm>EPSILON?values.map(value=>value/norm):[1,0,0,0]; }
    function rotateByQuaternion(vector,quaternion) { const [qw,qx,qy,qz]=quaternion,[vx,vy,vz]=vector; return [(1-2*(qy*qy+qz*qz))*vx+2*(qx*qy-qw*qz)*vy+2*(qx*qz+qw*qy)*vz,2*(qx*qy+qw*qz)*vx+(1-2*(qx*qx+qz*qz))*vy+2*(qy*qz-qw*qx)*vz,2*(qx*qz-qw*qy)*vx+2*(qy*qz+qw*qx)*vy+(1-2*(qx*qx+qy*qy))*vz]; }
    function rotateByPsi(vector,psi) { const cosine=Math.cos(psi),sine=Math.sin(psi); return [cosine*vector[0]-sine*vector[1],sine*vector[0]+cosine*vector[1],vector[2]]; }
    function buildWorldMesh(unit) { const topology=unit.platform==="uav"?UAV_MESH:USV_MESH,position=unit.position_m.map(Number),orientation=unit.orientation||{}; let rotate=vector=>vector; if(unit.platform==="uav")rotate=vector=>rotateByQuaternion(vector,quaternion4(orientation.quaternion_wb)); if(unit.platform==="usv"){const psi=Number(orientation.psi_rad);rotate=vector=>rotateByPsi(vector,Number.isFinite(psi)?psi:0);} return {unit_id:unit.unit_id,platform:unit.platform,base_color:unitColor(unit),vertices:topology.vertices.map(vertex=>{const rotated=rotate(vertex);return position.map((value,index)=>value+rotated[index]);}),faces:topology.faces}; }
    function buildWorldMeshes() { const meshes=new Map();unitList().forEach(unit=>meshes.set(unit.unit_id,buildWorldMesh(unit)));return meshes; }
    function subtract3(a,b) { return [a[0]-b[0],a[1]-b[1],a[2]-b[2]]; }
    function cross3(a,b) { return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]; }
    function dot3(a,b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
    function faceBrightness(mesh,face) { if(face.length<3)return .68; const a=mesh.vertices[face[0]],b=mesh.vertices[face[1]],c=mesh.vertices[face[2]],normal=normalize3(cross3(subtract3(b,a),subtract3(c,a))); return clamp(.62+.34*dot3(normal,MESH_LIGHT_DIRECTION),.34,1.04); }
    function meshFaceColor(hex,brightness) { const value=hex.replace("#",""),factor=Number(brightness),red=Math.round(clamp(parseInt(value.slice(0,2),16)*factor,0,255)),green=Math.round(clamp(parseInt(value.slice(2,4),16)*factor,0,255)),blue=Math.round(clamp(parseInt(value.slice(4,6),16)*factor,0,255)); return `rgb(${red},${green},${blue})`; }
    function projectMesh(mesh,canvas,mode) { const project=projector(canvas,mode),projected=mesh.vertices.map(project),center=project(mesh.vertices.reduce((sum,point)=>sum.map((value,index)=>value+point[index]),[0,0,0]).map(value=>value/mesh.vertices.length)); let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;projected.forEach(point=>{minX=Math.min(minX,point.x);maxX=Math.max(maxX,point.x);minY=Math.min(minY,point.y);maxY=Math.max(maxY,point.y);}); const scale=Math.min(MESH_MAX_SCREEN_SCALE,Math.max(1,MESH_MIN_SCREEN_SIZE_PX/Math.max(maxX-minX,1),MESH_MIN_SCREEN_SIZE_PX/Math.max(maxY-minY,1))),visible=projected.map(point=>({x:center.x+(point.x-center.x)*scale,y:center.y+(point.y-center.y)*scale,depth:Number(point.depth||0)})); return mesh.faces.map((indices,faceIndex)=>({faceIndex,points:indices.map(index=>visible[index]),depth:indices.reduce((sum,index)=>sum+visible[index].depth,0)/indices.length,fill:meshFaceColor(mesh.base_color,faceBrightness(mesh,indices))})).sort((a,b)=>a.depth-b.depth||a.faceIndex-b.faceIndex); }
    function drawMesh(ctx,canvas,mode,unit,mesh,selected) { const faces=projectMesh(mesh,canvas,mode),allPoints=[];faces.forEach(face=>{face.points.forEach(point=>allPoints.push(point));polygon(ctx,face.points,face.fill,rgba(mesh.base_color,.88),.75);});if(selected){const minX=Math.min(...allPoints.map(point=>point.x)),maxX=Math.max(...allPoints.map(point=>point.x)),minY=Math.min(...allPoints.map(point=>point.y)),maxY=Math.max(...allPoints.map(point=>point.y)),centerX=(minX+maxX)/2,centerY=(minY+maxY)/2,radius=Math.max(10,(maxX-minX)/2+5,(maxY-minY)/2+5);ctx.save();ctx.strokeStyle=colors.text;ctx.lineWidth=2;ctx.setLineDash([4,3]);ctx.beginPath();ctx.arc(centerX,centerY,radius,0,Math.PI*2);ctx.stroke();ctx.restore();} }
    function unitColor(unit) { if (unit.side === "enemy") return unit.platform === "uav" ? colors.enemyUav : colors.enemyUsv; if (unit.role === "scout") return colors.friendlyScout; return unit.platform === "uav" ? colors.friendlyUav : colors.friendlyUsv; }
    function unitList(frame = currentFrame()) { return frame.units || []; }
    function unitById(unitId, frame = currentFrame()) { return unitList(frame).find(unit => unit.unit_id === unitId) || null; }
    function routePoints(route) { return route && (route.waypoints_m || route.raw_waypoints_m) || []; }
    function routeFor(unitId, frame = currentFrame()) { if (frame.routes && frame.routes[unitId]) return frame.routes[unitId]; const candidates = data.routes.filter(route => route.owner_id === unitId && Number(route.planned_at_s) <= Number(frame.time_s)+EPSILON && route.success); return candidates.length ? candidates[candidates.length-1] : null; }
    function history(unitId) { const points=[]; data.frames.slice(0,frameIndex+1).forEach(frame => { const unit=unitById(unitId,frame); if (unit && Array.isArray(unit.position_m)) points.push(unit.position_m); }); return points; }
    function drawProjectedPath(ctx, points, canvas, mode, color, width, dash=[]) { const project=projector(canvas,mode); line(ctx,points.map(project),color,width,dash); }
    function drawGrid3d(ctx,width,height) { const z=mapBounds[2][0]; for (let value=mapBounds[0][0]; value<=mapBounds[0][1]+EPSILON; value+=500) drawProjectedPath(ctx,[[value,mapBounds[1][0],z],[value,mapBounds[1][1],z]],scene3d,"3d",rgba(colors.grid,.65),1); for (let value=mapBounds[1][0]; value<=mapBounds[1][1]+EPSILON; value+=500) drawProjectedPath(ctx,[[mapBounds[0][0],value,z],[mapBounds[0][1],value,z]],scene3d,"3d",rgba(colors.grid,.65),1); }
    function drawAxes3d(ctx,width,height) { const origin=[mapBounds[0][0],mapBounds[1][0],mapBounds[2][0]], x=[mapBounds[0][1],mapBounds[1][0],mapBounds[2][0]], y=[mapBounds[0][0],mapBounds[1][1],mapBounds[2][0]], z=[mapBounds[0][0],mapBounds[1][0],mapBounds[2][1]]; const p=projector(scene3d,"3d"); line(ctx,[p(origin),p(x)],"#e67e22",1.4); line(ctx,[p(origin),p(y)],"#4ade80",1.4); line(ctx,[p(origin),p(z)],"#60a5fa",1.4); ctx.save(); ctx.fillStyle=colors.text; ctx.font="12px Segoe UI,Microsoft YaHei,sans-serif"; [ [x,"X"],[y,"Y"],[z,"Z"] ].forEach(item => { const point=p(item[0]); ctx.fillText(item[1],point.x+4,point.y); }); ctx.restore(); }
    function ring3d(obstacle,radius,z,width,height) { const points=[]; for (let index=0; index<=32; index+=1) { const angle=2*Math.PI*index/32; points.push(project3d([obstacle.center_xy_m[0]+radius*Math.cos(angle),obstacle.center_xy_m[1]+radius*Math.sin(angle),z],width,height)); } return points; }
    function drawEntity3d(ctx,obstacle,width,height) { const segments=28, bottom=[], top=[]; for(let index=0;index<segments;index+=1){const a=2*Math.PI*index/segments;bottom.push(project3d([obstacle.center_xy_m[0]+obstacle.radius_m*Math.cos(a),obstacle.center_xy_m[1]+obstacle.radius_m*Math.sin(a),obstacle.z_min_m],width,height));top.push(project3d([obstacle.center_xy_m[0]+obstacle.radius_m*Math.cos(a),obstacle.center_xy_m[1]+obstacle.radius_m*Math.sin(a),obstacle.z_max_m],width,height));} for(let index=0;index<segments;index+=1){const next=(index+1)%segments;polygon(ctx,[bottom[index],bottom[next],top[next],top[index]],"rgba(247,210,106,.28)","rgba(118,80,27,.55)",.7);} polygon(ctx,top,"rgba(247,210,106,.48)","#f7d26a",1.2); }
    function drawObstacles3d(ctx,width,height) { data.obstacles.forEach(obstacle => { drawEntity3d(ctx,obstacle,width,height); if (document.getElementById("toggle-safety").getAttribute("aria-pressed") === "true") { line(ctx,ring3d(obstacle,obstacle.radius_m+Number(data.hard_clearance_m),0,width,height),rgba(colors.hard,.9),1.4,[6,4]); line(ctx,ring3d(obstacle,obstacle.radius_m+Number(data.repulsion_range_m),0,width,height),rgba(colors.soft,.55),1,[2,6]); } }); }
    function obstacleRangesXY(ctx,width,height) { const showSafety=document.getElementById("toggle-safety").getAttribute("aria-pressed")==="true", scale=Math.min((width-MAP_PAD*2)/(mapBounds[0][1]-mapBounds[0][0]),(height-MAP_PAD*2)/(mapBounds[1][1]-mapBounds[1][0])); data.obstacles.forEach(obstacle=>{const center=xyProject([obstacle.center_xy_m[0],obstacle.center_xy_m[1]],width,height); const drawRange=(radius,stroke,fill,dash)=>{ctx.save();ctx.beginPath();ctx.arc(center.x,center.y,radius*scale,0,Math.PI*2);if(fill){ctx.fillStyle=fill;ctx.fill();}ctx.strokeStyle=stroke;ctx.lineWidth=dash.length?1.2:1.6;ctx.setLineDash(dash);ctx.stroke();ctx.restore();};if(showSafety)drawRange(obstacle.radius_m+Number(data.repulsion_range_m),rgba(colors.soft,.7),null,[3,6]);if(showSafety)drawRange(obstacle.radius_m+Number(data.hard_clearance_m),rgba(colors.hard,.95),"rgba(255,189,105,.08)",[6,4]);drawRange(obstacle.radius_m,rgba(colors.obstacle,.98),"rgba(247,210,106,.30)",[]);if(document.getElementById("toggle-labels").getAttribute("aria-pressed")==="true"){ctx.fillStyle=colors.text;ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(obstacle.id,center.x+5,center.y-5);}}); }
    function obstacleRangesXZ(ctx,width,height) { const showSafety=document.getElementById("toggle-safety").getAttribute("aria-pressed")==="true", project=point=>xzProject(point,width,height); data.obstacles.forEach(obstacle=>{const drawRange=(radius,stroke,fill,dash)=>{const left=project([obstacle.center_xy_m[0]-radius,obstacle.z_max_m]),right=project([obstacle.center_xy_m[0]+radius,obstacle.z_min_m]);ctx.save();ctx.fillStyle=fill;ctx.strokeStyle=stroke;ctx.lineWidth=1.1;ctx.setLineDash(dash);ctx.fillRect(left.x,left.y,right.x-left.x,right.y-left.y);ctx.strokeRect(left.x,left.y,right.x-left.x,right.y-left.y);ctx.restore();};if(showSafety)drawRange(obstacle.radius_m+Number(data.repulsion_range_m),rgba(colors.soft,.6),"rgba(138,180,248,.035)",[3,6]);if(showSafety)drawRange(obstacle.radius_m+Number(data.hard_clearance_m),rgba(colors.hard,.88),"rgba(255,189,105,.07)",[6,4]);drawRange(obstacle.radius_m,rgba(colors.obstacle,.98),"rgba(247,210,106,.28)",[]);}); }
    function drawUnit(ctx,canvas,mode,unit,alpha=1,meshes=new Map()) { const project=projector(canvas,mode), point=project(unit.position_m), selected=selectedUnitId===unit.unit_id, mesh=meshes.get(unit.unit_id); if(!Number.isFinite(point.x)||!Number.isFinite(point.y)||alpha<=0||!mesh)return; ctx.save();ctx.globalAlpha=alpha;drawMesh(ctx,canvas,mode,unit,mesh,selected);if(document.getElementById("toggle-labels").getAttribute("aria-pressed")==="true"){ctx.fillStyle=colors.text;ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(unit.unit_id,point.x+7,point.y-6);}ctx.restore(); }
    function drawWaypointMarkers(ctx,canvas,mode) { if(!waypointToggle || waypointToggle.getAttribute("aria-pressed")!=="true")return; const project=projector(canvas,mode), labels=document.getElementById("toggle-labels").getAttribute("aria-pressed")!=="false"; unitList().forEach(unit=>{const route=routeFor(unit.unit_id),points=routePoints(route);if(!route||!points.length)return;const rawIndex=Number(route.waypoint_index),currentIndex=Number.isFinite(rawIndex)?Math.max(0,Math.floor(rawIndex)):0;points.forEach((waypoint,index)=>{const point=project(waypoint);if(!Number.isFinite(point.x)||!Number.isFinite(point.y))return;ctx.save();if(index<currentIndex){ctx.fillStyle=rgba(colors.route,.82);ctx.beginPath();ctx.arc(point.x,point.y,3,0,Math.PI*2);ctx.fill();}else if(index===currentIndex){const size=7;ctx.fillStyle=colors.estimate;ctx.strokeStyle=colors.text;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(point.x,point.y-size);ctx.lineTo(point.x+size,point.y);ctx.lineTo(point.x,point.y+size);ctx.lineTo(point.x-size,point.y);ctx.lineTo(point.x,point.y-size);ctx.closePath();ctx.fill();ctx.save();ctx.strokeStyle=colors.estimate;ctx.lineWidth=1.5;ctx.setLineDash([4,3]);ctx.beginPath();ctx.arc(point.x,point.y,10,0,Math.PI*2);ctx.stroke();ctx.restore();if(labels){ctx.fillStyle=colors.text;ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText("下一航点",point.x+9,point.y-8);}}else{ctx.strokeStyle=rgba(colors.route,.82);ctx.lineWidth=1.4;ctx.setLineDash([]);ctx.beginPath();ctx.arc(point.x,point.y,3,0,Math.PI*2);ctx.stroke();}ctx.restore();});}); }
    function collisionEvents() { return (data.events||[]).filter(event=>event.effective && event.code==="collision"); }
    function visualAlpha(unit) { return unit.alive ? 1 : 0; }
    function drawTrailsAndRoutes(ctx,canvas,mode) { unitList().forEach(unit=>{const trail=history(unit.unit_id);if(trail.length>1)drawProjectedPath(ctx,trail,canvas,mode,rgba(unitColor(unit),.34),1.5);const route=routeFor(unit.unit_id);const points=routePoints(route);if(points.length>1)drawProjectedPath(ctx,points,canvas,mode,colors.route,2,[6,4]);}); }
    function drawEstimates(ctx,canvas,mode) { const project=projector(canvas,mode);Object.values(currentFrame().estimates||{}).forEach(estimate=>{if(!estimate.valid)return;const point=project(estimate.position_m);ctx.save();ctx.strokeStyle=rgba(colors.estimate,.92);ctx.lineWidth=1.4;ctx.setLineDash([3,3]);ctx.beginPath();ctx.arc(point.x,point.y,7,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(point.x-9,point.y);ctx.lineTo(point.x+9,point.y);ctx.moveTo(point.x,point.y-9);ctx.lineTo(point.x,point.y+9);ctx.stroke();ctx.fillStyle=colors.estimate;ctx.font="9px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(`${estimate.target_id} 估计`,point.x+9,point.y+10);ctx.restore();}); }
    function drawEvents(ctx,canvas,mode) { const project=projector(canvas,mode);(data.events||[]).forEach(event=>{const index=Number(event.frame_index),delta=frameIndex-index;if(event.effective && event.code==="collision" && delta>=0 && delta<=collisionFadeFrames){const point=project(event.position_m),fraction=delta/collisionFadeFrames;ctx.save();ctx.globalAlpha=1-fraction;ctx.strokeStyle=colors.event;ctx.lineWidth=2;ctx.beginPath();ctx.arc(point.x,point.y,10+30*fraction,0,Math.PI*2);ctx.stroke();ctx.restore();}if(!event.effective && delta===0){const point=project(event.position_m);ctx.save();ctx.strokeStyle=colors.invalid;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(point.x-7,point.y-7);ctx.lineTo(point.x+7,point.y+7);ctx.moveTo(point.x+7,point.y-7);ctx.lineTo(point.x-7,point.y+7);ctx.stroke();ctx.fillStyle=colors.invalid;ctx.font="9px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(`${event.code} · ${event.friendly_id}`,point.x+9,point.y-7);ctx.restore();}}); }
    function drawAxisFrame(ctx,width,height,mode) { ctx.save();ctx.strokeStyle=rgba(colors.grid,.95);ctx.lineWidth=1;if(mode==="xy"){ctx.strokeRect(MAP_PAD,MAP_PAD,width-MAP_PAD*2,height-MAP_PAD*2);for(let value=0;value<=3000;value+=500){const a=xyProject([value,0],width,height),b=xyProject([value,3000],width,height),c=xyProject([0,value],width,height),d=xyProject([3000,value],width,height);line(ctx,[a,b],rgba(colors.grid,.6),.8);line(ctx,[c,d],rgba(colors.grid,.6),.8);}ctx.fillStyle=colors.muted;ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText("x / m",width-48,height-9);ctx.fillText("y / m",5,34);}else{const left=36,right=width-12,top=28,bottom=height-26;ctx.strokeRect(left,top,right-left,bottom-top);[-200,-100,0,100,200,300].forEach(z=>{const a=xzProject([0,z],width,height),b=xzProject([3000,z],width,height);line(ctx,[a,b],rgba(colors.grid,.58),z===0?1.5:.8);ctx.fillStyle=colors.muted;ctx.fillText(String(z),5,a.y+3);});for(let x=0;x<=3000;x+=500){const a=xzProject([x,-200],width,height),b=xzProject([x,300],width,height);line(ctx,[a,b],rgba(colors.grid,.5),.8);ctx.fillStyle=colors.muted;ctx.fillText(String(x),a.x-10,bottom+13);}const waterA=xzProject([0,Number(data.water_surface_z_m)],width,height),waterB=xzProject([3000,Number(data.water_surface_z_m)],width,height);line(ctx,[waterA,waterB],rgba("#8be9ff",.95),2,[6,4]);ctx.fillStyle="#a8efff";ctx.fillText("水面 z=0",right-50,waterA.y-5);ctx.fillText("x / m",width-48,height-9);ctx.fillText("z / m",5,34);}ctx.restore(); }
    function draw3d(meshes) { const {ctx,width,height}=resizeCanvas(scene3d);ctx.clearRect(0,0,width,height);ctx.fillStyle="#09111f";ctx.fillRect(0,0,width,height);const water=[ [mapBounds[0][0],mapBounds[1][0],0],[mapBounds[0][1],mapBounds[1][0],0],[mapBounds[0][1],mapBounds[1][1],0],[mapBounds[0][0],mapBounds[1][1],0] ];polygon(ctx,water.map(point=>project3d(point,width,height)),"rgba(45,120,166,.17)","rgba(139,220,242,.48)",1);drawGrid3d(ctx,width,height);drawAxes3d(ctx,width,height);drawObstacles3d(ctx,width,height);drawTrailsAndRoutes(ctx,scene3d,"3d");drawEstimates(ctx,scene3d,"3d");drawEvents(ctx,scene3d,"3d");unitList().slice().sort((a,b)=>project3d(a.position_m,width,height).depth-project3d(b.position_m,width,height).depth).forEach(unit=>drawUnit(ctx,scene3d,"3d",unit,visualAlpha(unit),meshes));drawWaypointMarkers(ctx,scene3d,"3d");ctx.fillStyle=colors.muted;ctx.font="12px Segoe UI,Microsoft YaHei,sans-serif";ctx.fillText(`yaw ${(cameraState.yaw*180/Math.PI).toFixed(0)}° / pitch ${(cameraState.pitch*180/Math.PI).toFixed(0)}°`,12,20); }
    function drawXY(meshes) { const {ctx,width,height}=resizeCanvas(canvasXY);ctx.clearRect(0,0,width,height);ctx.fillStyle="#09111f";ctx.fillRect(0,0,width,height);drawAxisFrame(ctx,width,height,"xy");obstacleRangesXY(ctx,width,height);drawTrailsAndRoutes(ctx,canvasXY,"xy");drawEstimates(ctx,canvasXY,"xy");drawEvents(ctx,canvasXY,"xy");unitList().forEach(unit=>drawUnit(ctx,canvasXY,"xy",unit,visualAlpha(unit),meshes));drawWaypointMarkers(ctx,canvasXY,"xy"); }
    function drawXZ(meshes) { const {ctx,width,height}=resizeCanvas(canvasXZ);ctx.clearRect(0,0,width,height);ctx.fillStyle="#09111f";ctx.fillRect(0,0,width,height);drawAxisFrame(ctx,width,height,"xz");obstacleRangesXZ(ctx,width,height);drawTrailsAndRoutes(ctx,canvasXZ,"xz");drawEstimates(ctx,canvasXZ,"xz");drawEvents(ctx,canvasXZ,"xz");unitList().forEach(unit=>drawUnit(ctx,canvasXZ,"xz",unit,visualAlpha(unit),meshes));drawWaypointMarkers(ctx,canvasXZ,"xz"); }
    function drawAll() { const meshes=buildWorldMeshes();draw3d(meshes);drawXY(meshes);drawXZ(meshes); }
    function roleLabel(unit) { return unit.role==="scout"?"侦察兵":unit.role==="striker"?"打击兵":"目标"; }
    function sideLabel(unit) { return unit.side==="friendly"?"我方":"敌方"; }
    function showSelection(unit) { if(!unit){selection.textContent="点击 3D 画布中的单位查看当前帧信息。";return;}const route=routeFor(unit.unit_id),assignments=currentFrame().assignments||{},assignment=Object.entries(assignments.group_targets||{}).find(item=>item[0]===unit.group_id);const routeText=route?`${route.mode||"astar"} → ${route.target_id||"—"}；航点 ${Number(route.waypoint_index||0)+1}/${routePoints(route).length}`:"当前帧无已应用路线";selection.textContent=`${unit.unit_id}\n${sideLabel(unit)} · ${roleLabel(unit)} · ${String(unit.platform).toUpperCase()} · ${unit.medium}\n坐标：(${unit.position_m.map(value=>Number(value).toFixed(2)).join(", ")}) m\n存活：${unit.alive?"是":"否"} · 编组：${unit.group_id||"—"}\n任务：${assignment?assignment[0]+" → "+assignment[1]:"—"}\n路线：${routeText}`; }
    function selectNearest(clientX,clientY) { const rect=scene3d.getBoundingClientRect(), scaleX=(scene3d.clientWidth||scene3d.width)/rect.width, scaleY=(scene3d.clientHeight||scene3d.height)/rect.height, x=(clientX-rect.left)*scaleX, y=(clientY-rect.top)*scaleY;let nearest=null,distance=20;unitList().forEach(unit=>{const point=project3d(unit.position_m,scene3d.clientWidth||scene3d.width,scene3d.clientHeight||scene3d.height),d=Math.hypot(point.x-x,point.y-y);if(d<distance){distance=d;nearest=unit;}});selectedUnitId=nearest?nearest.unit_id:null;showSelection(nearest);drawAll();}
    function updateAudit() { const frame=currentFrame(), result=data.result||{}, currentWaypoints={};unitList().forEach(unit=>{const route=routeFor(unit.unit_id);currentWaypoints[unit.unit_id]=route&&routePoints(route)[Number(route.waypoint_index||0)]||null;});timeline.max=String(Math.max(0,data.frames.length-1));timeline.value=String(frameIndex);timeLabel.textContent=`t=${Number(frame.time_s).toFixed(1)} s`;frameLabel.textContent=`帧 ${frameIndex+1} / ${data.frames.length}`;snapshotLabel.textContent=`snapshot ${frame.snapshot_id||"—"}`;terminationLabel.textContent=result.termination||"—";const currentEvents=frame.events||[];eventLabel.textContent=currentEvents.length?currentEvents.map(event=>event.effective?"有效碰撞":event.code).join("、"):"无";routeCount.textContent=String(data.routes.length);eventCount.textContent=String(data.events.length);statusLine.textContent=`${result.termination||"unknown"} · ${data.frames.length} 帧`;routeAudit.textContent=JSON.stringify({time_s:frame.time_s,snapshot_id:frame.snapshot_id,routes:frame.routes||{},trajectory_units:unitList().map(unit=>unit.unit_id),current_waypoints:currentWaypoints},null,2);artifactAudit.textContent=JSON.stringify({contract:data.replay_contract,fade_frame_count:data.fade_frame_count,hard_clearance_m:data.hard_clearance_m,repulsion_range_m:data.repulsion_range_m,termination:result.termination,remaining_targets:result.remaining_targets||[],diagnostics:data.diagnostics||[]},null,2);}
    function render() { updateAudit();drawAll();if(selectedUnitId)showSelection(unitById(selectedUnitId)); }
    function stopPlayback() { if(playbackHandle!==null){window.cancelAnimationFrame(playbackHandle);playbackHandle=null;}playButton.textContent="播放"; }
    function reanchorPlayback(now) { playbackAnchorWallMs=Number(now); playbackAnchorSimulationS=Number(currentFrame().time_s); }
    function frameAtOrBefore(targetSimulationS) { let low=frameIndex,high=data.frames.length;while(low<high){const middle=Math.floor((low+high)/2);if(Number(data.frames[middle].time_s)<=targetSimulationS+EPSILON)low=middle+1;else high=middle;}return Math.max(frameIndex,low-1); }
    function playbackTick(now) { if(playbackHandle===null)return;const wallDeltaS=Math.max(0,(Number(now)-playbackAnchorWallMs)/1000);const targetSimulationS=playbackAnchorSimulationS+wallDeltaS*currentPlaybackRate;const nextFrameIndex=frameAtOrBefore(targetSimulationS);if(nextFrameIndex!==frameIndex){frameIndex=nextFrameIndex;render();}if(frameIndex>=data.frames.length-1){stopPlayback();return;}playbackHandle=window.requestAnimationFrame(playbackTick); }
    function startPlayback() { if(playbackHandle!==null)return;reanchorPlayback(performance.now());playButton.textContent="暂停";playbackHandle=window.requestAnimationFrame(playbackTick); }
    let down=null,dragStart=null;
    scene3d.addEventListener("pointerdown",event=>{cameraState.dragging=true;down={x:event.clientX,y:event.clientY};dragStart={x:event.clientX,y:event.clientY};scene3d.classList.add("dragging");scene3d.setPointerCapture(event.pointerId);});
    scene3d.addEventListener("pointermove",event=>{if(!cameraState.dragging||!down)return;cameraState.yaw+=(event.clientX-down.x)*.009;cameraState.pitch=clamp(cameraState.pitch+(event.clientY-down.y)*.009,-1.35,1.35);down={x:event.clientX,y:event.clientY};drawAll();});
    scene3d.addEventListener("pointerup",event=>{const moved=dragStart&&Math.hypot(event.clientX-dragStart.x,event.clientY-dragStart.y)>3;cameraState.dragging=false;scene3d.classList.remove("dragging");if(!moved)selectNearest(event.clientX,event.clientY);down=null;dragStart=null;});
    scene3d.addEventListener("pointercancel",()=>{cameraState.dragging=false;down=null;dragStart=null;scene3d.classList.remove("dragging");});
    scene3d.addEventListener("wheel",event=>{event.preventDefault();cameraState.zoom=clamp(cameraState.zoom*(event.deltaY > 0 ? 0.91 : 1.1),.55,2.2);drawAll();},{passive:false});
    playButton.addEventListener("click",()=>{playbackHandle===null?startPlayback():stopPlayback();});
    playbackRate.addEventListener("change",event=>{const requestedRate=Number(event.currentTarget.value);currentPlaybackRate=allowedPlaybackRates.includes(requestedRate)?requestedRate:defaultPlaybackRate;event.currentTarget.value=String(currentPlaybackRate);if(playbackHandle!==null)reanchorPlayback(performance.now());});
    timeline.addEventListener("input",()=>{stopPlayback();frameIndex=clamp(Number(timeline.value)||0,0,data.frames.length-1);render();});
    document.getElementById("reset-camera").addEventListener("click",()=>{Object.assign(cameraState,DEFAULT_CAMERA);drawAll();});
    document.getElementById("toggle-labels").addEventListener("click",event=>{const enabled=event.currentTarget.getAttribute("aria-pressed")==="true";event.currentTarget.setAttribute("aria-pressed",String(!enabled));event.currentTarget.textContent=!enabled?"隐藏编号":"显示编号";drawAll();});
    document.getElementById("toggle-safety").addEventListener("click",event=>{const enabled=event.currentTarget.getAttribute("aria-pressed")==="true";event.currentTarget.setAttribute("aria-pressed",String(!enabled));event.currentTarget.textContent=!enabled?"隐藏安全范围":"显示安全范围";drawAll();});
    if(waypointToggle)waypointToggle.addEventListener("click",event=>{const enabled=event.currentTarget.getAttribute("aria-pressed")==="true";event.currentTarget.setAttribute("aria-pressed",String(!enabled));event.currentTarget.textContent=!enabled?"隐藏航点":"显示航点";drawAll();});
    window.addEventListener("resize",render);
    render();
  })();
  </script>
</body>
</html>'''


def build_replay_html(config: object, trace: RunTrace, result: object) -> str:
    """从 RunTrace 生成 Task 7 正式离线 Canvas 三视图回放。"""

    payload = json.dumps(
        _replay_payload(config, trace, result),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    # JSON 位于 script 元素内，转义标签起始字符，避免事件 details 破坏 HTML。
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _CANVAS_TEMPLATE.replace("__TASK7_DATA__", payload)


def build_replay_figure(config: object, trace: RunTrace, result: object) -> str:
    """兼容 Task 7 旧名称；现在返回 Canvas HTML，而不是图形对象。"""

    return build_replay_html(config, trace, result)


__all__ = (
    "EventRecord",
    "RouteRecord",
    "RunTrace",
    "StepRecord",
    "build_replay_figure",
    "build_replay_html",
    "write_run_artifacts",
)
