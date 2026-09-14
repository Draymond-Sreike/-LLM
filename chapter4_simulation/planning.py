"""第四章 Task 5：三维／水面 A*、人工势场和严格航点执行。

本模块只消费当前规划可见的数值状态和固定场景配置。A* 使用稀疏
25 m 体素节点；圆柱安全边界在每条搜索边和最终原始航点折线上做解析
线段检查。敌方逃逸制导只返回给 Task 2 动力学使用的期望方向与速度比例，
不创建路线状态，也不运行 A*。
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any
import time

import numpy as np

from . import state_dynamics


_EPS = 1e-12
_CLEARANCE_TOLERANCE_M = 1e-9
_PREDICTIVE_ESCAPE_HORIZON_S = 5.0
_REPLAN_ORDER = (
    "initial_assignment",
    "target_changed",
    "target_moved",
    "period_elapsed",
    "route_stalled",
)
_Geometry = tuple[float, float, float, float, float]


def _finite_vector(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array.copy()


def _readonly_vector(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = _finite_vector(value, name)
    array.setflags(write=False)
    return array


def _normalise(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    array = _finite_vector(vector, "vector")
    norm = float(np.linalg.norm(array))
    if norm <= _EPS:
        return np.zeros(3, dtype=float)
    return array / norm


def _readonly_waypoints(value: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size == 0:
        array = np.empty((0, 3), dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("waypoints_m must have shape (N, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError("waypoints_m must contain only finite numbers")
    copied = array.copy()
    copied.setflags(write=False)
    return copied


def _finite_float(value: object, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _bounds(value: Sequence[Sequence[float]]) -> tuple[tuple[float, float], ...]:
    try:
        axes = tuple(tuple(float(item) for item in axis) for axis in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("map_bounds_m must contain three min/max pairs") from exc
    if len(axes) != 3 or any(len(axis) != 2 for axis in axes):
        raise ValueError("map_bounds_m must contain three min/max pairs")
    if any(not math.isfinite(item) for axis in axes for item in axis):
        raise ValueError("map_bounds_m must be finite")
    if any(low >= high for low, high in axes):
        raise ValueError("map_bounds_m must use non-empty ordered intervals")
    return axes


def _config_value(config: object, name: str, default: object) -> object:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _obstacle_value(obstacle: object, name: str) -> object:
    if isinstance(obstacle, Mapping):
        return obstacle[name]
    return getattr(obstacle, name)


def _obstacle_geometry(obstacle: object) -> _Geometry:
    center = _finite_vector(
        (*tuple(_obstacle_value(obstacle, "center_xy_m")), 0.0),
        "obstacle.center_xy_m",
    )[:2]
    radius = _finite_float(_obstacle_value(obstacle, "radius_m"), "obstacle.radius_m")
    z_min = _finite_float(_obstacle_value(obstacle, "z_min_m"), "obstacle.z_min_m")
    z_max = _finite_float(_obstacle_value(obstacle, "z_max_m"), "obstacle.z_max_m")
    if radius < 0.0 or z_min > z_max:
        raise ValueError("obstacle geometry is invalid")
    return float(center[0]), float(center[1]), radius, z_min, z_max


@dataclass(frozen=True, slots=True)
class VoxelIndex:
    """半开区间体素的整数索引。"""

    ix: int
    iy: int
    iz: int

    def __post_init__(self) -> None:
        for name in ("ix", "iy", "iz"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")


@dataclass(frozen=True, slots=True)
class PlanResult:
    """一次 A* 规划的不可变、可审计结果。"""

    success: bool
    waypoints_m: np.ndarray
    reason: str
    expanded_nodes: int
    planning_seconds: float
    minimum_clearance_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool):
            raise TypeError("success must be bool")
        object.__setattr__(self, "waypoints_m", _readonly_waypoints(self.waypoints_m))
        if not isinstance(self.reason, str):
            raise TypeError("reason must be str")
        if isinstance(self.expanded_nodes, bool) or not isinstance(self.expanded_nodes, int):
            raise TypeError("expanded_nodes must be an int")
        if self.expanded_nodes < 0:
            raise ValueError("expanded_nodes must be non-negative")
        planning_seconds = _finite_float(self.planning_seconds, "planning_seconds")
        if planning_seconds < 0.0:
            raise ValueError("planning_seconds must be non-negative")
        object.__setattr__(self, "planning_seconds", planning_seconds)
        clearance = float(self.minimum_clearance_m)
        if math.isnan(clearance) or clearance < 0.0:
            raise ValueError("minimum_clearance_m must be non-negative or +inf")
        object.__setattr__(self, "minimum_clearance_m", clearance)


@dataclass(frozen=True, slots=True)
class _ProgressWindow:
    start_time_s: float | None = None
    start_distance_m: float | None = None
    last_time_s: float | None = None
    last_distance_m: float | None = None
    stalled: bool = False
    samples: tuple[tuple[float, float], ...] = ()


def _progress_window(value: object) -> _ProgressWindow:
    if isinstance(value, _ProgressWindow):
        return value
    if isinstance(value, Mapping):
        get = value.get
        samples = _progress_samples(get("samples", ()))
        return _ProgressWindow(
            _optional_float(get("start_time_s")),
            _optional_float(get("start_distance_m")),
            _optional_float(get("last_time_s")),
            _optional_float(get("last_distance_m")),
            bool(get("stalled", False)),
            samples,
        )
    return _ProgressWindow()


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return _finite_float(value, "progress window value")


def _progress_samples(value: object) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ()
    try:
        raw_samples = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("progress window samples must be pairs") from exc
    samples: list[tuple[float, float]] = []
    for raw_sample in raw_samples:
        try:
            sample = tuple(raw_sample)
        except TypeError as exc:
            raise ValueError("progress window samples must be pairs") from exc
        if len(sample) != 2:
            raise ValueError("progress window samples must be pairs")
        samples.append(
            (
                _finite_float(sample[0], "progress sample time"),
                _finite_float(sample[1], "progress sample distance"),
            )
        )
    return tuple(samples)


def _window_samples(window: _ProgressWindow) -> list[tuple[float, float]]:
    if window.samples:
        return list(window.samples)
    samples: list[tuple[float, float]] = []
    if window.start_time_s is not None and window.start_distance_m is not None:
        samples.append((window.start_time_s, window.start_distance_m))
    if (
        window.last_time_s is not None
        and window.last_distance_m is not None
        and (not samples or window.last_time_s != samples[-1][0] or window.last_distance_m != samples[-1][1])
    ):
        samples.append((window.last_time_s, window.last_distance_m))
    return samples


@dataclass(frozen=True, slots=True)
class RouteState:
    """我方一条原始路线及其严格顺序执行状态。"""

    owner_id: str
    target_id: str
    planned_target_position_m: np.ndarray
    waypoints_m: np.ndarray
    waypoint_index: int
    planned_at_s: float
    trigger: str
    terminal_mode: bool
    progress_window: object

    def __post_init__(self) -> None:
        if not isinstance(self.owner_id, str) or not self.owner_id:
            raise ValueError("owner_id must be a non-empty string")
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError("target_id must be a non-empty string")
        object.__setattr__(self, "planned_target_position_m", _readonly_vector(self.planned_target_position_m, "planned_target_position_m"))
        points = _readonly_waypoints(self.waypoints_m)
        object.__setattr__(self, "waypoints_m", points)
        if isinstance(self.waypoint_index, bool) or not isinstance(self.waypoint_index, int):
            raise TypeError("waypoint_index must be an int")
        if self.waypoint_index < 0 or self.waypoint_index >= max(len(points), 1):
            raise ValueError("waypoint_index is outside waypoints_m")
        object.__setattr__(self, "planned_at_s", _finite_float(self.planned_at_s, "planned_at_s"))
        if not isinstance(self.trigger, str) or not self.trigger:
            raise ValueError("trigger must be a non-empty string")
        if not isinstance(self.terminal_mode, bool):
            raise TypeError("terminal_mode must be bool")
        object.__setattr__(self, "progress_window", _progress_window(self.progress_window))


@dataclass(frozen=True, slots=True)
class PlanApplication:
    """不可变的规划候选应用结果，统一承载替换、保留或安全等待决策。"""

    plan: PlanResult
    route: RouteState | None
    disposition: str
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.plan, PlanResult):
            raise TypeError("plan must be a PlanResult")
        if self.route is not None and not isinstance(self.route, RouteState):
            raise TypeError("route must be a RouteState or None")
        if self.disposition not in {"replace_route", "preserve_old_route", "safe_deceleration_wait"}:
            raise ValueError("disposition is invalid")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a non-empty string")

    @property
    def replaced_route(self) -> bool:
        return self.disposition == "replace_route"

    @property
    def preserved_old_route(self) -> bool:
        return self.disposition == "preserve_old_route"

    @property
    def safe_deceleration_wait(self) -> bool:
        return self.disposition == "safe_deceleration_wait"


def _route_is_valid(route: RouteState | None, owner_id: str, target_id: str) -> bool:
    if not isinstance(route, RouteState):
        return False
    if route.owner_id != owner_id or route.target_id != target_id:
        return False
    if len(route.waypoints_m) == 0:
        return False
    return 0 <= route.waypoint_index < len(route.waypoints_m)


def apply_plan_result(
    plan: PlanResult,
    *,
    current_position_m: Sequence[float] | np.ndarray,
    owner_id: str,
    target_id: str,
    target_position_m: Sequence[float] | np.ndarray,
    planned_at_s: float,
    trigger: str,
    old_route: RouteState | None = None,
) -> PlanApplication:
    """把规划候选应用为路线、旧路线保留或安全减速等待。"""

    if not isinstance(plan, PlanResult):
        raise TypeError("plan must be a PlanResult")
    current = _finite_vector(current_position_m, "current_position_m")
    target = _finite_vector(target_position_m, "target_position_m")
    planned_at = _finite_float(planned_at_s, "planned_at_s")
    if not isinstance(owner_id, str) or not owner_id:
        raise ValueError("owner_id must be a non-empty string")
    if not isinstance(target_id, str) or not target_id:
        raise ValueError("target_id must be a non-empty string")
    if not isinstance(trigger, str) or not trigger:
        raise ValueError("trigger must be a non-empty string")

    if plan.success:
        points = np.asarray(plan.waypoints_m, dtype=float).copy()
        if len(points) and np.array_equal(points[0], current):
            points = points[1:]
        route = RouteState(
            owner_id=owner_id,
            target_id=target_id,
            planned_target_position_m=target,
            waypoints_m=points,
            waypoint_index=0,
            planned_at_s=planned_at,
            trigger=trigger,
            terminal_mode=len(points) == 0,
            progress_window=(),
        )
        return PlanApplication(plan, route, "replace_route", "successful_candidate")

    if _route_is_valid(old_route, owner_id, target_id):
        return PlanApplication(plan, old_route, "preserve_old_route", "failed_candidate_preserved_old_route")
    return PlanApplication(plan, None, "safe_deceleration_wait", "failed_candidate_requires_safe_wait")


def _neighbor_offsets(platform: str) -> tuple[tuple[int, int, int], ...]:
    if platform == "uav":
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        ]
    elif platform == "usv":
        offsets = [
            (dx, dy, 0)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (dx, dy) != (0, 0)
        ]
    else:
        raise ValueError("platform must be 'uav' or 'usv'")
    return tuple(sorted(offsets))


def _voxel_size(config: object) -> float:
    size = _finite_float(_config_value(config, "voxel_size_m", 25.0), "voxel_size_m")
    if size <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    return size


def _voxel_counts(bounds: tuple[tuple[float, float], ...], size: float) -> tuple[int, int, int]:
    return tuple(max(1, int(math.ceil((high - low) / size - 1e-12))) for low, high in bounds)  # type: ignore[return-value]


def _inside_map(point: np.ndarray, bounds: tuple[tuple[float, float], ...]) -> bool:
    return all(low <= float(point[index]) < high for index, (low, high) in enumerate(bounds))


def _point_to_voxel(point: np.ndarray, bounds: tuple[tuple[float, float], ...], size: float) -> VoxelIndex:
    return VoxelIndex(
        *(int(math.floor((float(point[index]) - bounds[index][0]) / size)) for index in range(3))
    )


def _voxel_center(index: VoxelIndex, bounds: tuple[tuple[float, float], ...], size: float) -> np.ndarray:
    return np.array(
        [bounds[axis][0] + (getattr(index, ("ix", "iy", "iz")[axis]) + 0.5) * size for axis in range(3)],
        dtype=float,
    )


def segment_clearance_to_cylinder(
    start_m: Sequence[float] | np.ndarray,
    end_m: Sequence[float] | np.ndarray,
    obstacle: object,
) -> float:
    """返回线段到圆柱侧面的最小水平净空，考虑圆柱 z 范围。"""

    start = _finite_vector(start_m, "start_m")
    end = _finite_vector(end_m, "end_m")
    return _segment_clearance_geometry(start, end, _obstacle_geometry(obstacle))


def _segment_clearance_geometry(
    start: np.ndarray,
    end: np.ndarray,
    geometry: _Geometry,
) -> float:
    return _segment_clearance_values(
        (float(start[0]), float(start[1]), float(start[2])),
        (float(end[0]), float(end[1]), float(end[2])),
        geometry,
    )


def _segment_clearance_values(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    geometry: _Geometry,
) -> float:
    center_x, center_y, radius, z_min, z_max = geometry
    start_x, start_y, start_z = start
    end_x, end_y, end_z = end
    delta_x = end_x - start_x
    delta_y = end_y - start_y
    delta_z = end_z - start_z

    t_low, t_high = 0.0, 1.0
    if abs(delta_z) <= _EPS:
        if start_z < z_min or start_z > z_max:
            return math.inf
    else:
        first = (z_min - start_z) / delta_z
        second = (z_max - start_z) / delta_z
        t_low = max(t_low, min(first, second))
        t_high = min(t_high, max(first, second))
        if t_low > t_high:
            return math.inf

    relative_x = start_x - center_x
    relative_y = start_y - center_y
    denominator = delta_x * delta_x + delta_y * delta_y
    if denominator <= _EPS:
        parameter = t_low
    else:
        projection = -(relative_x * delta_x + relative_y * delta_y) / denominator
        parameter = min(t_high, max(t_low, projection))
    closest_x = relative_x + parameter * delta_x
    closest_y = relative_y + parameter * delta_y
    return math.hypot(closest_x, closest_y) - radius


def _point_clearance(point: np.ndarray, obstacles: Iterable[object]) -> float:
    values = [segment_clearance_to_cylinder(point, point, obstacle) for obstacle in obstacles]
    return min(values, default=math.inf)


def _point_clearance_geometry(
    point: np.ndarray,
    geometries: tuple[_Geometry, ...],
) -> float:
    return min(
        (_segment_clearance_geometry(point, point, geometry) for geometry in geometries),
        default=math.inf,
    )


def _hard_clearance(config: object) -> float:
    value = _finite_float(_config_value(config, "hard_clearance_m", 10.0), "hard_clearance_m")
    if value < 0.0:
        raise ValueError("hard_clearance_m must be non-negative")
    return value


def _safe_segment(
    start: np.ndarray,
    end: np.ndarray,
    obstacles: tuple[_Geometry, ...],
    hard: float,
) -> bool:
    return all(
        _segment_clearance_geometry(start, end, obstacle) >= hard - _CLEARANCE_TOLERANCE_M
        for obstacle in obstacles
    )


def _safe_segment_values(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    obstacles: tuple[_Geometry, ...],
    hard: float,
) -> bool:
    return all(
        _segment_clearance_values(start, end, obstacle) >= hard - _CLEARANCE_TOLERANCE_M
        for obstacle in obstacles
    )


def _failed_plan(reason: str, started_at: float, expanded_nodes: int = 0) -> PlanResult:
    return PlanResult(False, np.empty((0, 3), dtype=float), reason, expanded_nodes, time.perf_counter() - started_at, math.inf)


def _route_clearance(waypoints: np.ndarray, obstacles: tuple[object, ...]) -> float:
    if len(waypoints) == 0:
        return math.inf
    values: list[float] = [_point_clearance(waypoints[0], obstacles)]
    values.extend(
        segment_clearance_to_cylinder(start, end, obstacle)
        for start, end in zip(waypoints[:-1], waypoints[1:])
        for obstacle in obstacles
    )
    return min(values, default=math.inf)


def plan_astar(
    start_m: Sequence[float] | np.ndarray,
    goal_m: Sequence[float] | np.ndarray,
    platform: str,
    config: object,
) -> PlanResult:
    """在固定体素地图上执行确定性稀疏 A*。"""

    started_at = time.perf_counter()
    try:
        start = _finite_vector(start_m, "start_m")
        goal = _finite_vector(goal_m, "goal_m")
        bounds = _bounds(_config_value(config, "map_bounds_m", ()))
        size = _voxel_size(config)
        hard = _hard_clearance(config)
        obstacles = tuple(_config_value(config, "obstacles", ()))
        obstacle_geometries = tuple(_obstacle_geometry(obstacle) for obstacle in obstacles)
        if platform not in ("uav", "usv"):
            raise ValueError("platform must be 'uav' or 'usv'")
        if platform == "usv" and (abs(start[2]) > _CLEARANCE_TOLERANCE_M or abs(goal[2]) > _CLEARANCE_TOLERANCE_M):
            raise ValueError("USV A* endpoints must lie on z=0")
    except (TypeError, ValueError):
        raise

    if not _inside_map(start, bounds):
        return _failed_plan("start_out_of_bounds", started_at)
    if not _inside_map(goal, bounds):
        return _failed_plan("goal_out_of_bounds", started_at)
    if _point_clearance_geometry(start, obstacle_geometries) < hard - _CLEARANCE_TOLERANCE_M:
        return _failed_plan("start_inside_hard_boundary", started_at)
    if _point_clearance_geometry(goal, obstacle_geometries) < hard - _CLEARANCE_TOLERANCE_M:
        return _failed_plan("goal_inside_hard_boundary", started_at)

    counts = _voxel_counts(bounds, size)
    start_index = _point_to_voxel(start, bounds, size)
    goal_index = _point_to_voxel(goal, bounds, size)
    start_node = (start_index.ix, start_index.iy, start_index.iz)
    goal_node = (goal_index.ix, goal_index.iy, goal_index.iz)

    def valid_node(node: tuple[int, int, int]) -> bool:
        return (
            0 <= node[0] < counts[0]
            and 0 <= node[1] < counts[1]
            and 0 <= node[2] < counts[2]
            and (platform != "usv" or node[2] == start_node[2])
        )

    def cell_center_values(node: tuple[int, int, int]) -> tuple[float, float, float]:
        z_value = 0.0 if platform == "usv" else bounds[2][0] + (node[2] + 0.5) * size
        return (
            bounds[0][0] + (node[0] + 0.5) * size,
            bounds[1][0] + (node[1] + 0.5) * size,
            z_value,
        )

    def cell_center(node: tuple[int, int, int]) -> np.ndarray:
        center = np.asarray(cell_center_values(node), dtype=float)
        if platform == "usv":
            center[2] = 0.0
        return center

    start_center_values = cell_center_values(start_node)
    goal_center_values = cell_center_values(goal_node)
    start_center = np.asarray(start_center_values, dtype=float)
    goal_center = np.asarray(goal_center_values, dtype=float)
    start_values = (float(start[0]), float(start[1]), float(start[2]))
    goal_values = (float(goal[0]), float(goal[1]), float(goal[2]))
    if not _safe_segment_values(start_values, start_center_values, obstacle_geometries, hard):
        return _failed_plan("start_to_voxel_blocked", started_at)
    if not _safe_segment_values(goal_center_values, goal_values, obstacle_geometries, hard):
        return _failed_plan("goal_to_voxel_blocked", started_at)

    if start_node == goal_node:
        if not _safe_segment_values(start_values, goal_values, obstacle_geometries, hard):
            return _failed_plan("same_voxel_segment_blocked", started_at)
        points = np.vstack((start, goal)) if not np.array_equal(start, goal) else start.reshape(1, 3)
        return PlanResult(True, points, "success", 0, time.perf_counter() - started_at, _route_clearance(points, obstacles))

    offsets = _neighbor_offsets(platform)
    g_score: dict[tuple[int, int, int], float] = {start_node: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    closed: set[tuple[int, int, int]] = set()
    open_heap: list[tuple[float, float, int, int, int]] = []

    def heuristic(node: tuple[int, int, int]) -> float:
        x_value, y_value, z_value = cell_center_values(node)
        return math.sqrt(
            (x_value - goal_center_values[0]) ** 2
            + (y_value - goal_center_values[1]) ** 2
            + (z_value - goal_center_values[2]) ** 2
        )

    heapq.heappush(open_heap, (heuristic(start_node), 0.0, start_node[0], start_node[1], start_node[2]))
    step_costs = {
        offset: size * math.sqrt(offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2)
        for offset in offsets
    }
    expanded_nodes = 0
    found = False

    while open_heap:
        _, current_g, ix, iy, iz = heapq.heappop(open_heap)
        current = (ix, iy, iz)
        if current in closed:
            continue
        if current_g > g_score.get(current, math.inf) + _EPS:
            continue
        closed.add(current)
        expanded_nodes += 1
        if current == goal_node:
            found = True
            break

        current_center_values = cell_center_values(current)
        for dx, dy, dz in offsets:
            neighbor = (current[0] + dx, current[1] + dy, current[2] + dz)
            if not valid_node(neighbor) or neighbor in closed:
                continue
            neighbor_center_values = cell_center_values(neighbor)
            if not _safe_segment_values(current_center_values, neighbor_center_values, obstacle_geometries, hard):
                continue
            if neighbor == goal_node and not _safe_segment_values(neighbor_center_values, goal_values, obstacle_geometries, hard):
                continue
            step_cost = step_costs[(dx, dy, dz)]
            tentative = current_g + step_cost
            if tentative + _EPS >= g_score.get(neighbor, math.inf):
                continue
            g_score[neighbor] = tentative
            came_from[neighbor] = current
            f_score = tentative + heuristic(neighbor)
            heapq.heappush(open_heap, (f_score, tentative, neighbor[0], neighbor[1], neighbor[2]))

    if not found:
        return _failed_plan("no_path", started_at, expanded_nodes)

    indices = [goal_node]
    while indices[-1] != start_node:
        indices.append(came_from[indices[-1]])
    indices.reverse()
    centers = [cell_center(index) for index in indices]
    points: list[np.ndarray] = [start]
    for center in centers:
        if not np.array_equal(points[-1], center):
            points.append(center)
    if not np.array_equal(points[-1], goal):
        points.append(goal)
    route = np.asarray(points, dtype=float)
    if any(
        not _safe_segment(
            previous,
            current,
            obstacle_geometries,
            hard,
        )
        for previous, current in zip(route[:-1], route[1:])
    ):
        return _failed_plan("final_route_blocked", started_at, expanded_nodes)
    return PlanResult(
        True,
        route,
        "success",
        expanded_nodes,
        time.perf_counter() - started_at,
        _route_clearance(route, obstacles),
    )


def compute_intercept_point(
    pursuer_position_m: Sequence[float] | np.ndarray,
    target_position_m: Sequence[float] | np.ndarray,
    target_velocity_mps: Sequence[float] | np.ndarray,
    pursuer_speed_mps: float,
    map_bounds_m: Sequence[Sequence[float]],
) -> np.ndarray:
    """用当前校正估计的匀速状态求最小正实根拦截点。"""

    pursuer = _finite_vector(pursuer_position_m, "pursuer_position_m")
    target = _finite_vector(target_position_m, "target_position_m")
    velocity = np.asarray(target_velocity_mps, dtype=float)
    speed = float(pursuer_speed_mps)
    valid_velocity = velocity.shape == (3,) and np.all(np.isfinite(velocity))
    if not valid_velocity or not math.isfinite(speed) or speed <= 0.0:
        result = target.copy()
        result.setflags(write=False)
        return result
    bounds = _bounds(map_bounds_m)
    relative = target - pursuer
    a = float(np.dot(velocity, velocity) - speed * speed)
    b = float(2.0 * np.dot(relative, velocity))
    c = float(np.dot(relative, relative))
    roots: list[float] = []
    if abs(a) <= _EPS:
        if abs(b) > _EPS:
            roots.append(-c / b)
    else:
        discriminant = b * b - 4.0 * a * c
        if math.isfinite(discriminant) and discriminant >= 0.0:
            root = math.sqrt(max(discriminant, 0.0))
            roots.extend(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
    positive = [root for root in roots if math.isfinite(root) and root > 0.0]
    if positive:
        tau = min(positive)
        candidate = target + velocity * tau
        if np.all(np.isfinite(candidate)) and _inside_map(candidate, bounds):
            candidate = candidate.copy()
            candidate.setflags(write=False)
            return candidate
    result = target.copy()
    result.setflags(write=False)
    return result


def advance_route(
    route: RouteState,
    current_position_m: Sequence[float] | np.ndarray,
    time_s: float,
    config: object,
) -> RouteState:
    """最多推进当前一个航点；滚动窗口只标记停滞，不改变索引。"""

    if not isinstance(route, RouteState):
        raise TypeError("route must be a RouteState")
    current = _finite_vector(current_position_m, "current_position_m")
    now = _finite_float(time_s, "time_s")
    radius = _finite_float(_config_value(config, "waypoint_radius_m", 5.0), "waypoint_radius_m")
    period = _finite_float(_config_value(config, "replan_period_s", 5.0), "replan_period_s")
    progress_threshold = _finite_float(_config_value(config, "progress_threshold_m", 5.0), "progress_threshold_m")
    if radius < 0.0 or period <= 0.0 or progress_threshold < 0.0:
        raise ValueError("route progress parameters are invalid")
    if len(route.waypoints_m) == 0:
        return RouteState(
            route.owner_id,
            route.target_id,
            route.planned_target_position_m,
            route.waypoints_m,
            0,
            route.planned_at_s,
            route.trigger,
            True,
            _ProgressWindow(now, 0.0, now, 0.0, False),
        )

    index = route.waypoint_index
    terminal = route.terminal_mode
    distance = float(np.linalg.norm(current - route.waypoints_m[index]))
    reached = not terminal and distance <= radius
    if reached:
        if index < len(route.waypoints_m) - 1:
            index += 1
            terminal = False
        else:
            terminal = True

    if reached:
        next_distance = float(np.linalg.norm(current - route.waypoints_m[index]))
        window = _ProgressWindow(now, next_distance, now, next_distance, False, ((now, next_distance),))
    else:
        old = _progress_window(route.progress_window)
        if old.last_time_s is not None and now < old.last_time_s - _EPS:
            raise ValueError("time_s must be non-decreasing")
        samples = _window_samples(old)
        samples.append((now, distance))
        cutoff = now - period
        samples = [sample for sample in samples if sample[0] >= cutoff - _EPS]
        if not samples:
            samples = [(now, distance)]
        start_time, start_distance = samples[0]
        stalled = old.stalled
        if now - start_time >= period:
            stalled = stalled or (start_distance - distance) < progress_threshold
        window = _ProgressWindow(
            start_time,
            start_distance,
            now,
            distance,
            stalled,
            tuple(samples),
        )

    return RouteState(
        route.owner_id,
        route.target_id,
        route.planned_target_position_m,
        route.waypoints_m,
        index,
        route.planned_at_s,
        route.trigger,
        terminal,
        window,
    )


def replan_reasons(
    route: RouteState | None,
    assigned_target_id: str,
    estimate: object,
    time_s: float,
    assignment_changed: bool,
) -> tuple[str, ...]:
    """按固定顺序合并本步所有重规划触发原因。"""

    now = _finite_float(time_s, "time_s")
    if route is None:
        return ("initial_assignment",)
    reasons: list[str] = []
    if assignment_changed or assigned_target_id != route.target_id:
        reasons.append("target_changed")
    estimate_position = _finite_vector(_entity_value(estimate, "position_m"), "estimate.position_m")
    target_displacement = float(np.linalg.norm(estimate_position - route.planned_target_position_m))
    threshold = 50.0
    if target_displacement > threshold:
        reasons.append("target_moved")
    if now - route.planned_at_s >= 5.0:
        reasons.append("period_elapsed")
    if _progress_window(route.progress_window).stalled:
        reasons.append("route_stalled")
    return tuple(reason for reason in _REPLAN_ORDER if reason in reasons)


def _repulsion_weight(clearance_m: float, config: object) -> float:
    distance = _finite_float(clearance_m, "clearance_m")
    range_m = _finite_float(_config_value(config, "repulsion_range_m", 200.0), "repulsion_range_m")
    split_m = _finite_float(_config_value(config, "repulsion_split_m", 50.0), "repulsion_split_m")
    gain = _finite_float(_config_value(config, "repulsion_gain", 40.0), "repulsion_gain")
    cap = _finite_float(_config_value(config, "repulsion_weight_cap", 1.0), "repulsion_weight_cap")
    if range_m <= 0.0 or split_m <= 0.0 or split_m >= range_m or gain < 0.0 or cap < 0.0:
        raise ValueError("repulsion parameters are invalid")
    if distance >= range_m:
        return 0.0
    if distance >= split_m:
        magnitude = gain * (1.0 / distance - 1.0 / range_m)
    else:
        continuity = gain * (1.0 / split_m - 1.0 / range_m) * split_m * split_m
        magnitude = continuity / max(distance, np.finfo(float).eps) ** 2
    return float(min(cap, max(0.0, magnitude)))


def task_intent_direction(
    position_m: Sequence[float] | np.ndarray,
    attractive_target_m: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """返回不含任何环境项的单位任务意图方向。"""

    position = _finite_vector(position_m, "position_m")
    target = _finite_vector(attractive_target_m, "attractive_target_m")
    direction = target - position
    distance = float(np.linalg.norm(direction))
    if distance <= _EPS:
        return _readonly_vector(np.zeros(3, dtype=float), "task_intent_direction")
    return _readonly_vector(direction / distance, "task_intent_direction")


def combined_guidance(
    position_m: Sequence[float] | np.ndarray,
    attractive_target_m: Sequence[float] | np.ndarray,
    obstacles: Iterable[object],
    map_bounds_m: Sequence[Sequence[float]],
    config: object,
) -> np.ndarray:
    """返回吸引与圆柱侧面斥力的合成期望向量，不做动力学限幅。"""

    position = _finite_vector(position_m, "position_m")
    target = _finite_vector(attractive_target_m, "attractive_target_m")
    _bounds(map_bounds_m)
    force = task_intent_direction(position, target).copy()
    for obstacle in obstacles:
        center_x, center_y, radius, z_min, z_max = _obstacle_geometry(obstacle)
        if position[2] < z_min or position[2] > z_max:
            continue
        horizontal = position[:2] - np.array([center_x, center_y], dtype=float)
        horizontal_distance = float(np.linalg.norm(horizontal))
        if horizontal_distance <= _EPS:
            away = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            away = np.array([horizontal[0] / horizontal_distance, horizontal[1] / horizontal_distance, 0.0])
        clearance = horizontal_distance - radius
        force += _repulsion_weight(clearance, config) * away
    return _readonly_vector(force, "combined_guidance")


def _entity_value(entity: object, name: str, default: object = None) -> object:
    if isinstance(entity, Mapping):
        return entity.get(name, default)
    if hasattr(entity, name):
        return getattr(entity, name)
    if name == "position_m":
        try:
            return state_dynamics.world_position(entity)
        except (AttributeError, AssertionError, TypeError, ValueError):
            pass
    if name == "velocity_mps":
        try:
            return state_dynamics.world_velocity(entity)
        except (AttributeError, AssertionError, TypeError, ValueError):
            pass
    return default


def _boundary_repulsion(position: np.ndarray, bounds: tuple[tuple[float, float], ...]) -> np.ndarray:
    force = np.zeros(3, dtype=float)
    for axis, (low, high) in enumerate(bounds):
        distance_low = float(position[axis] - low)
        distance_high = float(high - position[axis])
        if distance_low < 200.0:
            force[axis] += max(0.0, min(1.0, (200.0 - distance_low) / 200.0))
        if distance_high < 200.0:
            force[axis] -= max(0.0, min(1.0, (200.0 - distance_high) / 200.0))
    return force


def _limit_value(limits: object, name: str, default: object = None) -> object:
    if isinstance(limits, Mapping):
        return limits.get(name, default)
    return getattr(limits, name, default)


def _enemy_escape_motion_limits(
    enemy_state: object,
    platform: str,
    config: object,
    enemy_position: np.ndarray,
    *,
    axis: int = 0,
) -> tuple[float, float, float] | None:
    del enemy_position  # 兼容旧调用签名；轴向介质由 state 自身位置解析。
    return _motion_limits_for_axis(enemy_state, platform, axis, config)


def _motion_limits_for_axis(
    state: object,
    platform: str,
    axis: int,
    config: object,
) -> tuple[float, float, float] | None:
    """返回指定地图轴的线加速度、转速和转角加速度能力。"""

    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    side = _entity_value(state, "side", "enemy")
    if platform == "usv":
        if axis == 2:
            return None
        limits_by_side = _config_value(config, "usv_motion_limits", None)
        limits = limits_by_side.get(side) if isinstance(limits_by_side, Mapping) else None
        if limits is None:
            return None
        linear = _limit_value(limits, "linear_acceleration_max_mps2", None)
        turn_rate = _limit_value(limits, "r_abs_max_radps", None)
        turn_acceleration = _limit_value(limits, "angular_acceleration_max_radps2", None)
    elif platform == "uav":
        medium = _entity_value(state, "medium", None)
        if medium not in ("air", "underwater"):
            position = _finite_vector(_entity_value(state, "position_m"), "state.position_m")
            medium = "underwater" if position[2] < -_EPS else "air"
        limits_by_side_medium = _config_value(config, "uav_motion_limits", None)
        limits = (
            limits_by_side_medium.get((side, medium))
            if isinstance(limits_by_side_medium, Mapping)
            else None
        )
        if limits is None:
            return None
        if axis == 2:
            linear = _limit_value(
                limits,
                "w_acceleration_abs_max_mps2",
                _limit_value(limits, "linear_acceleration_max_mps2", None),
            )
            turn_rate = _limit_value(limits, "q_abs_max_radps", None)
            turn_acceleration = _limit_value(
                limits,
                "q_angular_acceleration_abs_radps2",
                _limit_value(limits, "angular_acceleration_max_radps2", None),
            )
        else:
            linear = _limit_value(
                limits,
                "u_acceleration_abs_max_mps2",
                _limit_value(limits, "linear_acceleration_max_mps2", None),
            )
            turn_rate = _limit_value(limits, "r_abs_max_radps", None)
            turn_acceleration = _limit_value(
                limits,
                "r_angular_acceleration_abs_max_radps2",
                _limit_value(limits, "angular_acceleration_max_radps2", None),
            )
    else:
        raise ValueError("platform must be 'uav' or 'usv'")
    if linear is None or turn_rate is None or turn_acceleration is None:
        return None
    values = tuple(
        _finite_float(value, name)
        for value, name in (
            (linear, "axis linear acceleration"),
            (turn_rate, "axis turn rate"),
            (turn_acceleration, "axis turn acceleration"),
        )
    )
    if any(value <= _EPS for value in values):
        return None
    return values  # type: ignore[return-value]


def _kinematic_boundary_escape(
    enemy_state: object,
    enemy_position: np.ndarray,
    platform: str,
    bounds: tuple[tuple[float, float], ...],
    config: object,
    force: np.ndarray,
    fraction: float,
) -> tuple[np.ndarray, float]:
    """在地图边界前按当前外向速度建立可达的减速／转向缓冲。"""

    if platform not in ("uav", "usv"):
        raise ValueError("platform must be 'uav' or 'usv'")
    velocity_value = _entity_value(enemy_state, "velocity_mps", None)
    if velocity_value is None:
        velocity = np.zeros(3, dtype=float)
    else:
        velocity = _finite_vector(velocity_value, "enemy_state.velocity_mps")
    dt_s = _finite_float(_config_value(config, "dt_s", 0.1), "config.dt_s")
    boundary_range = _finite_float(
        _config_value(config, "repulsion_range_m", 200.0),
        "config.repulsion_range_m",
    )
    if dt_s <= _EPS or boundary_range <= _EPS:
        return force, fraction

    axes = (0, 1) if platform == "usv" else (0, 1, 2)
    active_boundaries: list[tuple[int, int, float, float]] = []
    safety_fraction = 1.0
    for axis in axes:
        axis_limits = _enemy_escape_motion_limits(
            enemy_state,
            platform,
            config,
            enemy_position,
            axis=axis,
        )
        if axis_limits is None:
            continue
        linear_acceleration, turn_rate, turn_acceleration = axis_limits
        turn_time = turn_rate / turn_acceleration
        minimum_step_distance = 0.5 * linear_acceleration * dt_s**2
        coordinate = float(enemy_position[axis])
        velocity_axis = float(velocity[axis])
        force_axis = float(force[axis])
        low, high = bounds[axis]
        candidates = (
            (-1, coordinate - low, max(-velocity_axis, 0.0), max(-force_axis, 0.0)),
            (1, high - coordinate, max(velocity_axis, 0.0), max(force_axis, 0.0)),
        )
        for outward_sign, distance, outward_speed, outward_force in candidates:
            if outward_speed <= _EPS and outward_force <= _EPS:
                continue
            stopping_distance = (
                outward_speed * dt_s
                + outward_speed**2 / (2.0 * linear_acceleration)
            )
            turn_distance = outward_speed * turn_time
            required_distance = min(
                boundary_range,
                max(
                    minimum_step_distance,
                    stopping_distance + turn_distance,
                ),
            )
            if outward_force > _EPS and outward_speed <= _EPS:
                required_distance = minimum_step_distance
            if distance > required_distance + _CLEARANCE_TOLERANCE_M:
                continue
            inward_sign = -outward_sign
            active_boundaries.append((axis, inward_sign, outward_speed, required_distance))
            safety_fraction = min(
                safety_fraction,
                max(0.0, min(1.0, distance / max(required_distance, _EPS))),
            )

    if not active_boundaries:
        return force, fraction

    safety_force = np.asarray(force, dtype=float).copy()
    for axis, inward_sign, outward_speed, _ in active_boundaries:
        safety_force[axis] = inward_sign * max(1.0, outward_speed)
    velocity_norm = float(np.linalg.norm(velocity))
    if velocity_norm > _EPS:
        dot = float(np.dot(safety_force, velocity))
        if dot >= -_EPS:
            safety_force -= velocity * (dot / (velocity_norm**2) + 1.0)
    if platform == "usv":
        safety_force[2] = 0.0
    return safety_force, min(fraction, safety_fraction)


def _environment_obstacle_force(
    position: np.ndarray,
    desired_direction: np.ndarray,
    obstacles: tuple[object, ...],
    bounds: tuple[tuple[float, float], ...],
    config: object,
) -> np.ndarray:
    """计算统一环境层的圆柱软斥力及当前直达走廊保护项。"""

    force = combined_guidance(
        position,
        position,
        obstacles,
        bounds,
        config,
    ).copy()
    direction = _readonly_vector(desired_direction, "desired_direction")
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= _EPS:
        return force
    direction = direction / direction_norm
    hard = _hard_clearance(config)
    range_m = _finite_float(
        _config_value(config, "repulsion_range_m", 200.0),
        "config.repulsion_range_m",
    )
    if range_m <= 0.0:
        return force
    probe_end = position + direction * range_m
    geometries = tuple(_obstacle_geometry(obstacle) for obstacle in obstacles)
    for center_x, center_y, radius, z_min, z_max in geometries:
        if position[2] < z_min or position[2] > z_max:
            continue
        horizontal = position[:2] - np.array([center_x, center_y], dtype=float)
        horizontal_distance = float(np.linalg.norm(horizontal))
        if horizontal_distance <= _EPS:
            away = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            away = np.array(
                [horizontal[0] / horizontal_distance, horizontal[1] / horizontal_distance, 0.0],
                dtype=float,
            )
        clearance = horizontal_distance - radius
        if clearance >= range_m:
            continue
        toward_obstacle = max(0.0, -float(np.dot(direction, away)))
        if toward_obstacle <= _EPS:
            continue
        # A task-intent vector that would enter the 10 m planning boundary
        # within the shared 200 m environment horizon gets a deterministic
        # outward component.  This covers follow/standoff intent, which does
        # not itself carry A* corridor geometry, without changing the route.
        if _segment_clearance_geometry(position, probe_end, (center_x, center_y, radius, z_min, z_max)) < hard - _CLEARANCE_TOLERANCE_M:
            force += away * (1.0 + toward_obstacle)
    return force


def _platform_forward_speed_limit(state: object, platform: str, config: object) -> float | None:
    side = _entity_value(state, "side", "enemy")
    if platform == "usv":
        limits_by_side = _config_value(config, "usv_motion_limits", None)
        limits = limits_by_side.get(side) if isinstance(limits_by_side, Mapping) else None
    else:
        medium = _entity_value(state, "medium", None)
        if medium not in ("air", "underwater"):
            position = _finite_vector(_entity_value(state, "position_m"), "state.position_m")
            medium = "underwater" if position[2] < -_EPS else "air"
        limits_by_side_medium = _config_value(config, "uav_motion_limits", None)
        limits = (
            limits_by_side_medium.get((side, medium))
            if isinstance(limits_by_side_medium, Mapping)
            else None
        )
    if limits is None:
        return None
    value = _limit_value(limits, "u_max_mps", None)
    if value is None:
        return None
    speed = _finite_float(value, "platform forward speed")
    return speed if speed > _EPS else None


def _kinematic_cylinder_escape(
    state: object,
    position: np.ndarray,
    platform: str,
    obstacles: tuple[object, ...],
    config: object,
    force: np.ndarray,
    fraction: float,
    desired_direction: np.ndarray,
) -> tuple[np.ndarray, float]:
    """在高速逼近圆柱时提前建立制动距离和方向缓冲。"""

    velocity_value = _entity_value(state, "velocity_mps", None)
    velocity = (
        np.zeros(3, dtype=float)
        if velocity_value is None
        else _finite_vector(velocity_value, "state.velocity_mps")
    )
    direction = _finite_vector(desired_direction, "desired_direction")
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= _EPS:
        command_direction = np.zeros(3, dtype=float)
    else:
        command_direction = direction / direction_norm
    dt_s = _finite_float(_config_value(config, "dt_s", 0.1), "config.dt_s")
    range_m = _finite_float(
        _config_value(config, "repulsion_range_m", 200.0),
        "config.repulsion_range_m",
    )
    if dt_s <= _EPS or range_m <= _EPS:
        return force, fraction
    speed_limit = _platform_forward_speed_limit(state, platform, config)
    if speed_limit is None:
        return force, fraction
    hard = _hard_clearance(config)
    geometries = tuple(_obstacle_geometry(obstacle) for obstacle in obstacles)
    adjusted = np.asarray(force, dtype=float).copy()
    for center_x, center_y, radius, z_min, z_max in geometries:
        if position[2] < z_min or position[2] > z_max:
            continue
        horizontal = position[:2] - np.array([center_x, center_y], dtype=float)
        horizontal_distance = float(np.linalg.norm(horizontal))
        if horizontal_distance <= _EPS:
            away = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            away = np.array(
                [horizontal[0] / horizontal_distance, horizontal[1] / horizontal_distance, 0.0],
                dtype=float,
            )
        clearance = horizontal_distance - radius
        if clearance >= range_m:
            continue
        velocity_toward = max(0.0, -float(np.dot(velocity, away)))
        command_toward = max(0.0, -float(np.dot(command_direction, away)))
        axis_limits = _motion_limits_for_axis(state, platform, 0, config)
        if axis_limits is None:
            continue
        linear_acceleration, turn_rate, turn_acceleration = axis_limits
        approach_speed = max(velocity_toward, command_toward * speed_limit * fraction)
        if approach_speed <= _EPS:
            continue
        stopping_distance = approach_speed * dt_s + approach_speed**2 / (2.0 * linear_acceleration)
        turn_distance = approach_speed * (turn_rate / turn_acceleration)
        required_distance = min(
            range_m,
            max(hard, stopping_distance + turn_distance + hard),
        )
        if clearance > required_distance + _CLEARANCE_TOLERANCE_M:
            continue
        adjusted += away * max(1.0, approach_speed)
        available_distance = max(0.0, clearance - hard)
        fraction = min(
            fraction,
            max(0.0, min(1.0, available_distance / max(required_distance, _EPS))),
        )
    return adjusted, fraction


def apply_environment_safety(
    state: object,
    command: state_dynamics.GuidanceCommand,
    config: object,
) -> state_dynamics.GuidanceCommand:
    """统一把任务意图限制为当前环境中可执行的制导命令。

    该入口只读取传入单位自身真值、公开圆柱／地图和冻结运动参数。
    它不读取目标估计、规划快照或其他单位状态；输出只改变期望方向和
    速度比例，位置仍由后续唯一一次动力学传播产生。
    """

    if not isinstance(command, state_dynamics.GuidanceCommand):
        raise TypeError("command must be GuidanceCommand")
    position = _finite_vector(_entity_value(state, "position_m"), "state.position_m")
    platform = _entity_value(state, "platform")
    if platform not in ("uav", "usv"):
        raise ValueError("state.platform must be 'uav' or 'usv'")
    bounds = _bounds(_config_value(config, "map_bounds_m", ()))
    obstacles = tuple(_config_value(config, "obstacles", ()))
    desired = _finite_vector(command.desired_world_direction, "command.desired_world_direction")
    fraction = float(command.desired_speed_fraction)

    force = _normalise(desired)
    force += _environment_obstacle_force(position, desired, obstacles, bounds, config)
    force, fraction = _kinematic_cylinder_escape(
        state,
        position,
        platform,
        obstacles,
        config,
        force,
        fraction,
        desired,
    )
    force += _boundary_repulsion(position, bounds)
    if platform == "usv":
        force[2] = 0.0
    force, fraction = _kinematic_boundary_escape(
        state,
        position,
        platform,
        bounds,
        config,
        force,
        fraction,
    )
    if float(np.linalg.norm(force)) <= _EPS:
        return state_dynamics.GuidanceCommand((0.0, 0.0, 0.0), 0.0)
    return state_dynamics.GuidanceCommand(
        tuple(float(value) for value in force),
        float(np.clip(fraction, 0.0, 1.0)),
    )


def _boundary_aware_enemy_escape_direction(
    enemy_state: object,
    enemy_position: np.ndarray,
    platform: str,
    bounds: tuple[tuple[float, float], ...],
    config: object,
    direction: np.ndarray,
) -> np.ndarray:
    """在水平边界预警带内，把外向逃逸意图改为可退出边界带的方向。"""

    warning_range = _finite_float(
        _config_value(config, "repulsion_range_m", 200.0),
        "config.repulsion_range_m",
    )
    if warning_range <= _EPS:
        return direction.copy()

    release_range = 1.5 * warning_range
    velocity_value = _entity_value(enemy_state, "velocity_mps", None)
    velocity = (
        np.zeros(3, dtype=float)
        if velocity_value is None
        else _finite_vector(velocity_value, "enemy_state.velocity_mps")
    )
    risks: list[tuple[int, int]] = []
    for axis in (0, 1):
        low, high = bounds[axis]
        distance_low = float(enemy_position[axis] - low)
        distance_high = float(high - enemy_position[axis])
        if distance_low < warning_range and direction[axis] < -_EPS:
            risks.append((axis, -1))
        elif distance_high < warning_range and direction[axis] > _EPS:
            risks.append((axis, 1))
        elif platform == "uav":
            if (
                warning_range <= distance_low <= release_range
                and direction[axis] < -_EPS
                and velocity[axis] > _EPS
            ):
                risks.append((axis, -1))
            elif (
                warning_range <= distance_high <= release_range
                and direction[axis] > _EPS
                and velocity[axis] < -_EPS
            ):
                risks.append((axis, 1))

    if not risks:
        return direction.copy()

    adjusted = direction.copy()
    if platform == "usv":
        if len(risks) == 1:
            axis, _ = risks[0]
            tangent_axis = 1 - axis
            tangent_low, tangent_high = bounds[tangent_axis]
            distance_to_low = float(enemy_position[tangent_axis] - tangent_low)
            distance_to_high = float(tangent_high - enemy_position[tangent_axis])
            tangent_sign = -1 if distance_to_low > distance_to_high else 1
            tangent_magnitude = abs(float(direction[tangent_axis]))
            if tangent_magnitude <= _EPS:
                tangent_magnitude = 1.0
            adjusted[axis] = 0.0
            adjusted[tangent_axis] = tangent_sign * tangent_magnitude
        else:
            velocity_value = _entity_value(enemy_state, "velocity_mps", None)
            velocity = (
                np.zeros(3, dtype=float)
                if velocity_value is None
                else _finite_vector(velocity_value, "enemy_state.velocity_mps")
            )
            candidates: list[tuple[int, int, float, np.ndarray]] = []
            for axis, outward_sign in risks:
                inward_sign = -outward_sign
                low, high = bounds[axis]
                runway = (
                    float(enemy_position[axis] - low)
                    if inward_sign < 0
                    else float(high - enemy_position[axis])
                )
                candidate = np.zeros(3, dtype=float)
                candidate[axis] = float(inward_sign)
                candidates.append((axis, inward_sign, runway, candidate))

            longest_runway = max(item[2] for item in candidates)
            candidates = [
                item
                for item in candidates
                if longest_runway - item[2] <= _CLEARANCE_TOLERANCE_M
            ]
            if len(candidates) > 1:
                best_velocity = max(float(np.dot(item[3], velocity)) for item in candidates)
                candidates = [
                    item
                    for item in candidates
                    if best_velocity - float(np.dot(item[3], velocity)) <= _EPS
                ]
            if len(candidates) > 1:
                best_original = max(float(np.dot(item[3], direction)) for item in candidates)
                candidates = [
                    item
                    for item in candidates
                    if best_original - float(np.dot(item[3], direction)) <= _EPS
                ]
            _, _, _, candidate = min(
                candidates,
                key=lambda item: (item[0], 0 if item[1] < 0 else 1),
            )
            adjusted[0] = candidate[0]
            adjusted[1] = candidate[1]
        adjusted[2] = 0.0
        return adjusted

    if len(risks) == 1:
        axis, _ = risks[0]
        tangent_axis = 1 - axis
        tangent_low, tangent_high = bounds[tangent_axis]
        distance_to_low = float(enemy_position[tangent_axis] - tangent_low)
        distance_to_high = float(tangent_high - enemy_position[tangent_axis])
        tangent_component = float(direction[tangent_axis])
        if abs(tangent_component) <= _EPS:
            tangent_velocity = float(velocity[tangent_axis])
            if abs(tangent_velocity) > _EPS:
                tangent_sign = 1.0 if tangent_velocity > 0.0 else -1.0
            else:
                tangent_sign = -1.0 if distance_to_low > distance_to_high else 1.0
            adjusted[tangent_axis] = tangent_sign
        adjusted[axis] = (-risks[0][1]) * max(abs(float(direction[axis])), 1.0)
    else:
        for axis, outward_sign in risks:
            adjusted[axis] = (-outward_sign) * max(abs(float(direction[axis])), 1.0)

    z_low, z_high = bounds[2]
    surface = _finite_float(
        _config_value(config, "water_surface_z_m", 0.0),
        "config.water_surface_z_m",
    )
    surface = min(max(surface, z_low), z_high)
    medium = _entity_value(enemy_state, "medium", None)
    if medium not in ("air", "underwater"):
        medium = "underwater" if enemy_position[2] < -_EPS else "air"
    if medium == "air":
        vertical_low, vertical_high = surface, z_high
        default_sign = 1.0
    else:
        vertical_low, vertical_high = z_low, surface
        default_sign = -1.0

    current_z = min(max(float(enemy_position[2]), vertical_low), vertical_high)
    upward_clearance = vertical_high - current_z
    downward_clearance = current_z - vertical_low
    vertical_span = vertical_high - vertical_low
    if vertical_span > _EPS:
        # 当前介质上下各四分之一作为强制回转带，中间一半为滞回安全带；
        # 安全带内优先延续已有垂向速度，以避免净空比较造成方向抖动。
        boundary_band = 0.25 * vertical_span
        bottom_switch = vertical_low + boundary_band
        top_switch = vertical_high - boundary_band
    else:
        bottom_switch = vertical_low
        top_switch = vertical_high

    if current_z <= bottom_switch:
        vertical_sign = 1.0
    elif current_z >= top_switch:
        vertical_sign = -1.0
    elif abs(float(velocity[2])) > _EPS:
        vertical_sign = 1.0 if velocity[2] > 0.0 else -1.0
    elif abs(float(direction[2])) > _EPS:
        vertical_sign = 1.0 if direction[2] > 0.0 else -1.0
    elif upward_clearance > downward_clearance + _CLEARANCE_TOLERANCE_M:
        vertical_sign = 1.0
    elif downward_clearance > upward_clearance + _CLEARANCE_TOLERANCE_M:
        vertical_sign = -1.0
    else:
        vertical_sign = default_sign

    if vertical_sign > 0.0 and upward_clearance <= _EPS:
        vertical_sign = -1.0
    elif vertical_sign < 0.0 and downward_clearance <= _EPS:
        vertical_sign = 1.0
    adjusted[2] = vertical_sign * max(abs(float(direction[2])), 1.0)

    return adjusted


def _segment_distance_to_origin(start: np.ndarray, end: np.ndarray) -> float:
    """返回三维相对位置线段到原点的最近距离。"""

    delta = end - start
    denominator = float(np.dot(delta, delta))
    if denominator <= _EPS:
        return float(np.linalg.norm(start))
    fraction = float(np.clip(-float(np.dot(start, delta)) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(start + fraction * delta))


def _predictive_escape_directions(
    preferred_direction: np.ndarray,
    legacy_direction: np.ndarray,
    current_velocity: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """生成保持、左右、升降及组合机动的确定性世界系方向。"""

    preferred = _normalise(preferred_direction)
    current = _normalise(current_velocity)
    if float(np.linalg.norm(current)) <= _EPS:
        current = preferred.copy()
    horizontal = preferred.copy()
    horizontal[2] = 0.0
    if float(np.linalg.norm(horizontal)) <= _EPS:
        horizontal = current.copy()
        horizontal[2] = 0.0
    if float(np.linalg.norm(horizontal)) <= _EPS:
        horizontal = np.array([1.0, 0.0, 0.0], dtype=float)
    horizontal = _normalise(horizontal)
    left = np.array([-horizontal[1], horizontal[0], 0.0], dtype=float)
    right = -left
    vertical = np.array([0.0, 0.0, 1.0], dtype=float)

    raw_candidates = (
        current,
        preferred,
        _normalise(legacy_direction),
        left,
        right,
        _normalise(horizontal + vertical),
        _normalise(horizontal - vertical),
        _normalise(left + vertical),
        _normalise(right + vertical),
        _normalise(left - vertical),
        _normalise(right - vertical),
    )
    candidates: list[np.ndarray] = []
    for candidate in raw_candidates:
        if float(np.linalg.norm(candidate)) <= _EPS:
            continue
        if any(np.allclose(candidate, existing, rtol=0.0, atol=1e-12) for existing in candidates):
            continue
        candidates.append(candidate)
    return tuple(candidates)


def _predictive_enemy_escape_command(
    enemy_state: state_dynamics.TruthState,
    threat_states: tuple[object, ...],
    config: object,
    preferred_direction: np.ndarray,
    legacy_direction: np.ndarray,
    speed_fraction: float,
) -> state_dynamics.GuidanceCommand | None:
    """以非互惠短时预测选择敌方 UAV 的可达规避机动。"""

    if enemy_state.platform != "uav" or enemy_state.uav_state is None or not threat_states:
        return None
    dt_s = _finite_float(_config_value(config, "dt_s", 0.1), "config.dt_s")
    if dt_s <= _EPS:
        return None
    bounds = _bounds(_config_value(config, "map_bounds_m", ()))
    obstacles = tuple(_config_value(config, "obstacles", ()))
    hard_clearance = _hard_clearance(config)
    collision_distance = _finite_float(
        _config_value(config, "collision_distance_m", 1.0),
        "config.collision_distance_m",
    )
    collision_cone_radius = max(collision_distance, hard_clearance)
    current_velocity = state_dynamics.world_velocity(enemy_state)
    directions = _predictive_escape_directions(
        preferred_direction,
        legacy_direction,
        current_velocity,
    )
    threat_kinematics: list[tuple[np.ndarray, np.ndarray]] = []
    for threat in threat_states:
        position = _finite_vector(_entity_value(threat, "position_m"), "striker.position_m")
        velocity_value = _entity_value(threat, "velocity_mps", None)
        velocity = (
            np.zeros(3, dtype=float)
            if velocity_value is None
            else _finite_vector(velocity_value, "striker.velocity_mps")
        )
        threat_kinematics.append((position, velocity))

    best: tuple[tuple[float, float, float, float, int], np.ndarray] | None = None
    for candidate_index, direction in enumerate(directions):
        predicted = enemy_state
        elapsed_s = 0.0
        minimum_separation = math.inf
        minimum_boundary_clearance = math.inf
        previous_enemy_position = state_dynamics.world_position(predicted)
        previous_threat_positions = [position.copy() for position, _ in threat_kinematics]
        feasible = True
        while elapsed_s < _PREDICTIVE_ESCAPE_HORIZON_S - _EPS:
            step_s = min(dt_s, _PREDICTIVE_ESCAPE_HORIZON_S - elapsed_s)
            raw_command = state_dynamics.GuidanceCommand(
                tuple(float(value) for value in direction),
                speed_fraction,
            )
            safe_command = apply_environment_safety(predicted, raw_command, config)
            predicted = state_dynamics.propagate_truth_state(
                predicted,
                safe_command,
                config,
                step_s,
            )
            elapsed_s += step_s
            enemy_position = state_dynamics.world_position(predicted)
            if not _inside_map(enemy_position, bounds):
                feasible = False
                break
            if _point_clearance(enemy_position, obstacles) < hard_clearance - _CLEARANCE_TOLERANCE_M:
                feasible = False
                break
            boundary_clearance = min(
                min(float(enemy_position[axis] - low), float(high - enemy_position[axis]))
                for axis, (low, high) in enumerate(bounds)
            )
            minimum_boundary_clearance = min(minimum_boundary_clearance, boundary_clearance)
            for threat_index, (threat_position, threat_velocity) in enumerate(threat_kinematics):
                predicted_threat_position = threat_position + threat_velocity * elapsed_s
                relative_start = previous_enemy_position - previous_threat_positions[threat_index]
                relative_end = enemy_position - predicted_threat_position
                minimum_separation = min(
                    minimum_separation,
                    _segment_distance_to_origin(relative_start, relative_end),
                )
                previous_threat_positions[threat_index] = predicted_threat_position
            previous_enemy_position = enemy_position

        if not feasible or minimum_separation < collision_cone_radius - _CLEARANCE_TOLERANCE_M:
            continue
        final_velocity = state_dynamics.world_velocity(predicted)
        final_direction = _normalise(final_velocity)
        continuity = float(np.dot(final_direction, _normalise(current_velocity)))
        preference = float(np.dot(direction, _normalise(preferred_direction)))
        score = (
            minimum_separation,
            minimum_boundary_clearance,
            continuity,
            preference,
            -candidate_index,
        )
        if best is None or score > best[0]:
            best = (score, direction)

    if best is None:
        return None
    return state_dynamics.GuidanceCommand(
        tuple(float(value) for value in best[1]),
        speed_fraction,
    )


def enemy_escape_intent(
    enemy_state: object,
    friendly_strikers: Iterable[object],
    config: object,
    d_near_m: float,
    d_far_m: float,
) -> state_dynamics.GuidanceCommand:
    """只按当前主威胁生成不含环境项的确定性逃逸任务意图。"""

    enemy_position = _finite_vector(_entity_value(enemy_state, "position_m"), "enemy_state.position_m")
    platform = _entity_value(enemy_state, "platform")
    if platform not in ("uav", "usv"):
        raise ValueError("enemy_state.platform must be 'uav' or 'usv'")
    near = _finite_float(d_near_m, "d_near_m")
    far = _finite_float(d_far_m, "d_far_m")
    if near < 0.0 or far <= near:
        raise ValueError("d_near_m and d_far_m must satisfy 0 <= near < far")
    allowed_platforms = {"uav"} if platform == "uav" else {"uav", "usv"}
    candidates: list[tuple[float, str, object, np.ndarray]] = []
    for sequence_index, striker in enumerate(friendly_strikers):
        if _entity_value(striker, "alive", True) is not True:
            continue
        if _entity_value(striker, "role") != "striker":
            continue
        if _entity_value(striker, "side", "friendly") != "friendly":
            continue
        if _entity_value(striker, "platform") not in allowed_platforms:
            continue
        position = _finite_vector(_entity_value(striker, "position_m"), "striker.position_m")
        distance = float(np.linalg.norm(position - enemy_position))
        identifier = str(_entity_value(striker, "unit_id", f"{sequence_index:09d}"))
        candidates.append((distance, identifier, striker, position))
    candidates.sort(key=lambda item: (item[0], item[1]))

    force = np.zeros(3, dtype=float)
    threat_distance = math.inf
    if candidates:
        threat_distance, _, _, threat_position = candidates[0]
        delta = enemy_position - threat_position
        norm = float(np.linalg.norm(delta))
        force += delta / norm if norm > _EPS else np.array([1.0, 0.0, 0.0])

    if platform == "usv":
        force[2] = 0.0
    if float(np.linalg.norm(force)) <= _EPS:
        force = np.array([1.0, 0.0, 0.0])
    preferred_force = force.copy()
    legacy_force = _boundary_aware_enemy_escape_direction(
        enemy_state,
        enemy_position,
        platform,
        _bounds(_config_value(config, "map_bounds_m", ())),
        config,
        force,
    )

    if not math.isfinite(threat_distance) or threat_distance >= far:
        fraction = 0.60
    elif threat_distance <= near:
        fraction = 1.0
    else:
        fraction = 0.60 + 0.40 * (far - threat_distance) / (far - near)
    if (
        _config_value(config, "enemy_predictive_escape_enabled", False) is True
        and isinstance(enemy_state, state_dynamics.TruthState)
        and platform == "uav"
    ):
        predictive = _predictive_enemy_escape_command(
            enemy_state,
            tuple(item[2] for item in candidates),
            config,
            preferred_force,
            legacy_force,
            float(fraction),
        )
        if predictive is not None:
            return predictive
    return state_dynamics.GuidanceCommand(
        tuple(float(value) for value in legacy_force),
        float(fraction),
    )


def enemy_escape_guidance(
    enemy_state: object,
    friendly_strikers: Iterable[object],
    config: object,
    d_near_m: float,
    d_far_m: float,
) -> state_dynamics.GuidanceCommand:
    """保留 Task 5 的完整逃逸接口；生产 Task 7 另用纯任务意图入口。"""

    enemy_position = _finite_vector(_entity_value(enemy_state, "position_m"), "enemy_state.position_m")
    platform = _entity_value(enemy_state, "platform")
    if platform not in ("uav", "usv"):
        raise ValueError("enemy_state.platform must be 'uav' or 'usv'")
    near = _finite_float(d_near_m, "d_near_m")
    far = _finite_float(d_far_m, "d_far_m")
    if near < 0.0 or far <= near:
        raise ValueError("d_near_m and d_far_m must satisfy 0 <= near < far")
    bounds = _bounds(_config_value(config, "map_bounds_m", ()))
    intent = enemy_escape_intent(enemy_state, friendly_strikers, config, near, far)
    force = np.asarray(intent.desired_world_direction, dtype=float).copy()
    obstacles = tuple(_config_value(config, "obstacles", ()))
    force += combined_guidance(
        enemy_position,
        enemy_position,
        obstacles,
        bounds,
        config,
    )
    force += _boundary_repulsion(enemy_position, bounds)
    if platform == "usv":
        force[2] = 0.0
    if float(np.linalg.norm(force)) <= _EPS:
        force = np.array([1.0, 0.0, 0.0])
    force, fraction = _kinematic_boundary_escape(
        enemy_state,
        enemy_position,
        platform,
        bounds,
        config,
        force,
        intent.desired_speed_fraction,
    )
    return state_dynamics.GuidanceCommand(tuple(float(value) for value in force), float(fraction))


__all__ = (
    "VoxelIndex",
    "PlanResult",
    "RouteState",
    "PlanApplication",
    "apply_plan_result",
    "compute_intercept_point",
    "plan_astar",
    "segment_clearance_to_cylinder",
    "advance_route",
    "replan_reasons",
    "task_intent_direction",
    "combined_guidance",
    "apply_environment_safety",
    "enemy_escape_intent",
    "enemy_escape_guidance",
)
