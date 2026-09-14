"""A* 原始航点账本与局部圆滑连续参考。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


_EPS = 1e-12


def _points(value: object, name: str = "waypoints") -> np.ndarray:
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError(f"{name} 必须是形状为 (N, 3) 且 N>0 的数组")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} 不能包含非有限数值")
    result = points.copy()
    result.setflags(write=False)
    return result


def _finite_positive(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} 必须是有限正数")
    return result


def _finite_nonnegative(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} 必须是有限非负数")
    return result


def _unit(vector: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > _EPS:
        return vector / norm
    if fallback is not None:
        fallback_norm = float(np.linalg.norm(fallback))
        if fallback_norm > _EPS:
            return fallback / fallback_norm
    return np.array([1.0, 0.0, 0.0], dtype=float)


def _nonzero_direction(points: np.ndarray, start: int, step: int) -> np.ndarray:
    index = start
    while 0 <= index + step < len(points):
        candidate = points[index + step] - points[index]
        if float(np.linalg.norm(candidate)) > _EPS:
            return _unit(candidate)
        index += step
    return np.array([1.0, 0.0, 0.0], dtype=float)


def _turn_speed(
    incoming: np.ndarray,
    outgoing: np.ndarray,
    cruise_mps: float,
    minimum_speed_mps: float,
) -> float:
    cosine = float(np.clip(np.dot(incoming, outgoing), -1.0, 1.0))
    angle = math.acos(cosine)
    return max(minimum_speed_mps, cruise_mps * math.cos(0.5 * angle))


@dataclass(frozen=True)
class _Piece:
    kind: Literal["line", "quadratic"]
    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray | None
    length_m: float
    table_t: np.ndarray
    table_s: np.ndarray

    def __post_init__(self) -> None:
        for name in ("p0", "p1", "table_t", "table_s"):
            value = getattr(self, name)
            value.setflags(write=False)
        if self.p2 is not None:
            self.p2.setflags(write=False)

    def position_tangent(self, local_distance_m: float) -> tuple[np.ndarray, np.ndarray]:
        if self.length_m <= _EPS:
            tangent = self.p1 - self.p0
            if self.p2 is not None:
                tangent = self.p2 - self.p0
            return self.p0.copy(), _unit(tangent)
        local = float(np.clip(local_distance_m, 0.0, self.length_m))
        if self.kind == "line":
            tangent = self.p1 - self.p0
            return self.p0 + tangent * (local / self.length_m), _unit(tangent)
        assert self.p2 is not None
        t = float(np.interp(local, self.table_s, self.table_t))
        one_minus = 1.0 - t
        position = one_minus * one_minus * self.p0 + 2.0 * one_minus * t * self.p1 + t * t * self.p2
        tangent = 2.0 * (one_minus * (self.p1 - self.p0) + t * (self.p2 - self.p1))
        return position, _unit(tangent)


def _line_piece(start: np.ndarray, end: np.ndarray) -> _Piece | None:
    tangent = end - start
    length = float(np.linalg.norm(tangent))
    if length <= _EPS:
        return None
    return _Piece(
        "line",
        start.copy(),
        end.copy(),
        None,
        length,
        np.array([0.0, 1.0], dtype=float),
        np.array([0.0, length], dtype=float),
    )


def _quadratic_piece(start: np.ndarray, control: np.ndarray, end: np.ndarray) -> _Piece | None:
    if float(np.linalg.norm(end - start)) <= _EPS:
        return None
    table_t = np.linspace(0.0, 1.0, 65)
    one_minus = 1.0 - table_t
    positions = (
        one_minus[:, None] ** 2 * start[None, :]
        + 2.0 * one_minus[:, None] * table_t[:, None] * control[None, :]
        + table_t[:, None] ** 2 * end[None, :]
    )
    increments = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    table_s = np.concatenate(([0.0], np.cumsum(increments)))
    length = float(table_s[-1])
    if length <= _EPS:
        return None
    return _Piece(
        "quadratic",
        start.copy(),
        control.copy(),
        end.copy(),
        length,
        table_t,
        table_s,
    )


class WaypointTracker:
    """只用实际位置按序确认原始航点，参考曲线不能推进该账本。"""

    def __init__(self, waypoints: object, radius_m: float) -> None:
        self._waypoints = _points(waypoints)
        self.radius_m = _finite_positive(radius_m, "radius_m")
        self._next_index = 0
        self._reached: list[int] = []

    @property
    def waypoints(self) -> np.ndarray:
        return self._waypoints

    @property
    def next_index(self) -> int:
        return self._next_index

    @property
    def reached_indices(self) -> tuple[int, ...]:
        return tuple(self._reached)

    def observe(self, position_w_m: object) -> int | None:
        position = np.asarray(position_w_m, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_w_m 必须是长度为 3 的有限向量")
        if self._next_index >= len(self._waypoints):
            return None
        distance = float(np.linalg.norm(position - self._waypoints[self._next_index]))
        if distance > self.radius_m:
            return None
        reached = self._next_index
        self._reached.append(reached)
        self._next_index += 1
        return reached


class ReferencePath:
    """以弧长参数化的局部圆滑参考，原始航点只读保留。"""

    def __init__(
        self,
        waypoints: np.ndarray,
        pieces: list[_Piece],
        piece_starts_m: np.ndarray,
        raw_waypoint_distances_m: np.ndarray,
        speed_anchor_distances_m: np.ndarray,
        speed_anchor_values_mps: np.ndarray,
        cruise_mps: float,
        special_turn_indices: tuple[int, ...],
    ) -> None:
        self.waypoints = waypoints
        self._pieces = tuple(pieces)
        self._piece_starts_m = piece_starts_m.copy()
        self._piece_starts_m.setflags(write=False)
        self.raw_waypoint_distances_m = raw_waypoint_distances_m.copy()
        self.raw_waypoint_distances_m.setflags(write=False)
        self._speed_anchor_distances_m = speed_anchor_distances_m.copy()
        self._speed_anchor_distances_m.setflags(write=False)
        self._speed_anchor_values_mps = speed_anchor_values_mps.copy()
        self._speed_anchor_values_mps.setflags(write=False)
        self.cruise_mps = cruise_mps
        self.special_turn_indices = tuple(int(index) for index in special_turn_indices)
        self.total_length_m = float(sum(piece.length_m for piece in pieces))

    def _piece_at(self, distance_m: float) -> tuple[_Piece, float]:
        if not self._pieces:
            raise RuntimeError("reference path has no nonzero geometric segment")
        distance = float(np.clip(distance_m, 0.0, self.total_length_m))
        index = int(np.searchsorted(self._piece_starts_m, distance, side="right") - 1)
        index = max(0, min(index, len(self._pieces) - 1))
        return self._pieces[index], distance - float(self._piece_starts_m[index])

    def sample(self, distance_m: float) -> tuple[np.ndarray, np.ndarray, float]:
        distance = float(distance_m)
        if not math.isfinite(distance):
            raise ValueError("distance_m 必须是有限数值")
        if self.total_length_m <= _EPS:
            return self.waypoints[0].copy(), np.array([1.0, 0.0, 0.0]), 0.0
        piece, local = self._piece_at(distance)
        position, direction = piece.position_tangent(local)
        speed = float(
            np.interp(
                np.clip(distance, 0.0, self.total_length_m),
                self._speed_anchor_distances_m,
                self._speed_anchor_values_mps,
            )
        )
        return position, direction, speed


def build_reference(
    waypoints: object,
    radius_m: float,
    cruise_mps: float,
    *,
    minimum_speed_mps: float = 0.5,
) -> ReferencePath:
    """保留原始航点，围绕内部转角生成局部二次 Bézier 参考。"""

    points = _points(waypoints)
    radius = _finite_positive(radius_m, "radius_m")
    cruise = _finite_positive(cruise_mps, "cruise_mps")
    minimum_speed = _finite_nonnegative(minimum_speed_mps, "minimum_speed_mps")
    if minimum_speed > cruise:
        raise ValueError("minimum_speed_mps 不能高于 cruise_mps")

    geometry_points = [points[0].copy()]
    raw_to_geometry = [0]
    for point in points[1:]:
        if float(np.linalg.norm(point - geometry_points[-1])) <= _EPS:
            raw_to_geometry.append(len(geometry_points) - 1)
        else:
            geometry_points.append(point.copy())
            raw_to_geometry.append(len(geometry_points) - 1)
    geometry = np.asarray(geometry_points, dtype=float)
    raw_to_geometry_array = np.asarray(raw_to_geometry, dtype=int)
    n_geometry = len(geometry)

    entries = [geometry[index].copy() for index in range(n_geometry)]
    exits = [geometry[index].copy() for index in range(n_geometry)]
    corner_speeds = np.full(n_geometry, cruise, dtype=float)
    special_turn_geometry_indices: set[int] = set()
    for index in range(1, n_geometry - 1):
        incoming = _unit(geometry[index] - geometry[index - 1])
        outgoing = _unit(geometry[index + 1] - geometry[index])
        cosine = float(np.clip(np.dot(incoming, outgoing), -1.0, 1.0))
        if cosine <= -1.0 + 1e-10:
            # 精确掉头不能用非零速度拼接反向切向量；保留两个原始线段，
            # 在其公共航点给出零速恢复点，允许方向 PID 停稳后再反转。
            corner_speeds[index] = 0.0
            special_turn_geometry_indices.add(index)
            continue
        corner_speeds[index] = _turn_speed(incoming, outgoing, cruise, minimum_speed)
        previous_length = float(np.linalg.norm(geometry[index] - geometry[index - 1]))
        next_length = float(np.linalg.norm(geometry[index + 1] - geometry[index]))
        if previous_length <= _EPS or next_length <= _EPS:
            continue
        blend = min(0.8 * radius, 0.25 * previous_length, 0.25 * next_length)
        entries[index] = geometry[index] - incoming * blend
        exits[index] = geometry[index] + outgoing * blend

    pieces: list[_Piece] = []
    cursor = geometry[0].copy()
    cumulative = 0.0
    geometry_raw_distances = np.zeros(n_geometry, dtype=float)
    for index in range(1, n_geometry - 1):
        line = _line_piece(cursor, entries[index])
        if line is not None:
            pieces.append(line)
            cumulative += line.length_m
        if index in special_turn_geometry_indices:
            geometry_raw_distances[index] = cumulative
            cursor = exits[index]
            continue
        curve = _quadratic_piece(entries[index], geometry[index], exits[index])
        if curve is not None:
            geometry_raw_distances[index] = cumulative + 0.5 * curve.length_m
            pieces.append(curve)
            cumulative += curve.length_m
        else:
            geometry_raw_distances[index] = cumulative
        cursor = exits[index]
    final_line = _line_piece(cursor, geometry[-1])
    if final_line is not None:
        pieces.append(final_line)
        cumulative += final_line.length_m
    if n_geometry:
        geometry_raw_distances[0] = 0.0
        geometry_raw_distances[-1] = cumulative

    if not pieces:
        geometry_raw_distances[:] = 0.0
    else:
        geometry_raw_distances = np.maximum.accumulate(
            np.clip(geometry_raw_distances, 0.0, cumulative)
        )
    raw_distances = geometry_raw_distances[raw_to_geometry_array]
    raw_distances[0] = 0.0
    raw_distances[-1] = cumulative
    speed_distances = raw_distances.copy()
    corner_speeds[0] = cruise
    corner_speeds[-1] = 0.0
    speed_values = corner_speeds[raw_to_geometry_array]
    speed_values[0] = cruise
    speed_values[-1] = 0.0
    special_turn_indices = tuple(
        raw_index
        for raw_index, geometry_index in enumerate(raw_to_geometry_array)
        if geometry_index in special_turn_geometry_indices
    )
    return ReferencePath(
        points,
        pieces,
        np.concatenate(([0.0], np.cumsum([piece.length_m for piece in pieces[:-1]])))
        if pieces
        else np.zeros(0, dtype=float),
        raw_distances,
        speed_distances,
        speed_values,
        cruise,
        special_turn_indices,
    )


__all__ = ["ReferencePath", "WaypointTracker", "build_reference"]
