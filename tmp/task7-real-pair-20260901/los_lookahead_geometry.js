(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.LosLookaheadGeometry = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const EPSILON = 1e-9;

  function point3(value, label) {
    if (!Array.isArray(value) || value.length < 3) {
      throw new TypeError(`${label} 必须是三维坐标`);
    }
    const result = value.slice(0, 3).map(Number);
    if (!result.every(Number.isFinite)) {
      throw new TypeError(`${label} 必须包含有限数值`);
    }
    return result;
  }

  function subtract(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function addScaled(origin, direction, scale) {
    return [
      origin[0] + direction[0] * scale,
      origin[1] + direction[1] * scale,
      origin[2] + direction[2] * scale,
    ];
  }

  function dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function norm(vector) {
    return Math.sqrt(dot(vector, vector));
  }

  function projectAndLookahead(positionM, waypointsM, lookaheadM) {
    const position = point3(positionM, "当前位置");
    if (!Array.isArray(waypointsM) || waypointsM.length < 2) {
      throw new TypeError("A* 路线至少需要两个点");
    }
    const points = waypointsM.map((point, index) => point3(point, `A* 路线点 ${index}`));
    const lookahead = Number(lookaheadM);
    if (!Number.isFinite(lookahead) || lookahead < 0) {
      throw new RangeError("前视距离必须是非负有限数值");
    }

    let best = null;
    let progressBeforeSegmentM = 0;
    let cumulativeLengthM = 0;
    for (let index = 0; index < points.length - 1; index += 1) {
      const start = points[index];
      const end = points[index + 1];
      const segment = subtract(end, start);
      const lengthSquared = dot(segment, segment);
      const segmentLength = Math.sqrt(lengthSquared);
      if (lengthSquared <= EPSILON) {
        continue;
      }
      const offset = subtract(position, start);
      const fraction = Math.max(0, Math.min(1, dot(offset, segment) / lengthSquared));
      const projection = addScaled(start, segment, fraction);
      const distanceSquared = dot(subtract(position, projection), subtract(position, projection));
      if (!best || distanceSquared < best.distanceSquared - EPSILON) {
        best = {
          distanceSquared,
          fraction,
          projection,
          segmentIndex: index,
          segmentLength,
          pathProgressM: cumulativeLengthM + fraction * segmentLength,
        };
      }
      cumulativeLengthM += segmentLength;
    }

    if (!best) {
      throw new RangeError("A* 路线不能全部由重复点组成");
    }

    let remainingM = lookahead;
    let cursor = best.projection.slice();
    for (let index = best.segmentIndex; index < points.length - 1; index += 1) {
      const segmentEnd = points[index + 1];
      const vector = subtract(segmentEnd, cursor);
      const availableM = norm(vector);
      if (availableM > EPSILON && remainingM <= availableM + EPSILON) {
        cursor = addScaled(cursor, vector, Math.min(1, remainingM / availableM));
        remainingM = 0;
        break;
      }
      remainingM = Math.max(0, remainingM - availableM);
      cursor = segmentEnd.slice();
    }

    return {
      projectionPointM: best.projection,
      lookaheadPointM: cursor,
      crossTrackDistanceM: Math.sqrt(best.distanceSquared),
      projectionSegmentIndex: best.segmentIndex,
      pathProgressM: best.pathProgressM,
      requestedLookaheadM: lookahead,
      realizedLookaheadM: lookahead - remainingM,
    };
  }

  return { projectAndLookahead };
});
