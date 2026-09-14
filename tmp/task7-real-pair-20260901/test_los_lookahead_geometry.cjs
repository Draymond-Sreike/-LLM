const test = require('node:test');
const assert = require('node:assert/strict');

function loadGeometry() {
  try {
    return require('./los_lookahead_geometry.js');
  } catch (error) {
    assert.fail(`LOS 前视几何尚未实现: ${error.message}`);
  }
}

test('直线路段上的投影点和前视点按路径弧长计算', () => {
  const { projectAndLookahead } = loadGeometry();
  const result = projectAndLookahead(
    [4, 2, 0],
    [[0, 0, 0], [10, 0, 0], [10, 10, 0]],
    3,
  );

  assert.deepEqual(result.projectionPointM, [4, 0, 0]);
  assert.deepEqual(result.lookaheadPointM, [7, 0, 0]);
  assert.equal(result.crossTrackDistanceM, 2);
  assert.equal(result.projectionSegmentIndex, 0);
});

test('前视距离跨过拐角时沿折线继续累计', () => {
  const { projectAndLookahead } = loadGeometry();
  const result = projectAndLookahead(
    [9, 0.2, 0],
    [[0, 0, 0], [10, 0, 0], [10, 10, 0]],
    3,
  );

  assert.deepEqual(result.projectionPointM, [9, 0, 0]);
  assert.deepEqual(result.lookaheadPointM, [10, 2, 0]);
});

test('前视距离超过剩余路线时停在A星终点', () => {
  const { projectAndLookahead } = loadGeometry();
  const result = projectAndLookahead(
    [9, 0, 0],
    [[0, 0, 0], [10, 0, 0]],
    50,
  );

  assert.deepEqual(result.lookaheadPointM, [10, 0, 0]);
});
