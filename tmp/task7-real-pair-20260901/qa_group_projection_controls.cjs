const fs = require("fs");
const vm = require("vm");
const assert = require("assert/strict");

const html = fs.readFileSync(process.argv[2], "utf8");
assert.equal((html.match(/id="reset-xz-camera"/g) || []).length, 1, "one X-Z reset button");
assert.equal((html.match(/id="current-guidance-mode"/g) || []).length, 1, "one selected-unit mode chip");

const block = html.match(/\/\* group-xz-controls-start \*\/([\s\S]*?)\/\* group-xz-controls-end \*\//);
assert.ok(block, "executable X-Z interaction block must exist");

const listeners = {};
let resetHandler = null;
let drawCalls = 0;
let prevented = 0;
const canvasXZ = {
  style: {},
  addEventListener(name, handler) { listeners[name] = handler; },
  getBoundingClientRect() { return {left: 0, top: 0, width: 400, height: 200}; },
  setPointerCapture() {},
};
function xzViewBounds() { return {x: [0, 3000], y: [-200, 300]}; }
xzViewBounds.camera = {zoom: 1, dx: 0, dz: 0};
function xzPlotGeometry(width, height) {
  const camera = xzViewBounds.camera;
  const scaleX = width / 3000 * camera.zoom;
  const scaleZ = height / 500 * camera.zoom;
  const cx = 1500 + camera.dx;
  const cz = 50 + camera.dz;
  return {
    left: 0,
    bottom: height,
    scaleX,
    scaleZ,
    bounds: {
      x: [cx - width / (2 * scaleX), cx + width / (2 * scaleX)],
      y: [cz - height / (2 * scaleZ), cz + height / (2 * scaleZ)],
    },
  };
}
const document = {
  getElementById(identifier) {
    assert.equal(identifier, "reset-xz-camera");
    return {addEventListener(name, handler) { assert.equal(name, "click"); resetHandler = handler; }};
  },
};
vm.runInNewContext(block[1], {
  canvasXZ,
  xzViewBounds,
  xzPlotGeometry,
  document,
  drawAll() { drawCalls += 1; },
  clamp(value, low, high) { return Math.max(low, Math.min(high, value)); },
});

for (const name of ["wheel", "pointerdown", "pointermove", "pointerup", "pointercancel", "lostpointercapture", "dblclick"]) {
  assert.equal(typeof listeners[name], "function", `${name} listener`);
}
assert.equal(canvasXZ.style.cursor, "grab");
assert.equal(canvasXZ.style.touchAction, "none");

listeners.wheel({
  preventDefault() { prevented += 1; },
  clientX: 200,
  clientY: 100,
  deltaY: -1,
});
assert.equal(prevented, 1);
assert.ok(xzViewBounds.camera.zoom > 1, "wheel zooms X-Z around the cursor");

const beforePan = {...xzViewBounds.camera};
listeners.pointerdown({button: 0, preventDefault() {}, clientX: 100, clientY: 80, pointerId: 7});
listeners.pointermove({clientX: 130, clientY: 105, pointerId: 7});
listeners.pointerup({pointerId: 7});
assert.notEqual(xzViewBounds.camera.dx, beforePan.dx, "drag pans x");
assert.notEqual(xzViewBounds.camera.dz, beforePan.dz, "drag pans z");

listeners.dblclick({preventDefault() { prevented += 1; }});
assert.deepEqual({...xzViewBounds.camera}, {zoom: 1, dx: 0, dz: 0});
xzViewBounds.camera = {zoom: 2, dx: 25, dz: -10};
assert.equal(typeof resetHandler, "function");
resetHandler();
assert.deepEqual({...xzViewBounds.camera}, {zoom: 1, dx: 0, dz: 0});
assert.ok(drawCalls >= 4, "all interactions redraw the synchronized views");

console.log("PASS: X-Z wheel zoom, drag pan, and both reset paths are executable");
