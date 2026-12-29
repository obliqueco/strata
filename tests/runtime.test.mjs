import assert from "node:assert/strict";
import test from "node:test";
import {
  Dynamics,
  FixedStep,
  FrameLoop,
  Pacing,
  packTerrain,
} from "@strata/engine";

function display(t) {
  let id = 0;
  const callbacks = new Map();
  globalThis.requestAnimationFrame = (cb) => {
    callbacks.set(++id, cb);
    return id;
  };
  globalThis.cancelAnimationFrame = (key) => callbacks.delete(key);
  t.after(() => {
    delete globalThis.requestAnimationFrame;
    delete globalThis.cancelAnimationFrame;
  });
  return {
    callbacks,
    advance(time) {
      assert.equal(callbacks.size, 1);
      const [[key, cb]] = callbacks;
      callbacks.delete(key);
      cb(time);
    },
    busy: false,
    gpuBusy() {
      return this.busy;
    },
    gpuTime: () => 0,
    setRenderScale(scale, fast) {
      this.scale = scale;
      this.fast = fast;
    },
    resize(width, height, hdr) {
      this.output = { width, height, hdr };
    },
  };
}

test("a 120 Hz simulation advances by elapsed time, not submitted frame count", () => {
  const clock = new FixedStep(120);
  for (const hz of [30, 59, 60, 120, 144, 165, 240]) {
    let ticks = 0;
    for (let n = 0; n < hz * 3; ++n) ticks += clock.advance(1 / hz);
    assert.equal(ticks, 360);
    assert.ok(clock.fraction < 1e-9);
    clock.reset();
  }
  assert.equal(clock.advance(1 / 240), 0);
  assert.equal(clock.fraction, 0.5);
  assert.equal(clock.advance(Number.NaN), 0);
  assert.equal(clock.advance(1 / 240), 1);
  assert.throws(() => new FixedStep(0), RangeError);
});

test("GPU pressure defers a tick without losing its simulation time", (t) => {
  const target = display(t);
  const loop = new FrameLoop();
  const ticks = [];
  loop.start(
    target,
    () => "running",
    (tick) => ticks.push(tick),
  );
  target.advance(10);
  target.busy = true;
  target.advance(26);
  target.advance(42);
  target.busy = false;
  target.advance(58);
  assert.deepEqual(
    ticks.map(({ elapsed }) => elapsed),
    [0, 0.048],
  );
  loop.stop();
  assert.equal(target.callbacks.size, 0);
});

test("uneven GPU pressure leaves headroom before missed refreshes", () => {
  const pacing = new Pacing();
  const budget = 1000 / 60;
  for (const ms of [13, 19, 13, 19, 14, 18.5, 14, 15])
    pacing.update(budget, ms);
  assert.equal(pacing.scale, 0.94);
  for (let i = 0; i < 500; i++) pacing.update(budget, 14.5);
  assert.equal(pacing.scale, 0.94);
  for (let i = 0; i < 500; i++) pacing.update(budget, 7);
  assert.equal(pacing.scale, 1);
  for (let i = 0; i < 100; i++) pacing.update(budget * 2, 29);
  assert.equal(pacing.scale, 0.6);
});

test("pause, suspend and photo preview each have their own time origin", (t) => {
  const target = display(t);
  const loop = new FrameLoop();
  const elapsed = [];
  let mode = "running";
  loop.start(
    target,
    () => mode,
    (tick) => elapsed.push(tick.interval),
  );
  target.advance(0);
  target.advance(17);
  mode = "suspended";
  target.advance(34);
  mode = "running";
  target.advance(5000);
  mode = "preview";
  target.advance(5016);
  target.advance(5033);
  mode = "paused";
  target.advance(5100);
  mode = "running";
  target.advance(8000);
  assert.deepEqual(elapsed, [0, 17, 0, 0, 17, 0, 0]);
  loop.stop();
});

test("calibration, fixed reference steps, capture and restart do not leak callbacks", (t) => {
  const target = display(t);
  const loop = new FrameLoop({ step: 1 / 60 });
  loop.measure();
  for (let i = 0; i < 20; ++i) target.advance(i * 6);
  let ticks = 0;
  loop.start(
    target,
    () => "running",
    ({ elapsed, interval }) => {
      if (++ticks === 1) return;
      assert.equal(interval, 12);
      assert.equal(elapsed, 1 / 60);
      if (ticks === 7) {
        loop.start(
          target,
          () => "preview",
          () => false,
        );
        return false;
      }
    },
  );
  for (let i = 0; i < 7; ++i) target.advance(120 + i * 12);
  assert.ok(target.fast);
  assert.ok(target.scale < 1);
  const size = { width: 2048, height: 1024 };
  loop.resize(target, size, false, true);
  assert.deepEqual(target.output, { ...size, hdr: false });
  assert.equal(target.scale, 1);
  assert.equal(target.fast, false);
  target.advance(204);
  assert.equal(target.callbacks.size, 0);
});

test("a dynamics adapter checks the current heap after growth, alignment and bounds", () => {
  const m = {
    HEAPF64: Float64Array.of(0, 9, 8),
    _reset: () => 8,
    _step() {
      this.HEAPF64 = Float64Array.of(0, 0, 2, 4);
      return 16;
    },
    _telemetry: () => 16,
  };
  const dynamics = new Dynamics(m, 2);
  assert.deepEqual([...dynamics.reset()], [9, 8]);
  assert.deepEqual([...dynamics.step()], [2, 4]);
  assert.throws(() => dynamics.telemetry(3), RangeError);
  assert.throws(() => dynamics.telemetry(-1), RangeError);
  m.HEAPF64[2] = Number.NaN;
  assert.throws(() => dynamics.telemetry(1), /state/);
  for (const ptr of [0, 3, 32, -8]) {
    m._reset = () => ptr;
    assert.throws(() => dynamics.reset(), RangeError);
  }
});

test("terrain packing preserves material channels and mip order in place", () => {
  const data = Uint8Array.of(
    255,
    0,
    0,
    255,
    0,
    0,
    0,
    255,
    140,
    122,
    249,
    255,
    131,
    123,
    252,
    255,
    230,
    170,
    0,
    255,
    200,
    161,
    1,
    255,
    4,
    3,
    2,
    1,
    8,
    7,
    6,
    5,
  );
  assert.equal(packTerrain(data, 4, [1]), data);
  assert.deepEqual(
    [...data],
    [
      255, 0, 0, 230, 0, 0, 0, 200, 140, 122, 170, 0, 131, 123, 161, 1, 140,
      122, 128, 230, 131, 123, 0, 200, 4, 3, 2, 1, 8, 7, 6, 5,
    ],
  );
  assert.throws(() => packTerrain(data, 2, [1]), RangeError);
});
