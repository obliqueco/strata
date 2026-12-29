import assert from "node:assert/strict";
import test from "node:test";
import { roomPaths, spatialPath } from "@strata/engine";

const room = {
  speaker: [0.38, 0.1, -0.8],
  walls: [
    [-2, 2, 0.45, 6500],
    [-1, 1.5, 0.32, 5000],
    [-1.2, 2.2, 0.36, 3200],
  ],
};

test("image sources obey distance, absorption and sound speed", () => {
  const right = roomPaths(room, 1);
  const left = roomPaths(room, -1, 171.5);
  assert.equal(right.length, 4);
  assert.equal(right[0].gain, 1);
  for (const [i, path] of right.entries()) {
    assert.equal(path.delay, Math.hypot(...path.position) / 343);
    assert.equal(left[i].delay, path.delay * 2);
    assert.equal(left[i].position[0], -path.position[0]);
    if (i > 0) {
      assert.ok(path.delay > right[0].delay);
      assert.ok(path.gain < 1);
      assert.ok(path.cutoff < right[0].cutoff);
    }
  }
  assert.throws(() => roomPaths(room, 1, 0), RangeError);
  assert.throws(
    () => roomPaths({ ...room, speaker: [0, 0, 0] }, 1),
    RangeError,
  );
  assert.throws(
    () => roomPaths({ ...room, speaker: [3, 0, 0] }, 1),
    RangeError,
  );
});

test("propagation fades on cuts, waits for a fresh signal and silences out-of-range sources", (t) => {
  const nodes = [];
  const parameter = () => ({
    maxValue: 7,
    setValueAtTime(value, at) {
      this.value = value;
      this.time = at;
    },
    setTargetAtTime(value, at) {
      this.setValueAtTime(value, at);
    },
    cancelScheduledValues(time) {
      this.canceled = time;
    },
  });
  for (const key of [
    "PannerNode",
    "DelayNode",
    "BiquadFilterNode",
    "GainNode",
  ]) {
    globalThis[key] = class {
      constructor(_, options) {
        Object.assign(this, options);
        for (const name of [
          "positionX",
          "positionY",
          "positionZ",
          "orientationX",
          "orientationY",
          "orientationZ",
          "delayTime",
          "frequency",
          "gain",
        ])
          this[name] = parameter();
        nodes.push(this);
      }
      connect(target) {
        return target;
      }
    };
    t.after(() => delete globalThis[key]);
  }
  const path = spatialPath(
    { sampleRate: 32000 },
    { connect: (node) => node },
    {},
    { maxDistance: 500 },
  );
  const [source, delay, filter, level] = nodes;
  const arrival = {
    position: [0, 0, -170],
    direction: [1, 0, 0],
    gain: 0.7,
    cutoff: 4000,
    speed: 340,
    cut: false,
    leadTime: 0.25,
    buffered: 0.25,
  };
  path.reset(1);
  path.update(1.4, arrival);
  assert.equal(level.gain.canceled, 1);
  assert.equal(level.gain.value, 0);
  assert.equal(delay.delayTime.value, 0.25);
  assert.equal(filter.frequency.value, 4000);
  assert.equal(source.orientationX.value, 1);
  path.update(1.6, arrival);
  assert.equal(level.gain.value, 0.7);
  path.update(2, { ...arrival, cut: true });
  assert.equal(level.gain.time, 2.012);
  path.update(3, { ...arrival, position: [0, 1, -500] });
  assert.equal(level.gain.value, 0);
});
