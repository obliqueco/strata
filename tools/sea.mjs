import { writeFileSync } from "node:fs";
import { seaState } from "../../Overclock.js/engine/src/water/sea.js";

const sea = seaState({
  wind: [3, 9],
  gale: 24,
  count: 32,
  split: 5,
  seed: 37,
  swell: [{ height: 2.8, period: 8.6, towards: [0.84, -0.54] }],
});

const number = (x) => x.toFixed(7);
const rows = sea.waves.map(({ x, z, k, phase, amplitude, grown }) => {
  const cycles = (d) => Math.round((d * k * 16384) / (2 * Math.PI));
  const heights = grown.map((gain) => number(gain * amplitude));
  const table = heights.every((h) => h === heights[0])
    ? `${heights[0]}; 17`
    : heights.join(", ");
  return `    (${cycles(x)}, ${cycles(z)}, ${number(phase)}, [${table}]),`;
});
writeFileSync(
  new URL("../crates/world/src/sea/spectrum.rs", import.meta.url),
  `#[rustfmt::skip]
pub(super) const SPECTRUM: [(i16, i16, f32, [f32; 17]); ${rows.length}] = [
${rows.join("\n")}
];
`,
);
