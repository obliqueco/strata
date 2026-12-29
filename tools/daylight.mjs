import { writeFileSync } from "node:fs";
import {
  atmosphereTables,
  earth,
  skyRadiance,
  skyRay,
} from "../../Overclock.js/engine/src/lighting/scattering.js";

const air = atmosphereTables({ aureole: 0.015 });
const heights = [0, 0.5, 1.5, 3, 6, 12];
const samples = [];

function store(rgb) {
  for (const c of rgb) {
    if (!(c >= 0 && c < 16)) throw RangeError(`Invalid radiance ${c}`);
    samples.push(Math.round(Math.sqrt(c) * 16383));
  }
}

for (const h of heights) {
  const dip = Math.sqrt(h * (2 * earth.radius + h)) / (earth.radius + h);
  const path = (up) => ({ up, ray: skyRay(air, up, h) });
  const rows = Array.from({ length: 16 }, (_, i) =>
    path((1 + dip) * (i / 15) ** 2 - dip),
  );
  const dome = Array.from({ length: 16 }, (_, i) => path((i + 0.5) / 16));
  for (let i = -16; i <= 32; i++) {
    const sun = (i * Math.abs(i)) / 1800;
    const east = Math.sqrt(1 - sun * sun);
    const radiance = ({ up, ray }, mu) => skyRadiance(air, up, sun, mu, h, ray);
    store(air.sun.sample(h, sun));
    const up = [0, 0, 0],
      toward = [0, 0, 0],
      away = [0, 0, 0];
    for (const row of dome) {
      for (let j = 0; j < 32; j++) {
        const x =
          Math.sqrt(1 - row.up ** 2) * Math.cos(((j + 0.5) * Math.PI) / 32);
        const sky = radiance(row, row.up * sun + x * east);
        for (let c = 0; c < 3; c++) {
          const weight = (2 * sky[c]) / (dome.length * 32);
          up[c] += weight * row.up;
          toward[c] += weight * Math.max(x, 0);
          away[c] += weight * Math.max(-x, 0);
        }
      }
    }
    store(up);
    store(toward);
    store(away);
    for (const row of rows) {
      for (let j = 0; j < 12; j++) store(radiance(row, 1 - 2 * (j / 11) ** 3));
    }
  }
}

const bytes = Buffer.alloc(samples.length * 2);
samples.forEach((sample, i) => bytes.writeUInt16LE(sample, i * 2));
writeFileSync(
  new URL("../crates/world/src/daylight/sky.bin", import.meta.url),
  bytes,
);
