//! Sun, moon and the shadows that move with them. `src/daytime.ts` runs the
//! clock. One key light serves the whole scene: the sun by day and the moon by
//! night. They swap at twilight, when neither casts any light.
use crate::terrain::{CELL, SIZE, Terrain};
use std::f32::consts::TAU;
use strata_core::math::Vec3;

const HEIGHTS: [f32; 6] = [0., 500., 1500., 3000., 6000., 12000.];
const SUNS: usize = 49;
const SKY: usize = 16 * 12;
const STRIDE: usize = 4 + SKY;
const RADIANCE: &[u8; HEIGHTS.len() * SUNS * STRIDE * 6] = include_bytes!("daylight/sky.bin");
pub const UNIFORMS: usize = 16 + 5 * 4 + 2 * 4 + SKY * 4;
/// Tilt of the sun's path above the northern horizon, in radians.
const TILT: f32 = 0.56;
/// Shadows never stretch further than this height of the key light allows.
const LOWEST: f32 = 0.1;
/// Turn of the key light, in radians, that is worth new shadows.
const TURN: f32 = 0.006;
/// Lines of terrain to shade, and then to upload, in one frame.
pub const SWEEP: usize = 32;
pub const UPLOAD: usize = 64;

#[derive(Clone, Copy)]
pub struct Daylight {
    pub sun: Vec3,
    pub key: Vec3,
    /// Key light and ambient light relative to a low morning sun.
    light: Vec3,
    ambient: Vec3,
    night: f32,
}

fn smooth(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

struct Atmosphere {
    index: usize,
    fraction: f32,
}

impl Atmosphere {
    fn new(sun: f32) -> Self {
        let pos = (16. + (sun.abs() * 1800.).sqrt().copysign(sun)).clamp(0., (SUNS - 1) as f32);
        let index = (pos as usize).min(SUNS - 2);
        Self {
            index,
            fraction: pos - index as f32,
        }
    }

    fn sample(&self, layer: usize, point: usize) -> Vec3 {
        let start = ((layer * SUNS + self.index) * STRIDE + point) * 6;
        let read = |i| {
            let channel = |j| {
                let v = u16::from_le_bytes([RADIANCE[j], RADIANCE[j + 1]]) as f32 / 16383.;
                v * v
            };
            Vec3::new(channel(i), channel(i + 2), channel(i + 4))
        };
        read(start).lerp(read(start + STRIDE * 6), self.fraction)
    }

    fn beam(&self, layer: usize) -> Vec3 {
        self.sample(layer, 0) / Vec3::new(0.875, 0.668, 0.5)
    }
}

impl Default for Daylight {
    fn default() -> Self {
        Self::at(0.15)
    }
}

impl Daylight {
    /// Phase 0 is sunrise, 0.25 noon, 0.5 sunset and 0.75 midnight.
    pub fn at(phase: f32) -> Self {
        let (up, east) = (phase * TAU).sin_cos();
        let sun = Vec3::new(east, up * TILT.sin(), -up * TILT.cos());
        let height = sun.y;
        let air = Atmosphere::new(height);
        let moonlit = height < -0.068;
        let mut key = if moonlit { -sun } else { sun };
        key.y = key.y.max(LOWEST);
        let light = if moonlit {
            Vec3::new(0.011, 0.02, 0.04) * smooth(0.068, 0.22, -height)
        } else {
            air.beam(0)
        };
        let dark = Vec3::new(0.011, 0.015, 0.027);
        let diffuse = air.sample(0, 1) / Vec3::new(0.0086, 0.0162, 0.0332);
        let fill = diffuse.lerp(Vec3::splat(diffuse.y), 0.52).powf(0.66);
        let ambient = dark + fill * smooth(-0.14, -0.025, height);
        Self {
            sun,
            key: key.normalize(),
            light,
            ambient,
            night: smooth(0.03, -0.17, height),
        }
    }

    fn uniforms(&self, data: &mut [f32]) {
        data[..3].copy_from_slice(&self.key.to_array());
        data[4..7].copy_from_slice(&self.light.to_array());
        data[7] = self.night;
        data[8..11].copy_from_slice(&self.ambient.to_array());
        data[12..15].copy_from_slice(&self.sun.to_array());
    }

    pub fn atmosphere(&self, altitude: f32, data: &mut [f32]) {
        self.uniforms(data);
        let air = Atmosphere::new(self.sun.y);
        let mut previous = air.beam(0);
        for (i, interval) in HEIGHTS.windows(2).enumerate() {
            let next = air.beam(i + 1);
            let change = next - previous;
            let at = 16 + i * 4;
            data[at..at + 3].copy_from_slice(&change.to_array());
            data[at + 3] = 1. / (interval[1] - interval[0]);
            previous = next;
        }
        let layer = HEIGHTS
            .partition_point(|&h| h < altitude)
            .clamp(1, HEIGHTS.len() - 1);
        let low = HEIGHTS[layer - 1];
        let t = ((altitude - low) / (HEIGHTS[layer] - low)).clamp(0., 1.);
        let sample = |point| {
            air.sample(layer - 1, point)
                .lerp(air.sample(layer, point), t)
        };
        let toward = sample(2);
        let away = sample(3);
        let contrast = (toward - away) / (toward + away + Vec3::splat(0.0005));
        let rise = sample(1) / air.sample(0, 1).max(Vec3::splat(0.0001));
        data[36..39].copy_from_slice(&contrast.to_array());
        data[40..43].copy_from_slice(&rise.clamp(Vec3::splat(0.18), Vec3::ONE).to_array());
        let gain = 12.
            + 6. * (1. - smooth(0., 0.25, self.sun.y))
            + 13. * (1. - smooth(-0.06, 0.03, self.sun.y));
        for (i, rgb) in data[44..UNIFORMS]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            rgb[..3].copy_from_slice(&(sample(4 + i) * gain).to_array());
        }
    }
}

/// Heights of the shadows that hills cast, swept away from the light one line
/// at a time over a repeating map.
pub struct Shades {
    /// Depth, shadow height, shore distance and sand, as the shaders read them.
    pub texels: Vec<[u8; 4]>,
    horizon: Vec<f32>,
    toward: Vec3,
    line: usize,
}

impl Shades {
    pub fn new(terrain: &impl Terrain, coast: Vec<[u8; 2]>, toward: Vec3) -> Self {
        let texels = coast
            .into_iter()
            .enumerate()
            .map(|(i, [distance, sand])| {
                let depth = (24. - terrain.at(i % SIZE, i / SIZE)) * 2.;
                [depth.clamp(0., 255.) as u8, 0, distance, sand]
            })
            .collect();
        let mut shades = Self {
            texels,
            horizon: vec![0.; SIZE],
            toward,
            line: 0,
        };
        shades.sweep(terrain, 2 * SIZE);
        shades.line = 3 * SIZE;
        shades
    }

    fn sweep(&mut self, terrain: &impl Terrain, lines: usize) {
        let d = self.toward;
        let by_row = d.z.abs() >= d.x.abs();
        let (along, across) = if by_row { (d.z, d.x) } else { (d.x, d.z) };
        let slide = across / along.abs();
        let fall = CELL * d.y / along.abs();
        for line in self.line..self.line + lines {
            let at = line % SIZE;
            let at = if along < 0. { at } else { SIZE - 1 - at };
            let offset = (slide * line as f32).rem_euclid(SIZE as f32);
            let shift = offset as usize;
            let fraction = offset.fract();
            if line >= SIZE {
                for i in 0..SIZE {
                    let (x, z) = if by_row { (i, at) } else { (at, i) };
                    let j = (i + shift) % SIZE;
                    let shadow = self.horizon[j] - fall;
                    let next = self.horizon[(j + 1) % SIZE] - fall;
                    let height = shadow + (next - shadow) * fraction;
                    self.texels[z * SIZE + x][1] = (height / 8.).round().clamp(0., 255.) as u8;
                }
            }
            for i in 0..SIZE {
                let (x, z) = if by_row { (i, at) } else { (at, i) };
                let adjacent = if by_row {
                    (x + SIZE - 1, z)
                } else {
                    (x, z + SIZE - 1)
                };
                let height = terrain.at(x, z);
                let blocker = height + (terrain.at(adjacent.0, adjacent.1) - height) * fraction;
                let ray = &mut self.horizon[(i + shift) % SIZE];
                *ray = (*ray - fall).max(blocker);
            }
        }
        self.line += lines;
    }

    /// Follow the light, and return the rows of texels to upload.
    pub fn follow(
        &mut self,
        terrain: &impl Terrain,
        key: Vec3,
        cut: bool,
    ) -> std::ops::Range<usize> {
        if cut || (self.line >= 3 * SIZE && self.toward.dot(key) < TURN.cos()) {
            self.toward = key;
            self.line = 0;
            self.horizon.fill(0.);
        }
        if cut {
            self.sweep(terrain, 2 * SIZE);
            self.line = 3 * SIZE;
            return 0..SIZE;
        }
        if self.line < 2 * SIZE {
            self.sweep(terrain, SWEEP);
            return 0..0;
        }
        if self.line >= 3 * SIZE {
            return 0..0;
        }
        let row = self.line - 2 * SIZE;
        self.line += UPLOAD;
        row..row + UPLOAD
    }
}

#[cfg(test)]
#[expect(
    clippy::chunks_exact_to_as_chunks,
    reason = "Keep the pre-extraction lighting regression fixtures unchanged"
)]
mod tests {
    use super::*;

    #[test]
    fn the_light_never_jumps_and_the_moon_takes_over_in_the_dark() {
        let mut last = Daylight::at(0.);
        let steps = 20_000;
        for i in 1..=steps {
            let now = Daylight::at(i as f32 / steps as f32);
            assert!((now.key.length() - 1.).abs() < 1e-4 && now.key.y > 0.09);
            assert!((now.light - last.light).abs().max_element() < 0.01);
            assert!((now.ambient - last.ambient).abs().max_element() < 0.01);
            if now.key.dot(last.key) < 0.99 {
                assert!(now.light.max_element() < 1e-3 && last.light.max_element() < 1e-3);
            }
            last = now;
        }
        let (noon, midnight) = (Daylight::at(0.25), Daylight::at(0.75));
        assert!(noon.night == 0. && midnight.night == 1.);
        assert!(noon.light.x > 10. * midnight.light.x);
        assert!(midnight.light.min_element() > 0.);
        assert!(midnight.key.y > 0.4);
        let mut data = [0.; UNIFORMS];
        midnight.uniforms(&mut data);
        // The shaders draw the moon opposite the sun, where the key light is.
        assert!(Vec3::from_slice(&data[12..]).dot(Vec3::from_slice(&data)) < -0.999);
        assert_eq!(data[7], 1.);
    }

    #[test]
    fn sunset_reaches_the_peaks_after_the_valley_is_in_shadow() {
        let light = Daylight::at(0.504);
        let mut data = [0.; UNIFORMS];
        light.atmosphere(3000., &mut data);
        let mut beam = Vec3::from_slice(&data[4..]);
        assert_eq!(beam, Vec3::ZERO);
        for step in data[16..28].chunks_exact(4) {
            beam += Vec3::from_slice(step);
        }
        assert!(beam.x > 0.1 && beam.x > 3. * beam.y && beam.y > beam.z);
        assert!(data[36] > 0.);
    }

    #[test]
    fn the_sky_interpolates_across_altitudes_and_the_day_boundary() {
        let mut low = [0.; UNIFORMS];
        let mut high = [0.; UNIFORMS];
        for phase in [0., 0.018, 0.25, 0.49, 0.51, 0.75, 1.] {
            let light = Daylight::at(phase);
            for height in HEIGHTS {
                light.atmosphere(height - 0.01, &mut low);
                light.atmosphere(height + 0.01, &mut high);
                for (&a, &b) in low.iter().zip(&high) {
                    assert!((a - b).abs() < 0.002);
                }
            }
        }
        Daylight::at(0.).atmosphere(700., &mut low);
        Daylight::at(1.).atmosphere(700., &mut high);
        assert!(low[44] > low[44 + 11 * 4]);
        assert!(low.iter().zip(high).all(|(a, b)| (a - b).abs() < 0.01));
    }
}
