#[allow(
    clippy::excessive_precision,
    reason = "Generated wave table with fixed decimal precision"
)]
mod spectrum;

use crate::terrain::Terrain;
use spectrum::SPECTRUM;
use std::f32::consts::TAU;
use std::sync::Arc;
use strata_core::math::{Vec2, Vec3, Vec4, Vec4Swizzles};
use strata_core::spatial::PERIOD;

pub const UNIFORMS: usize = 4 * SPECTRUM.len();

#[derive(Clone, Default)]
pub struct Sea {
    pub time: f32,
    wind: Option<f32>,
    coast: Arc<[u8]>,
}

#[derive(Default)]
pub struct Surface {
    pub level: f32,
    pub slope: Vec2,
    pub flow: Vec3,
}

impl Surface {
    pub fn normal(&self) -> Vec3 {
        Vec3::new(self.slope.x, 1., self.slope.y)
    }
}

fn ridge(roll: Vec2, number: f32, depth: f32) -> (f32, f32) {
    let tall = roll.length();
    if tall < 1e-5 {
        return (roll.x, 1.);
    }
    let x = (number * depth).clamp(0.05, 5.);
    let u = 0.25 * number * tall * x.cosh() * (1. + 2. * x.cosh().powi(2)) / x.sinh().powi(3);
    let narrow = (1. + u * (10.3 - 6.3 / (1. + 4. * u))).min(36.);
    let t = ((narrow - 2.) / 18.).clamp(0., 1.);
    let amplitude = (tall * (1. + 0.3 * t * t * (3. - 2. * t))).min(0.6 * depth);
    let up = tall + roll.x;
    let width = up + narrow * (tall - roll.x);
    let height = 2. * amplitude * (up / width - 1. / (1. + narrow.sqrt()));
    (height, 4. * amplitude * tall * narrow / width.powi(2))
}

impl Sea {
    pub fn new(time: f32, wind: Vec2) -> Self {
        Self {
            time,
            wind: Some(wind.length()),
            ..Self::default()
        }
    }

    pub fn set_coast(&mut self, coast: &[[u8; 2]]) {
        self.coast = coast.iter().map(|cell| cell[0]).collect();
    }

    pub fn set_wind(&mut self, wind: Vec2) {
        self.wind = Some(wind.length());
    }

    fn waves(&self) -> impl Iterator<Item = Vec4> {
        let speed = self.wind.unwrap_or_default().clamp(0., 24.) / 1.5;
        let i = (speed as usize).min(15);
        SPECTRUM.iter().map(move |&(x, z, phase, ref heights)| {
            let k = Vec2::new(x as f32, z as f32) * (TAU / PERIOD);
            let omega = (9.81 * k.length()).sqrt();
            let amplitude = if self.wind.is_some() {
                heights[i] + (heights[i + 1] - heights[i]) * (speed - i as f32)
            } else {
                0.
            };
            Vec4::new(k.x, k.y, amplitude, phase - omega * self.time)
        })
    }

    pub fn uniforms(&self, data: &mut [f32]) {
        for (dst, wave) in data.as_chunks_mut::<4>().0.iter_mut().zip(self.waves()) {
            dst.copy_from_slice(&wave.to_array());
        }
    }

    pub fn sample(&self, p: Vec2, depth: f32) -> Surface {
        let mut surface = Surface::default();
        if self.wind.is_none() || depth <= 0. {
            return surface;
        }
        let t = (depth / 5.).min(1.);
        let gain = t * t * (3. - 2. * t);
        let mut roll = Vec2::ZERO;
        let mut bend = Vec2::ZERO;
        let mut slope = Vec2::ZERO;
        for wave in self.waves() {
            let k = wave.xy();
            let number = k.length();
            let a = wave.z * gain;
            let (s, c) = (k.dot(p) + wave.w).sin_cos();
            let sharp = (1.1 * number * a).min(0.22);
            let rise = a * (c + sharp * (2. * c * c - 1.));
            let fall = a * s * (1. + 4. * sharp * c);
            if number < 0.16 {
                roll += Vec2::new(c, s) * a;
                bend += Vec2::new(number, 1.) * a;
                slope += k * (a * s);
            } else {
                surface.level += rise;
                surface.slope += k * fall;
            }
            let omega = (9.81 * number).sqrt();
            let flow = k * (omega * rise / number);
            surface.flow += Vec3::new(flow.x, omega * fall, flow.y);
        }
        let (height, scale) = ridge(roll, bend.x / bend.y.max(1e-6), depth);
        surface.level = (surface.level + height).max(-0.7 * depth);
        surface.slope += slope * scale;
        surface
    }

    fn breaker(&self, p: Vec2, d: f32, depth: f32, time: f32) -> f32 {
        let q = p * (TAU / PERIOD);
        let bend = (q.dot(Vec2::new(18., 31.))).sin() + 0.62 * q.dot(Vec2::new(-46., 26.)).sin();
        let cross = (q.dot(Vec2::new(-57., 119.)) + 0.37 * time + 0.056 * d).sin();
        let group = 0.82 + 0.2 * (0.24 * time + q.dot(Vec2::new(32., -53.))).sin() + 0.16 * cross;
        let wind = smooth(4., 21., self.wind.unwrap_or_default());
        let (x, z, start, _) = SPECTRUM[5];
        let omega = (9.81 * (Vec2::new(x as f32, z as f32) * (TAU / PERIOD)).length()).sqrt();
        let phase =
            omega * time - start + bend + 0.53 * cross + 0.234 * d / (1. + 0.006 * d.max(0.));
        let turn = phase + 0.32 * phase.sin() + 0.28 * (phase.cos() - 1.);
        let runup = (0.46 + 0.52 * wind)
            * group
            * (0.08 + 0.92 * (0.5 + 0.5 * (phase - 0.64).cos()).powf(1.5));
        let amp = ((0.78 + 0.72 * wind) * group).min(0.32 * depth.max(0.) + 0.08);
        let crest = amp * (turn.cos() + 0.28 * (2. * turn).cos());
        let front = smooth(0., 11., d);
        (runup * (1. - front) + crest * front) * smooth(-14., -1., d)
    }

    pub fn at(&self, p: Vec2, terrain: &impl Terrain, sector: Vec2) -> Surface {
        let bed = |q| terrain.water_bed(q, sector, &self.coast);
        let Vec2 { x: depth, y: d } = bed(p);
        if self.wind.is_none() || !(-14. ..82.).contains(&d) {
            return self.sample(p, depth);
        }
        let share = 1. - smooth(14., 82., d);
        let mut surface = if share < 1. {
            self.sample(p, depth)
        } else {
            Surface::default()
        };
        let level = self.breaker(p, d, depth, self.time);
        let sample = |q| {
            let b = bed(q);
            Vec2::new(self.breaker(q, b.y, b.x, self.time), b.y)
        };
        let slope = |v| sample(p - v) - sample(p + v);
        let dx = slope(Vec2::X * 0.5);
        let dz = slope(Vec2::Y * 0.5);
        let tilt = Vec2::new(dx.x, dz.x);
        let speed = (self.breaker(p, d, depth, self.time + 0.05) - level) * 20.;
        let inland = Vec2::new(dx.y, dz.y).normalize_or_zero();
        let current = level * (9.81 / depth.max(0.8)).sqrt();
        let flow = inland * (current + (speed * 5. - current) * (1. - smooth(0., 11., d)));
        surface.level += (level - surface.level) * share;
        surface.slope = surface.slope.lerp(tilt, share);
        surface.flow = surface.flow.lerp(Vec3::new(flow.x, speed, flow.y), share);
        surface
    }

    pub fn water_above(
        &self,
        p: Vec2,
        terrain: &impl Terrain,
        sector: Vec2,
        ground: f32,
    ) -> Option<Surface> {
        if ground > 2. {
            return None;
        }
        let water = self.at(p, terrain, sector);
        (ground == 0. || water.level > ground).then_some(water)
    }

    pub fn height(&self, p: Vec2, terrain: &impl Terrain, sector: Vec2) -> f32 {
        let ground = terrain.surface_in(p, sector);
        self.water_above(p, terrain, sector, ground)
            .map_or(ground, |water| water.level)
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_builds_chop_without_resetting_the_swell() {
        let calm = Sea::new(13., Vec2::ZERO);
        let gale = Sea::new(13., Vec2::Y * 21.);
        let mut energy = [0.; 2];
        for (a, b) in calm.waves().zip(gale.waves()) {
            assert_eq!(a.xy(), b.xy());
            assert_eq!(a.w, b.w);
            energy[0] += a.z * a.z;
            energy[1] += b.z * b.z;
        }
        assert!(energy[0] > 0.9 && energy[1] > 4. * energy[0]);
        let mut uniforms = [0.; UNIFORMS];
        gale.uniforms(&mut uniforms);
        assert_eq!(uniforms.len(), 32 * 4);
        assert!(uniforms.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn waves_wrap_and_troughs_do_not_pass_through_the_bed() {
        let sea = Sea::new(456., Vec2::X * 24.);
        for i in -64..64 {
            let p = Vec2::new(123. + i as f32, -53.7);
            let a = sea.sample(p, 50.);
            let b = sea.sample(p + Vec2::splat(PERIOD), 50.);
            assert!((a.level - b.level).abs() < 0.003);
            assert!(a.flow.is_finite() && a.slope.is_finite());
            assert!(sea.sample(p, 1.).level >= -0.7);
            assert_eq!(sea.sample(p, 0.).level, 0.);
        }
    }
}
