use crate::visibility::Frustum;
use glam::{IVec2, Vec2, Vec3};
use std::ops::Range;
pub const PERIOD: f32 = 16384.;
pub fn noise(p: Vec2, frequency: i32) -> f32 {
    let q = p * (frequency as f32 / PERIOD);
    let a = q
        .floor()
        .as_ivec2()
        .rem_euclid(glam::IVec2::splat(frequency));
    let f = q - q.floor();
    let t = f * f * (Vec2::splat(3.) - 2. * f);
    let hash = |x: i32, y: i32| {
        let n = (((a.x + x) % frequency) as u32)
            .wrapping_mul(374761393)
            .wrapping_add((((a.y + y) % frequency) as u32).wrapping_mul(668265263));
        let n = (n ^ (n >> 13)).wrapping_mul(1274126177);
        (n ^ (n >> 16)) as f32 / 2147483648. - 1.
    };
    let row = |y| hash(0, y) * (1. - t.x) + hash(1, y) * t.x;
    row(0) * (1. - t.y) + row(1) * t.y
}

pub fn wrap(v: f32) -> f32 {
    v - (v / PERIOD).round() * PERIOD
}
pub fn smoothstep(a: f32, b: f32, v: f32) -> f32 {
    let t = ((v - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub struct Grove {
    pub center: Vec3,
    pub extent: Vec3,
    pub first: u32,
    pub count: u32,
}

impl Grove {
    pub fn visible(
        &self,
        frustum: &Frustum,
        eye: Vec3,
        scale: f32,
        density: fn(f32) -> f32,
    ) -> Option<(f32, Range<u32>)> {
        let d = self.center + Vec3::Y * (19. - self.extent.y) - eye;
        let offset = Vec3::new(wrap(d.x), d.y, wrap(d.z));
        let distance = (offset.abs() - self.extent).max(Vec3::ZERO).length() / scale;
        let count = (self.count as f32 * density(distance)).ceil() as u32;
        (count > 0 && frustum.intersects(eye + offset, self.extent))
            .then_some((distance, self.first..self.first + count))
    }
}

pub fn traverse(
    start: Vec2,
    dir: Vec2,
    limit: f32,
    mut visit: impl FnMut(IVec2, f32, f32, Vec2) -> bool,
) {
    let mut cell = start.floor().as_ivec2();
    let step = dir.signum();
    let stride = dir.abs().max(Vec2::splat(1e-12)).recip();
    let mut next = (cell.as_vec2() + step.max(Vec2::ZERO) - start).abs() * stride;
    if dir.x == 0. {
        next.x = f32::INFINITY;
    }
    if dir.y == 0. {
        next.y = f32::INFINITY;
    }
    let mut enter = 0.;
    let mut normal = Vec2::ZERO;
    while enter < limit {
        let exit = next.min_element().min(limit);
        if exit > enter && visit(cell, enter, exit, normal) {
            break;
        }
        enter = exit;
        let axis = usize::from(next.y < next.x);
        normal = Vec2::ZERO;
        normal[axis] = -step[axis];
        cell[axis] += step[axis] as i32;
        next[axis] += stride[axis];
    }
}
