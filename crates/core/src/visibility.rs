use crate::spatial::PERIOD;
use glam::{Mat4, Vec2, Vec3, Vec3Swizzles, Vec4};

pub struct Frustum([Vec4; 6]);

impl Frustum {
    pub fn new(vp: Mat4) -> Self {
        let [x, y, z, w] = vp.transpose().to_cols_array_2d().map(Vec4::from_array);
        Self([w + x, w - x, w + y, w - y, z, w - z].map(|p| p / p.truncate().length()))
    }

    pub fn sphere(&self, center: Vec3, radius: f32) -> bool {
        self.0.iter().all(|p| p.dot(center.extend(1.)) >= -radius)
    }

    pub fn intersects(&self, center: Vec3, extent: Vec3) -> bool {
        self.0
            .iter()
            .all(|p| p.dot(center.extend(1.)) + p.truncate().abs().dot(extent) >= 0.)
    }

    pub fn sees_water(&self, eye: Vec3, lowest_ray_y: f32) -> bool {
        const FAR_AIR: f32 = 18000.;
        if lowest_ray_y >= 0. {
            return false;
        }
        if eye.y <= 1. {
            return true;
        }
        if eye.y > FAR_AIR {
            return false;
        }
        let radius = (FAR_AIR * FAR_AIR - eye.y * eye.y).sqrt();
        let center = Vec3::new(eye.x, 0., eye.z).extend(1.);
        self.0
            .iter()
            .all(|p| p.dot(center) + radius * p.truncate().xz().length() >= -1.)
    }
}

pub const WIDTH: f32 = 1024.;

pub struct GridPatch {
    center: Vec3,
    extent: Vec3,
    end: u32,
}

pub fn grid_patches(
    indices: &mut [u32],
    side: u32,
    axis: impl Fn(f32) -> f32,
    heights: (f32, f32),
) -> Vec<GridPatch> {
    const BLOCK: u32 = 32;
    let width = (side - 1).div_ceil(BLOCK);
    let mut blocks = vec![Vec::new(); (width * width) as usize];
    for quad in indices.as_chunks::<6>().0 {
        let x = quad[0] % side / BLOCK;
        let z = quad[0] / side / BLOCK;
        blocks[(z * width + x) as usize].extend_from_slice(quad);
    }
    let mut patches = Vec::new();
    let mut offset = 0;
    for (i, block) in blocks.into_iter().enumerate() {
        if block.is_empty() {
            continue;
        }
        indices[offset..offset + block.len()].copy_from_slice(&block);
        offset += block.len();
        let x = i as u32 % width * BLOCK;
        let z = i as u32 / width * BLOCK;
        let lo = |v| axis(v as f32) - 2.;
        let hi = |v: u32| axis((v + BLOCK).min(side - 1) as f32) + 2.;
        let min = Vec3::new(lo(x), heights.0, lo(z));
        let max = Vec3::new(hi(x), heights.1, hi(z));
        patches.push(GridPatch {
            center: (min + max) * 0.5,
            extent: (max - min) * 0.5,
            end: offset as u32,
        });
    }
    patches
}

pub fn visible_ranges(
    patches: &[GridPatch],
    frustum: &Frustum,
    origin: Vec2,
    mut draw: impl FnMut(std::ops::Range<u32>),
) {
    let offset = Vec3::new(origin.x, 0., origin.y);
    let mut start = 0;
    let mut end = 0;
    for patch in patches {
        if !frustum.intersects(offset + patch.center, patch.extent) {
            if start < end {
                draw(start..end);
            }
            start = patch.end;
        }
        end = patch.end;
    }
    if start < end {
        draw(start..end);
    }
}

pub fn mountain_indices() -> Vec<u16> {
    const HALF: i32 = 124;
    const ROW: u16 = (2 * HALF + 1) as u16;
    let mut indices = Vec::with_capacity(280_000);
    for z in -HALF..HALF {
        for x in -HALF..HALF {
            let center = Vec2::new(x as f32 + 0.5, z as f32 + 0.5) * 256.;
            if !(7000.0_f32.powi(2)..=31400.0_f32.powi(2)).contains(&center.length_squared()) {
                continue;
            }
            let a = (z + HALF) as u16 * ROW + (x + HALF) as u16;
            indices.extend([a, a + ROW, a + 1, a + 1, a + ROW, a + ROW + 1]);
        }
    }
    indices
}

pub fn mountain_mesh() -> Vec<u32> {
    const ROW: u32 = 497;
    let mut indices = Vec::with_capacity(400_000);
    for quad in mountain_indices().as_chunks::<6>().0 {
        let start = u32::from(quad[0]);
        let (x, z) = (start % 249, start / 249);
        let center = Vec2::new(x as f32, z as f32) - 123.5;
        let step = if center.length_squared() < 52. * 52. {
            1
        } else {
            2
        };
        for j in (0..2).step_by(step) {
            for i in (0..2).step_by(step) {
                let a = (2 * z + j) * ROW + 2 * x + i;
                let b = a + ROW * step as u32;
                indices.extend([a, b, a + step as u32, a + step as u32, b, b + step as u32]);
            }
        }
    }
    indices
}

pub const MIRROR_SIZE: (u32, u32) = (1024, 640);

pub fn mirror_extent(altitude: f32, lowest_ray_y: f32, focal_pixels: f32) -> (u32, u32) {
    let nearest = altitude.max(0.) / (-lowest_ray_y).clamp(0.0001, 1.);
    if nearest >= 10000. || lowest_ray_y >= 0. {
        return (0, 0);
    }
    let scale = (focal_pixels / 910.).clamp(0.45, 1.) / (1. + nearest / 1800.).sqrt();
    let align = |n: u32| ((n as f32 * scale.max(0.25) / 32.).round() as u32) * 32;
    (align(MIRROR_SIZE.0), align(MIRROR_SIZE.1))
}

pub const STEPS: [usize; 5] = [1, 2, 4, 8, 16];
const CUTS: [f32; STEPS.len() - 1] = [2150., 4620., 7100., 10000.];

pub fn parent_edge(x: i32, z: i32) -> Option<(u8, i32, i32)> {
    let level = (x | z).trailing_zeros() as usize;
    if level >= CUTS.len() {
        return None;
    }
    let step = STEPS[level] as i32;
    Some((level as u8, x & step, -(z & step)))
}

fn morph(level: usize, distance: f32) -> f32 {
    let Some(cut) = CUTS.get(level) else {
        return 0.;
    };
    let t = ((distance / cut - 0.73) / 0.20).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub struct Tile {
    pub center: Vec2,
    pub peak: f32,
    pub start: i32,
    pub levels: [usize; 2],
}

impl Tile {
    fn shift(&self, eye: Vec3) -> Vec2 {
        ((eye.xz() - self.center) / PERIOD).round()
    }

    fn distance(&self, eye: Vec3, scale: f32) -> f32 {
        let delta = self.center + self.shift(eye) * PERIOD - eye.xz();
        let vertical = eye.y - eye.y.clamp(0., self.peak);
        (delta.length_squared() + vertical * vertical).sqrt() / scale
    }

    pub fn instance(&self, eye: Vec3, scale: f32, level: usize, id: u32) -> u32 {
        let blend = morph(level, self.distance(eye, scale));
        id | ((level as u32) << 5) | (((blend * 65535.).round() as u32) << 8)
    }

    pub fn visible(
        &mut self,
        frustum: &Frustum,
        eye: Vec3,
        scale: f32,
        mirror: bool,
    ) -> Option<(usize, u32)> {
        let shift = self.shift(eye);
        let center = self.center + shift * PERIOD;
        let delta = center - eye.xz();
        let nearest = (delta.abs() - WIDTH * 0.5).max(Vec2::ZERO).length();
        let top = self.peak;
        if nearest >= 7440.
            || !frustum.intersects(
                Vec3::new(center.x, top * 0.5, center.y),
                Vec3::new(WIDTH, top, WIDTH) * 0.5,
            )
        {
            return None;
        }
        let distance = self.distance(eye, scale);
        let level = &mut self.levels[usize::from(mirror)];
        *level = CUTS
            .iter()
            .enumerate()
            .take_while(|&(i, &cut)| distance > cut * if i < *level { 0.94 } else { 1. })
            .count();
        let id = (shift.x + 1.) as u32 + 3 * (shift.y + 1.) as u32 + 1;
        Some((*level, id))
    }
}

#[cfg(test)]
#[expect(
    clippy::chunks_exact_to_as_chunks,
    reason = "Keep the pre-extraction index regression fixtures unchanged"
)]
mod tests {
    use super::*;

    #[test]
    fn grid_culling_keeps_visible_quads_and_skips_hidden_blocks() {
        let mut indices = mountain_mesh();
        let axis = |cell: f32| (cell - 248.) * 128.;
        let patches = grid_patches(&mut indices, 497, axis, (-640., 4096.));
        let eye = Vec3::new(110., 120., -70.);
        for direction in [Vec3::NEG_Z, Vec3::X, Vec3::new(-1., -0.7, 1.)] {
            let frustum = Frustum::new(camera(eye, direction));
            let mut visible = vec![false; indices.len()];
            visible_ranges(&patches, &frustum, Vec2::ZERO, |range| {
                visible[range.start as usize..range.end as usize].fill(true);
            });
            assert!(visible.contains(&false));
            assert!(visible.contains(&true));
            for (i, &vertex) in indices.iter().enumerate() {
                let p = Vec3::new(axis((vertex % 497) as f32), 0., axis((vertex / 497) as f32));
                assert!(visible[i] || !frustum.sphere(p, 0.));
            }
        }
    }

    #[test]
    fn mountain_subdivision_preserves_area_and_bounds() {
        let indices = mountain_mesh();
        assert!(indices.len() < 3 * 135_000);
        let mut area = 0;
        for quad in indices.chunks_exact(6) {
            let step = quad[2] - quad[0];
            assert!(matches!(step, 1 | 2));
            assert_eq!(quad[1] - quad[0], 497 * step);
            assert!(quad[5] < 497 * 497);
            area += step * step;
        }
        assert_eq!(area as usize, mountain_indices().len() / 6 * 4);
    }

    #[test]
    fn mountain_grid_covers_the_annulus_even_between_snap_points() {
        let indices = mountain_indices();
        assert!(indices.len() <= 3 * 92_000);
        let mut covered = vec![false; 249 * 249];
        for quad in indices.chunks_exact(6) {
            let a = quad[0];
            assert_eq!(quad, [a, a + 249, a + 1, a + 1, a + 249, a + 250]);
            covered[a as usize] = true;
        }
        for (index, present) in covered.into_iter().enumerate() {
            let p = (Vec2::new((index % 249) as f32, (index / 249) as f32) - 123.5) * 256.;
            let margin = 256. * std::f32::consts::SQRT_2;
            if (7440. - margin..=31000. + margin).contains(&p.length()) {
                assert!(present, "{p}");
            }
        }
    }

    #[test]
    fn reflection_area_tracks_visible_water_and_keeps_exact_mip_extents() {
        assert_eq!(mirror_extent(5., -0.5, 1100.), MIRROR_SIZE);
        assert_eq!(mirror_extent(100., 0.1, 1100.), (0, 0));
        assert_eq!(mirror_extent(5500., -0.5, 1100.), (0, 0));
        assert!(mirror_extent(50., -0.5, 400.).0 < MIRROR_SIZE.0);
        let mut previous = MIRROR_SIZE;
        for h in (0..5000).step_by(17) {
            let size = mirror_extent(h as f32, -0.5, 1000.);
            assert!(size.0 <= previous.0 && size.1 <= previous.1);
            assert!(size.0 >= 256 && size.1 >= 160);
            assert_eq!((size.0 % 32, size.1 % 32), (0, 0));
            previous = size;
        }
    }

    fn camera(eye: Vec3, direction: Vec3) -> Mat4 {
        Mat4::perspective_rh(1., 1.6, 0.5, 19000.)
            * Mat4::look_to_rh(eye, direction.normalize(), Vec3::Y)
    }

    #[test]
    fn refinement_follows_the_coarse_diagonal_and_keeps_shared_vertices() {
        for (level, &step) in STEPS.iter().enumerate() {
            let step = step as i32;
            for x in (0..=64).step_by(step as usize) {
                for z in (0..=64).step_by(step as usize) {
                    let edge = parent_edge(x, z);
                    if level == CUTS.len() || (x | z) & step == 0 {
                        assert!(edge.is_none_or(|(rank, _, _)| rank as usize > level));
                    } else {
                        let (rank, dx, dz) = edge.unwrap();
                        assert_eq!(rank as usize, level);
                        assert!(dx >= 0 && dz <= 0 && dx - dz > 0);
                        for (a, b) in [(x - dx, z - dz), (x + dx, z + dz)] {
                            assert!((0..=64).contains(&a) && (0..=64).contains(&b));
                            assert_eq!((a | b) % (2 * step), 0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn both_sides_of_each_mesh_switch_match_the_coarse_surface() {
        for (level, cut) in CUTS.into_iter().enumerate() {
            for distance in [cut * 0.94, cut] {
                assert_eq!(morph(level, distance), 1.);
                assert_eq!(morph(level + 1, distance), 0.);
            }
            assert!((morph(level, cut * 0.83) - 0.5).abs() < 0.001);
        }
    }

    #[test]
    fn distant_peak_stays_visible_above_the_horizon_until_the_fade_finishes() {
        let mut tile = Tile {
            center: Vec2::new(0., -7600.),
            peak: 800.,
            start: 0,
            levels: [0; 2],
        };
        let eye = Vec3::Y * 300.;
        let frustum = Frustum::new(camera(eye, Vec3::new(0., 0.6, -1.)));
        assert!(tile.visible(&frustum, eye, 1., false).is_some());
        tile.center.y = -8000.;
        assert!(tile.visible(&frustum, eye, 1., false).is_none());
    }

    #[test]
    fn webgpu_planes_keep_intersections_not_just_centers() {
        let f = Frustum::new(camera(Vec3::ZERO, Vec3::NEG_Z));
        for p in [
            Vec3::Z,
            Vec3::NEG_Z * 0.2,
            Vec3::NEG_Z * 21000.,
            Vec3::new(0., 6., -10.),
            Vec3::new(-9., 0., -10.),
        ] {
            assert!(!f.sphere(p, 0.1));
        }
        assert!(f.sphere(Vec3::new(-9., 0., -10.), 1.));
        assert!(f.intersects(Vec3::new(0., 6., -10.), Vec3::Y));
        assert!(f.intersects(Vec3::ZERO, Vec3::ONE));
    }

    #[test]
    fn water_and_reflections_use_their_own_view() {
        let eye = Vec3::Y * 300.;
        let vp = camera(eye, Vec3::NEG_Z);
        let main = Frustum::new(vp);
        let mirror = Frustum::new(vp * Mat4::from_scale(Vec3::new(1., -1., 1.)));
        let point = Vec3::new(0., 500., -600.);
        assert!(main.sphere(point, 5.));
        assert!(!mirror.sphere(point, 5.));
        assert!(main.sees_water(eye, -0.55));
        assert!(!Frustum::new(camera(eye, Vec3::new(0., 1., -1.))).sees_water(eye, 0.32));
        let high = Vec3::Y * 11000.;
        assert!(!Frustum::new(camera(high, Vec3::NEG_Z)).sees_water(high, -0.55));
        assert!(Frustum::new(camera(high, Vec3::new(0., -1., -1.))).sees_water(high, -1.1));
    }

    #[test]
    fn wrapped_tiles_choose_stable_per_pass_lods() {
        let mut tile = Tile {
            center: Vec2::new(7680., 7680.),
            peak: 600.,
            start: 0,
            levels: [0; 2],
        };
        let mut sample = |z: f32, y: f32, scale, mirror| {
            let eye = Vec3::new(7680., y, 7680. - PERIOD + z);
            let dir = Vec3::new(0., -y, -z);
            tile.visible(&Frustum::new(camera(eye, dir)), eye, scale, mirror)
        };
        assert_eq!(sample(1000., 100., 1., false), Some((0, 2)));
        assert_eq!(sample(2200., 100., 1., false), Some((1, 2)));
        assert_eq!(sample(2100., 100., 1., false), Some((1, 2)));
        assert_eq!(sample(1900., 100., 1., false), Some((0, 2)));
        assert_eq!(sample(1900., 100., 0.6, true), Some((1, 2)));
        assert_eq!(sample(1000., 11000., 1., false), Some((4, 2)));
        assert_eq!(sample(8000., 100., 1., false), None);
    }
}
