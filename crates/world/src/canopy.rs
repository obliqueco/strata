use strata_core::math::Vec2;

pub const SIZE: u32 = 256;
pub const VARIANTS: u32 = 8;

struct Crown {
    pixels: Vec<[u8; 4]>,
    seed: u32,
}

impl Crown {
    fn random(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 8) as f32 / 16777216.
    }

    fn stamp(&mut self, p: Vec2, radius: f32, shade: f32, leaf: bool) {
        let size = SIZE as f32;
        let center = p * size;
        let r = radius * size;
        let low = (center - r).max(Vec2::ZERO).as_uvec2();
        let high = (center + r).ceil().min(Vec2::splat(size)).as_uvec2();
        for y in low.y..high.y {
            for x in low.x..high.x {
                let q = (Vec2::new(x as f32, y as f32) + 0.5 - center) / r;
                let noise = if leaf { self.random() } else { 0.5 };
                if q.length_squared() < 0.68 + noise * 0.64 {
                    let value = shade * (0.62 + 0.61 * noise + 0.22 * q.y);
                    self.pixels[(y * SIZE + x) as usize] = [
                        (value * 164.) as u8,
                        (q.x * 55. + 128.) as u8,
                        if leaf { 255 } else { 0 },
                        255,
                    ];
                }
            }
        }
    }

    fn branch(&mut self, from: Vec2, to: Vec2, width: f32) {
        let count = (from.distance(to) * SIZE as f32).ceil().max(1.);
        for i in 0..=count as u32 {
            let t = i as f32 / count;
            self.stamp(from.lerp(to, t), (width * (1. - t)).max(0.003), 0.63, false);
        }
    }

    fn leaves(&mut self, p: Vec2, spread: Vec2, light: f32) {
        for _ in 0..21 {
            let offset =
                Vec2::from_angle(self.random() * std::f32::consts::TAU) * self.random().sqrt();
            let radius = 0.004 + 0.016 * self.random();
            let shade = light * (0.59 + 0.64 * self.random() + 0.41 * offset.y);
            self.stamp(p + offset * spread, radius, shade, true);
        }
    }

    fn grow(&mut self, evergreen: bool) {
        let root = Vec2::new(0.5, 0.01);
        let tip = Vec2::new(
            0.475 + 0.05 * self.random(),
            if evergreen { 0.95 } else { 0.73 },
        );
        self.branch(root, tip, 0.015);
        if evergreen {
            let trunk = 0.15 + 0.17 * self.random();
            for i in 0..26 {
                let t = trunk + (0.99 - trunk) * i as f32 / 25.;
                let joint = root.lerp(tip, t);
                for side in [-1., 1.] {
                    let length = (0.035 + 0.46 * (1. - t)) * (0.38 + 0.79 * self.random());
                    let end =
                        joint + Vec2::new(length * side, -length * (0.12 + 0.32 * self.random()));
                    self.branch(joint, end, 0.005);
                    let light = 0.52 + 0.44 * t + 0.22 * self.random();
                    for j in 0..8 {
                        let p = joint.lerp(end, j as f32 / 7.);
                        let tip = p + Vec2::new(0.025 * side, 0.035 * self.random());
                        self.leaves(tip, Vec2::new(0.029, 0.015 + 0.062 * length), light);
                    }
                }
            }
        } else {
            let span = Vec2::new(0.24 + 0.09 * self.random(), 0.17 + 0.11 * self.random());
            for i in 0..17 {
                let angle = i as f32 * 2.399963 + 0.4 * self.random();
                let offset = Vec2::from_angle(angle) * (0.47 + 0.53 * self.random());
                let end = Vec2::new(tip.x, 0.61) + span * offset;
                let joint = root.lerp(tip, 0.26 + 0.25 * self.random());
                self.branch(joint, end, 0.009);
                let light = 0.23 + 0.87 * end.y + 0.48 * self.random();
                for _ in 0..12 {
                    let limb = Vec2::from_angle(self.random() * std::f32::consts::TAU)
                        * (0.1 * self.random());
                    self.leaves(end + limb, Vec2::new(0.066, 0.046), light + limb.y * 2.1);
                }
            }
        }
    }
}

pub fn atlas() -> Vec<u8> {
    let mut atlas = Vec::new();
    for variant in 0..VARIANTS {
        let mut crown = Crown {
            pixels: vec![[0; 4]; (SIZE * SIZE) as usize],
            seed: 739391 + variant * 9781,
        };
        crown.grow(variant >= VARIANTS / 2);
        let mut width = SIZE as usize;
        while width > 0 {
            atlas.extend_from_slice(crown.pixels[..width * width].as_flattened());
            for y in 0..width / 2 {
                for x in 0..width / 2 {
                    let k = 2 * (y * width + x);
                    crown.pixels[y * (width / 2) + x] = std::array::from_fn(|c| {
                        let sum = [k, k + 1, k + width, k + width + 1]
                            .map(|i| u16::from(crown.pixels[i][c]))
                            .into_iter()
                            .sum::<u16>();
                        ((sum + 2) / 4) as u8
                    });
                }
            }
            width /= 2;
        }
    }
    atlas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowns_have_distinct_silhouettes_with_coverage_in_every_mip() {
        let layers = atlas();
        let stride = ((SIZE * SIZE * 4 - 1) / 3 * 4) as usize;
        assert_eq!(layers.len(), stride * VARIANTS as usize);
        for (i, layer) in layers.chunks_exact(stride).enumerate() {
            let filled = layer[..(SIZE * SIZE * 4) as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[3] == 255)
                .count();
            let coverage = (filled * 255 / (SIZE * SIZE) as usize) as u8;
            assert!((30..160).contains(&coverage), "{coverage}");
            assert!(coverage.abs_diff(layer[stride - 1]) <= 3);
            if i > 0 {
                assert_ne!(layer, &layers[(i - 1) * stride..i * stride]);
            }
        }
    }
}
