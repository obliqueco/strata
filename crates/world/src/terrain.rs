use strata_core::math::Vec2;
use strata_core::spatial::{PERIOD, noise};
pub trait Terrain {
    fn at(&self, x: usize, z: usize) -> f32;

    fn surface_in(&self, p: Vec2, sector: Vec2) -> f32 {
        self.sample_region(p, sector).max(0.)
    }
    fn elevation_map(&self) -> Vec<[u8; 4]> {
        (0..SIZE * SIZE)
            .map(|i| {
                let (x, z) = (i % SIZE, i / SIZE);
                let height = self.at(x, z);
                let [lo, hi] = ((height.max(0.) * 16.) as u16).to_le_bytes();
                let slope = |a: f32, b: f32| (128. + (a - b) * (64. / (6. * CELL))).round() as u8;
                [
                    lo,
                    hi,
                    slope(self.at(x + SIZE - 3, z), self.at(x + 3, z)),
                    slope(self.at(x, z + SIZE - 3), self.at(x, z + 3)),
                ]
            })
            .collect()
    }
    fn grass_in_reach(&self, eye: strata_core::math::Vec3) -> bool {
        let x = (eye.x / CELL).floor() as i32 + SIZE as i32 / 2;
        let z = (eye.z / CELL).floor() as i32 + SIZE as i32 / 2;
        let minimum = (eye.y - 47.).max(6.);
        (z - 3..=z + 4).any(|j| (x - 3..=x + 4).any(|i| self.at(i as usize, j as usize) >= minimum))
    }
    fn horizon_light(&self, x: usize, z: usize, normal: [f32; 3]) -> [u8; 4] {
        let h = self.at(x, z);
        if h < -24. {
            return [255, 0, 0, 0];
        }
        let n = strata_core::math::Vec3::from_array(normal).normalize();
        let mut occlusion = 0.;
        let mut bounce = 0.;
        for (dx, dz) in [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ] {
            let axis = Vec2::new(dx as f32, dz as f32);
            let run = axis.length() * CELL;
            let mut horizon = -1.;
            let mut wall = 0.;
            for step in [1, 3, 8, 21, 55] {
                let y = self
                    .at(
                        (x as i32 + dx * step) as usize,
                        (z as i32 + dz * step) as usize,
                    )
                    .max(0.);
                let rise = (y - h) / (step as f32 * run);
                if rise > horizon {
                    horizon = rise;
                    wall = y;
                }
            }
            let facing = axis.normalize().dot(Vec2::new(n.x, n.z));
            let blocked = (facing + n.y * horizon).max(0.).powi(2) / (1. + horizon * horizon);
            let reflectance = 0.12 + 0.1 * ramp(300., 600., wall) + 0.52 * ramp(800., 1150., wall);
            occlusion += blocked;
            bounce += blocked * reflectance;
        }
        let sky = (1. - 1.65 * occlusion / 8.).clamp(0.16, 1.);
        [(sky * 255.) as u8, (bounce * 255. / 8.) as u8, 0, 0]
    }
    fn sample(&self, p: Vec2) -> f32 {
        self.interpolate(p, |_| 0.).0
    }
    fn water_bed(&self, p: Vec2, sector: Vec2, coast: &[u8]) -> Vec2 {
        let q = (p + Vec2::splat(PERIOD * 0.5)) / CELL;
        let f = q - q.floor();
        let x = q.x.floor() as i32 as usize % SIZE;
        let z = q.y.floor() as i32 as usize % SIZE;
        let bed = |x, z| {
            let depth = ((24. - self.at(x, z)) * 2.) as u8 as f32 * 0.5 - 24.;
            let shore = coast.get(index(x, z)).copied().unwrap_or(255) as f32 - 96.;
            Vec2::new(depth, shore)
        };
        let row = |z| bed(x, z).lerp(bed(x + 1, z), f.x);
        row(z).lerp(row(z + 1), f.y) + Vec2::new(1., 2.) * subsidence(p + sector * PERIOD)
    }
    fn sample_region(&self, p: Vec2, sector: Vec2) -> f32 {
        self.surface_plane(p, sector).0
    }
    fn surface_plane(&self, p: Vec2, sector: Vec2) -> (f32, Vec2) {
        self.interpolate(p, |v| subsidence(v + sector * PERIOD))
    }
    fn interpolate(&self, p: Vec2, lower: impl Fn(Vec2) -> f32) -> (f32, Vec2) {
        let q = (p + Vec2::splat(PERIOD * 0.5)) / CELL;
        let f = q - q.floor();
        let x = q.x.floor() as i32 as usize;
        let z = q.y.floor() as i32 as usize;
        let (x, z) = (x % SIZE, z % SIZE);
        let origin = p - f * CELL;
        let h = self.at(x, z) - lower(origin);
        let d = self.at(x + 1, z + 1) - lower(origin + CELL);
        let b = self.at(x + 1, z) - lower(origin + Vec2::X * CELL);
        let c = self.at(x, z + 1) - lower(origin + Vec2::Y * CELL);
        // Use the same diagonal as the near-field triangles.
        if f.x + f.y <= 1. {
            (
                h + f.x * (b - h) + f.y * (c - h),
                Vec2::new(b - h, c - h) / CELL,
            )
        } else {
            (
                d + (1. - f.x) * (c - d) + (1. - f.y) * (b - d),
                Vec2::new(d - c, d - b) / CELL,
            )
        }
    }
    /// Estimate air deflected upward on the windward face and downward in
    /// the lee. Wider terrain features affect the flow higher above ground.
    /// The boundary condition for shallow slopes is w = U · grad(height).
    fn ridge_wind(&self, point: Vec2, altitude: f32, wind: Vec2) -> f32 {
        let speed = wind.length();
        if speed < 0.01 {
            return 0.;
        }
        let direction = wind / speed;
        let clearance = (altitude - self.sample(point).max(0.)).max(0.);
        let height = |p| self.sample(p).max(0.);
        let mut vertical = 0.;
        // Average slopes at several lengths to avoid turning individual
        // 16 m terrain triangles into sharp gusts. Water is flat.
        for (radius, weight) in [(80., 0.25), (240., 0.45), (640., 0.30)] {
            let span = direction * radius;
            let slope = (height(point + span) - height(point - span)) / (2. * radius);
            vertical += weight * speed * slope.atan().sin() * (-clearance / radius).exp();
        }
        vertical
    }
}
pub fn subsidence(p: Vec2) -> f32 {
    let span = 5. * PERIOD;
    let q = p - (p / span).round() * span;
    let inland = ramp(4900., 10500., q.length());
    if inland == 0. {
        return 0.;
    }
    let a = q * (std::f32::consts::TAU / span);
    let bend = (a.x * 4. + a.y * 3.).sin();
    let basin = (a.x * 9. - a.y * 5. + bend * 2.).sin()
        + 0.72 * (a.y * 13. + a.x * 6. - bend).cos()
        + 0.38 * (a.x * 23. + a.y * 17.).sin();
    inland * (115. + 155. * basin).max(0.)
}
pub const SIZE: usize = 1024;
pub const CELL: f32 = PERIOD / SIZE as f32;

pub struct HeightField(Vec<f32>);

impl HeightField {
    pub fn generate(mut elevation: impl FnMut(Vec2) -> f32) -> Self {
        let mut grid = Vec::with_capacity(SIZE * SIZE);
        for z in 0..SIZE {
            for x in 0..SIZE {
                let position = Vec2::new(x as f32, z as f32) * CELL - PERIOD * 0.5;
                grid.push(elevation(position));
            }
        }
        Self(grid)
    }

    pub fn coast(&self) -> Vec<[u8; 2]> {
        let mut distance = vec![0.; self.0.len()];
        shore_distance(&self.0, &mut distance);
        distance.into_iter().map(|d| [(d + 96.) as u8, 0]).collect()
    }
}

impl Terrain for HeightField {
    fn at(&self, x: usize, z: usize) -> f32 {
        self.0[index(x, z)]
    }
}

pub fn index(x: usize, z: usize) -> usize {
    (z % SIZE) * SIZE + x % SIZE
}
fn smooth_relief(grid: &mut [f32], scratch: &mut [f32]) {
    for (i, h) in grid.iter().enumerate() {
        let (x, z) = (i % SIZE, i / SIZE);
        scratch[i] = 0.5 * h + 0.25 * (grid[index(x + SIZE - 1, z)] + grid[index(x + 1, z)]);
    }
    for (i, h) in grid.iter_mut().enumerate() {
        let (x, z) = (i % SIZE, i / SIZE);
        let filtered =
            0.5 * scratch[i] + 0.25 * (scratch[index(x, z + SIZE - 1)] + scratch[index(x, z + 1)]);
        let ridge = ramp(180., 640., *h) * ramp(0., 9., *h - filtered);
        *h += (filtered - *h).clamp(-16., 16.) * (1. - 0.85 * ridge);
    }
}

pub fn ramp(start: f32, end: f32, value: f32) -> f32 {
    let t = ((value - start) / (end - start)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn carve_spurs(grid: &mut [f32], seed: Vec2, scratch: &mut [f32]) {
    for (radius, frequency, depth) in [(9, 66, 73.), (4, 147, 33.), (2, 313, 15.)] {
        for (i, &h) in grid.iter().enumerate() {
            if h <= 60. {
                continue;
            }
            let (x, z) = (i % SIZE, i / SIZE);
            let slope = Vec2::new(
                grid[index(x + radius, z)] - grid[index(x + SIZE - radius, z)],
                grid[index(x, z + radius)] - grid[index(x, z + SIZE - radius)],
            ) / (2. * radius as f32 * CELL);
            let strength = ramp(60., 330., h) * ramp(0.06, 0.65, slope.length());
            let along = slope.normalize_or_zero() * (CELL * radius as f32 * 0.68);
            let p = Vec2::new(x as f32, z as f32) * CELL + seed;
            let field = |offset| noise(p + along * offset, frequency);
            let cut = 0.5 * field(0.) + 0.25 * (field(-1.) + field(1.));
            let gully = 1. - ramp(0., 0.23, cut.abs());
            scratch[i] = h - strength * depth * (0.52 + 0.42 * gully - cut.abs() * 1.77);
        }
        for (h, &eroded) in grid.iter_mut().zip(scratch.iter()) {
            if *h > 60. {
                *h = eroded;
            }
        }
    }
}

pub fn shore_distance(grid: &[f32], distance: &mut [f32]) {
    distance.fill(160.);
    for (i, &h) in grid.iter().enumerate() {
        let (x, z) = (i % SIZE, i / SIZE);
        for j in [index(x + 1, z), index(x, z + 1)] {
            if (h > 0.) != (grid[j] > 0.) {
                let fraction = h / (h - grid[j]);
                distance[i] = distance[i].min(CELL * fraction);
                distance[j] = distance[j].min(CELL * (1. - fraction));
            }
        }
    }
    for direction in [1, SIZE - 1, 1, SIZE - 1] {
        for k in 0..grid.len() {
            let i = if direction == 1 {
                grid.len() - k - 1
            } else {
                k
            };
            let (x, z) = (i % SIZE, i / SIZE);
            let row = z + direction;
            let axial = distance[index(x + direction, z)].min(distance[index(x, row)]);
            let diagonal = distance[index(x + SIZE - 1, row)].min(distance[index(x + 1, row)]);
            distance[i] = distance[i]
                .min(axial + CELL)
                .min(diagonal + CELL * std::f32::consts::SQRT_2);
        }
    }
    for (d, &height) in distance.iter_mut().zip(grid) {
        if height > 0. {
            *d = -*d;
        }
    }
}

fn beaches(
    grid: &mut [f32],
    distance: &mut [f32],
    heights: &mut [f32],
    protection: impl Fn(Vec2) -> f32,
) -> Vec<[u8; 2]> {
    shore_distance(grid, distance);
    heights.copy_from_slice(grid);
    let mut coast = vec![[0; 2]; grid.len()];
    for (i, h) in grid.iter_mut().enumerate() {
        let d = distance[i];
        if !(-96. ..150.).contains(&d) {
            continue;
        }
        let (x, z) = (i % SIZE, i / SIZE);
        let adjacent = |step: usize| {
            [
                index(x + step, z),
                index(x + SIZE - step, z),
                index(x, z + step),
                index(x, z + SIZE - step),
            ]
        };
        let fetch = adjacent(6)
            .into_iter()
            .map(|k| distance[k])
            .fold(d, f32::max);
        let exposure = ramp(12., 84., fetch);
        let p = Vec2::new(x as f32, z as f32) * CELL - PERIOD * 0.5;
        let q = p * (std::f32::consts::TAU / PERIOD);
        let drift = (q.x * 17. + q.y * 23.).sin() + 0.45 * (q.x * 39. - q.y * 31.).cos();
        let ridge = adjacent(4)
            .into_iter()
            .map(|k| heights[k])
            .fold(*h, f32::max);
        let outside = protection(p);
        let headland = adjacent(5)
            .into_iter()
            .map(|k| distance[k] - d)
            .sum::<f32>()
            * 0.5;
        let rock = ramp(5., 21., headland + 5. * drift);
        let sand =
            (1. - ramp(21., 69., ridge + 11. * drift)) * ramp(0., 28., outside) * (1. - rock);
        coast[i][1] = (if d > 0. { exposure } else { sand } * 255.).round() as u8;
        let width = 54. + 13. * drift;
        let blend = if d < 0. {
            sand * (1. - ramp(width, width + 22., -d))
        } else {
            (0.32 + 0.68 * sand) * (1. - ramp(56., 148., d))
        };
        let grade = if d < 0. {
            0.076 + 0.012 * drift
        } else {
            0.073 + 0.00062 * d
        };
        *h += blend * (-d * grade - *h);
    }
    shore_distance(grid, distance);
    for (i, &d) in distance.iter().enumerate() {
        let (x, z) = (i % SIZE, i / SIZE);
        let average = (distance[index(x + 1, z)]
            + distance[index(x + SIZE - 1, z)]
            + distance[index(x, z + 1)]
            + distance[index(x, z + SIZE - 1)])
            * 0.25;
        let shore = d + (average - d) * 0.72 * ramp(CELL, 44., d);
        coast[i][0] = (shore + 96.).round().clamp(0., 255.) as u8;
    }
    coast
}

pub fn erode(
    grid: &mut [f32],
    seed: Vec2,
    grade: impl Fn(Vec2, &mut f32),
    protection: impl Fn(Vec2) -> f32,
) -> Vec<[u8; 2]> {
    assert_eq!(grid.len(), SIZE * SIZE);
    // Route rainfall down the steepest gradient. Concentrated runoff scours
    // gullies and deposits sediment as it slows near the waterline.
    let mut flow = vec![1_f32; grid.len()];
    let mut next = vec![0_f32; grid.len()];
    let mut sediment = vec![0_f32; grid.len()];
    carve_spurs(grid, seed, &mut next);
    for _ in 0..12 {
        next.fill(1.);
        for (i, &h) in grid.iter().enumerate() {
            if h <= 0. {
                continue;
            }
            let x = i % SIZE;
            let z = i / SIZE;
            let mut low = i;
            for j in [
                index(x + 1, z),
                index(x + SIZE - 1, z),
                index(x, z + 1),
                index(x, z + SIZE - 1),
            ] {
                if grid[j] < grid[low] {
                    low = j
                }
            }
            if low == i {
                continue;
            }
            next[low] += flow[i] * 0.91;
            let cut = (flow[i].sqrt() * 0.39 * (h - grid[low]) / CELL).min(2.);
            sediment[i] -= cut;
            sediment[low] += cut * if grid[low] < 12. { 0.86 } else { 0.22 };
        }
        for (h, change) in grid.iter_mut().zip(&mut sediment) {
            *h += *change;
            *change = 0.;
        }
        std::mem::swap(&mut flow, &mut next);
    }
    smooth_relief(grid, &mut next);
    // Wave abrasion cuts a bench. Sheltered low-gradient coasts retain more sand.
    for (i, h) in grid.iter_mut().enumerate() {
        if h.abs() < 80. {
            let exposure = 1. - 0.4 * (flow[i] / 12.).min(1.);
            let abrasion = (1. - h.abs() / 80.).powi(2);
            *h -= abrasion * (*h * 0.65 + 10. * exposure);
        }

        let point = Vec2::new((i % SIZE) as f32, (i / SIZE) as f32) * CELL - PERIOD * 0.5;
        grade(point, h);
    }
    beaches(grid, &mut next, &mut sediment, protection)
}
