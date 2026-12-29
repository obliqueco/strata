//! Live weather as the renderer sees it: cloud cover, rain, wet surfaces and
//! lightning. `src/weather.ts` decides what the weather does.
use crate::terrain::Terrain;
use strata_core::math::{Vec2, Vec3};
use strata_core::spatial::{PERIOD, noise, smoothstep};

pub const SPAN: f32 = 5. * PERIOD;
const ORIGIN_RANGE: f32 = 1500.;
const CELLS: usize = 3;
pub const SIZE: usize = 512;
const FLOW: usize = 24 + 8 * CELLS;
pub const UNIFORMS: usize = FLOW + 12;
/// Cloud base and top in metres, as in `weather.wgsl`.
const BASE: f32 = 670.;
const TOP: f32 = 2680.;
/// The rain fills a box around the camera. The map repeats a whole number of
/// boxes, so drops never jump at its seam.
const BOX: f32 = 128.;
const FALL: f32 = 9.;
const FLASH: f32 = 0.8;
/// Rows of eight texels in the cached sunlight volume.
pub const ROWS: u32 = 32;
pub const BLEND: u32 = 16;

fn wrapped(p: Vec2) -> Vec2 {
    p - (p / SPAN).round() * SPAN
}

#[derive(Clone, Copy, Default)]
struct Cell {
    center: Vec2,
    radius: f32,
    top: f32,
    axis: Vec2,
    aspect: f32,
    maturity: f32,
}

fn systems(seed: Vec2) -> [Cell; CELLS] {
    let mut state = seed.x.to_bits() ^ seed.y.to_bits().rotate_left(16);
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.
    };
    let mut cells = [Cell::default(); CELLS];
    for i in 0..CELLS {
        let center = if i == 0 {
            Vec2::new(450. * (seed.y - 0.5), -11900. - 650. * seed.x)
        } else {
            loop {
                let p = (Vec2::new(random(), random()) - 0.5) * SPAN;
                if p.length() > 21000.
                    && cells[..i]
                        .iter()
                        .all(|c| wrapped(p - c.center).length() > 26000.)
                {
                    break p;
                }
            }
        };
        let (radius, top, aspect, maturity) = match i {
            0 => (
                3900. + 750. * random(),
                5400. + 1300. * random(),
                0.87,
                0.65 + 0.35 * random(),
            ),
            1 => (
                2350. + 900. * random(),
                3750. + 1400. * random(),
                0.78,
                0.04 + 0.2 * random(),
            ),
            _ => (
                4850. + 1200. * random(),
                4900. + 1900. * random(),
                0.54,
                0.28 + 0.32 * random(),
            ),
        };
        cells[i] = Cell {
            center,
            radius,
            top,
            axis: Vec2::from_angle(random() * std::f32::consts::TAU),
            aspect,
            maturity,
        };
    }
    cells
}

fn coverage(seed: Vec2, cells: &[Cell; CELLS]) -> Vec<u8> {
    let mut map = Vec::with_capacity(SIZE * SIZE * 2);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = (Vec2::new(x as f32, y as f32) + 0.5) * (SPAN / SIZE as f32);
            let q = p / 5. + seed * PERIOD;
            let edge = 0.22 * noise(q, 39) + 0.13 * noise(q, 83) + 0.07 * noise(q, 173);
            let banks = 0.57 + 0.73 * noise(q, 11) + 0.34 * noise(q, 21) + edge;
            let channel = (wrapped(p) / Vec2::new(2200., 5400.)).length();
            let deck = banks.max(1. - smoothstep(0.9, 1.65, channel + 0.5 * edge));
            let mut core = 0_f32;
            for c in cells {
                let d = wrapped(p - c.center) / c.radius;
                if d.length_squared() > 2.56 {
                    continue;
                }
                let r = d.dot(c.axis).hypot(d.perp_dot(c.axis) / c.aspect);
                core = core.max(1. - smoothstep(0.32, 1.18, r + edge * r));
            }
            map.extend([(deck * 255.) as u8, (core * 255.) as u8]);
        }
    }
    map
}

struct Bolt {
    top: Vec3,
    ground: f32,
    seed: f32,
    age: f32,
}

#[derive(Default)]
pub struct Storm {
    pub origin: Vec2,
    cells: [Cell; CELLS],
    pub coverage: Vec<u8>,
    pub cover: f32,
    rain: f32,
    pub lens_rain: f32,
    wet: f32,
    pub convection: f32,
    pub peak_rain: f32,
    pub cell_share: f32,
    pub steering: Vec2,
    pub skin: f32,
    pub raindrops: u32,
    /// How far the clouds have drifted since the start of the flight.
    pub drift: Vec2,
    shear: Vec2,
    roll: f32,
    last_drift: Vec2,
    pub blending: u32,
    fallen: Vec3,
    bolt: Option<Bolt>,
    seed: f32,
    beads: f32,
    row: u32,
    fresh: bool,
    lighting: Option<(Vec3, f32, f32, f32)>,
    pending_rows: u32,
}

/// One return stroke and one weaker flicker. More would risk a strobe.
fn flash(age: f32) -> f32 {
    let stroke = |start: f32, decay: f32| {
        if age < start {
            0.
        } else {
            (-(age - start) * decay).exp()
        }
    };
    (stroke(0., 9.) + 0.7 * stroke(0.2, 6.)) * (1. - age / FLASH).max(0.)
}

impl Storm {
    pub fn new(seed: Vec2) -> Self {
        let cells = systems(seed);
        Self {
            origin: (seed - 0.5) * ORIGIN_RANGE,
            cells,
            coverage: coverage(seed, &cells),
            ..Default::default()
        }
    }

    pub fn precipitation(&self, position: Vec2) -> Vec2 {
        let p = (position + self.origin - self.drift) * (SIZE as f32 / SPAN) - 0.5;
        let [x, y] = p.floor().as_ivec2().to_array();
        let t = p - p.floor();
        let texel = |x: i32, y: i32| {
            let wrap = |v: i32| v.rem_euclid(SIZE as i32) as usize;
            let index = 2 * (wrap(y) * SIZE + wrap(x));
            Vec2::new(self.coverage[index] as f32, self.coverage[index + 1] as f32) / 255.
        };
        let row = |y| texel(x, y).lerp(texel(x + 1, y), t.x);
        row(y)
            .lerp(row(y + 1), t.y)
            .map(|v| smoothstep(0.3, 0.76, v))
    }

    pub fn focus(&mut self, position: Vec2) {
        let local = self.precipitation(position);
        self.lens_rain =
            self.peak_rain * (local.x * (1. - self.cell_share) + local.y * self.cell_share);
    }

    pub fn set(&mut self, cover: f32, rain: f32, wet: f32, cut: bool) {
        self.fresh |= cut
            && self.lighting.is_none_or(|(_, old, convection, peak)| {
                (old, convection, peak) != (cover, self.convection, self.peak_rain)
            });
        (self.cover, self.rain, self.wet) = (cover, rain, wet);
        self.lens_rain = rain;
        if cut {
            self.bolt = None;
            self.beads = 0.;
        }
    }

    pub fn soak(&mut self, height: f32, speed: f32, dt: f32) {
        let rain = self.airframe_rain(height);
        let target = (rain * 2.).min(1.);
        if dt == 0. {
            self.skin = target;
            return;
        }
        let rate = if target > self.skin {
            1.2
        } else {
            0.03 + speed.min(400.) * 0.001
        };
        self.skin += (target - self.skin) * (1. - (-rate * dt).exp());
        if self.skin < 0.001 {
            self.skin = 0.;
        }
    }

    pub fn airframe_rain(&self, height: f32) -> f32 {
        Self::rain_at(self.rain, height)
    }

    pub fn cell(&self, position: Vec2) -> [f32; 4] {
        let mut nearest = [0.; 4];
        let mut best = f32::MAX;
        for c in &self.cells {
            let delta = wrapped(c.center - position + self.drift - self.origin);
            let distance = delta.length_squared() / (c.radius * c.radius);
            if distance < best {
                best = distance;
                nearest = [delta.x, -delta.y, c.radius, c.top];
            }
        }
        nearest
    }

    /// Rebuild every row of the sunlight volume in the next frame.
    pub fn redraw(&mut self) {
        self.fresh = true;
    }

    /// Begin a new flight under the same sky.
    pub fn restart(&mut self) {
        self.fresh |= self.roll != 0. || self.shear != Vec2::ZERO;
        self.drift = Vec2::ZERO;
        self.last_drift = Vec2::ZERO;
        self.shear = Vec2::ZERO;
        self.roll = 0.;
        self.bolt = None;
        self.skin = 0.;
    }

    pub fn strike(
        &mut self,
        from: Vec3,
        offset: Vec2,
        terrain: &impl Terrain,
        sector: Vec2,
    ) -> Vec3 {
        let point = Vec2::new(from.x, from.z) + offset;
        let crossed = (point / PERIOD).round();
        let ground = terrain.surface_in(point - crossed * PERIOD, sector + crossed);
        let world = point + sector * PERIOD;
        let height = BASE + 0.2 * (TOP - BASE);
        self.seed = (self.seed + 0.618_034).fract();
        let top = Vec3::new(world.x, height.max(ground + 450.), world.y);
        self.bolt = Some(Bolt {
            top,
            ground,
            seed: self.seed,
            age: 0.,
        });
        top.with_y(from.y.clamp(ground + 30., top.y))
    }

    pub fn advance(&mut self, dt: f32, wind: Vec2) {
        self.drift += self.steering * dt;
        self.drift = wrapped(self.drift);
        self.fallen += (Vec3::new(wind.x, 0., wind.y) - Vec3::Y * FALL) * dt;
        self.fallen = self.fallen.map(|v| v.rem_euclid(BOX));
        if let Some(bolt) = &mut self.bolt {
            bolt.age += dt;
            if bolt.age >= FLASH {
                self.bolt = None;
            }
        }
    }

    pub fn evolve(&mut self, dt: f32) {
        if dt <= 0. {
            return;
        }
        let extra = self.steering * 0.32 - self.steering.perp() * 0.18;
        self.shear = wrapped(self.shear + dt * extra);
        self.roll = (self.roll + dt * (0.018 + 0.001 * self.steering.length()))
            .rem_euclid(std::f32::consts::TAU);
        self.pending_rows = ROWS;
    }

    /// Rain at this height. None falls above the clouds.
    fn rain_at(rain: f32, height: f32) -> f32 {
        rain * (1. - (height - BASE) / (0.5 * (TOP - BASE))).clamp(0., 1.)
    }

    pub fn striking(&self) -> bool {
        self.bolt.is_some()
    }

    pub fn wet(&self) -> bool {
        self.wet > 0.
    }

    /// Raindrops to draw around a camera at this height.
    pub fn drops(&self, height: f32) -> u32 {
        (self.raindrops as f32 * Self::rain_at(self.lens_rain, height).sqrt()) as u32
    }

    /// New drops to land on the lens this step.
    pub fn beads(&mut self, dt: f32, height: f32, airspeed: f32) -> usize {
        let rate = Self::rain_at(self.lens_rain, height) * (58. + 210. * (airspeed / 180.).min(1.));
        self.beads += rate * dt;
        let count = self.beads as usize;
        self.beads -= count as f32;
        count
    }

    pub fn light_rows(&mut self, key: Vec3) -> (u32, u32) {
        let inputs = (key, self.cover, self.convection, self.peak_rain);
        self.fresh |= self.lighting.is_none();
        if self.lighting.replace(inputs) != Some(inputs) {
            self.pending_rows = ROWS;
        }
        self.blending = (self.blending << 1) & ((1 << BLEND) - 1);
        if !self.fresh && self.pending_rows == 0 {
            if self.blending != 0 {
                self.row = (self.row + 1) % ROWS;
            }
            return (0, 0);
        }
        let update = self.refresh();
        self.blending = if update.1 == ROWS {
            0
        } else {
            self.blending | 1
        };
        self.pending_rows = self.pending_rows.saturating_sub(update.1);
        update
    }

    /// Rows of the sunlight volume to rebuild this frame, as (first, count).
    /// Slow changes spread over many frames. A cut rebuilds it all.
    fn refresh(&mut self) -> (u32, u32) {
        if std::mem::take(&mut self.fresh) {
            self.row = 0;
            return (0, ROWS);
        }
        self.row = (self.row + 1) % ROWS;
        (self.row, 1)
    }

    pub fn uniforms(
        &mut self,
        data: &mut [f32],
        eye: Vec3,
        velocity: Vec3,
        wind: Vec2,
        region: Vec2,
        row: u32,
    ) {
        let deck = (self.cover - self.convection).max(0.);
        data[..4].copy_from_slice(&[deck, self.lens_rain, self.wet, row as f32]);
        data[5] = wind.length();
        if let Some(bolt) = &self.bolt {
            let delta = bolt.top - Vec3::new(region.x, 0., region.y) - eye;
            let near = delta - (delta.with_y(0.) / (5. * PERIOD)).round() * (5. * PERIOD);
            data[4] = flash(bolt.age) / (1. + near.length_squared() / 4.5e7);
            data[6] = bolt.seed;
            data[7] = bolt.ground;
            data[8..11].copy_from_slice(&(eye + near).to_array());
        }
        data[12..15].copy_from_slice(&self.fallen.to_array());
        let speed = Vec3::new(wind.x, -FALL, wind.y) - velocity;
        data[16..19].copy_from_slice(&speed.to_array());
        data[19] = self.skin;
        data[20..24].copy_from_slice(&[
            self.convection,
            self.peak_rain,
            self.steering.x,
            self.steering.y,
        ]);
        let cells = self.cells.map(|c| {
            [
                c.center.x, c.center.y, c.radius, c.top, c.axis.x, c.axis.y, c.aspect, c.maturity,
            ]
        });
        data[24..FLOW].copy_from_slice(cells.as_flattened());
        let direction = self.steering.normalize_or_zero();
        let roll = Vec2::from_angle(self.roll);
        let delta = wrapped(self.drift - self.last_drift);
        self.last_drift = self.drift;
        data[FLOW..UNIFORMS].copy_from_slice(&[
            direction.x,
            direction.y,
            roll.x,
            roll.y,
            self.shear.x,
            self.shear.y,
            self.row as f32,
            self.blending as f32,
            delta.x,
            delta.y,
            self.roll / std::f32::consts::TAU,
            self.cell_share,
        ]);
        data[11] = self.origin.x / ORIGIN_RANGE;
        data[15] = self.origin.y / ORIGIN_RANGE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_layers_keep_their_phase_and_reproject_across_the_world_seam() {
        let mut storm = Storm {
            steering: Vec2::new(5., 16.),
            drift: Vec2::splat(SPAN / 2. - 1.),
            ..Default::default()
        };
        let mut data = [0.; UNIFORMS];
        let draw = |storm: &mut Storm, data: &mut [f32]| {
            storm.uniforms(data, Vec3::ZERO, Vec3::ZERO, Vec2::ZERO, Vec2::ZERO, 0);
        };
        draw(&mut storm, &mut data);
        storm.advance(0.25, Vec2::ZERO);
        storm.evolve(0.25);
        draw(&mut storm, &mut data);
        assert_eq!(&data[FLOW + 8..FLOW + 10], &[1.25, 4.]);
        assert!(storm.shear.dot(storm.steering) > 0.);
        let phase = (storm.shear, storm.roll);
        storm.evolve(0.);
        draw(&mut storm, &mut data);
        assert_eq!(&data[FLOW + 8..FLOW + 10], &[0., 0.]);
        assert_eq!((storm.shear, storm.roll), phase);
        storm.restart();
        assert_eq!((storm.shear, storm.roll), (Vec2::ZERO, 0.));
    }

    #[test]
    fn only_live_strips_blend_and_a_cut_discards_their_history() {
        let mut storm = Storm::default();
        let key = Vec3::Y;
        assert_eq!(storm.light_rows(key), (0, ROWS));
        storm.evolve(0.1);
        for i in 1..=ROWS {
            assert_eq!(storm.light_rows(key), (i % ROWS, 1));
            assert_eq!(storm.blending, (1 << i.min(BLEND)) - 1);
        }
        for i in 1..=BLEND {
            assert_eq!(storm.light_rows(key), (0, 0));
            assert_eq!(storm.blending, (1 << BLEND) - (1 << i));
        }
        storm.evolve(0.1);
        assert_eq!(storm.light_rows(key).1, 1);
        assert_eq!(storm.blending, 1);
        storm.redraw();
        assert_eq!(storm.light_rows(key), (0, ROWS));
        assert_eq!(storm.blending, 0);
    }

    #[test]
    fn storm_groups_vary_and_leave_most_of_the_world_dry() {
        let storm = Storm::new(Vec2::new(0.25, 0.81));
        let other = systems(Vec2::new(0.72, 0.46));
        for (i, cell) in storm.cells.iter().enumerate() {
            assert_ne!(cell.center, other[i].center);
            assert_ne!(cell.axis, other[i].axis);
            assert_eq!(storm.precipitation(cell.center - storm.origin).y, 1.);
            for neighbor in &storm.cells[..i] {
                assert!(wrapped(cell.center - neighbor.center).length() > 26000.);
                assert_ne!(cell.aspect, neighbor.aspect);
            }
        }
        let wet = storm
            .coverage
            .iter()
            .skip(1)
            .step_by(2)
            .filter(|&&v| v > 76)
            .count();
        assert!(wet > 0 && wet < SIZE * SIZE / 20);
    }

    #[test]
    fn the_northbound_route_crosses_one_drifting_cell_through_the_map_seam() {
        let mut storm = Storm::new(Vec2::splat(0.5));
        storm.steering = Vec2::new(3., 20.);
        let [x, north, radius, _] = storm.cell(Vec2::ZERO);
        assert!(north > 10000. && x.abs() < radius);
        let at_seam = Vec2::NEG_Y * (PERIOD / 2.);
        assert_eq!(
            storm.cell(at_seam),
            storm.cell(at_seam + Vec2::Y * 5. * PERIOD)
        );
        storm.advance(50., Vec2::ZERO);
        let [east, ahead, _, _] = storm.cell(Vec2::NEG_Y * 10000.);
        assert_eq!(east, x + 150.);
        assert_eq!(ahead, north - 11000.);
        assert!(east.hypot(ahead) < radius * 0.42);
        let [east, ahead, r, _] = storm.cell(Vec2::NEG_Y * 18000.);
        assert!(east.hypot(ahead) > r);
    }

    #[test]
    fn water_persists_on_the_skin_and_clears_faster_in_flight() {
        let mut storm = Storm::default();
        storm.set(1., 1., 1., true);
        storm.soak(3100., 200., 0.);
        assert_eq!(storm.skin, 0.);
        storm.soak(300., 200., 3.);
        assert!(storm.skin > 0.9);
        storm.set(1., 0., 1., false);
        storm.soak(300., 0., 5.);
        assert!(storm.skin > 0.75);
        storm.soak(300., 200., 5.);
        assert!((0.1..0.3).contains(&storm.skin));
        storm.restart();
        assert_eq!(storm.skin, 0.);
    }

    #[test]
    fn rain_stops_above_the_clouds_and_costs_nothing_when_dry() {
        let mut storm = Storm {
            raindrops: 1000,
            ..Default::default()
        };
        assert_eq!(storm.drops(100.), 0);
        storm.set(1., 1., 1., false);
        assert_eq!(storm.drops(100.), 1000);
        assert!((1..1000).contains(&storm.drops(1200.)));
        assert_eq!(storm.drops(3000.), 0);
        let count = |storm: &mut Storm, height, speed| -> usize {
            (0..120)
                .map(|_| storm.beads(1. / 120., height, speed))
                .sum()
        };
        assert!(count(&mut storm, 100., 180.) > 3 * count(&mut storm, 100., 0.));
        assert_eq!(count(&mut storm, 3000., 180.), 0);
        assert!(storm.wet());
    }

    #[test]
    fn cloud_light_reuses_stationary_weather_and_finishes_partial_sweeps() {
        let mut storm = Storm::default();
        let key = Vec3::Y;
        assert_eq!(storm.light_rows(key), (0, ROWS));
        storm.steering = Vec2::new(4., 12.);
        storm.advance(60., Vec2::ZERO);
        storm.set(0., 0.5, 1., false);
        assert_eq!(storm.light_rows(key), (0, 0));
        storm.convection = 0.5;
        assert_eq!(storm.light_rows(key).1, 1);
        storm.peak_rain = 0.8;
        assert_eq!(storm.light_rows(key).1, 1);
        storm.cover = 0.84;
        for _ in 0..ROWS {
            assert_eq!(storm.light_rows(key).1, 1);
        }
        assert_eq!(storm.light_rows(key).1, 0);
        let sunset = Vec3::new(0.95, 0.25, 0.);
        assert_eq!(storm.light_rows(sunset).1, 1);
        storm.redraw();
        assert_eq!(storm.light_rows(sunset), (0, ROWS));
        assert_eq!(storm.light_rows(sunset).1, 0);
    }

    #[test]
    fn slow_changes_rebuild_the_clouds_in_turn_and_a_cut_rebuilds_them_at_once() {
        let mut storm = Storm {
            raindrops: 1,
            ..Default::default()
        };
        storm.set(0.5, 0., 0., true);
        assert_eq!(storm.refresh(), (0, ROWS));
        let mut rows: Vec<_> = (0..ROWS).map(|_| storm.refresh()).collect();
        storm.redraw();
        assert_eq!(storm.refresh(), (0, ROWS));
        rows.sort_unstable();
        assert_eq!(rows, (0..ROWS).map(|i| (i, 1)).collect::<Vec<_>>());
    }
}
