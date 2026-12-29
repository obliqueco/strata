use crate::spatial::wrap;
use glam::{Mat4, Vec2, Vec3};

const OFFSETS: [(f32, f32); 8] = [
    (1., -3.),
    (-1., 3.),
    (5., 1.),
    (-3., -5.),
    (-5., 5.),
    (-7., -1.),
    (3., 7.),
    (7., -7.),
];

#[derive(Clone, Copy)]
pub struct Frame {
    pub mode: u32,
    pub time: f32,
    pub eye: Vec3,
    pub projection: Mat4,
    pub subject: Mat4,
}

#[derive(Default)]
pub struct History {
    last: Option<Frame>,
    sample: usize,
}

impl History {
    pub fn advance(&mut self, frame: Frame, data: &mut [f32]) -> Vec2 {
        let previous = self.last.replace(frame);
        let Some(old) = previous.filter(|old| {
            old.mode == frame.mode && (0.0..=0.15).contains(&(frame.time - old.time))
        }) else {
            self.sample = 0;
            data[32] = 0.;
            return Vec2::ZERO;
        };
        let delta = frame.eye - old.eye;
        let delta = Vec3::new(wrap(delta.x), delta.y, wrap(delta.z));
        let world = old.projection * Mat4::from_translation(delta);
        let object = old.projection * old.subject * frame.subject.inverse();
        data[..16].copy_from_slice(&world.to_cols_array());
        data[16..32].copy_from_slice(&object.to_cols_array());
        data[32] = 1.;
        let (x, y) = OFFSETS[self.sample];
        self.sample = (self.sample + 1) % OFFSETS.len();
        Vec2::new(x, y) / 16.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reprojection_separates_jet_from_wrapping_world_and_resets_on_cuts() {
        let mut history = History::default();
        let mut data = [0.; 36];
        let mut frame = Frame {
            mode: 0,
            time: 0.,
            eye: Vec3::X * 8191.,
            projection: Mat4::IDENTITY,
            subject: Mat4::from_translation(Vec3::NEG_Z * 30.),
        };
        assert_eq!(history.advance(frame, &mut data), Vec2::ZERO);
        frame.eye.x = -8191.;
        frame.time = 0.02;
        let mut sum = Vec2::ZERO;
        for i in 0..8 {
            sum += history.advance(frame, &mut data);
            if i == 0 {
                assert_eq!(data[12], 2.);
                assert_eq!(data[28], 0.);
                assert_eq!(data[32], 1.);
            }
        }
        assert_eq!(sum, Vec2::ZERO);
        frame.mode = 1;
        assert_eq!(history.advance(frame, &mut data), Vec2::ZERO);
        assert_eq!(data[32], 0.);
    }
}
