use std::collections::VecDeque;
use strata_core::math::Vec3;

pub const CHANNELS: usize = 2;
const RANGE: f32 = 8000.;

#[derive(Clone, Copy)]
pub struct Emitter {
    pub position: Vec3,
    pub velocity: Vec3,
    pub power: f32,
}

#[derive(Clone, Copy)]
struct Sample {
    time: f32,
    source: Emitter,
}

pub struct Air {
    pub time: f32,
    pub eye: Vec3,
    pub listener: Vec3,
    pub speed: f32,
    pub wind: Vec3,
}

#[derive(Clone, Copy)]
pub struct Arrival {
    pub position: Vec3,
    pub pitch: f32,
    pub power: f32,
    pub aspect: f32,
    pub mach: f32,
}

impl Air {
    fn intercept(&self, b: Sample, a: Option<Sample>, paths: &mut [Option<Arrival>; CHANNELS]) {
        let age = self.time - b.time;
        let span = a.map_or(f32::INFINITY, |s| b.time - s.time);
        if span < 1e-5 {
            return;
        }
        let delta = b.source.position - self.eye + self.wind * age;
        let velocity = a.map_or(b.source.velocity, |s| {
            (b.source.position - s.source.position) / span
        }) - self.wind;
        let c2 = self.speed * self.speed;
        let k = velocity.length_squared() - c2;
        let h = delta.dot(velocity) + c2 * age;
        let d = delta.length_squared() - c2 * age * age;
        let discriminant = h * h - k * d;
        if discriminant < 0. {
            return;
        }
        let q = h + discriminant.sqrt().copysign(h);
        if q.abs() < 1e-6 {
            return;
        }
        for past in [d / q, q / k] {
            if !past.is_finite() || past < 0. || past >= span || self.speed * (past + age) >= RANGE
            {
                continue;
            }
            let offset = delta - velocity * past;
            let ray = offset.normalize_or_zero();
            let radial = self.speed + velocity.dot(ray);
            let path = &mut paths[usize::from(radial < 0.)];
            if path.is_some() {
                continue;
            }
            let pitch = (self.speed + (self.listener - self.wind).dot(ray)).abs()
                / radial.abs().max(0.05 * self.speed);
            let power = a.map_or(b.source.power, |s| {
                b.source.power + (s.source.power - b.source.power) * (past / span)
            });
            *path = Some(Arrival {
                position: self.eye + offset,
                pitch: pitch.clamp(0.35, 3.5),
                power,
                aspect: velocity.normalize_or_zero().dot(ray),
                mach: velocity.length() / self.speed,
            });
        }
    }
}

#[derive(Default)]
pub struct History {
    samples: VecDeque<Sample>,
    receiver: Option<(Vec3, f32)>,
    inside: bool,
    shock_time: Option<f32>,
}

impl History {
    pub fn solve(
        &mut self,
        air: &Air,
        source: Emitter,
    ) -> ([Option<Arrival>; CHANNELS], bool, bool) {
        let now = air.time;
        if let Some(last) = self.samples.back()
            && (now < last.time
                || now - last.time > 0.5
                || (source.position
                    - last.source.position
                    - last.source.velocity * (now - last.time))
                    .length()
                    > 40.)
        {
            *self = Self::default();
        }
        let cut = self.receiver.is_none_or(|(eye, time)| {
            now - time > 0.25 || (air.eye - eye - air.listener * (now - time)).length() > 40.
        });
        self.receiver = Some((air.eye, now));
        let current = Sample { time: now, source };
        let mut paths = [None; CHANNELS];
        let mut b = current;
        for &a in self.samples.iter().rev() {
            if (b.time - a.time) < 1e-5 {
                continue;
            }
            let lag = now - b.time;
            if lag * air.speed >= RANGE {
                break;
            }
            let delta = b.source.position - air.eye + air.wind * lag;
            let travel = (b.source.position - a.source.position).length()
                + (b.time - a.time) * (air.speed + air.wind.length());
            if (delta.length() - lag * air.speed).abs() <= travel {
                air.intercept(b, Some(a), &mut paths);
            }
            b = a;
            if paths.iter().all(Option::is_some) {
                break;
            }
        }
        if paths.iter().any(Option::is_none) && (now - b.time) * air.speed < RANGE {
            air.intercept(b, None, &mut paths);
        }
        if self
            .samples
            .back()
            .is_none_or(|last| now - last.time >= 0.024)
        {
            self.samples.push_back(current);
            while self.samples.front().is_some_and(|s| now - s.time > 30.) {
                self.samples.pop_front();
            }
        }
        let inside = paths[1].is_some();
        let shock = !cut
            && !self.inside
            && inside
            && paths[0].is_some()
            && self.shock_time.is_none_or(|last| now - last > 0.45);
        if shock {
            self.shock_time = Some(now);
        }
        self.inside = inside;
        (paths, shock, cut)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn listen(time: f32) -> Air {
        Air {
            time,
            eye: Vec3::ZERO,
            listener: Vec3::ZERO,
            speed: 340.,
            wind: Vec3::ZERO,
        }
    }

    fn passing(time: f32, speed: f32) -> Emitter {
        let velocity = Vec3::X * speed;
        Emitter {
            position: Vec3::Z * 68. + velocity * (time - 3.),
            velocity,
            power: 1.,
        }
    }

    #[test]
    fn subsonic_sound_trails_the_jet_and_pitch_crosses_unity_after_the_visible_pass() {
        let mut history = History::default();
        for i in 0..=360 {
            let time = i as f32 / 60.;
            let source = passing(time, 230.);
            let ([path, reverse], shock, _) = history.solve(&listen(time), source);
            let s = path.unwrap();
            assert!(!shock && reverse.is_none());
            let emission = time - s.position.length() / 340.;
            assert!((s.position.x - (emission - 3.) * 230.).abs() < 0.01);
            if i <= 180 {
                assert!(s.pitch > 1.);
            }
            if i == 192 {
                assert!((s.pitch - 1.).abs() < 0.01);
            }
            if i > 193 {
                assert!(s.pitch < 1.);
            }
        }
    }

    #[test]
    fn mach_cone_reaches_the_listener_once_after_closest_approach() {
        for hz in [30, 60, 120] {
            let mut history = History::default();
            let crossing = 3. + 68. * (1. / 340_f32.powi(2) - 1. / 425_f32.powi(2)).sqrt();
            let mut booms = 0;
            for i in 0..5 * hz {
                let time = i as f32 / hz as f32;
                let (paths, shock, _) = history.solve(&listen(time), passing(time, 425.));
                if time < crossing - 0.001 {
                    assert!(paths.iter().all(Option::is_none));
                }
                if time > crossing + 0.001 {
                    assert!(paths.iter().all(Option::is_some));
                }
                if shock {
                    booms += 1;
                    assert!((time - crossing).abs() <= 1.01 / hz as f32);
                }
            }
            assert_eq!(booms, 1);
        }
    }

    #[test]
    fn camera_cuts_into_the_cone_do_not_trigger_a_shock() {
        let mut history = History::default();
        let source = passing(0., 425.);
        let (front, _, _) = history.solve(&listen(0.), source);
        assert!(front.iter().all(Option::is_none));
        let air = Air {
            eye: Vec3::NEG_X * 1500.,
            ..listen(0.05)
        };
        let (inside, shock, cut) = history.solve(&air, passing(0.05, 425.));
        assert!(cut && !shock && inside.iter().all(Option::is_some));
    }

    #[test]
    fn matching_receiver_velocity_preserves_pitch_and_no_boom_fires_at_mach_one() {
        let mut history = History::default();
        for i in 0..300 {
            let time = i as f32 / 60.;
            let velocity = Vec3::X * (300. + time * 16.);
            let source = Emitter {
                velocity,
                power: 1.,
                position: Vec3::X * (300. * time + 8. * time * time),
            };
            let air = Air {
                eye: source.position - Vec3::X * 100.,
                listener: velocity,
                ..listen(time)
            };
            let (paths, shock, _) = history.solve(&air, source);
            assert!(!shock && paths[1].is_none());
            assert!((paths[0].unwrap().pitch - 1.).abs() < 0.01);
        }
    }

    #[test]
    fn wind_advects_the_front_and_a_thrust_change_arrives_after_travel() {
        let mut history = History::default();
        for i in 0..=400 {
            let time = i as f32 * 0.05;
            let air = Air {
                wind: Vec3::NEG_X * 20.,
                ..listen(time)
            };
            let source = Emitter {
                position: Vec3::X * 3600.,
                velocity: Vec3::ZERO,
                power: if time < 2. { 0.4 } else { 1. },
            };
            let s = history.solve(&air, source).0[0].unwrap();
            if time < 11.95 {
                assert_eq!(s.power, 0.4);
            }
            if time > 12.05 {
                assert_eq!(s.power, 1.);
            }
            assert!((s.position.x - 3400.).abs() < 0.01);
        }
    }
}
