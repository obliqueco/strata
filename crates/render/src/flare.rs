use strata_core::math::{Vec2, Vec3};

const IRIS: usize = 7;
const STOP_RADIUS: f32 = 1.18;
const FOCAL_LENGTH: f32 = 22.0235;

const SURFACES: [(f32, f32, f32, f32); 15] = [
    (f32::INFINITY, 1.4, 1.520, 550.),
    (f32::INFINITY, 2.0, 1.000, 0.),
    (35.98738, 1.21638, 1.540, 463.),
    (11.69718, 9.99570, 1.000, 460.),
    (13.08714, 5.12622, 1.772, 694.),
    (-22.63294, 1.76924, 1.617, 0.),
    (71.05802, 0.81840, 1.000, 574.),
    (0., 2.27766, 1.000, 0.),
    (-9.58584, 2.43254, 1.617, 512.),
    (-11.28864, 0.11506, 1.000, 430.),
    (-166.7765, 3.09606, 1.713, 528.),
    (-7.59110, 1.32682, 1.805, 0.),
    (-16.7662, 3.98068, 1.000, 490.),
    (-7.70286, 1.21638, 1.617, 429.),
    (-11.97328, 14.31826, 1.000, 599.),
];

struct Bundle {
    sensor: Vec2,
    iris: [Vec2; 3],
    exit: Vec2,
}

fn trace(mut reflections: &[usize], dispersion: f32) -> Bundle {
    let mut height = Vec2::X;
    let mut slope = Vec2::Y;
    let mut iris = [Vec2::ZERO; 3];
    let mut crossing = 0;
    let mut reverse = false;
    let mut index = 1.;
    let mut exit = Vec2::ZERO;
    let mut i = 0;
    while i < SURFACES.len() {
        let (radius, thickness, glass, _) = SURFACES[i];
        if i == SURFACES.len() - 1 {
            exit = height;
        }
        if i == IRIS {
            iris[crossing] = height;
            crossing += 1;
        } else if reflections.first() == Some(&i) {
            slope = -slope - height * (2. / radius);
            reverse = !reverse;
            reflections = &reflections[1..];
        } else {
            let medium = if reverse { SURFACES[i - 1].2 } else { glass };
            let next = medium + (medium - 1.) * dispersion;
            slope = (index * slope + height * ((index - next) / radius)) / next;
            index = next;
        }
        if reverse {
            i -= 1;
            height -= slope * SURFACES[i].1;
        } else {
            height += slope * thickness;
            i += 1;
        }
    }
    iris.sort_by(|a, b| b.x.abs().total_cmp(&a.x.abs()));
    Bundle {
        sensor: height,
        iris,
        exit,
    }
}

impl Bundle {
    fn through_stop(&self, plane: Vec2) -> Vec2 {
        let pupil = self.iris[0];
        let scale = plane.x / pupil.x;
        Vec2::new(scale * STOP_RADIUS, plane.y - scale * pupil.y)
    }

    fn image(&self) -> Vec2 {
        self.through_stop(self.sensor) / FOCAL_LENGTH
    }
}

fn reflectance(i: usize) -> Vec3 {
    let (_, _, n, coating_nm) = SURFACES[i];
    let previous = if i == 0 { 1. } else { SURFACES[i - 1].2 };
    let fresnel = ((n - previous) / (n + previous)).powi(2);
    Vec3::from_array([630., 540., 460.].map(|nm| {
        let phase = std::f32::consts::FRAC_PI_2 * coating_nm / nm;
        fresnel * (0.033 + 0.967 * phase.cos().powi(2))
    }))
}

pub type Instance = [[f32; 4]; 4];

pub fn instances() -> Vec<Instance> {
    let mut images = vec![[[0.; 4]; 4]];
    for (back, surface) in SURFACES.iter().enumerate() {
        if surface.3 == 0. {
            continue;
        }
        for (front, other) in SURFACES[..back].iter().enumerate() {
            if other.3 == 0. {
                continue;
            }
            let path = [back, front];
            let rays = trace(&path, 0.);
            let image = rays.image();
            let density = 2500. / ((rays.sensor.x.powi(2) + 0.68) * (1. + 175. * image.x.powi(2)));
            let energy = reflectance(back) * reflectance(front) * density;
            if energy.max_element() < 0.005 {
                continue;
            }
            let spread = (trace(&path, 0.01).image() - image) / image.x;
            let entry = rays.through_stop(Vec2::X) / 15.;
            let exit = rays.through_stop(rays.exit) / 8.998;
            let middle = rays.through_stop(rays.iris[1]) / STOP_RADIUS;
            let last = rays.through_stop(rays.iris[2]) / STOP_RADIUS;
            images.push([
                [image.x, image.y, spread.x, spread.y],
                energy.extend(0.).to_array(),
                [entry.x, entry.y, exit.x, exit.y],
                [middle.x, middle.y, last.x, last.y],
            ]);
        }
    }
    images
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_rays_focus_at_the_sensor() {
        let rays = trace(&[], 0.);
        assert!(rays.sensor.x.abs() < 0.0001);
        assert!((rays.sensor.y - FOCAL_LENGTH).abs() < 0.001);
    }

    #[test]
    fn reflections_crossing_the_stop_have_three_aperture_limits() {
        let rays = trace(&[9, 4], 0.);
        assert!(rays.iris.iter().all(|v| v.x != 0.));
        assert_eq!(rays.through_stop(rays.iris[0]), Vec2::new(STOP_RADIUS, 0.));
        let images = instances();
        assert!(images.iter().flatten().flatten().all(|v| v.is_finite()));
        assert!(images.iter().any(|p| p[0][1] < 0.));
        assert!(images.iter().any(|p| p[0][1] > 1.));
    }
}
