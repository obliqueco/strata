use std::f32::consts::PI;
use strata_core::math::{Vec2, Vec3};

const BINS: usize = 4096;
const ANGLE_STEP: f32 = PI / BINS as f32;
const SUN_RADIUS: f32 = 0.266_f32.to_radians();

fn water_index(nm: f32) -> f32 {
    let l2 = (nm as f64 / 1000.).powi(2);
    let n2 = 1.
        + 0.5684027565 * l2 / (l2 - 0.005101829712)
        + 0.1726177391 * l2 / (l2 - 0.01821153936)
        + 0.02086189578 * l2 / (l2 - 0.02620722293)
        + 0.1130748688 * l2 / (l2 - 10.69792721);
    n2.sqrt() as f32
}

fn solar_rgb(nm: f32) -> Vec3 {
    const SUN_K: f32 = 5772.;
    const SECOND_RADIATION_CONSTANT_NM_K: f32 = 14_387_769.;
    let lobe = |center, left, right| {
        let t: f32 = (nm - center) * if nm < center { left } else { right };
        (-0.5 * t * t).exp()
    };
    let x = 0.362 * lobe(442., 0.0624, 0.0374) + 1.056 * lobe(599.8, 0.0264, 0.0323)
        - 0.065 * lobe(501.1, 0.049, 0.0382);
    let y = 0.821 * lobe(568.8, 0.0213, 0.0247) + 0.286 * lobe(530.9, 0.0613, 0.0322);
    let z = 1.217 * lobe(437., 0.0845, 0.0278) + 0.681 * lobe(459., 0.0385, 0.0725);
    let rgb = x * Vec3::new(3.2406, -0.9689, 0.0557)
        + y * Vec3::new(-1.5372, 1.8758, -0.204)
        + z * Vec3::new(-0.4986, 0.0415, 1.057);
    let u = SECOND_RADIATION_CONSTANT_NM_K / (SUN_K * nm);
    rgb * (u.powi(5) / u.exp_m1())
}

fn scatter(profile: &mut [Vec3], n: f32, rgb: Vec3) {
    const RAYS: usize = 8192;
    const STEP: f32 = 0.5 * PI / RAYS as f32;
    for ray in 0..RAYS {
        let i = (ray as f32 + 0.5) * STEP;
        let (sin_i, cos_i) = i.sin_cos();
        let r = (sin_i / n).asin();
        let cos_r = r.cos();
        let a = Vec2::new(cos_i, n * cos_i);
        let b = Vec2::new(n * cos_r, cos_r);
        let amplitude = (a - b) / (a + b);
        let reflect = amplitude * amplitude;
        let transmit = Vec2::ONE - reflect;
        let primary = transmit * transmit * reflect;
        let incident = rgb * (2. * sin_i * cos_i * STEP);
        for (radius, power) in [
            (4. * r - 2. * i, primary),
            (PI + 2. * i - 6. * r, primary * reflect),
        ] {
            let bin = (radius / ANGLE_STEP) as usize;
            profile[bin] += incident * power.element_sum();
        }
    }
}

pub fn phase_table() -> Vec<[f32; 4]> {
    let mut profile = vec![Vec3::ZERO; BINS];
    let mut white = Vec3::ZERO;
    for nm in (380..=740).step_by(5) {
        let rgb = solar_rgb(nm as f32);
        white += rgb;
        scatter(&mut profile, water_index(nm as f32), rgb);
    }
    for (i, power) in profile.iter_mut().enumerate() {
        let angle = (i as f32 + 0.5) * ANGLE_STEP;
        *power /= white * (angle.sin() * ANGLE_STEP);
    }
    let radius = SUN_RADIUS / ANGLE_STEP;
    let limit = radius.floor() as isize;
    let disk: Vec<_> = (-limit..=limit)
        .map(|j| (j, (radius * radius - (j * j) as f32).sqrt()))
        .collect();
    let area: f32 = disk.iter().map(|(_, w)| w).sum();
    (0..BINS)
        .map(|i| {
            let mut rgb = Vec3::ZERO;
            for &(j, weight) in &disk {
                rgb += profile[i.saturating_add_signed(j).min(BINS - 1)] * weight;
            }
            (rgb / area).max(Vec3::ZERO).extend(0.).to_array()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispersion_reverses_between_the_two_bows() {
        for (nm, primary, secondary) in [(400., 40.57, 53.62), (700., 42.44, 50.24)] {
            let mut profile = vec![Vec3::ZERO; BINS];
            scatter(&mut profile, water_index(nm), Vec3::ONE);
            let edge = |i: usize| (i as f32 + 0.5) * ANGLE_STEP.to_degrees();
            let split = BINS / 4;
            let inner = profile[..split].iter().rposition(|v| v.x > 0.).unwrap();
            let outer = profile[split..].iter().position(|v| v.x > 0.).unwrap() + split;
            assert!((edge(inner) - primary).abs() < ANGLE_STEP.to_degrees());
            assert!((edge(outer) - secondary).abs() < ANGLE_STEP.to_degrees());
        }
    }

    #[test]
    fn sunlight_leaves_a_dark_band_and_a_fainter_secondary() {
        let table = phase_table();
        assert!(table.iter().flatten().all(|v| v.is_finite() && *v >= 0.));
        let at =
            |degrees: f32| Vec3::from_slice(&table[(degrees.to_radians() / ANGLE_STEP) as usize]);
        assert!(at(35.).min_element() > 0.);
        assert_eq!(at(46.), Vec3::ZERO);
        assert!(at(42.2).x > at(42.2).z && at(41.).z > at(41.).x);
        assert!(at(50.8).x > at(50.8).z && at(53.).z > at(53.).x);
        assert!(at(50.8).x < 0.5 * at(42.2).x);
    }

    #[test]
    fn integrated_scattering_matches_fresnel_energy_fractions() {
        let mut power = [0.; 2];
        for (i, [_, green, _, _]) in phase_table().into_iter().enumerate() {
            let angle = (i as f32 + 0.5) * ANGLE_STEP;
            let order = usize::from(angle > PI / 4.);
            power[order] += 0.5 * green * angle.sin() * ANGLE_STEP;
        }
        assert!((power[0] - 0.0408).abs() < 0.001);
        assert!((power[1] - 0.0062).abs() < 0.0003);
    }
}
