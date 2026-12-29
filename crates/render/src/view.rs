use bytemuck::{Pod, Zeroable};
use strata_core::{
    math::{Mat4, Vec2, Vec3, Vec3Swizzles, Vec4Swizzles},
    temporal::{Frame, History},
    visibility::{Frustum, mirror_extent},
};
use strata_world::{
    daylight::{self, Daylight},
    sea::{self, Sea},
    storm::{self, Storm},
};

#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub cloud_width: u32,
    pub reflection_steps: u32,
    pub probe_hz: u32,
    pub raindrops: u32,
    pub epic: bool,
    pub ray_tracing: bool,
}

pub const CLOUD_LIMIT: (u32, u32) = (1152, 648);
pub const TRACE_LIMIT: (u32, u32) = (512, 352);
pub const GLOBAL_BYTES: usize = size_of::<Globals>();
const MIRROR_SCALE: f32 = 0.88;
const PHASES: [(u32, u32); 8] = [
    (0, 0),
    (3, 1),
    (1, 0),
    (2, 1),
    (2, 0),
    (1, 1),
    (3, 0),
    (0, 1),
];

impl Default for Quality {
    fn default() -> Self {
        Self {
            cloud_width: 640,
            reflection_steps: 28,
            probe_hz: 20,
            raindrops: 16_000,
            epic: false,
            ray_tracing: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub width: u32,
    pub height: u32,
    pub hdr: bool,
    pub rendered: (u32, u32),
    pub high_refresh: bool,
}

impl Viewport {
    pub fn new(width: u32, height: u32, hdr: bool) -> Self {
        let width = width.clamp(1, 8192);
        let height = height.clamp(1, 8192);
        Self {
            width,
            height,
            hdr,
            rendered: (width, height),
            high_refresh: false,
        }
    }

    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height as f32
    }

    pub fn set_scale(&mut self, scale: f32, high_refresh: bool) {
        self.high_refresh = high_refresh;
        let scale = if scale.is_finite() {
            scale.clamp(0.25, 1.)
        } else {
            1.
        };
        let size = |pixels: u32| ((pixels as f32 * scale).round() as u32).max(1);
        self.rendered = (size(self.width), size(self.height));
    }
}

#[derive(Clone, Copy)]
pub struct Camera {
    pub mode: u32,
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub tan_half_fov: f32,
}

impl Camera {
    pub fn look_at(eye: Vec3, target: Vec3, vertical_fov: f32) -> Self {
        let forward = (target - eye).try_normalize().unwrap_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
        Self {
            mode: 0,
            eye,
            forward,
            right,
            up: right.cross(forward),
            tan_half_fov: (vertical_fov.clamp(0.01, 3.10) * 0.5).tan(),
        }
    }
}

pub struct Lighting<'a> {
    pub sun: &'a Daylight,
    pub sky: &'a mut Storm,
    pub ocean: &'a Sea,
    pub wind: Vec2,
    pub velocity: Vec3,
    pub region: Vec2,
    pub cut: bool,
}

pub struct View<'a> {
    pub viewport: Viewport,
    pub camera: Camera,
    pub subject: Mat4,
    pub time: f32,
    pub grade: Option<&'a [f32; 9]>,
    pub detail_layers: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Globals {
    view_projection: [f32; 16],
    subject: [f32; 16],
    eye: [f32; 4],
    look: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    history: [f32; 36],
    clouds: [f32; 4],
    mirror: [f32; 4],
    sweep: [f32; 2],
    drift: [f32; 2],
    water: [f32; 4],
    region: [f32; 2],
    scenery_scale: f32,
    probe_stride: f32,
    probe_phase: f32,
    trace: f32,
    padding: [f32; 2],
    weather: [f32; storm::UNIFORMS],
    daylight: [f32; daylight::UNIFORMS],
    grade: [f32; 9],
    epic: f32,
    cloud_stride: f32,
    detail_layers: f32,
    swell: [f32; sea::UNIFORMS],
    trace_region: [f32; 4],
    trace_target: [f32; 4],
}

struct Mirror {
    eye: Vec3,
    projection: Mat4,
    subject: Mat4,
    area: (u32, u32),
    time: f32,
    shift: Vec2,
}

pub struct Plan {
    pub frustum: Frustum,
    pub reflected: Frustum,
    pub view_projection: Mat4,
    pub eye: Vec3,
    pub detail_pixels: f32,
    pub reflected_pixels: f32,
    pub scenery_scale: f32,
    pub water: bool,
    pub lowest_ray: f32,
    pub redraw_mirror: bool,
    pub mirror_size: (u32, u32),
    pub rendered: (u32, u32),
    pub cloud_size: (u32, u32),
    pub stride: u32,
    pub volume: usize,
    pub light_rows: u32,
    pub blending: u32,
    pub update_waves: bool,
    pub probe_stride: u32,
    pub(crate) globals: Globals,
    reflected_projection: Mat4,
}

impl Plan {
    pub fn set_ray_tracing(&mut self, active: bool) {
        self.globals.trace = f32::from(active);
        if !active {
            self.globals.trace_target = [0.; 4];
        }
    }

    pub fn ray_tracing(&self) -> bool {
        self.globals.trace > 0.
    }

    pub fn trace_plane(&mut self, height: f32, half_extent: Vec3) {
        self.globals.trace_target = [0.; 4];
        self.globals.trace_region = [0.; 4];
        if !self.ray_tracing()
            || self.eye.y <= height
            || !height.is_finite()
            || !half_extent.is_finite()
            || half_extent.min_element() <= 0.
        {
            return;
        }
        let model = Mat4::from_cols_array(&self.globals.subject);
        let mut low = Vec2::INFINITY;
        let mut high = Vec2::NEG_INFINITY;
        let corners: [_; 8] = std::array::from_fn(|i| {
            let corner = Vec3::from_array([1, 2, 4].map(|bit| if bit & i == 0 { -1. } else { 1. }));
            let mut point = model.transform_point3(corner * half_extent);
            point.y = 2. * height - point.y;
            self.view_projection * point.extend(1.)
        });
        for (index, &clip) in corners.iter().enumerate() {
            if clip.z < 0. || clip.w <= 0. {
                continue;
            }
            let xy = clip.xy() / clip.w;
            low = low.min(xy);
            high = high.max(xy);
            for axis in [1, 2, 4] {
                let other = corners[index ^ axis];
                if other.z < 0. {
                    let edge = clip.lerp(other, clip.z / (clip.z - other.z));
                    let xy = edge.xy() / edge.w;
                    low = low.min(xy);
                    high = high.max(xy);
                }
            }
        }
        let margin = Vec2::splat(0.045);
        low = (low - margin).max(-Vec2::ONE - margin);
        high = (high + margin).min(Vec2::ONE + margin);
        let span = high - low;
        if !span.is_finite() || span.min_element() <= 0. {
            return;
        }
        let epic = self.globals.epic > 0.;
        let size = |n: f32, pixels: u32, limit: u32| {
            let requested = n * 0.5 * pixels as f32 * if epic { 1. } else { 0.5 };
            let ceiling = if epic { limit } else { limit / 2 / 32 * 32 };
            ((requested.ceil() as u32).div_ceil(32) * 32).clamp(32, ceiling) as f32
        };
        self.globals.trace_region = [low.x, low.y, span.x, span.y];
        self.globals.trace_target = [
            size(span.x, self.rendered.0, TRACE_LIMIT.0),
            size(span.y, self.rendered.1, TRACE_LIMIT.1),
            height,
            0.,
        ];
    }

    pub fn trace_size(&self) -> (u32, u32) {
        let [width, height, ..] = self.globals.trace_target;
        (width as u32, height as u32)
    }

    pub fn set_water_patch(&mut self, patch: [f32; 4]) {
        if self.water {
            self.globals.water = patch;
        }
    }

    pub fn mirror_projection(&self) -> Mat4 {
        self.reflected_projection
    }

    #[cfg(any(target_arch = "wasm32", feature = "native-gpu", test))]
    pub(crate) fn mirror_globals(&self) -> Globals {
        let mut globals = self.globals;
        globals.view_projection = self.reflected_projection.to_cols_array();
        globals.eye[1] *= -1.;
        globals.look[1] *= -1.;
        for axis in [&mut globals.right, &mut globals.up] {
            axis[1] *= -1.;
            for component in &mut axis[..3] {
                *component /= MIRROR_SCALE;
            }
        }
        globals.right[3] = self.mirror_size.0 as f32;
        globals.up[3] = self.mirror_size.1 as f32;
        globals.trace = 0.;
        globals.trace_target = [0.; 4];
        globals
    }
}

#[derive(Default)]
pub struct ViewState {
    pub quality: Quality,
    history: History,
    mirror: Option<Mirror>,
    phase: usize,
    previous_width: u32,
    detail_pixels: f32,
    wave_time: Option<f32>,
    probe_time: Option<f32>,
    probe_phase: u32,
}

impl ViewState {
    pub fn invalidate(&mut self) {
        self.history = History::default();
        self.mirror = None;
        self.wave_time = None;
        self.probe_time = None;
    }

    pub fn prepare(&mut self, view: View<'_>, lighting: Lighting<'_>) -> Plan {
        let Camera {
            mode,
            eye,
            forward,
            right,
            up,
            tan_half_fov: tan,
        } = view.camera;
        let time = view.time;
        let viewport = view.viewport;
        let aspect = viewport.aspect();
        let (width, height) = (viewport.rendered.0 as f32, viewport.rendered.1 as f32);
        let scale = height / viewport.height as f32;
        let photo = view.grade.is_some();
        let quality = self.quality;
        let mut globals = Globals::zeroed();
        let projection = Mat4::perspective_rh(2. * tan.atan(), aspect, 0.5, 48000.)
            * Mat4::look_to_rh(Vec3::ZERO, forward, up);
        let mut subject = view.subject;
        subject.w_axis -= eye.extend(0.);
        let offset = self.history.advance(
            Frame {
                mode,
                time,
                eye,
                projection,
                subject,
            },
            &mut globals.history,
        );
        let cut = globals.history[32] == 0.;
        let shift = offset * Vec2::new(2. / width, -2. / height);
        let vp =
            Mat4::from_translation(-shift.extend(0.)) * projection * Mat4::from_translation(-eye);
        let frustum = Frustum::new(vp);
        let ray = forward + tan * (right * aspect * shift.x + up * shift.y);
        let lowest_ray = ray.y - tan * (right.y.abs() * aspect + up.y.abs());
        let water = eye.y < 16. || frustum.sees_water(eye, lowest_ray);
        let focal_pixels = height / (2. * tan);
        if cut {
            self.detail_pixels = focal_pixels;
        } else {
            self.detail_pixels += (focal_pixels - self.detail_pixels).clamp(-9., 9.);
        }
        let scenery_scale = if quality.epic {
            (self.detail_pixels / 840.).clamp(0.72, 1.32)
        } else {
            (self.detail_pixels / 1000.).clamp(0.55, 1.)
        };
        let area = if water && quality.reflection_steps > 0 {
            let pixels = if photo || quality.epic {
                focal_pixels
            } else {
                let height = ((eye.y - 12.) / 100.).clamp(0., 1.);
                focal_pixels.min(910.) * (1. - 0.3 * height)
            };
            mirror_extent(eye.y, lowest_ray, pixels)
        } else {
            (0, 0)
        };
        let reuse = !photo
            && !lighting.cut
            && !cut
            && self.mirror.as_ref().is_some_and(|old| {
                let lifetime = if viewport.high_refresh || quality.epic {
                    1. / 60.
                } else {
                    1. / 32.
                };
                old.area == area
                    && (0.0..lifetime).contains(&(time - old.time))
                    && old.eye.distance_squared(eye) < 0.02_f32.powi(2)
                    && old.projection.abs_diff_eq(projection, 0.0002)
                    && old.subject.abs_diff_eq(subject, 0.01)
            });
        if !reuse {
            self.mirror = (area.0 > 0).then_some(Mirror {
                eye,
                projection,
                subject,
                area,
                time,
                shift,
            });
        }
        let reflected_projection = Mat4::from_scale(Vec3::new(MIRROR_SCALE, MIRROR_SCALE, 1.))
            * vp
            * Mat4::from_scale(Vec3::new(1., -1., 1.));
        let mirror_shift = self
            .mirror
            .as_ref()
            .map_or(Vec2::ZERO, |mirror| mirror.shift);
        let update_waves = water && self.wave_time != Some(time);
        if update_waves {
            self.wave_time = Some(time);
        }
        self.phase = (self.phase + 1) % PHASES.len();
        let stride = if !photo && (!quality.epic || (viewport.high_refresh && scale < 0.8)) {
            4
        } else {
            2
        };
        let (x, y) = PHASES[self.phase];
        let cloud_scale = if cut && !photo && time > 0. {
            scale * 0.56
        } else {
            scale
        };
        let blocks = ((quality.cloud_width as f32 * cloud_scale / 16.).round() as u32)
            .clamp(1, CLOUD_LIMIT.0 / 16);
        let cloud_size = (blocks * 16, blocks * 9);
        let steps = (quality.reflection_steps.min(64) as f32 * scale).ceil();
        globals.clouds = [
            cloud_size.0 as f32,
            cloud_size.1 as f32,
            steps,
            self.previous_width as f32,
        ];
        self.previous_width = cloud_size.0;
        globals.view_projection = vp.to_cols_array();
        globals.subject = view.subject.to_cols_array();
        globals.eye = eye.extend(time).to_array();
        globals.look = ray.extend(0.).to_array();
        globals.right = (right * tan * aspect).extend(width).to_array();
        globals.up = (up * tan).extend(height).to_array();
        globals.history[33..].copy_from_slice(&[shift.x, shift.y, MIRROR_SCALE]);
        globals.mirror = [area.0 as f32, area.1 as f32, mirror_shift.x, mirror_shift.y];
        globals.sweep = [(x % stride) as f32, y as f32];
        globals.region = lighting.region.to_array();
        globals.scenery_scale = scenery_scale;
        globals.epic = f32::from(quality.epic);
        globals.cloud_stride = stride as f32;
        globals.detail_layers = view.detail_layers as f32;
        globals.grade = view.grade.copied().unwrap_or_default();
        lighting.sun.atmosphere(eye.y, &mut globals.daylight);
        lighting.ocean.uniforms(&mut globals.swell);
        let sky = lighting.sky;
        if lighting.cut {
            sky.redraw();
        }
        let (row, light_rows) = sky.light_rows(lighting.sun.key);
        sky.focus(eye.xz() + lighting.region);
        sky.uniforms(
            &mut globals.weather,
            eye,
            lighting.velocity,
            lighting.wind,
            lighting.region,
            row,
        );
        globals.drift = (sky.drift - lighting.region - sky.origin).to_array();
        Plan {
            frustum,
            reflected: Frustum::new(reflected_projection),
            view_projection: vp,
            eye,
            detail_pixels: self.detail_pixels,
            reflected_pixels: area.1 as f32 * MIRROR_SCALE / (2. * tan),
            scenery_scale,
            water,
            lowest_ray,
            redraw_mirror: area.0 > 0 && !reuse,
            mirror_size: area,
            rendered: viewport.rendered,
            cloud_size,
            stride,
            volume: self.phase & 1,
            light_rows,
            blending: sky.blending,
            update_waves,
            probe_stride: 0,
            globals,
            reflected_projection,
        }
    }

    pub fn update_probe(&mut self, plan: &mut Plan) {
        let time = plan.globals.eye[3];
        if self.probe_time == Some(time) {
            return;
        }
        let delta = self
            .probe_time
            .replace(time)
            .map_or(0., |previous| time - previous);
        let stride = if !(0.0..=0.15).contains(&delta) || delta == 0. {
            1
        } else {
            (1. / (delta * self.quality.probe_hz.max(1) as f32))
                .round()
                .clamp(1., 16.) as u32
        };
        self.probe_phase = (self.probe_phase + 1) % stride;
        plan.probe_stride = stride;
        plan.globals.probe_stride = stride as f32;
        plan.globals.probe_phase = self.probe_phase as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_plan(state: &mut ViewState, sky: &mut Storm, time: f32, position: Vec3) -> Plan {
        let mut viewport = Viewport::new(1920, 1080, false);
        viewport.set_scale(0.75, true);
        state.prepare(
            View {
                viewport,
                camera: Camera::look_at(Vec3::new(0., 2., 0.), Vec3::new(0., 2., -1.), 1.),
                subject: Mat4::from_translation(position),
                time,
                grade: None,
                detail_layers: 0,
            },
            Lighting {
                sun: &Daylight::default(),
                sky,
                ocean: &Sea::new(0., Vec2::ZERO),
                velocity: Vec3::ZERO,
                wind: Vec2::ZERO,
                region: Vec2::ZERO,
                cut: false,
            },
        )
    }

    #[test]
    fn reflection_crop_clips_against_the_camera_and_keeps_all_mip_levels_aligned() {
        let mut state = ViewState::default();
        let mut sky = Storm::new(Vec2::ZERO);
        let mut close = make_plan(&mut state, &mut sky, 1., Vec3::new(0., 0., -1.));
        close.set_ray_tracing(true);
        close.trace_plane(0., Vec3::splat(3.));
        let (w, h) = close.trace_size();
        assert!(w > 0 && h > 0 && w <= TRACE_LIMIT.0 && h <= TRACE_LIMIT.1);
        assert_eq!((w % 32, h % 32), (0, 0));
        assert!(close.globals.trace_region[2] >= 2.);
        let mirror = close.mirror_globals();
        assert_eq!(mirror.eye[1], -2.);
        assert_eq!(mirror.trace_target, [0.; 4]);
        assert_eq!(mirror.trace, 0.);
        close.set_ray_tracing(false);
        assert_eq!(close.trace_size(), (0, 0));
        for pos in [Vec3::Z * 18., Vec3::new(130., 0., -12.)] {
            let mut plan = make_plan(&mut state, &mut sky, 2., pos);
            plan.set_ray_tracing(true);
            plan.trace_plane(0., Vec3::ONE);
            assert_eq!(plan.trace_size(), (0, 0));
        }
    }

    #[test]
    fn render_plan_respects_timing_cuts_and_stationary_views() {
        let mut state = ViewState::default();
        let mut sky = Storm::new(Vec2::ZERO);
        let pos = Vec3::new(0., 2., -16.);
        let mut first = make_plan(&mut state, &mut sky, 0., pos);
        state.update_probe(&mut first);
        assert!(first.redraw_mirror && first.update_waves);
        assert_eq!(first.rendered, (1440, 810));
        assert_eq!(first.probe_stride, 1);
        assert_eq!(first.globals.history[32], 0.);
        let mut second = make_plan(&mut state, &mut sky, 1. / 144., pos);
        state.update_probe(&mut second);
        assert!(!second.redraw_mirror);
        assert_eq!(second.globals.history[32], 1.);
        assert_ne!(first.volume, second.volume);
        assert_eq!(second.probe_stride, 7);
        let mut paused = make_plan(&mut state, &mut sky, 1. / 144., pos);
        state.update_probe(&mut paused);
        assert!(!paused.update_waves);
        assert_eq!(paused.probe_stride, 0);
        state.invalidate();
        let mut cut = make_plan(&mut state, &mut sky, 1. / 144., pos);
        state.update_probe(&mut cut);
        assert_eq!(cut.globals.history[32], 0.);
        assert_eq!(cut.probe_stride, 1);
        assert!(cut.redraw_mirror && cut.update_waves);
    }

    #[test]
    fn vertical_cameras_and_degenerate_viewports_stay_finite() {
        let mut view = Viewport::new(0, 10000, false);
        assert_eq!(view.rendered, (1, 8192));
        view.set_scale(f32::NAN, false);
        assert_eq!(view.rendered, (1, 8192));
        for target in [Vec3::Y, Vec3::NEG_Y, Vec3::ZERO] {
            let camera = Camera::look_at(Vec3::ZERO, target, 0.);
            assert!(camera.right.is_normalized() && camera.up.is_normalized());
            assert_eq!(camera.forward.dot(camera.up), 0.);
            assert!(camera.tan_half_fov > 0.);
        }
    }
}
