use crate::{
    SAMPLES, Viewport,
    assets::{Geometry, Vertex},
    optics::{HDR, Optics},
    reflections::Reflections,
    scene::{Billboard, Blend, DrawList, Frame, Renderer, Scatter, Scene, Stone, TextureData},
    timing::Timer,
    water::Water,
    weather::Weather,
};
use strata_core::{
    math::{Vec2, Vec3Swizzles},
    visibility::{self, MIRROR_SIZE},
};
use strata_world::{canopy, storm, terrain::SIZE};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsValue;
#[cfg(target_arch = "wasm32")]
use web_sys::js_sys;
use wgpu::{
    util::{DeviceExt, TextureDataOrder},
    *,
};

mod display;
mod draw;
mod geometry;
pub(crate) mod program;
mod scenery;
use program::{FrameSet, Program};
mod setup;
pub use display::Display;
use display::attachment;
use geometry::Mesh;
use scenery::{Outlines, Scenery, Shoreline};

struct Overlay {
    main: Program,
    mirror: Option<Program>,
    billboards: bool,
}

#[derive(Default, Clone, Copy)]
pub struct FrameCounts {
    pub submitted: u32,
    pub tracing_enabled: u32,
    pub traced_planes: u32,
}

pub struct GpuRenderer {
    counts: FrameCounts,
    display: Display,
    module: ShaderModule,
    color: TextureView,
    depth: TextureView,
    optics: Optics,
    timer: Option<Timer>,
    waves: (ComputePipeline, BindGroup),
    ripples: Water,
    water_grid: Program,
    weather: Weather,
    sky: Program,
    mountains: Program,
    mountain_grid: Buffer,
    mountain_patches: Vec<visibility::GridPatch>,
    solid: Program,
    land: Program,
    reflected_land: Program,
    reflection: Program,
    mirror_sky: Program,
    reflections: Reflections,
    shadow: Program,
    occlusion: TextureView,
    overlays: Vec<Overlay>,
    detail: Option<Texture>,
    detail_layers: u32,
    scenery: [Option<Scenery>; 2],
    shore: Shoreline,
    grass: Program,
    outlines: Outlines,
    mirror_depth: TextureView,
    reflected: Buffer,
    uniform: Buffer,
    mesh: Mesh,
    water_tracks: Buffer,
    relief: Texture,
    static_shadow: Option<Program>,
    static_depth: TextureView,
    instances: Buffer,
}
impl GpuRenderer {
    pub fn frame_counts(&self) -> FrameCounts {
        self.counts
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_rgba(&self) -> Result<Vec<u8>, String> {
        self.display.readback()
    }

    pub fn supports_detail(&self) -> bool {
        self.detail.is_some()
    }

    pub fn upload_detail(
        &self,
        layer: u32,
        mip: u32,
        row: u32,
        bytes: &[u8],
    ) -> Result<(), String> {
        let texture = self.detail.as_ref().ok_or("BC7 unavailable")?;
        if layer >= texture.depth_or_array_layers() || mip >= texture.mip_level_count() {
            return Err("Invalid detail layer".into());
        }
        let width = texture.width() >> mip;
        let height = bytes.len() as u32 / width;
        if !row.is_multiple_of(4)
            || !height.is_multiple_of(4)
            || height == 0
            || row > width
            || height > width - row
            || bytes.len() != (width * height) as usize
        {
            return Err("Invalid detail block".into());
        }
        self.display.queue.write_texture(
            TexelCopyTextureInfo {
                texture,
                mip_level: mip,
                origin: Origin3d {
                    x: 0,
                    y: row,
                    z: layer,
                },
                aspect: TextureAspect::All,
            },
            bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: None,
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    pub fn activate_detail(&mut self, layers: u32) {
        if self
            .detail
            .as_ref()
            .is_some_and(|t| layers <= t.depth_or_array_layers())
        {
            self.detail_layers = layers;
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn first_frame_ready(&self) -> js_sys::Promise {
        let fence = self.display.device.create_buffer(&BufferDescriptor {
            label: Some("First frame"),
            size: 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .display
            .device
            .create_command_encoder(&Default::default());
        encoder.clear_buffer(&fence, 0, None);
        self.display.queue.submit([encoder.finish()]);
        js_sys::Promise::new(&mut |resolve, reject| {
            let buffer = fence.clone();
            fence.slice(..).map_async(MapMode::Read, move |result| {
                if result.is_ok() {
                    buffer.unmap();
                    let _ = resolve.call0(&JsValue::UNDEFINED);
                } else {
                    let _ = reject.call1(&JsValue::UNDEFINED, &"First frame failed".into());
                }
            });
        })
    }

    pub fn gpu_busy(&self) -> bool {
        self.timer.as_ref().is_some_and(Timer::full)
    }

    /// GPU milliseconds for a recent frame, or zero without a new measurement.
    pub fn gpu_time(&self) -> f32 {
        self.timer.as_ref().map_or(0., Timer::take)
    }

    fn reconfigure(&mut self, width: u32, height: u32, hdr: bool) {
        let previous = self.display.config.format;
        self.display.configure(width, height, hdr);
        self.depth = attachment(
            &self.display.device,
            &self.display.config,
            TextureFormat::Depth24Plus,
            SAMPLES,
        );
        self.color = attachment(&self.display.device, &self.display.config, HDR, SAMPLES);
        if previous == self.display.config.format {
            self.optics.resize(
                &self.display.device,
                &self.display.config,
                &self.uniform,
                &self.weather.sunlight,
            );
        } else {
            self.optics = Optics::new(
                &self.display.device,
                &self.display.config,
                &self.module,
                &self.uniform,
                &self.weather.sunlight,
            );
        }
    }
}
