use strata_world::storm::{BLEND, ROWS};
use wgpu::{util::DeviceExt, *};

const NOISE: u32 = 128;
const DETAIL_LEVELS: u32 = 6;
const LIGHT: u32 = ROWS * 8;
const LAYERS: u32 = 48;
use crate::view::CLOUD_LIMIT as VIEW;

pub struct Weather {
    snapshot: (ComputePipeline, BindGroup),
    bake: (ComputePipeline, BindGroup),
    blend: (ComputePipeline, BindGroup),
    march: ComputePipeline,
    reproject: ComputePipeline,
    inputs: [[BindGroup; 2]; 2],
    pub sunlight: TextureView,
    pub scattering: [TextureView; 2],
    pub field: TextureView,
    pub detail: TextureView,
}

impl Weather {
    pub fn new(resources: &crate::gpu::program::Resources, queue: &Queue) -> Self {
        use crate::gpu::program::{buffer, texture};
        let device = resources.device;
        let volume = |label, width, height, depth_or_array_layers, format, mip_level_count| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers,
                },
                mip_level_count,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
        };
        let field = volume(
            "Cloud noise",
            NOISE,
            NOISE,
            NOISE,
            TextureFormat::Rgba8Unorm,
            1,
        )
        .create_view(&Default::default());
        let detail_map = volume(
            "Cloud billows and fibres",
            NOISE,
            NOISE,
            NOISE,
            TextureFormat::Rgba8Unorm,
            DETAIL_LEVELS,
        );
        let detail = detail_map.create_view(&Default::default());
        let sunlight = volume(
            "Sun transmittance",
            LIGHT,
            LIGHT,
            LAYERS,
            TextureFormat::Rgba8Unorm,
            1,
        )
        .create_view(&Default::default());
        let scattering = [0, 1].map(|_| {
            volume(
                "View scattering",
                VIEW.0,
                VIEW.1,
                16,
                TextureFormat::Rgba16Float,
                1,
            )
            .create_view(&Default::default())
        });
        let (noise, output) = resources.compute("weather_noise", &[texture(7, &field)]);
        let level = |base_mip_level| {
            detail_map.create_view(&TextureViewDescriptor {
                base_mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let (billows, first) = resources.compute("cloud_noise", &[texture(7, &level(0))]);
        let filter = resources.kernel("filter_noise");
        let strips = device.create_buffer(&BufferDescriptor {
            label: Some("Cloud strip transitions"),
            size: u64::from(LIGHT * 8 * BLEND * LAYERS * 8),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let snapshot = resources.compute(
            "snapshot_clouds",
            &[texture(10, &sunlight), buffer(44, &strips)],
        );
        let bake = resources.compute(
            "sunlight_volume",
            &[
                texture(8, &field),
                texture(9, &sunlight),
                buffer(44, &strips),
            ],
        );
        let blend = resources.compute(
            "blend_clouds",
            &[texture(9, &sunlight), buffer(44, &strips)],
        );
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&noise);
            pass.set_bind_group(0, &output, &[]);
            pass.dispatch_workgroups(NOISE / 4, NOISE / 4, NOISE / 4);
            pass.set_pipeline(&billows);
            pass.set_bind_group(0, &first, &[]);
            pass.dispatch_workgroups(NOISE / 4, NOISE / 4, NOISE / 4);
            pass.set_pipeline(&filter);
            for i in 1..DETAIL_LEVELS {
                let group = resources.inputs(
                    "filter_noise",
                    &filter,
                    &[texture(8, &level(i - 1)), texture(7, &level(i))],
                );
                let n = (NOISE >> i).div_ceil(4);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(n, n, n);
            }
        }
        queue.submit([encoder.finish()]);
        let rainbow = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Raindrop scattering phase"),
            contents: bytemuck::cast_slice(&crate::rainbow::phase_table()),
            usage: BufferUsages::STORAGE,
        });

        let march = resources.kernel("integrate_sky");
        let reproject = resources.kernel("reproject_sky");
        let inputs = [0, 1].map(|i| {
            let entries = [
                texture(8, &field),
                texture(10, &sunlight),
                texture(11, &scattering[i]),
                texture(27, &scattering[1 - i]),
                buffer(39, &rainbow),
                texture(47, &detail),
            ];
            [
                resources.inputs("integrate_sky", &march, &entries),
                resources.inputs("reproject_sky", &reproject, &entries),
            ]
        });
        Self {
            snapshot,
            bake,
            blend,
            march,
            reproject,
            inputs,
            sunlight,
            scattering,
            field,
            detail,
        }
    }

    /// Rebuild rows of the sunlight volume for the current cloud cover, from
    /// the row in the uniforms.
    pub fn rebuild(&self, pass: &mut ComputePass<'_>, rows: u32, blending: u32) {
        let mut dispatch = |(pipeline, group): &(ComputePipeline, BindGroup), count, layers| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(LIGHT / 8, count, layers);
        };
        if rows == 1 {
            dispatch(&self.snapshot, 1, LAYERS);
        }
        if rows > 0 {
            dispatch(&self.bake, rows, 1);
        }
        if blending != 0 {
            dispatch(&self.blend, BLEND, LAYERS);
        }
    }

    pub fn integrate(
        &self,
        pass: &mut ComputePass<'_>,
        (width, height): (u32, u32),
        target: usize,
        stride: u32,
    ) {
        let [march, reproject] = &self.inputs[target];
        pass.set_pipeline(&self.march);
        pass.set_bind_group(0, march, &[]);
        pass.dispatch_workgroups(width.div_ceil(8 * stride), height.div_ceil(16), 1);
        pass.set_pipeline(&self.reproject);
        pass.set_bind_group(0, reproject, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
}
