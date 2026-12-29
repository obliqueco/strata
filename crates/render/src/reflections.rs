use crate::{optics::HDR, view::TRACE_LIMIT};
use strata_core::visibility::MIRROR_SIZE;
use wgpu::*;

const SKY_SIZE: (u32, u32) = (MIRROR_SIZE.0 / 4, MIRROR_SIZE.1 / 4);
const PROBE_SIZE: (u32, u32) = (384, 192);
const SLOPE_SIZE: (u32, u32) = (256, 256);
const LEVELS: u32 = 6;

pub struct Radiance {
    pub base: TextureView,
    pub filtered: TextureView,
    reductions: Vec<BindGroup>,
}

impl Radiance {
    fn new(
        device: &Device,
        filter: &ComputePipeline,
        label: &str,
        (width, height): (u32, u32),
    ) -> Self {
        let map = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: LEVELS,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: HDR,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::STORAGE_BINDING
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let level = |base_mip_level| {
            map.create_view(&TextureViewDescriptor {
                base_mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let reductions = (1..LEVELS)
            .map(|i| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some(label),
                    layout: &filter.get_bind_group_layout(0),
                    entries: &[
                        BindGroupEntry {
                            binding: 22,
                            resource: BindingResource::TextureView(&level(i - 1)),
                        },
                        BindGroupEntry {
                            binding: 23,
                            resource: BindingResource::TextureView(&level(i)),
                        },
                    ],
                })
            })
            .collect();
        Self {
            base: level(0),
            filtered: map.create_view(&Default::default()),
            reductions,
        }
    }

    fn prefilter(
        &self,
        pass: &mut ComputePass<'_>,
        filter: &ComputePipeline,
        mut area: (u32, u32),
    ) {
        pass.set_pipeline(filter);
        for group in &self.reductions {
            area = (area.0 / 2, area.1 / 2);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(area.0.div_ceil(8), area.1.div_ceil(8), 1);
        }
    }
}

pub struct Reflections {
    pub slopes: Radiance,
    pub mirror: Radiance,
    pub probe: Radiance,
    pub traced: Radiance,
    pub clouds: TextureView,
    project: ComputePipeline,
    rays: [BindGroup; 2],
    sky: ComputePipeline,
    sky_inputs: [BindGroup; 2],
    capture: ComputePipeline,
    inputs: BindGroup,
    filter: ComputePipeline,
}

impl Reflections {
    pub fn new(
        resources: &crate::gpu::program::Resources,
        reflected: &Buffer,
        scattering: &[TextureView; 2],
        detail: Option<&TextureView>,
    ) -> Self {
        use crate::gpu::program::{buffer, texture};
        let device = resources.device;
        let filter = resources.kernel("prefilter");
        let clouds = device
            .create_texture(&TextureDescriptor {
                label: Some("Reflected clouds"),
                size: Extent3d {
                    width: SKY_SIZE.0,
                    height: SKY_SIZE.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: HDR,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mirror = Radiance::new(device, &filter, "Sea reflection", MIRROR_SIZE);
        let probe = Radiance::new(device, &filter, "Local radiance", PROBE_SIZE);
        let traced = Radiance::new(device, &filter, "Projected radiance", TRACE_LIMIT);
        let projection = [texture(51, &traced.base), texture(21, &probe.filtered)];
        let (project, base) = resources.compute("trace_plane", &projection);
        let full = match detail {
            Some(view) => resources.inputs(
                "trace_plane",
                &project,
                &[
                    texture(51, &traced.base),
                    texture(21, &probe.filtered),
                    texture(24, view),
                ],
            ),
            None => base.clone(),
        };

        let sky = resources.kernel("reflect_clouds");
        let sky_inputs = scattering.each_ref().map(|volume| {
            resources.inputs(
                "reflect_clouds",
                &sky,
                &[
                    buffer(0, reflected),
                    texture(12, volume),
                    texture(25, &clouds),
                ],
            )
        });
        let (capture, inputs) =
            resources.compute("capture_environment", &[texture(19, &probe.base)]);
        Self {
            slopes: Radiance::new(device, &filter, "Wave slopes", SLOPE_SIZE),
            mirror,
            probe,
            traced,
            project,
            rays: [base, full],
            clouds,
            sky,
            sky_inputs,
            capture,
            inputs,
            filter,
        }
    }

    pub fn filter_slopes(&self, pass: &mut ComputePass<'_>) {
        self.slopes.prefilter(pass, &self.filter, SLOPE_SIZE);
    }

    pub fn project(&self, pass: &mut ComputePass<'_>, area: (u32, u32), detail: bool) {
        pass.set_pipeline(&self.project);
        pass.set_bind_group(0, &self.rays[usize::from(detail)], &[]);
        pass.dispatch_workgroups(area.0 / 8, area.1 / 8, 1);
        self.traced.prefilter(pass, &self.filter, area);
    }

    pub fn reflect_clouds(&self, pass: &mut ComputePass<'_>, area: (u32, u32), volume: usize) {
        pass.set_pipeline(&self.sky);
        pass.set_bind_group(0, &self.sky_inputs[volume], &[]);
        pass.dispatch_workgroups(area.0 / 32, area.1 / 32, 1);
    }

    pub fn capture(&self, pass: &mut ComputePass<'_>, stride: u32) {
        pass.set_pipeline(&self.capture);
        pass.set_bind_group(0, &self.inputs, &[]);
        pass.dispatch_workgroups(PROBE_SIZE.0 / 8, PROBE_SIZE.1.div_ceil(stride * 8), 1);
        self.probe.prefilter(pass, &self.filter, PROBE_SIZE);
    }

    pub fn filter_mirror(&self, encoder: &mut CommandEncoder, area: (u32, u32)) {
        self.mirror.prefilter(
            &mut encoder.begin_compute_pass(&Default::default()),
            &self.filter,
            area,
        );
    }
}
