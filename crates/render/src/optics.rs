use crate::{
    SAMPLES,
    flare::{self, Instance as Reflection},
    scene::{LensLayer, MAX_MARKS, Mark},
    timing::Timer,
};
use wgpu::{util::DeviceExt, *};

pub const HDR: TextureFormat = TextureFormat::Rgba16Float;

fn developed_format(config: &SurfaceConfiguration) -> TextureFormat {
    if config.format == HDR {
        HDR
    } else {
        TextureFormat::Rgba8Unorm
    }
}

pub struct Optics {
    passes: [RenderPipeline; 7],
    meter: ComputePipeline,
    metering: BindGroup,
    pub scene: TextureView,
    pub motion: TextureView,
    bloom: Vec<(TextureView, BindGroup)>,
    develop: BindGroup,
    developed: TextureView,
    temporal: [BindGroup; 2],
    history: [TextureView; 2],
    flare: BindGroup,
    reflections: Buffer,
    reflection_count: u32,
    glass: BindGroup,
    rain: BindGroup,
    /// Raindrops to draw in the next frame.
    pub raindrops: u32,
    marks: Buffer,
    current: usize,
}

impl Optics {
    pub fn new(
        device: &Device,
        config: &SurfaceConfiguration,
        module: &ShaderModule,
        uniform: &Buffer,
        sunlight: &TextureView,
    ) -> Self {
        let reflections = [VertexBufferLayout {
            array_stride: size_of::<Reflection>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4,3=>Float32x4],
        }];
        let marks = [VertexBufferLayout {
            array_stride: size_of::<Mark>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0=>Float32x4,1=>Float32x4],
        }];
        let passes = [
            ("screen", "highlights", HDR),
            ("screen", "diffusion", HDR),
            ("screen", "develop", developed_format(config)),
            ("screen", "temporal", config.format),
            ("flare_bounds", "flare", HDR),
            ("mark_bounds", "glass", config.format),
            ("rain_bounds", "rain", config.format),
        ]
        .map(|(vertex, name, format)| {
            let mut color = ColorTargetState::from(format);
            let mut history = ColorTargetState::from(HDR);
            if matches!(name, "glass" | "flare" | "rain") {
                color.blend = Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING);
                history.write_mask = ColorWrites::empty();
            }
            let targets = [Some(color), Some(history)];
            let display = matches!(name, "temporal" | "glass" | "rain");
            let mut options = PipelineCompilationOptions::default();
            let constants;
            if config.format == HDR && matches!(name, "develop" | "temporal") {
                constants = [("extended_range".to_owned(), 1.)].into();
                options.constants = &constants;
            }
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(name),
                layout: None,
                vertex: VertexState {
                    module,
                    entry_point: Some(vertex),
                    buffers: match name {
                        "glass" => &marks,
                        "flare" => &reflections,
                        _ => &[],
                    },
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module,
                    entry_point: Some(name),
                    targets: &targets[..if display { 2 } else { 1 }],
                    compilation_options: options,
                }),
                primitive: Default::default(),
                multisample: Default::default(),
                multiview: None,
                cache: None,
                depth_stencil: None,
            })
        });
        let meter = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Camera meter"),
            layout: None,
            module,
            entry_point: Some("meter"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self::targets(device, config, uniform, sunlight, passes, meter)
    }

    pub fn resize(
        &mut self,
        device: &Device,
        config: &SurfaceConfiguration,
        uniform: &Buffer,
        sunlight: &TextureView,
    ) {
        *self = Self::targets(
            device,
            config,
            uniform,
            sunlight,
            self.passes.clone(),
            self.meter.clone(),
        );
    }

    fn targets(
        device: &Device,
        config: &SurfaceConfiguration,
        uniform: &Buffer,
        sunlight: &TextureView,
        passes: [RenderPipeline; 7],
        meter: ComputePipeline,
    ) -> Self {
        let size = |divisor| Extent3d {
            width: config.width.div_ceil(divisor),
            height: config.height.div_ceil(divisor),
            depth_or_array_layers: 1,
        };
        let texture = |label, size, format, sample_count, mip_level_count| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count,
                sample_count,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let full = |label, format, samples| {
            texture(label, size(1), format, samples, 1).create_view(&Default::default())
        };
        let scene = full("Linear radiance and heat", HDR, 1);
        let developed = full("Display referred color", developed_format(config), 1);
        let motion = full("Signed view depth", TextureFormat::R16Float, SAMPLES);
        let exposure = device.create_buffer(&BufferDescriptor {
            label: Some("Camera exposure"),
            size: 16,
            usage: BufferUsages::STORAGE | BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let metering = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Meter radiance and depth"),
            layout: &meter.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 15,
                    resource: BindingResource::TextureView(&scene),
                },
                BindGroupEntry {
                    binding: 17,
                    resource: BindingResource::TextureView(&motion),
                },
                BindGroupEntry {
                    binding: 45,
                    resource: exposure.as_entire_binding(),
                },
            ],
        });
        let history = std::array::from_fn(|_| full("Temporal color and depth", HDR, 1));
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let bind =
            |pipeline: &RenderPipeline, input: &TextureView, extra: &[(u32, BindingResource)]| {
                let mut entries = vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(&sampler),
                    },
                    BindGroupEntry {
                        binding: 15,
                        resource: BindingResource::TextureView(input),
                    },
                ];
                entries.extend(extra.iter().map(|(binding, resource)| BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                }));
                device.create_bind_group(&BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            };
        let [highlights, diffusion, develop, temporal, flare, glass, rain] = &passes;
        let levels = size(4).max_mips(TextureDimension::D2).min(5);
        let light = texture("Scattered light", size(4), HDR, 1, levels);
        let mut bloom = Vec::new();
        for base_mip_level in 0..levels {
            let view = light.create_view(&TextureViewDescriptor {
                base_mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let inputs = match bloom.last() {
                None => bind(highlights, &scene, &[]),
                Some((previous, _)) => bind(diffusion, previous, &[]),
            };
            bloom.push((view, inputs));
        }
        let develop = bind(
            develop,
            &scene,
            &[
                (
                    16,
                    BindingResource::TextureView(&light.create_view(&Default::default())),
                ),
                (17, BindingResource::TextureView(&motion)),
                (46, exposure.as_entire_binding()),
            ],
        );
        let temporal = std::array::from_fn(|i| {
            bind(
                temporal,
                &developed,
                &[
                    (17, BindingResource::TextureView(&motion)),
                    (18, BindingResource::TextureView(&history[1 - i])),
                ],
            )
        });
        let flare = bind(
            flare,
            &scene,
            &[
                (10, BindingResource::TextureView(sunlight)),
                (17, BindingResource::TextureView(&motion)),
            ],
        );
        let images = flare::instances();
        let reflections = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Solar reflection paths"),
            contents: bytemuck::cast_slice(&images),
            usage: BufferUsages::VERTEX,
        });
        let glass = bind(glass, &developed, &[]);
        let rain = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Rain"),
            layout: &rain.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 17,
                    resource: BindingResource::TextureView(&motion),
                },
            ],
        });
        let marks = device.create_buffer(&BufferDescriptor {
            label: Some("Lens deposits"),
            size: (2 * MAX_MARKS * size_of::<Mark>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            passes,
            meter,
            metering,
            scene,
            motion,
            bloom,
            develop,
            developed,
            temporal,
            history,
            flare,
            reflections,
            reflection_count: images.len() as u32,
            glass,
            rain,
            raindrops: 0,
            marks,
            current: 0,
        }
    }

    pub fn draw(
        &mut self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        target: &TextureView,
        rendered: (u32, u32),
        lens: &dyn LensLayer,
        timer: Option<&Timer>,
    ) {
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Adapt camera exposure"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.meter);
            pass.set_bind_group(0, &self.metering, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let mut marks = [[0.; 8]; MAX_MARKS];
        // Draw tracks first, so each drop covers the end of its own.
        let tracks = lens.tracks(&mut marks);
        if tracks > 0 {
            queue.write_buffer(&self.marks, 0, bytemuck::cast_slice(&marks[..tracks]));
        }
        let beads = lens.instances(&mut marks);
        if beads > 0 {
            let start = (tracks * size_of::<Mark>()) as u64;
            queue.write_buffer(&self.marks, start, bytemuck::cast_slice(&marks[..beads]));
        }
        let count = tracks + beads;
        let [highlights, diffusion, develop, temporal, flare, glass, rain] = &self.passes;
        let attachment = |view| {
            Some(RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })
        };
        let mut draw =
            |pipeline: &RenderPipeline, inputs: &BindGroup, outputs: &[_], area, display| {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: outputs,
                    timestamp_writes: if display {
                        timer.and_then(Timer::end)
                    } else {
                        None
                    },
                    ..Default::default()
                });
                if let Some((width, height)) = area {
                    pass.set_viewport(0., 0., width as f32, height as f32, 0., 1.);
                }
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, inputs, &[]);
                if std::ptr::eq(pipeline, flare) {
                    pass.set_vertex_buffer(0, self.reflections.slice(..));
                    pass.draw(0..6, 0..self.reflection_count);
                } else {
                    pass.draw(0..3, 0..1);
                }
                if display && self.raindrops > 0 {
                    pass.set_pipeline(rain);
                    pass.set_bind_group(0, &self.rain, &[]);
                    pass.draw(0..6, 0..self.raindrops);
                }
                if display && count > 0 {
                    pass.set_pipeline(glass);
                    pass.set_bind_group(0, &self.glass, &[]);
                    pass.set_vertex_buffer(0, self.marks.slice(..));
                    pass.draw(0..6, 0..count as u32);
                }
            };
        for (level, (view, inputs)) in self.bloom.iter().enumerate() {
            let filter = if level == 0 { highlights } else { diffusion };
            draw(filter, inputs, &[attachment(view)], None, false);
        }
        draw(
            flare,
            &self.flare,
            &[attachment(&self.bloom[0].0)],
            None,
            false,
        );
        draw(
            develop,
            &self.develop,
            &[attachment(&self.developed)],
            Some(rendered),
            false,
        );
        draw(
            temporal,
            &self.temporal[self.current],
            &[attachment(target), attachment(&self.history[self.current])],
            None,
            true,
        );
        self.current ^= 1;
    }
}
