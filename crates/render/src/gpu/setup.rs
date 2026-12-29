use super::*;

fn map_texture(
    device: &Device,
    queue: &Queue,
    bytes: &[u8],
    (width, height): (u32, u32),
    layers: u32,
    levels: u32,
    format: TextureFormat,
) -> TextureView {
    device
        .create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: None,
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            bytes,
        )
        .create_view(&Default::default())
}

impl GpuRenderer {
    pub fn new(display: Display, scene: Scene<'_>) -> Result<Self, String> {
        let device = &display.device;
        let queue = &display.queue;
        let config = &display.config;
        let Scene {
            materials,
            geometry,
            shader,
            trees,
            rocks,
            ..
        } = scene;

        use program::{Programs, Resources, buffer, texture};
        if scene.material_floats != shader.material_floats {
            return Err(format!(
                "Expected {} material floats, got {}",
                shader.material_floats, scene.material_floats
            ));
        }
        if materials.extra.iter().enumerate().any(|(i, (slot, _))| {
            !matches!(slot, 34..=36 | 42 | 53..=63)
                || materials.extra[..i].iter().any(|(other, _)| slot == other)
        }) {
            return Err("Invalid or duplicate scene texture binding".into());
        }
        let upload = |map: &TextureData| {
            if !map.valid() {
                return Err(format!(
                    "Invalid texture chain: {:?} x {}, {} bytes",
                    map.size,
                    map.layers,
                    map.bytes.len()
                ));
            }
            let format = if map.srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba8Unorm
            };
            Ok(map_texture(
                device,
                queue,
                map.bytes,
                map.size,
                map.layers,
                map.levels(),
                format,
            ))
        };
        let maps = upload(&materials.terrain)?;
        let skin = upload(&materials.model)?;
        let extra = materials
            .extra
            .iter()
            .map(|(slot, map)| upload(map).map(|view| (*slot, view)))
            .collect::<Result<Vec<_>, _>>()?;
        let mesh = Mesh::upload(device, geometry);
        let storage = |label, bytes: &[u8]| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some(label),
                contents: if bytes.is_empty() { &[0; 64] } else { bytes },
                usage: BufferUsages::STORAGE,
            })
        };
        let nodes = storage("Ray hierarchy", scene.acceleration.node_bytes());
        let triangles = storage("Ray primitives", scene.acceleration.triangle_bytes());
        drop(scene.acceleration);
        let relief_map = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("Coast and hill shadows"),
                size: Extent3d {
                    width: SIZE as u32,
                    height: SIZE as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(scene.relief),
        );
        let relief = relief_map.create_view(&Default::default());
        let habitat = map_texture(
            device,
            queue,
            bytemuck::cast_slice(&scene.habitat),
            (SIZE as u32, SIZE as u32),
            1,
            1,
            TextureFormat::Rgba8Unorm,
        );
        let mut offscreen = (*config).clone();
        (offscreen.width, offscreen.height) = MIRROR_SIZE;
        let mirror_depth = attachment(device, &offscreen, TextureFormat::Depth24Plus, 1);
        (offscreen.width, offscreen.height) = (1024, 1024);
        let occlusion = attachment(device, &offscreen, TextureFormat::Depth24Plus, 1);
        (offscreen.width, offscreen.height) = if shader.has("cast_static") {
            (2048, 1024)
        } else {
            (1, 1)
        };
        let static_depth = attachment(device, &offscreen, TextureFormat::Depth24Plus, 1);
        let compare = device.create_sampler(&SamplerDescriptor {
            compare: Some(CompareFunction::LessEqual),
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            ..Default::default()
        });
        let depth = attachment(device, config, TextureFormat::Depth24Plus, SAMPLES);
        let color = attachment(device, config, HDR, SAMPLES);
        let make_uniform = || {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: (crate::view::GLOBAL_BYTES + scene.material_floats * size_of::<f32>()) as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform = make_uniform();
        let reflected = make_uniform();
        let repeat = |anisotropy_clamp| {
            device.create_sampler(&SamplerDescriptor {
                address_mode_u: AddressMode::Repeat,
                address_mode_v: AddressMode::Repeat,
                address_mode_w: AddressMode::Repeat,
                mipmap_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                anisotropy_clamp,
                ..Default::default()
            })
        };

        let sampler = repeat(1);
        let surface_filter = repeat(8);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Outdoor scene"),
            source: ShaderSource::Wgsl(shader.source.into()),
        });
        let coverage = map_texture(
            device,
            queue,
            scene.coverage,
            (storm::SIZE as u32, storm::SIZE as u32),
            1,
            1,
            TextureFormat::Rg8Unorm,
        );
        let elevation = map_texture(
            device,
            queue,
            bytemuck::cast_slice(&scene.elevation),
            (SIZE as u32, SIZE as u32),
            1,
            1,
            TextureFormat::Rgba8Unorm,
        );
        let water_tracks = device.create_buffer(&BufferDescriptor {
            label: Some("Surface tracks"),
            size: scene.surface_bytes.max(16) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sites = (!scene.anchors.is_empty()).then(|| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Scene anchors"),
                contents: bytemuck::cast_slice(&scene.anchors),
                usage: BufferUsages::UNIFORM,
            })
        });
        let canopy = map_texture(
            device,
            queue,
            &scene.canopy,
            (scene.canopy_size, scene.canopy_size),
            1,
            scene.canopy_size.ilog2() + 1,
            TextureFormat::R8Unorm,
        );
        let crowns = (!trees.roots.is_empty()).then(|| {
            map_texture(
                device,
                queue,
                &canopy::atlas(),
                (canopy::SIZE, canopy::SIZE),
                canopy::VARIANTS,
                canopy::SIZE.ilog2() + 1,
                TextureFormat::Rgba8Unorm,
            )
        });
        let detail = (materials.detail_layers > 0
            && device.features().contains(Features::TEXTURE_COMPRESSION_BC))
        .then(|| {
            device.create_texture(&TextureDescriptor {
                label: Some("Compressed detail maps"),
                size: Extent3d {
                    width: 8192,
                    height: 8192,
                    depth_or_array_layers: materials.detail_layers,
                },
                mip_level_count: 12,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Bc7RgbaUnorm,
                usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });

        let detail_view = detail.as_ref().map(|t| t.create_view(&Default::default()));
        let mut resources = Resources {
            device,
            module: &module,
            shader,
            entries: vec![
                buffer(0, &uniform),
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(&sampler),
                },
                texture(5, &maps),
                texture(6, &relief),
                texture(13, &occlusion),
                BindGroupEntry {
                    binding: 14,
                    resource: BindingResource::Sampler(&compare),
                },
                texture(20, &elevation),
                texture(24, &skin),
                texture(33, &static_depth),
                texture(37, &habitat),
                texture(40, &coverage),
                buffer(41, &water_tracks),
                texture(43, &canopy),
                buffer(48, &nodes),
                buffer(49, &triangles),
                BindGroupEntry {
                    binding: 50,
                    resource: BindingResource::Sampler(&surface_filter),
                },
            ],
        };
        if let Some(anchors) = &sites {
            resources.entries.push(buffer(32, anchors));
        }
        if let Some(atlas) = &crowns {
            resources.entries.push(texture(38, atlas));
        }
        resources
            .entries
            .extend(extra.iter().map(|(slot, view)| texture(*slot, view)));
        let ripples = Water::new(&resources);
        let weather = Weather::new(&resources, queue);
        resources.entries.extend([
            texture(8, &weather.field),
            texture(10, &weather.sunlight),
            texture(47, &weather.detail),
        ]);
        let reflections = Reflections::new(
            &resources,
            &reflected,
            &weather.scattering,
            detail_view.as_ref(),
        );
        resources.entries.extend([
            texture(1, &reflections.slopes.base),
            texture(2, &reflections.slopes.filtered),
            texture(4, &reflections.mirror.filtered),
            texture(21, &reflections.probe.filtered),
            texture(26, &reflections.clouds),
            texture(52, &reflections.traced.filtered),
        ]);
        let waves = resources.compute("waves", &[]);
        let programs = Programs {
            resources: &resources,
            reflected: &reflected,
            scattering: &weather.scattering,
            water: &ripples.state,
            detail: detail_view.as_ref(),
        };
        let optics = Optics::new(device, config, &module, &uniform, &weather.sunlight);
        let layout = VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Unorm8x4,3=>Unorm16x2,4=>Snorm8x4,5=>Uint8x4],
        };
        let sky = programs.create("screen", Some("atmosphere"), &[], false, false, None);
        let mountains = programs.create(
            "mountain_grid",
            Some("mountain_surface"),
            &[],
            true,
            false,
            None,
        );
        let mut mountain_indices = visibility::mountain_mesh();
        let mountain_patches = visibility::grid_patches(
            &mut mountain_indices,
            497,
            |cell| (cell - 248.) * 128.,
            (-640., 4096.),
        );
        let mountain_grid = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Distant terrain"),
            contents: bytemuck::cast_slice(&mountain_indices),
            usage: BufferUsages::INDEX,
        });
        let water_grid =
            programs.create("water_grid", Some("water_fragment"), &[], true, false, None);
        let geometry = [layout];
        let land = programs.create(
            "ground_grid",
            Some("ground_surface"),
            &geometry,
            true,
            false,
            None,
        );
        let reflected_land = programs.create(
            "ground_grid",
            Some("ground_mirror"),
            &geometry,
            true,
            true,
            None,
        );
        let solid = programs.create("geometry", Some("surface"), &geometry, true, false, None);
        let reflection =
            programs.create("geometry", Some("reflection"), &geometry, true, true, None);
        let mirror_sky = programs.create("screen", Some("reflection_sky"), &[], false, true, None);
        let shadow = programs.create("cast_shadow", None, &geometry, true, false, None);
        let static_shadow = shader
            .has("cast_static")
            .then(|| programs.create("cast_static", None, &geometry, true, false, None));
        let add = BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        };
        let preserve = BlendComponent {
            src_factor: BlendFactor::Zero,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        };
        let instances = device.create_buffer(&BufferDescriptor {
            label: Some("Particles"),
            size: (scene.particle_capacity.max(1) * size_of::<Billboard>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let billboards = [VertexBufferLayout {
            array_stride: size_of::<Billboard>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4],
        }];
        let alpha_blend = Some(BlendState {
            color: BlendState::ALPHA_BLENDING.color,
            alpha: preserve,
        });

        let overlays = scene
            .layers
            .iter()
            .map(|layer| {
                let create = |mirror: bool| {
                    let blend = match layer.blend {
                        Blend::Alpha => alpha_blend,
                        Blend::Additive => Some(BlendState {
                            color: add,
                            alpha: if mirror { preserve } else { add },
                        }),
                    };
                    programs.create(
                        layer.vertex,
                        Some(layer.fragment),
                        if layer.billboards { &billboards } else { &[] },
                        false,
                        mirror,
                        blend,
                    )
                };
                Overlay {
                    main: create(false),
                    mirror: layer.reflected.then(|| create(true)),
                    billboards: layer.billboards,
                }
            })
            .collect();
        let stand = [VertexBufferLayout {
            array_stride: size_of::<[f32; 4]>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0=>Float32x4],
        }];

        let make_scenery = |vs: &str,
                            fs: &str,
                            Scatter {
                                roots,
                                patches,
                                density,
                            }: Scatter| {
            if roots.is_empty() {
                return None;
            }
            let pipeline = programs.create(vs, Some(fs), &stand, true, false, None);
            let instances = device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some(vs),
                contents: bytemuck::cast_slice(&roots),
                usage: BufferUsages::VERTEX,
            });
            Some(Scenery {
                pipeline,
                instances,
                patches,
                density,
            })
        };
        let grass = programs.create("grass", Some("blades"), &[], true, false, None);
        let stone_layout = [VertexBufferLayout {
            array_stride: size_of::<Stone>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0=>Float32x4, 1=>Float32x2],
        }];
        let shore_pipeline = programs.create(
            "shore_rock",
            Some("rocks"),
            &stone_layout,
            true,
            false,
            None,
        );

        let contact = programs.create(
            "stone_footprint",
            Some("stone_contact"),
            &stone_layout,
            false,
            false,
            alpha_blend,
        );
        let shore = Shoreline {
            pipeline: shore_pipeline,
            contact,
            instances: device.create_buffer(&BufferDescriptor {
                label: Some("Shoreline stones"),
                size: 65536,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let scenery = [
            make_scenery("tree", "foliage", trees),
            make_scenery("rock", "rocks", rocks),
        ];
        let outlines = Outlines::new(device);

        Ok(Self {
            counts: FrameCounts::default(),
            relief: relief_map,
            static_shadow,
            static_depth,
            timer: Timer::new(device, queue.get_timestamp_period()),
            scenery,
            shore,
            grass,
            outlines,
            display,
            module,
            color,
            depth,
            optics,
            waves,
            ripples,
            water_grid,
            weather,
            sky,
            mountains,
            mountain_grid,
            mountain_patches,
            solid,
            land,
            reflected_land,
            reflection,
            reflections,
            mirror_sky,
            shadow,
            occlusion,
            detail,
            detail_layers: 0,
            mirror_depth,
            reflected,
            uniform,
            mesh,
            water_tracks,
            instances,
            overlays,
        })
    }
}
