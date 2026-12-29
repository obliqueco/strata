use super::*;

impl Renderer for GpuRenderer {
    fn resize(&mut self, width: u32, height: u32, hdr: bool) {
        self.reconfigure(width, height, hdr);
    }
    fn detail_layers(&self) -> u32 {
        self.detail_layers
    }
    fn render(&mut self, scene: Frame<'_>) -> bool {
        let Ok((target, frame)) = self.display.acquire() else {
            let view = self.display.viewport();
            self.reconfigure(view.width, view.height, view.hdr);
            return false;
        };
        let plan = scene.plan;
        let eye = plan.eye;
        let main = &plan.frustum;
        let area = plan.mirror_size;
        let (width, height) = (plan.rendered.0 as f32, plan.rendered.1 as f32);
        let volume = plan.volume;
        let redraw_mirror = plan.redraw_mirror;
        let effects = scene.effects;
        debug_assert_eq!(effects.layers.len(), self.overlays.len());
        let lines = scene.changed_rows;
        let queue = &self.display.queue;
        if !effects.particles.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(effects.particles));
        }
        if !effects.tracks.is_empty() {
            queue.write_buffer(&self.water_tracks, 0, bytemuck::cast_slice(effects.tracks));
        }
        let upload = |buffer: &Buffer, globals: &crate::view::Globals| {
            let bytes = bytemuck::bytes_of(globals);
            queue.write_buffer(buffer, 0, bytes);
            queue.write_buffer(
                buffer,
                bytes.len() as u64,
                bytemuck::cast_slice(scene.materials),
            );
        };
        upload(&self.uniform, &plan.globals);
        if redraw_mirror {
            upload(&self.reflected, &plan.mirror_globals());
        }
        if !lines.is_empty() {
            let mut target = self.relief.as_image_copy();
            target.origin.y = lines.start as u32;
            self.display.queue.write_texture(
                target,
                bytemuck::cast_slice(&scene.relief[lines.start * SIZE..lines.end * SIZE]),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * SIZE as u32),
                    rows_per_image: None,
                },
                Extent3d {
                    width: SIZE as u32,
                    height: lines.len() as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        let mut encoder = self
            .display
            .device
            .create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Sea, sky and surroundings"),
                timestamp_writes: self.timer.as_mut().and_then(Timer::begin),
            });

            self.ripples
                .integrate(effects.water_steps, queue, &mut pass);
            self.weather
                .rebuild(&mut pass, plan.light_rows, plan.blending);
            if plan.update_waves {
                pass.set_pipeline(&self.waves.0);
                pass.set_bind_group(0, &self.waves.1, &[]);
                pass.dispatch_workgroups(16, 16, 1);
                self.reflections.filter_slopes(&mut pass);
            }
            self.weather
                .integrate(&mut pass, plan.cloud_size, volume, plan.stride);
            if redraw_mirror {
                self.reflections.reflect_clouds(&mut pass, area, volume);
            }
            if plan.probe_stride > 0 {
                self.reflections.capture(&mut pass, plan.probe_stride);
            }
            if plan.trace_size().0 > 0 {
                self.reflections
                    .project(&mut pass, plan.trace_size(), self.detail_layers > 0);
            }
        }

        let set = FrameSet::new(volume, self.ripples.index(), self.detail_layers > 0);
        if let Some(shadow) = &self.static_shadow
            && !scene.draws.static_shadow.batches.is_empty()
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.static_depth,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            shadow.bind(&mut pass, set);

            self.mesh.draw(&mut pass, &scene.draws.static_shadow);
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.occlusion,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.shadow.bind(&mut pass, set);

            self.mesh.draw(&mut pass, &scene.draws.shadow);
        }
        for (is_mirror, color, depth) in [
            (true, &self.reflections.mirror.base, &self.mirror_depth),
            (false, &self.color, &self.depth),
        ] {
            if is_mirror && !redraw_mirror {
                continue;
            }
            if !is_mirror && redraw_mirror {
                self.reflections.filter_mirror(&mut encoder, area);
            }
            let attachments = [
                Some(RenderPassColorAttachment {
                    view: color,
                    resolve_target: (!is_mirror).then_some(&self.optics.scene),
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: if is_mirror {
                            StoreOp::Store
                        } else {
                            StoreOp::Discard
                        },
                    },
                }),
                Some(RenderPassColorAttachment {
                    view: &self.optics.motion,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                }),
            ];
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &attachments[..if is_mirror { 1 } else { 2 }],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if is_mirror {
                pass.set_viewport(0., 0., area.0 as f32, area.1 as f32, 0., 1.);
                self.reflection.bind(&mut pass, set);

                self.mesh.draw(&mut pass, &scene.draws.reflected);
                self.reflected_land.bind(&mut pass, set);
                self.mesh.draw(&mut pass, &scene.draws.reflected_land);
            } else {
                pass.set_viewport(0., 0., width, height, 0., 1.);
                self.solid.bind(&mut pass, set);

                self.mesh.draw(&mut pass, &scene.draws.opaque);
                self.land.bind(&mut pass, set);
                self.mesh.draw(&mut pass, &scene.draws.land);
                pass.set_index_buffer(self.outlines.indices.slice(..), IndexFormat::Uint16);
                for (layer, levels) in self.scenery.iter().zip(&self.outlines.levels) {
                    let Some(layer) = layer else { continue };
                    layer.pipeline.bind(&mut pass, set);
                    pass.set_vertex_buffer(0, layer.instances.slice(..));
                    for patch in &layer.patches {
                        if let Some((distance, instances)) =
                            patch.visible(main, eye, plan.scenery_scale, layer.density)
                        {
                            let level = if distance < 240. {
                                0
                            } else if distance < 700. {
                                1
                            } else {
                                2
                            };
                            pass.draw_indexed(levels[level].clone(), 0, instances);
                        }
                    }
                }

                self.shore.draw(
                    &mut pass,
                    &self.display.device,
                    queue,
                    set,
                    &self.outlines,
                    scene.shore,
                );
                if scene.grass {
                    self.grass.bind(&mut pass, set);
                    pass.draw_indexed(0..6, 0, 0..2 * 192 * 192);
                }

                if scene.draw_water {
                    self.water_grid.bind(&mut pass, set);
                    self.ripples.draw(&mut pass, main, eye.xz());
                }

                if scene.mountains {
                    self.mountains.bind(&mut pass, set);
                    pass.set_index_buffer(self.mountain_grid.slice(..), IndexFormat::Uint32);
                    visibility::visible_ranges(
                        &self.mountain_patches,
                        main,
                        Vec2::new(
                            (eye.x / 256.).round_ties_even(),
                            (eye.z / 256.).round_ties_even(),
                        ) * 256.,
                        |range| pass.draw_indexed(range, 0, 0..1),
                    );
                }
                self.sky.bind(&mut pass, set);
                pass.draw(0..3, 0..1);
            }
            if is_mirror {
                self.mirror_sky.bind(&mut pass, set);
                pass.draw(0..3, 0..1);
            }
            for (program, ranges) in self.overlays.iter().zip(effects.layers) {
                let range = &ranges[usize::from(is_mirror)];
                if range.is_empty() {
                    continue;
                }
                let pipeline = if is_mirror {
                    let Some(mirror) = &program.mirror else {
                        continue;
                    };
                    mirror
                } else {
                    &program.main
                };
                pipeline.bind(&mut pass, set);
                if program.billboards {
                    pass.set_vertex_buffer(0, self.instances.slice(..));
                }
                pass.draw(0..6, range.clone());
            }
        }
        self.optics.raindrops = effects.raindrops;
        self.optics.draw(
            queue,
            &mut encoder,
            &target,
            plan.rendered,
            effects.lens,
            self.timer.as_ref(),
        );
        if let Some(timer) = &self.timer {
            timer.resolve(&mut encoder);
        }
        self.display.queue.submit([encoder.finish()]);
        self.counts.submitted = self.counts.submitted.wrapping_add(1);
        if plan.ray_tracing() {
            self.counts.tracing_enabled = self.counts.tracing_enabled.wrapping_add(1);
        }
        if plan.trace_size().0 > 0 {
            self.counts.traced_planes = self.counts.traced_planes.wrapping_add(1);
        }
        if let Some(timer) = &self.timer {
            timer.read();
        }
        if let Some(frame) = frame {
            frame.present();
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.display.device.poll(Maintain::Poll);
        true
    }
}
