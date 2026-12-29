use strata_core::{math::Vec2, visibility::Frustum};
use strata_world::water::{BATCH, SIZE, Step};
use wgpu::{util::DeviceExt, *};

const GRID: usize = SIZE + 64;

pub struct Water {
    pub state: [TextureView; 2],
    pipeline: ComputePipeline,
    input: Buffer,
    groups: [BindGroup; BATCH],
    slot: usize,
    indices: Buffer,
    patches: Vec<strata_core::visibility::GridPatch>,
}

impl Water {
    pub fn new(resources: &crate::gpu::program::Resources) -> Self {
        use crate::gpu::program::texture;
        let device = resources.device;
        let state = [0, 1].map(|_| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some("Water height and velocity"),
                    size: Extent3d {
                        width: SIZE as u32,
                        height: SIZE as u32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });

        let pipeline = resources.kernel("simulate_water");
        let input = device.create_buffer(&BufferDescriptor {
            label: Some("Water steps"),
            size: BATCH as u64 * 256,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let groups = std::array::from_fn(|i| {
            resources.inputs(
                "simulate_water",
                &pipeline,
                &[
                    texture(28, &state[i % 2]),
                    texture(29, &state[1 - i % 2]),
                    BindGroupEntry {
                        binding: 30,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: &input,
                            offset: i as u64 * 256,
                            size: BufferSize::new(size_of::<Step>() as u64),
                        }),
                    },
                ],
            )
        });
        let mut cells = Vec::with_capacity((GRID - 1).pow(2) * 6);
        for z in 0..GRID - 1 {
            for x in 0..GRID - 1 {
                let a = (z * GRID + x) as u32;
                let b = a + GRID as u32;
                cells.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        let patches = strata_core::visibility::grid_patches(
            &mut cells,
            GRID as u32,
            |cell| {
                let grid = cell - GRID as f32 * 0.5;
                let outer = (grid.abs() - 48.).max(0.);
                grid + grid.signum() * ((0.035 * outer).exp_m1() / 0.035 - outer)
            },
            (-32., 32.),
        );
        let indices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Water grid"),
            contents: bytemuck::cast_slice(&cells),
            usage: BufferUsages::INDEX,
        });
        Self {
            state,
            pipeline,
            input,
            groups,
            slot: 0,
            indices,
            patches,
        }
    }

    pub fn integrate(&mut self, steps: &mut Vec<Step>, queue: &Queue, pass: &mut ComputePass) {
        if steps.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        for step in steps.drain(..) {
            queue.write_buffer(
                &self.input,
                self.slot as u64 * 256,
                bytemuck::bytes_of(&step),
            );
            pass.set_bind_group(0, &self.groups[self.slot], &[]);
            pass.dispatch_workgroups(SIZE as u32 / 8, SIZE as u32 / 8, 1);
            self.slot = (self.slot + 1) % BATCH;
        }
    }

    pub fn index(&self) -> usize {
        self.slot % 2
    }
    pub fn draw(&self, pass: &mut RenderPass, frustum: &Frustum, eye: Vec2) {
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        strata_core::visibility::visible_ranges(&self.patches, frustum, eye.round(), |range| {
            pass.draw_indexed(range, 0, 0..1);
        });
    }
}
