use super::*;
use strata_core::spatial::Grove;
pub(super) struct Scenery {
    pub(super) pipeline: Program,
    pub(super) instances: Buffer,
    pub(super) patches: Vec<Grove>,
    pub(super) density: fn(f32) -> f32,
}

pub(super) struct Shoreline {
    pub(super) pipeline: Program,
    pub(super) contact: Program,
    pub(super) instances: Buffer,
}

impl Shoreline {
    pub(super) fn draw(
        &mut self,
        pass: &mut RenderPass,
        device: &Device,
        queue: &Queue,
        set: FrameSet,
        outlines: &Outlines,
        levels: &[Vec<Stone>; 4],
    ) {
        let count = levels.iter().map(Vec::len).sum::<usize>();
        if count == 0 {
            return;
        }
        let stride = size_of::<Stone>() as u64;
        let bytes = count as u64 * stride;
        if bytes > self.instances.size() {
            self.instances = device.create_buffer(&BufferDescriptor {
                label: Some("Shoreline stones"),
                size: bytes.next_power_of_two(),
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let mut first = 0;
        self.pipeline.bind(pass, set);
        pass.set_vertex_buffer(0, self.instances.slice(..));
        for (stones, indices) in levels.iter().zip(&outlines.shore) {
            if stones.is_empty() {
                continue;
            }
            queue.write_buffer(
                &self.instances,
                first as u64 * stride,
                bytemuck::cast_slice(stones),
            );
            let end = first + stones.len() as u32;
            pass.draw_indexed(indices.clone(), 0, first..end);
            first = end;
        }
        self.contact.bind(pass, set);
        pass.draw_indexed(0..6, 0, 0..first);
    }
}

pub(super) struct Outlines {
    pub(super) indices: Buffer,
    pub(super) levels: [[std::ops::Range<u32>; 3]; 2],
    pub(super) shore: [std::ops::Range<u32>; 4],
}

impl Outlines {
    pub(super) fn new(device: &Device) -> Self {
        let mut indices = Vec::new();
        for i in [0u16, 4, 8] {
            indices.extend([i, i + 2, i + 1, i + 1, i + 2, i + 3]);
        }
        let trees = [0..18, 0..12, 0..6];
        let mut shell = |size: u16, rows, sides| {
            let first = indices.len() as u32;
            for ring in (0..size).step_by(rows) {
                for side in (0..size).step_by(sides) {
                    let a = ring * size + side;
                    let b = ring * size + (side + sides as u16) % size;
                    let step = size * rows as u16;
                    indices.extend([a, a + step, b, b, a + step, b + step]);
                }
            }
            first..indices.len() as u32
        };
        let rocks = [shell(8, 1, 1), shell(8, 2, 2), shell(8, 4, 2)];
        let shore = [
            shell(32, 2, 1),
            shell(32, 2, 2),
            shell(32, 4, 4),
            shell(32, 8, 4),
        ];
        Self {
            indices: device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Scenery LODs"),
                contents: bytemuck::cast_slice(&indices),
                usage: BufferUsages::INDEX,
            }),
            levels: [trees, rocks],
            shore,
        }
    }
}
