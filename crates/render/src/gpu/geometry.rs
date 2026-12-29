use super::*;

pub(super) struct Mesh {
    vertices: Buffer,
    indices: Buffer,
}

impl Mesh {
    pub(super) fn upload(device: &Device, geometry: Geometry) -> Self {
        let buffer = |contents, usage| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        Self {
            vertices: buffer(
                bytemuck::cast_slice(&geometry.vertices),
                BufferUsages::VERTEX,
            ),
            indices: buffer(bytemuck::cast_slice(&geometry.indices), BufferUsages::INDEX),
        }
    }

    pub(super) fn draw(&self, pass: &mut RenderPass, draws: &DrawList) {
        if draws.batches.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        for draw in &draws.batches {
            pass.draw_indexed(draw.indices.clone(), draw.base, draw.instances.clone());
        }
    }
}
