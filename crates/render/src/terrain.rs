use crate::{
    Plan,
    assets::{Geometry, Vertex},
    scene::{DrawList, Draws},
};
use std::ops::Range;
use strata_core::{
    math::{Vec2, Vec3},
    visibility::{Frustum, STEPS, Tile, WIDTH, parent_edge},
};
use strata_world::terrain::{SIZE, Terrain};

pub struct TerrainMesh {
    tiles: Vec<Tile>,
    lod: [Range<u32>; STEPS.len()],
}
const N: i32 = (SIZE / 16) as i32;

impl TerrainMesh {
    pub fn append(terrain: &impl Terrain, geometry: &mut Geometry) -> Self {
        let Geometry { vertices, indices } = geometry;
        let mut tiles = Vec::new();
        let spacing = WIDTH / N as f32;
        for x in -8..8 {
            for z in -8..8 {
                let origin = Vec2::new(x as f32, z as f32) * WIDTH;
                let start = vertices.len();
                let mut peak = 0_f32;
                // Duplicate the perimeter below sea level to hide cracks between LODs.
                for j in -1..=N + 1 {
                    for i in -1..=N + 1 {
                        let a = i.clamp(0, N);
                        let b = j.clamp(0, N);
                        let p = origin + Vec2::new(a as f32, b as f32) * spacing;
                        let gx = ((x + 8) * N + a) as usize;
                        let gz = ((z + 8) * N + b) as usize;
                        let h = terrain.at(gx, gz);
                        peak = peak.max(h);
                        let normal = [
                            terrain.at(gx + SIZE - 1, gz) - terrain.at(gx + 1, gz),
                            2. * spacing,
                            terrain.at(gx, gz + SIZE - 1) - terrain.at(gx, gz + 1),
                        ];
                        let y = if a == i && b == j { h } else { -125. };
                        vertices.push(Vertex {
                            pos: [p.x, y, p.y],
                            normal,
                            color: terrain.horizon_light(gx, gz, normal),
                            ..Vertex::default()
                        });
                    }
                }
                if peak > 0. {
                    let ix = |i, j| start + ((j + 1) * (N + 3) + i + 1) as usize;
                    for j in 0..=N {
                        for i in 0..=N {
                            let Some((level, dx, dz)) = parent_edge(i, j) else {
                                continue;
                            };
                            let a = vertices[ix(i - dx, j - dz)];
                            let b = vertices[ix(i + dx, j + dz)];
                            let vertex = &mut vertices[ix(i, j)];
                            let height = (a.pos[1] + b.pos[1]) * 0.5;
                            let [lo, hi] = ((height * 16. + 2048.).round() as u16).to_le_bytes();
                            vertex.material = [lo, hi, level + 1, 0];
                            vertex.uv = [0, 2].map(|axis| {
                                (32768. + 16. * (a.normal[axis] + b.normal[axis])).round() as u16
                            });
                        }
                    }
                    tiles.push(Tile {
                        center: origin + Vec2::splat(WIDTH * 0.5),
                        peak,
                        start: start as i32,
                        levels: [0; 2],
                    });
                } else {
                    vertices.truncate(start);
                }
            }
        }
        let lod = STEPS.map(|step| {
            let start = indices.len() as u32;
            let coords: Vec<_> = std::iter::once(-1)
                .chain((0..=N).step_by(step))
                .chain([N + 1])
                .collect();
            let ix = |i, j| ((j + 1) * (N + 3) + i + 1) as u32;
            for z in coords.windows(2) {
                for x in coords.windows(2) {
                    let a = ix(x[0], z[0]);
                    let b = ix(x[0], z[1]);
                    let c = ix(x[1], z[0]);
                    let d = ix(x[1], z[1]);
                    indices.extend([a, b, c, c, b, d]);
                }
            }
            start..indices.len() as u32
        });

        Self { tiles, lod }
    }
    pub fn submit(&mut self, plan: &Plan, draws: &mut Draws) {
        let eye = plan.eye;
        if plan.redraw_mirror {
            self.visible(
                &mut draws.reflected_land,
                &plan.reflected,
                Vec3::new(eye.x, -eye.y, eye.z),
                plan.reflected_pixels,
                true,
            );
        }
        self.visible(
            &mut draws.land,
            &plan.frustum,
            eye,
            plan.detail_pixels,
            false,
        );
    }
    fn visible(
        &mut self,
        pass: &mut DrawList,
        frustum: &Frustum,
        eye: Vec3,
        focal_pixels: f32,
        mirror: bool,
    ) {
        let scale = if mirror {
            (focal_pixels / 1150.).clamp(0.42, 0.85)
        } else {
            (focal_pixels / 790.).clamp(1.08, 1.45).max(eye.y / 6500.)
        };
        for tile in &mut self.tiles {
            if let Some((level, id)) = tile.visible(frustum, eye, scale, mirror) {
                let instance = tile.instance(eye, scale, level, id);
                pass.draw_indexed(self.lod[level].clone(), tile.start, instance..instance + 1);
            }
        }
    }
}
