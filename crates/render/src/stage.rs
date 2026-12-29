use crate::{
    Camera, Lighting, Renderer, Scene, View, ViewState, Viewport,
    assets::Geometry,
    scene::{Draws, Effects, Frame, Materials, Scatter, TextureData},
    shaders,
    terrain::TerrainMesh,
};
use std::ops::Range;
use strata_core::math::{Mat4, Quat, Vec2, Vec3};
use strata_trace::Bvh;
use strata_world::{
    daylight::{Daylight, Shades},
    sea::Sea,
    storm::Storm,
    terrain::{HeightField, SIZE, Terrain},
};

const CAPACITY: usize = 64;
const STRIDE: usize = 24;

#[derive(Clone, Copy)]
pub struct Object {
    pub position: Vec3,
    pub rotation: Quat,
    pub color: Vec3,
    pub roughness: f32,
    pub metalness: f32,
    pub emission: f32,
}

impl Default for Object {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            color: Vec3::ONE,
            roughness: 0.44,
            metalness: 0.,
            emission: 0.,
        }
    }
}

impl Object {
    fn transform(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.position)
    }
    fn write(self, mesh: &Mesh, uniform: &mut [f32; STRIDE]) {
        uniform[..16].copy_from_slice(&self.transform().to_cols_array());
        uniform[16..20].copy_from_slice(&self.color.extend(mesh.root as f32).to_array());
        uniform[20..].copy_from_slice(&[
            self.roughness,
            self.metalness,
            self.emission,
            mesh.radius,
        ]);
    }
}

struct Mesh {
    indices: Range<u32>,
    base: i32,
    radius: f32,
    root: u32,
}

pub struct Stage<R> {
    pub renderer: R,
    pub view: ViewState,
    pub sky: Storm,
    pub sun: Daylight,
    pub ocean: Sea,
    pub wind: Vec2,
    viewport: Viewport,
    terrain: HeightField,
    landscape: TerrainMesh,
    shades: Shades,
    meshes: Vec<Mesh>,
    objects: Vec<(usize, Object)>,
    draws: Draws,
    previous_time: Option<f32>,
}

fn base_maps() -> [[u8; 4]; 22] {
    let mut maps = [[128, 128, 128, 255]; 22];
    for (i, color) in [[131, 102, 81, 255], [101, 102, 72, 255], [88, 73, 65, 255]]
        .into_iter()
        .enumerate()
    {
        maps[i * 3] = color;
        maps[i * 3 + 1] = [128, 128, 212, 0];
        maps[i * 3 + 2] = [128, 128, 128, 255];
    }
    maps
}

impl<R: Renderer> Stage<R> {
    pub fn new(
        viewport: Viewport,
        terrain: HeightField,
        models: impl IntoIterator<Item = Geometry>,
        create: impl FnOnce(Scene<'_>) -> Result<R, String>,
    ) -> Result<Self, String> {
        let mut geometry = Geometry::default();
        let mut meshes = Vec::new();
        let mut acceleration = Bvh::default();
        for model in models {
            if model.indices.is_empty()
                || !model.indices.len().is_multiple_of(3)
                || model
                    .indices
                    .iter()
                    .any(|&i| i as usize >= model.vertices.len())
            {
                return Err("Expected indexed triangles".into());
            }
            if model.vertices.iter().any(|v| {
                !Vec3::from(v.pos).is_finite() || Vec3::from(v.normal).try_normalize().is_none()
            }) {
                return Err("Expected finite positions and nonzero surface normals".into());
            }
            let tree = model.acceleration(0..model.indices.len() as u32, |v| {
                Some(u32::from_le_bytes(v.color))
            });
            let root = acceleration
                .append(tree)
                .ok_or("No nondegenerate triangles")?;
            let radius = model
                .vertices
                .iter()
                .map(|v| Vec3::from(v.pos).length_squared())
                .fold(0_f32, f32::max)
                .sqrt();
            let start = geometry.indices.len() as u32;
            let base = geometry.vertices.len() as i32;
            geometry.indices.extend(model.indices);
            geometry.vertices.extend(model.vertices);
            meshes.push(Mesh {
                indices: start..geometry.indices.len() as u32,
                base,
                radius,
                root,
            });
        }
        if meshes.is_empty() {
            return Err("Expected a subject mesh".into());
        }
        let landscape = TerrainMesh::append(&terrain, &mut geometry);
        let coast = terrain.coast();
        let mut ocean = Sea::new(0., Vec2::ZERO);
        ocean.set_coast(&coast);
        let sun = Daylight::default();
        let sky = Storm::new(Vec2::ZERO);
        let shades = Shades::new(&terrain, coast, sun.key);
        let maps = base_maps();
        let renderer = create(Scene {
            shader: shaders::standard(),
            geometry,
            acceleration,
            materials: Materials {
                terrain: TextureData::rgba(bytemuck::cast_slice(&maps), 1, 1, 22),
                model: TextureData::rgba(bytemuck::cast_slice(&maps[..3]), 1, 1, 3),
                extra: Vec::new(),
                detail_layers: 0,
            },
            material_floats: CAPACITY * STRIDE,
            anchors: Vec::new(),
            layers: &[],
            particle_capacity: 0,
            surface_bytes: 0,
            relief: &shades.texels,
            elevation: terrain.elevation_map(),
            habitat: vec![[118, 0, 128, 170]; SIZE * SIZE],
            coverage: &sky.coverage,
            canopy: vec![0],
            canopy_size: 1,
            trees: Scatter::empty(),
            rocks: Scatter::empty(),
        })?;
        Ok(Self {
            renderer,
            viewport,
            terrain,
            landscape,
            meshes,
            sky,
            sun,
            ocean,
            shades,
            view: ViewState::default(),
            wind: Vec2::ZERO,
            objects: vec![(0, Object::default())],
            draws: Draws::default(),
            previous_time: None,
        })
    }

    pub fn subject(&mut self) -> &mut Object {
        &mut self.objects[0].1
    }
    pub fn object(&mut self, index: usize) -> Option<&mut Object> {
        self.objects.get_mut(index).map(|(_, object)| object)
    }
    pub fn spawn(&mut self, mesh: usize, object: Object) -> Result<usize, String> {
        if mesh >= self.meshes.len() {
            return Err("Unknown mesh".into());
        }
        if self.objects.len() == CAPACITY {
            return Err("Stage capacity exceeded".into());
        }
        let id = self.objects.len();
        self.objects.push((mesh, object));
        Ok(id)
    }
    pub fn resize(&mut self, view: Viewport) {
        let old = self.viewport;
        if (old.width, old.height, old.hdr) != (view.width, view.height, view.hdr) {
            self.renderer.resize(view.width, view.height, view.hdr);
            self.view.invalidate();
        }
        self.viewport = view;
    }
    pub fn draw(&mut self, camera: Camera, time: f32) -> bool {
        let previous = self.previous_time.replace(time);
        let dt = previous.map_or(0., |last| (time - last).max(0.));
        self.sky.raindrops = self.view.quality.raindrops.min(40_000);
        self.sky.advance(dt, self.wind);
        self.ocean.time = time;
        self.ocean.set_wind(self.wind);
        let subject = self.objects[0].1;
        let mut plan = self.view.prepare(
            View {
                viewport: self.viewport,
                camera,
                time,
                subject: subject.transform(),
                detail_layers: self.renderer.detail_layers(),
                grade: None,
            },
            Lighting {
                sun: &self.sun,
                sky: &mut self.sky,
                ocean: &self.ocean,
                velocity: Vec3::ZERO,
                wind: self.wind,
                region: Vec2::ZERO,
                cut: previous.is_none(),
            },
        );
        self.view.update_probe(&mut plan);
        plan.set_ray_tracing(self.view.quality.ray_tracing);
        if self.sky.wet() {
            let p = subject.position;
            let height = self.terrain.sample(Vec2::new(p.x, p.z));
            if height > 0. {
                plan.trace_plane(height, Vec3::splat(self.meshes[0].radius));
            }
        }
        self.draws.clear();
        self.landscape.submit(&plan, &mut self.draws);
        let mut instances = [[0_f32; STRIDE]; CAPACITY];
        for (i, (id, object)) in self.objects.iter().enumerate() {
            let mesh = &self.meshes[*id];
            object.write(mesh, &mut instances[i]);
            let range = i as u32..i as u32 + 1;
            if plan.frustum.sphere(object.position, mesh.radius) {
                self.draws
                    .opaque
                    .draw_indexed(mesh.indices.clone(), mesh.base, range.clone());
            }
            if plan.redraw_mirror && plan.reflected.sphere(object.position, mesh.radius) {
                self.draws
                    .reflected
                    .draw_indexed(mesh.indices.clone(), mesh.base, range.clone());
            }
            if subject.position.distance(object.position) < mesh.radius + 20. {
                self.draws
                    .shadow
                    .draw_indexed(mesh.indices.clone(), mesh.base, range);
            }
        }
        let changed_rows = self
            .shades
            .follow(&self.terrain, self.sun.key, previous.is_none());
        let rendered = self.renderer.render(Frame {
            plan: &plan,
            draws: &self.draws,
            materials: instances.as_flattened(),
            shore: &Default::default(),
            grass: false,
            mountains: true,
            draw_water: plan.water,
            relief: &self.shades.texels,
            changed_rows,
            effects: Effects {
                particles: &[],
                layers: &[],
                raindrops: self.sky.drops(camera.eye.y),
                lens: &(),
                tracks: &[],
                water_steps: &mut Vec::new(),
            },
        });
        if !rendered {
            self.view.invalidate();
            self.previous_time = None;
        }
        rendered
    }
}
