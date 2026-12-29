use strata_core::math::Vec3;
use strata_trace::{Bvh, Triangle};

#[derive(bytemuck::Pod, bytemuck::Zeroable, Default, Clone, Copy, Debug)]
#[repr(C)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [u8; 4],
    pub uv: [u16; 2],
    pub tangent: [i8; 4],
    pub material: [u8; 4],
}

#[derive(Default)]
pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Geometry {
    pub fn acceleration(
        &self,
        indices: std::ops::Range<u32>,
        material: impl Fn(&Vertex) -> Option<u32>,
    ) -> Bvh {
        Bvh::build(self.triangles(indices, material))
    }

    pub fn triangles(
        &self,
        indices: std::ops::Range<u32>,
        material: impl Fn(&Vertex) -> Option<u32>,
    ) -> impl Iterator<Item = Triangle> {
        let triangles = &self.indices[indices.start as usize..indices.end as usize];
        let (faces, remainder) = triangles.as_chunks::<3>();
        assert!(remainder.is_empty());
        faces.iter().filter_map(move |face| {
            let vertices = face.map(|i| &self.vertices[i as usize]);
            let id = material(vertices[0])?;
            Some(
                Triangle::new(vertices.map(|v| Vec3::from(v.pos)), id)
                    .with_uvs(vertices.map(|v| v.uv)),
            )
        })
    }
}

pub struct Model(gltf::Gltf);
pub struct Mesh<'a>(gltf::Mesh<'a>);
pub struct Primitive<'a>(gltf::Primitive<'a>);

pub struct Node<'a> {
    pub name: Option<&'a str>,
    pub position: Vec3,
    pub mesh: Option<Mesh<'a>>,
}

impl Model {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let model = gltf::Gltf::from_slice(bytes).map_err(|err| err.to_string())?;
        if model.blob.is_none() || model.buffers().len() != 1 {
            return Err("Expected a GLB with one embedded buffer".into());
        }
        Ok(Self(model))
    }

    pub fn nodes(&self) -> impl Iterator<Item = Node<'_>> {
        self.0.nodes().map(|node| Node {
            name: node.name(),
            position: Vec3::from(node.transform().decomposed().0),
            mesh: node.mesh().map(Mesh),
        })
    }

    pub fn meshes(&self) -> impl Iterator<Item = Mesh<'_>> {
        self.0.meshes().map(Mesh)
    }

    pub fn textures(&self, name: &str) -> Option<[&[u8]; 3]> {
        let skin = self
            .0
            .materials()
            .find(|m| m.name().is_some_and(|s| s.ends_with(name)))?;
        let pbr = skin.pbr_metallic_roughness();
        let blob = self.0.blob.as_deref()?;
        let bytes = |texture: gltf::Texture<'_>| {
            let gltf::image::Source::View { view, .. } = texture.source().source() else {
                return None;
            };
            blob.get(view.offset()..view.offset().checked_add(view.length())?)
        };
        Some([
            bytes(pbr.base_color_texture()?.texture())?,
            bytes(skin.normal_texture()?.texture())?,
            bytes(pbr.metallic_roughness_texture()?.texture())?,
        ])
    }
}

impl<'a> Mesh<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.0.name()
    }

    pub fn primitives(&self) -> impl Iterator<Item = Primitive<'a>> {
        self.0.primitives().map(Primitive)
    }
}

impl<'a> Primitive<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.0.material().name()
    }

    pub fn roughness(&self) -> f32 {
        self.0
            .material()
            .pbr_metallic_roughness()
            .roughness_factor()
    }

    pub fn metalness(&self) -> f32 {
        self.0.material().pbr_metallic_roughness().metallic_factor()
    }

    pub fn index_count(&self) -> usize {
        self.0.indices().map_or(0, |indices| indices.count())
    }

    pub fn append(
        &self,
        asset: &Model,
        offset: Vec3,
        rotate: impl Fn(Vec3) -> Vec3,
        material: [u8; 4],
        vertices: &mut Vec<Vertex>,
        indices: &mut Vec<u32>,
    ) -> Result<(), &'static str> {
        let reader = self.0.reader(|_| asset.0.blob.as_deref());
        let base = vertices.len() as u32;
        let color = self
            .0
            .material()
            .pbr_metallic_roughness()
            .base_color_factor()
            .map(|v| (v * 255.).round() as u8);
        let positions = reader.read_positions().ok_or("missing positions")?;
        let normals = reader.read_normals().ok_or("missing normals")?;
        let coords = reader.read_tex_coords(0).ok_or("missing UVs")?.into_u16();
        let tangents = reader.read_tangents().ok_or("missing tangents")?;
        let elements = reader.read_indices().ok_or("missing indices")?.into_u32();
        if self.0.mode() != gltf::mesh::Mode::Triangles
            || elements.len() % 3 != 0
            || [normals.len(), coords.len(), tangents.len()]
                .iter()
                .any(|&len| len != positions.len())
        {
            return Err("expected indexed triangles with matching vertex attributes");
        }
        vertices.extend(positions.zip(normals).zip(coords).zip(tangents).map(
            |(((pos, normal), uv), [x, y, z, w])| {
                Vertex {
                    pos: rotate(Vec3::from(pos) + offset).to_array(),
                    normal: rotate(Vec3::from(normal)).to_array(),
                    color,
                    uv,
                    tangent: rotate(Vec3::new(x, y, z))
                        .extend(w)
                        .to_array()
                        .map(|v| (v * 127.).round() as i8),
                    material,
                }
            },
        ));
        indices.extend(elements.map(|i| base + i));
        Ok(())
    }
}
