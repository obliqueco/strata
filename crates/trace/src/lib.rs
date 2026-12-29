use bytemuck::{Pod, Zeroable};
use std::ops::Range;
use strata_core::math::{Vec2, Vec3};

mod build;

pub const WGSL: &str = include_str!("trace.wgsl");

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Triangle {
    origin: [f32; 3],
    pub material: u32,
    edge_u: [f32; 3],
    uv0: u32,
    edge_v: [f32; 3],
    uv1: u32,
    normal: [f32; 3],
    uv2: u32,
}

impl Triangle {
    pub fn new([a, b, c]: [Vec3; 3], material: u32) -> Self {
        let u = b - a;
        let v = c - a;
        Self {
            origin: a.to_array(),
            edge_u: u.to_array(),
            edge_v: v.to_array(),
            normal: u.cross(v).normalize_or_zero().to_array(),
            material,
            uv0: 0,
            uv1: 0,
            uv2: 0,
        }
    }

    pub fn with_uvs(mut self, uvs: [[u16; 2]; 3]) -> Self {
        [self.uv0, self.uv1, self.uv2] = uvs.map(|[u, v]| u32::from(u) | (u32::from(v) << 16));
        self
    }

    pub fn normal(&self) -> Vec3 {
        Vec3::from(self.normal)
    }

    pub fn uv(&self, barycentric: Vec2) -> Vec2 {
        let [a, b, c] = [self.uv0, self.uv1, self.uv2]
            .map(|uv| Vec2::new((uv & 65535) as f32, (uv >> 16) as f32) / 65535.);
        a + (b - a) * barycentric.x + (c - a) * barycentric.y
    }

    fn intersect(&self, origin: Vec3, direction: Vec3, range: Range<f32>) -> Option<(f32, Vec2)> {
        let e1 = Vec3::from(self.edge_u);
        let e2 = Vec3::from(self.edge_v);
        let h = direction.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-9 {
            return None;
        }
        let s = origin - Vec3::from(self.origin);
        let u = s.dot(h) / det;
        let q = s.cross(e1);
        let v = direction.dot(q) / det;
        let t = e2.dot(q) / det;
        (u >= 0. && v >= 0. && u + v <= 1. && range.contains(&t)).then_some((t, Vec2::new(u, v)))
    }
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Node {
    low: [f32; 3],
    leaf: u32,
    high: [f32; 3],
    escape: u32,
}

#[derive(Default)]
pub struct Bvh {
    nodes: Vec<Node>,
    triangles: Vec<Triangle>,
}

pub struct Hit<'a> {
    pub triangle: &'a Triangle,
    pub distance: f32,
    pub barycentric: Vec2,
}

impl Bvh {
    pub fn triangles(&self) -> &[Triangle] {
        &self.triangles
    }

    pub fn node_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.nodes)
    }

    pub fn triangle_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.triangles)
    }

    pub fn append(&mut self, mut tree: Bvh) -> Option<u32> {
        if tree.nodes.is_empty() {
            return None;
        }
        assert!(self.triangles.len() + tree.triangles.len() <= (u32::MAX >> 3) as usize);
        let root = self.nodes.len() as u32;
        let offset = (self.triangles.len() as u32) << 3;
        for node in &mut tree.nodes {
            node.escape += root;
            if node.leaf != 0 {
                node.leaf += offset;
            }
        }
        self.triangles.append(&mut tree.triangles);
        self.nodes.append(&mut tree.nodes);
        Some(root)
    }

    pub fn trace(&self, origin: Vec3, direction: Vec3, range: Range<f32>) -> Option<Hit<'_>> {
        self.trace_from(0, origin, direction, range)
    }

    pub fn trace_from(
        &self,
        root: u32,
        origin: Vec3,
        direction: Vec3,
        mut range: Range<f32>,
    ) -> Option<Hit<'_>> {
        if !origin.is_finite()
            || !direction.is_finite()
            || direction == Vec3::ZERO
            || range.is_empty()
        {
            return None;
        }
        let inv = direction.signum() / direction.abs().max(Vec3::splat(1e-20));
        let mut cursor = root as usize;
        let end = self.nodes.get(cursor)?.escape as usize;
        let mut result = None;
        while cursor < end {
            let node = &self.nodes[cursor];
            let a = (Vec3::from(node.low) - origin) * inv;
            let b = (Vec3::from(node.high) - origin) * inv;
            let near = a.min(b).max_element().max(range.start);
            let far = a.max(b).min_element().min(range.end);
            if near > far {
                cursor = node.escape as usize;
                continue;
            }
            cursor += 1;
            let start = (node.leaf >> 3) as usize;
            let count = (node.leaf & 7) as usize;
            for triangle in &self.triangles[start..start + count] {
                if let Some((distance, barycentric)) =
                    triangle.intersect(origin, direction, range.clone())
                {
                    range.end = distance;
                    result = Some(Hit {
                        triangle,
                        distance,
                        barycentric,
                    });
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests;
