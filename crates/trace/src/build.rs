use super::{Bvh, Node, Triangle};
use strata_core::math::Vec3;

const BINS: usize = 12;
const LEAF: usize = 4;

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3::INFINITY,
        hi: Vec3::NEG_INFINITY,
    };

    fn include(&mut self, b: Self) {
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
    }

    fn area(&self) -> f32 {
        let v = (self.hi - self.lo).max(Vec3::ZERO);
        v.x * v.y + v.y * v.z + v.z * v.x
    }
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Bounds,
    count: usize,
}

impl Bin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        count: 0,
    };

    fn merge(&mut self, other: Self) {
        self.bounds.include(other.bounds);
        self.count += other.count;
    }

    fn cost(&self) -> f32 {
        self.bounds.area() * self.count as f32
    }
}

struct Primitive {
    triangle: Triangle,
    bounds: Bounds,
    center: Vec3,
}

impl Primitive {
    fn new(triangle: Triangle) -> Option<Self> {
        let a = Vec3::from(triangle.origin);
        let b = a + Vec3::from(triangle.edge_u);
        let c = a + Vec3::from(triangle.edge_v);
        if !a.is_finite() || !b.is_finite() || !c.is_finite() || triangle.normal() == Vec3::ZERO {
            return None;
        }
        let bounds = Bounds {
            lo: a.min(b).min(c),
            hi: a.max(b).max(c),
        };
        Some(Self {
            center: 0.5 * bounds.lo + 0.5 * bounds.hi,
            triangle,
            bounds,
        })
    }
}

fn split(prims: &mut [Primitive], depth: u32) -> usize {
    let mut centers = Bounds::EMPTY;
    for p in prims.iter() {
        centers.lo = centers.lo.min(p.center);
        centers.hi = centers.hi.max(p.center);
    }
    let span = centers.hi - centers.lo;
    let mut best = None;
    let mut cost = f32::INFINITY;
    for axis in 0..3 {
        if span[axis] <= 1e-6 || depth >= 32 {
            continue;
        }
        let scale = BINS as f32 / span[axis];
        let mut bins = [Bin::EMPTY; BINS];
        for p in prims.iter() {
            let i = ((p.center[axis] - centers.lo[axis]) * scale) as usize;
            let b = &mut bins[i.min(BINS - 1)];
            b.bounds.include(p.bounds);
            b.count += 1;
        }
        let mut right = Bin::EMPTY;
        let mut suffix = [0.; BINS];
        for i in (1..BINS).rev() {
            right.merge(bins[i]);
            suffix[i] = right.cost();
        }
        let mut left = Bin::EMPTY;
        for i in 1..BINS {
            left.merge(bins[i - 1]);
            let candidate = left.cost() + suffix[i];
            if candidate < cost {
                cost = candidate;
                best = Some((axis, centers.lo[axis] + i as f32 / scale));
            }
        }
    }
    if let Some((axis, pivot)) = best {
        let mut mid = 0;
        for i in 0..prims.len() {
            if prims[i].center[axis] < pivot {
                prims.swap(mid, i);
                mid += 1;
            }
        }
        if mid > 0 && mid < prims.len() {
            return mid;
        }
    }
    let mid = prims.len() / 2;
    let axis = span.max_position();
    prims.select_nth_unstable_by(mid, |a, b| a.center[axis].total_cmp(&b.center[axis]));
    mid
}

impl Bvh {
    pub fn build(triangles: impl IntoIterator<Item = Triangle>) -> Self {
        let mut prims: Vec<_> = triangles.into_iter().filter_map(Primitive::new).collect();
        let mut bvh = Self::default();
        if !prims.is_empty() {
            assert!(prims.len() <= u32::MAX as usize >> 3);
            bvh.nodes.reserve(prims.len());
            bvh.triangles.reserve(prims.len());
            bvh.emit(&mut prims, 0);
        }
        bvh
    }

    fn emit(&mut self, prims: &mut [Primitive], depth: u32) {
        let mut bounds = Bounds::EMPTY;
        for p in prims.iter() {
            bounds.include(p.bounds);
        }
        let current = self.nodes.len();
        let pad = (bounds.lo.abs().max(bounds.hi.abs()) + 1.) * (4. * f32::EPSILON);
        self.nodes.push(Node {
            low: (bounds.lo - pad).to_array(),
            high: (bounds.hi + pad).to_array(),
            leaf: 0,
            escape: 0,
        });
        if prims.len() <= LEAF {
            self.nodes[current].leaf = ((self.triangles.len() as u32) << 3) | prims.len() as u32;
            self.triangles.extend(prims.iter().map(|p| p.triangle));
        } else {
            let mid = split(prims, depth);
            let (left, right) = prims.split_at_mut(mid);
            self.emit(left, depth + 1);
            self.emit(right, depth + 1);
        }
        self.nodes[current].escape = self.nodes.len() as u32;
    }
}
