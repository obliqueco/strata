use crate::assets::Geometry;
use crate::view::Plan;
use std::ops::Range;
use strata_core::spatial::Grove;
use strata_world::water::Step;

pub type Billboard = [f32; 12];
pub type Stone = [f32; 6];
pub type Mark = [f32; 8];
pub const MAX_MARKS: usize = 384;

#[derive(Clone, Copy)]
pub enum Blend {
    Alpha,
    Additive,
}

pub struct Layer {
    pub vertex: &'static str,
    pub fragment: &'static str,
    pub blend: Blend,
    pub billboards: bool,
    pub reflected: bool,
}

pub trait LensLayer {
    fn tracks(&self, output: &mut [Mark; MAX_MARKS]) -> usize;
    fn instances(&self, output: &mut [Mark; MAX_MARKS]) -> usize;
}

impl LensLayer for () {
    fn tracks(&self, _: &mut [Mark; MAX_MARKS]) -> usize {
        0
    }
    fn instances(&self, _: &mut [Mark; MAX_MARKS]) -> usize {
        0
    }
}

pub struct TextureData<'a> {
    pub bytes: &'a [u8],
    pub size: (u32, u32),
    pub layers: u32,
    pub srgb: bool,
}

impl<'a> TextureData<'a> {
    pub fn rgba(bytes: &'a [u8], width: u32, height: u32, layers: u32) -> Self {
        Self {
            bytes,
            size: (width, height),
            layers,
            srgb: false,
        }
    }

    pub fn levels(&self) -> u32 {
        self.size
            .0
            .min(self.size.1)
            .checked_ilog2()
            .map_or(0, |n| n + 1)
    }

    pub fn valid(&self) -> bool {
        let (w, h) = self.size;
        if w == 0 || h == 0 || w > 8192 || h > 8192 || !(1..=256).contains(&self.layers) {
            return false;
        }
        let pixels: u64 = (0..self.levels())
            .map(|i| u64::from(w >> i) * u64::from(h >> i))
            .sum();
        pixels * 4 * u64::from(self.layers) == self.bytes.len() as u64
    }
}

pub struct Materials<'a> {
    pub terrain: TextureData<'a>,
    pub model: TextureData<'a>,
    pub extra: Vec<(u32, TextureData<'a>)>,
    pub detail_layers: u32,
}

pub struct Scatter {
    pub roots: Vec<[f32; 4]>,
    pub patches: Vec<Grove>,
    pub density: fn(f32) -> f32,
}

impl Scatter {
    pub fn empty() -> Self {
        Self::new((Vec::new(), Vec::new()), |_| 0.)
    }

    pub fn new((roots, patches): (Vec<[f32; 4]>, Vec<Grove>), density: fn(f32) -> f32) -> Self {
        Self {
            roots,
            patches,
            density,
        }
    }
}

pub struct Scene<'a> {
    pub shader: crate::shaders::Shader,
    pub geometry: Geometry,
    pub acceleration: strata_trace::Bvh,
    pub materials: Materials<'a>,
    pub material_floats: usize,
    pub anchors: Vec<[f32; 4]>,
    pub layers: &'a [Layer],
    pub particle_capacity: usize,
    pub surface_bytes: usize,
    pub relief: &'a [[u8; 4]],
    pub elevation: Vec<[u8; 4]>,
    pub habitat: Vec<[u8; 4]>,
    pub coverage: &'a [u8],
    pub canopy: Vec<u8>,
    pub canopy_size: u32,
    pub trees: Scatter,
    pub rocks: Scatter,
}

#[derive(Debug)]
pub struct Draw {
    pub indices: Range<u32>,
    pub base: i32,
    pub instances: Range<u32>,
}

#[derive(Default)]
pub struct DrawList {
    pub batches: Vec<Draw>,
}

impl DrawList {
    pub fn clear(&mut self) {
        self.batches.clear();
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base: i32, instances: Range<u32>) {
        if !indices.is_empty() && !instances.is_empty() {
            self.batches.push(Draw {
                indices,
                base,
                instances,
            });
        }
    }
}

#[derive(Default)]
pub struct Draws {
    pub opaque: DrawList,
    pub land: DrawList,
    pub reflected_land: DrawList,
    pub reflected: DrawList,
    pub shadow: DrawList,
    pub static_shadow: DrawList,
}

impl Draws {
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.land.clear();
        self.reflected_land.clear();
        self.reflected.clear();
        self.shadow.clear();
        self.static_shadow.clear();
    }
}

pub struct Effects<'a> {
    pub particles: &'a [Billboard],
    pub layers: &'a [[Range<u32>; 2]],
    pub raindrops: u32,
    pub lens: &'a dyn LensLayer,
    pub tracks: &'a [[f32; 4]],
    pub water_steps: &'a mut Vec<Step>,
}

pub struct Frame<'a> {
    pub plan: &'a Plan,
    pub draws: &'a Draws,
    pub materials: &'a [f32],
    pub shore: &'a [Vec<Stone>; 4],
    pub grass: bool,
    pub mountains: bool,
    pub draw_water: bool,
    pub relief: &'a [[u8; 4]],
    pub changed_rows: Range<usize>,
    pub effects: Effects<'a>,
}

pub trait Renderer {
    fn resize(&mut self, width: u32, height: u32, hdr: bool);
    fn render(&mut self, frame: Frame<'_>) -> bool;
    fn detail_layers(&self) -> u32;
}
