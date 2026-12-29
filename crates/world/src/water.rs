pub const SIZE: usize = 256;
pub const BATCH: usize = 8;
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Wash {
    pub point: [f32; 2],
    pub strength: f32,
    pub width: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Step {
    pub origin: [f32; 2],
    pub shift: [f32; 2],
    pub end: [f32; 2],
    pub motion: [f32; 2],
    pub pressure: f32,
    pub radius: f32,
    pub impact: f32,
    pub dt: f32,
    pub jets: [Wash; 2],
}
