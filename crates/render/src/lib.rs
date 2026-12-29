pub mod assets;
#[cfg(feature = "compiler")]
mod compiler;
pub mod scene;
pub mod shaders;
pub mod stage;
pub mod terrain;
pub mod view;
pub use scene::{DrawList, Frame, Renderer, Scene};
pub use stage::{Object, Stage};
pub use view::{Camera, Lighting, Plan, Quality, View, ViewState, Viewport};

pub mod flare;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
mod gpu;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
mod optics;
pub mod rainbow;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
mod reflections;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
mod timing;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
mod water;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
mod weather;
#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
pub use gpu::{Display, FrameCounts, GpuRenderer};

#[cfg(any(target_arch = "wasm32", feature = "native-gpu"))]
const SAMPLES: u32 = 4;
