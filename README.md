# Strata

Strata is a Rust game engine for outdoor scenes. It runs the same wgpu renderer on native GPUs and WebGPU, with a small TypeScript runtime for the browser. Games supply models, rules, input and UI. Strata owns the camera, visibility, lighting, GPU resources, render passes, frame pacing and spatial audio primitives.

![Four reflective rings rendered by the headless Orbit example](docs/orbit.jpg)

## Render a scene

Use stable Rust with the 2024 edition. The [Orbit example](examples/orbit.rs) generates all geometry and terrain at runtime. No game checkout, platform window, asset downloads or API keys are required. The offscreen backend still needs a compatible GPU.

```sh
git clone https://github.com/obliqueco/strata.git
cd strata
cargo run --locked --release --features native-gpu --example orbit -- orbit.png
```

To use Strata from a different Rust project:

```toml
[dependencies]
strata-engine = { git = "https://github.com/obliqueco/strata.git", features = ["native-gpu"] }
```

Pin `rev` to the commit you tested for reproducible releases. For local development, `path = "../strata"` works instead of `git`. The default native build provides the CPU systems, typed scene API and a renderer trait. Enable `native-gpu` for a window or offscreen target. On `wasm32-unknown-unknown`, the WebGPU backend is enabled automatically.

## First scene

`Stage` is the ready-to-use renderer for a small outdoor world. This function takes an initialized display and an indexed mesh, then draws one frame:

```rust
use strata_engine::{
    math::Vec3,
    render::{Camera, Display, GpuRenderer, Stage, assets::Geometry},
    world::terrain::HeightField,
};

fn scene(display: Display, model: Geometry) -> Result<Stage<GpuRenderer>, String> {
    let viewport = display.viewport();
    let terrain = HeightField::generate(|p| (p.length() - 400.) * 0.03);
    let mut stage = Stage::new(viewport, terrain, [model], |scene| {
        GpuRenderer::new(display, scene)
    })?;
    stage.subject().position = Vec3::Y * 3.;
    stage.subject().metalness = 0.8;
    stage.subject().roughness = 0.15;
    let camera = Camera::look_at(
        Vec3::new(0., 5., 12.),
        Vec3::Y * 3.,
        50_f32.to_radians(),
    );
    stage.draw(camera, 0.);
    Ok(stage)
}
```

- Coordinates are in metres with +Y up. `Camera::look_at` takes a vertical field of view in radians. Call `draw` with absolute simulation time in seconds. A `false` return means no frame was presented; draw again on the next tick.
- Use `Display::headless(width, height).await` and `GpuRenderer::read_rgba()` for an SDR capture, or `Display::open(window, width, height).await` for a native surface. Pass an owned window handle such as an `Arc` accepted by wgpu. On the web, pass an `HtmlCanvasElement` and the requested HDR flag to `Display::open`.
- Supply vertices with finite positions, nonzero normals and RGBA8 colors. `assets::Model` reads a GLB with a single embedded buffer. `Primitive::append` expects indexed triangles, normals, UVs and tangents. Feed one or more `Geometry` values to `Stage::new`. Mesh zero creates the subject; `spawn(mesh, object)` returns a handle for `object(handle)`. Instances of a mesh share a single acceleration structure.
- `stage.sun`, `stage.sky`, `stage.wind` and `stage.view.quality` control the environment and render budget. `stage.resize(viewport)` updates output dimensions or internal resolution. Use `stage.view.invalidate()` after teleporting the camera.

`Stage` supports 64 rigid objects. Its temporal motion model follows the primary subject separately from the world. The wet-plane projection is centered on that subject, not on every instance. For a larger or articulated scene, use the lower-level API.

## Engine layers

Import the `strata_engine` facade rather than depending on subsystem crates individually.

| API | Responsibility |
| --- | --- |
| `math`, `spatial`, `visibility`, `temporal` | Vectors, transforms, wrapped coordinates, grid traversal, frustum culling, terrain LOD and reprojection |
| `world` | Height fields, erosion, shorelines, canopy, daylight scattering, sea spectra, surface waves and weather cells |
| `trace` | CPU and WGSL ray queries over a stackless, surface-area-heuristic triangle BVH |
| `render` | Assets, frame planning, terrain submission, material programs, wgpu and optical effects |
| `audio` | Finite-speed arrivals, moving emitters and receivers, wind, Doppler and shock fronts |

The renderer is **hybrid**, not a path tracer. Rasterization handles primary visibility. Local glossy reflections trace actual triangles in WGSL, without hardware ray-tracing extensions. A planar mirror handles water, a projected ray pass handles wet surfaces, and an amortized radiance probe covers distant reflections. A temporal volume integrates atmosphere and clouds. The final passes meter exposure, resolve motion and reconstruct the output. `GpuRenderer::frame_counts()` reports frame submissions, frames with tracing enabled and wet-plane dispatches, not individual ray counts.

### Custom rendering

Create a [Scene](crates/render/src/scene.rs) with persistent geometry, textures, acceleration data, shaders and optional overlay layers. Call `ViewState::prepare` to build a `Plan`, populate `Draws` for visible geometry, then pass a borrowed `Frame` to the `Renderer`. A CPU-only recorder can replace wgpu for tests; see [tests/stage.rs](tests/stage.rs).

For a custom shader program, also add `strata-engine` as a build dependency with the `compiler` feature. In `build.rs`, call `strata_engine::render::shaders::compile("src/shaders")`. Use `strata_engine::render::include_scene!()` in the client. The compiler joins WGSL files in filename order, validates the full program with Naga, derives per-entry-point binding masks and checks the global uniform layout.

Start with [the standard material](crates/render/src/standard/surface.wgsl). Supply `SceneData`, geometry and shadow vertices, surface and mirror fragments, and the environment hooks in that file. The engine owns the uniform prefix; `Shader::material_floats` includes padding in the client suffix. Keep resources in group zero. Additional texture slots are 34–36, 42 and 53–63. The hit buffers occupy 48–49. Use `Bvh::append` and `trace_from` for independent mesh roots, transforming world rays into each mesh's local coordinates.

### Browser runtime

The repository also exports `@strata/engine` as TypeScript source for bundlers such as Vite. For a local checkout use `npm install ../strata`. For a pinned release, use `npm install https://codeload.github.com/obliqueco/strata/tar.gz/COMMIT` with the same full Git SHA as Rust. When running Node tests against an installed copy, use a TypeScript loader such as `tsx/esm`; Node's built-in stripping excludes `node_modules`.

```ts
import { FixedStep, FrameLoop } from "@strata/engine";

const physics = new FixedStep(120);
const loop = new FrameLoop();
loop.start(renderer, () => "running", ({ elapsed }) => {
  const steps = physics.advance(elapsed);
  for (let i = 0; i < steps; i++) simulate(1 / physics.hz);
  draw(physics.fraction);
});
```

Implement the [RenderTarget](web/runtime.ts) methods for your binding. The host owns input and lifecycle; call `loop.stop()` on teardown. `Pacing` adjusts internal resolution using refresh intervals and available GPU timestamps. `Dynamics` validates typed-array access to an Emscripten model. `spatialPath` and `stereoRoom` provide HRTF, filtering, travel delay and room reflections.

`mipChains` produces layer-major RGBA8 levels ending when the shorter dimension reaches one. `packTerrain` packs each albedo, normal and ARM triplet in place: albedo RGB + AO, normal XY + roughness/metalness, and normal XY + scaled linear intensity + AO. `streamBc7` supports abortable uploads of optional 8192² gzip-compressed BC7 mip chains. Ordinary materials work without BC support.

## Development

Use Node.js 24 for the browser tests.

```sh
rustup target add wasm32-unknown-unknown
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked --workspace --target wasm32-unknown-unknown -- -D warnings
npm ci
npm run check
npm test
```

## License and provenance

[MIT](LICENSE). Strata was extracted from [Vector](https://github.com/obliqueco/flight). Its aircraft, missions, sounds, flight model and game assets are not bundled here.

Parts of the water, clouds, daylight and camera models are adapted from [Overclock.js](https://github.com/Cookiebubba/Overclock.js/tree/e2c84df5ef2264b46ee386291780b9ebbe94620a/engine/src) under its [MIT license](Overclock-LICENSE.txt). The generated wave spectrum and sky radiance lookup table are included. To regenerate them, place that revision at `../Overclock.js` and run `node tools/sea.mjs` and `node tools/daylight.mjs`. No sibling checkout is needed for normal builds.
