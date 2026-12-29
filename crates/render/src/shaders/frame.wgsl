struct StormCell {
    bounds:vec4f,
    profile:vec4f,
}

struct Globals {
    vp: mat4x4f, model: mat4x4f,
    eye: vec4f, look: vec4f, right: vec4f, up: vec4f,
    previous_world: mat4x4f, previous_subject: mat4x4f, temporal: vec4f,
    cloud_size: vec2f, reflection_steps: f32, previous_cloud_width: f32,
    mirror_size: vec2f, mirror_shift: vec2f,
    sweep: vec2f, drift: vec2f, water: vec4f,
    region: vec2f, scenery_scale: f32, probe_stride: f32,
    probe_phase: f32, trace: f32, reserved: vec2f,
    sky:vec4f, storm:vec4f, bolt:vec4f, fallen:vec4f, rainfall:vec4f,
    front:vec4f, cells:array<StormCell,3>,
    flow:vec4f, shear:vec4f, advection:vec4f,
    key:vec4f, light:vec4f, ambient:vec4f, solar:vec4f,
    climb:array<vec4f,5>, sky_contrast:vec4f, sky_rise:vec4f, dome:array<vec4f,192>,
    exposure:f32, contrast:f32, saturation:f32, warmth:f32,
    bloom_strength:f32, vignette:f32, grain:f32, focus:f32, blur:f32, epic:f32,
    cloud_stride:f32, detail_layers:f32,
    swell:array<vec4f,32>,
    trace_region:vec4f, trace_target:vec4f,
    scene: SceneData,
}

@group(0) @binding(0) var<uniform> f: Globals;
