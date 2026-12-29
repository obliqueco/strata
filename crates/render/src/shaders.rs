#[derive(Clone, Copy)]
pub struct Shader {
    pub source: &'static str,
    pub stages: &'static [(&'static str, u64)],
    pub global_bytes: usize,
    pub material_floats: usize,
}

impl Shader {
    pub fn has(&self, name: &str) -> bool {
        self.stages.iter().any(|&(entry, _)| entry == name)
    }

    pub fn bindings(&self, name: &str) -> u64 {
        self.stages
            .iter()
            .find_map(|&(key, mask)| (key == name).then_some(mask))
            .unwrap_or_else(|| panic!("Unknown shader entry point: {name}"))
    }
}

#[cfg(feature = "compiler")]
pub use crate::compiler::compile;

#[macro_export]
macro_rules! include_scene {
    () => {{
        use $crate::shaders::Shader;
        const MATERIAL: Shader = include!(concat!(env!("OUT_DIR"), "/shader.rs"));
        const _: () = assert!(MATERIAL.global_bytes == $crate::view::GLOBAL_BYTES);
        MATERIAL
    }};
}

pub fn standard() -> Shader {
    crate::include_scene!()
}
