pub fn compile(directory: &str) {
    use naga::{
        TypeInner,
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    use std::{env, fs, path::PathBuf};

    println!("cargo:rerun-if-changed={directory}");
    let mut files: Vec<_> = fs::read_dir(directory)
        .expect("material shader directory")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wgsl"))
        .collect();
    files.sort();
    let mut materials = String::new();
    for path in files {
        materials.push_str(&fs::read_to_string(path).expect("material shader"));
        materials.push('\n');
    }
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let text = outdoor(&materials);
    fs::write(output.join("scene.wgsl"), &text).unwrap();
    let module =
        wgsl::parse_str(&text).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&text)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&text)));
    let mut stages = Vec::new();
    for (i, entry) in module.entry_points.iter().enumerate() {
        let uses = info.get_entry_point(i);
        let mut mask = 0u64;
        for (id, var) in module.global_variables.iter() {
            if let Some(binding) = &var.binding
                && !uses[id].is_empty()
            {
                assert_eq!(binding.group, 0, "outdoor bindings use group zero");
                assert!(binding.binding < 64);
                mask |= 1 << binding.binding;
            }
        }
        stages.push((&entry.name, mask));
    }
    let globals = module
        .global_variables
        .iter()
        .find_map(|(_, var)| (var.name.as_deref() == Some("f")).then_some(var.ty))
        .unwrap();
    let TypeInner::Struct { members, span } = &module.types[globals].inner else {
        panic!("globals must be a struct")
    };
    let scene = members.last().unwrap();
    assert_eq!(scene.name.as_deref(), Some("scene"));
    let header = scene.offset;
    let floats = (*span - scene.offset) / 4;
    fs::write(output.join("shader.rs"),format!(
        r#"Shader{{global_bytes:{header},source:include_str!("scene.wgsl"),stages:&{stages:?},material_floats:{floats}}}"#
    )).unwrap();
}

pub fn outdoor(materials: &str) -> String {
    [
        include_str!("shaders/frame.wgsl"),
        strata_trace::WGSL,
        include_str!("shaders/material.wgsl"),
        include_str!("shaders/atmosphere.wgsl"),
        include_str!("shaders/ocean.wgsl"),
        include_str!("shaders/landscape.wgsl"),
        include_str!("shaders/precipitation.wgsl"),
        include_str!("shaders/forest.wgsl"),
        include_str!("shaders/rocks.wgsl"),
        materials,
        include_str!("shaders/surf.wgsl"),
        include_str!("shaders/water.wgsl"),
        include_str!("shaders/weather.wgsl"),
        include_str!("shaders/cloud_noise.wgsl"),
        include_str!("shaders/reflections.wgsl"),
        include_str!("shaders/optics.wgsl"),
        include_str!("shaders/lens.wgsl"),
    ]
    .join("\n")
}
