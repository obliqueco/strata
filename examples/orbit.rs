use std::{f32::consts::TAU, fs::File, io::BufWriter};
use strata_engine::{
    math::{Quat, Vec2, Vec3},
    render::{
        Camera, Display, GpuRenderer, Object, Stage,
        assets::{Geometry, Vertex},
    },
    spatial::noise,
    world::{daylight::Daylight, terrain::HeightField},
};

fn ring(radius: f32, tube: f32, color: [u8; 4]) -> Geometry {
    let mut mesh = Geometry::default();
    for i in 0..128 {
        let (s, c) = (TAU * i as f32 / 128.).sin_cos();
        let radial = Vec3::new(c, s, 0.);
        for j in 0..24 {
            let (v, u) = (TAU * j as f32 / 24.).sin_cos();
            let normal = u * radial + v * Vec3::Z;
            let position = radial * radius + normal * tube;
            mesh.vertices.push(Vertex {
                pos: position.to_array(),
                normal: normal.to_array(),
                color,
                ..Default::default()
            });
            let index = |i: u32, j: u32| (i % 128) * 24 + j % 24;
            let [a, b, c, d] = [
                index(i, j),
                index(i + 1, j),
                index(i, j + 1),
                index(i + 1, j + 1),
            ];
            mesh.indices.extend([a, b, c, c, b, d]);
        }
    }
    mesh
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .unwrap_or_else(|| "orbit.png".into());
    let display = pollster::block_on(Display::headless(1440, 810))?;
    let view = display.viewport();
    let meshes = [
        ring(2.82, 0.135, [245, 163, 55, 255]),
        ring(2.42, 0.19, [97, 181, 222, 255]),
        ring(1.85, 0.25, [240, 225, 185, 255]),
        ring(1.08, 0.34, [238, 74, 21, 255]),
    ];
    let elevation = HeightField::generate(|p| {
        let islands =
            noise(p, 6) + 0.31 * noise(p, 19) + 0.16 * noise(p, 67) + 0.066 * noise(p, 194);
        let coast = (p.length() - 680.).max(0.) * 0.42;
        ((islands - 0.14) * 770.).min(coast - 22.).max(-100.)
    });
    let mut stage = Stage::new(view, elevation, meshes, |scene| {
        GpuRenderer::new(display, scene)
    })?;
    stage.sun = Daylight::at(0.105);
    stage.wind = Vec2::new(4., 1.);
    let centre = Vec3::Y * 4.65;
    let gold = Object {
        position: centre,
        rotation: Quat::from_rotation_y(0.21),
        metalness: 0.94,
        roughness: 0.14,
        ..Default::default()
    };
    *stage.subject() = gold;
    stage.spawn(
        1,
        Object {
            rotation: Quat::from_rotation_x(1.12),
            roughness: 0.21,
            ..gold
        },
    )?;
    stage.spawn(
        2,
        Object {
            rotation: Quat::from_rotation_y(-0.94),
            roughness: 0.1,
            ..gold
        },
    )?;
    stage.spawn(
        3,
        Object {
            rotation: Quat::from_rotation_z(0.57) * Quat::from_rotation_x(-0.51),
            metalness: 0.72,
            ..gold
        },
    )?;
    let camera = Camera::look_at(
        Vec3::new(5.2, 6.35, 11.8),
        centre - Vec3::Y * 0.23,
        35_f32.to_radians(),
    );
    for frame in 0..16 {
        assert!(stage.draw(camera, frame as f32 / 60.));
    }
    let counts = stage.renderer.frame_counts();
    assert_eq!((counts.submitted, counts.tracing_enabled), (16, 16));
    let pixels = stage.renderer.read_rgba()?;
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[0].abs_diff(p[2]) > 25)
    );
    let mut output =
        png::Encoder::new(BufWriter::new(File::create(path)?), view.width, view.height);
    output.set_color(png::ColorType::Rgba);
    output.set_depth(png::BitDepth::Eight);
    output.write_header()?.write_image_data(&pixels)?;
    Ok(())
}
