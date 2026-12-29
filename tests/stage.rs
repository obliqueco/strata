use strata_engine::{
    math::Vec3,
    render::{
        Camera, Frame, Object, Renderer, Stage, Viewport,
        assets::{Geometry, Vertex},
        scene::TextureData,
        shaders,
    },
    world::terrain::HeightField,
};

#[derive(Default)]
struct Recorder {
    draws: Vec<(i32, u32)>,
    view: (u32, u32),
    resizes: usize,
    tracing: bool,
}

impl Renderer for Recorder {
    fn resize(&mut self, _: u32, _: u32, _: bool) {
        self.resizes += 1;
    }

    fn detail_layers(&self) -> u32 {
        0
    }

    fn render(&mut self, frame: Frame<'_>) -> bool {
        assert_eq!(frame.materials.len(), shaders::standard().material_floats);
        assert!(frame.materials.iter().all(|x| x.is_finite()));
        self.view = frame.plan.rendered;
        self.tracing = frame.plan.ray_tracing();
        self.draws = frame
            .draws
            .opaque
            .batches
            .iter()
            .map(|draw| (draw.base, draw.instances.start))
            .collect();
        true
    }
}

fn triangle(color: u8) -> Geometry {
    Geometry {
        vertices: [Vec3::NEG_X, Vec3::X, Vec3::Y]
            .into_iter()
            .map(|p| Vertex {
                pos: p.to_array(),
                normal: Vec3::Z.to_array(),
                color: [color, 90, 190, 255],
                ..Default::default()
            })
            .collect(),
        indices: vec![0, 1, 2],
    }
}

#[test]
fn an_independent_scene_can_share_meshes_and_switch_render_budgets() {
    let mut view = Viewport::new(1280, 720, false);
    let mut stage = Stage::new(
        view,
        HeightField::generate(|_| -6.),
        [triangle(231), triangle(38)],
        |scene| {
            assert_eq!(scene.acceleration.triangles().len(), 2);
            assert_ne!(
                scene.acceleration.triangles()[0].material,
                scene.acceleration.triangles()[1].material
            );
            assert!(scene.materials.terrain.valid() && scene.materials.model.valid());
            assert_ne!(scene.shader.bindings("surface") & (1 << 48), 0);
            assert_eq!(scene.shader.bindings("ground_surface") & (1 << 48), 0);
            Ok(Recorder::default())
        },
    )
    .unwrap();
    let camera = Camera::look_at(Vec3::new(0., 2., 10.), Vec3::ZERO, 1.);
    let right = stage
        .spawn(
            1,
            Object {
                position: Vec3::X * 2.,
                ..Default::default()
            },
        )
        .unwrap();
    stage
        .spawn(
            0,
            Object {
                position: Vec3::Z * 30.,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(stage.spawn(3, Object::default()).is_err());
    assert!(stage.draw(camera, 0.));
    assert_eq!(stage.renderer.draws, [(0, 0), (3, 1)]);
    assert!(stage.renderer.tracing);
    stage.object(right).unwrap().position = Vec3::X * 90.;
    stage.view.quality.ray_tracing = false;
    view.set_scale(0.75, false);
    stage.resize(view);
    assert!(stage.draw(camera, 1. / 60.));
    assert_eq!(stage.renderer.resizes, 0);
    assert_eq!(stage.renderer.view, (960, 540));
    assert!(!stage.renderer.tracing);
    assert_eq!(stage.renderer.draws, [(0, 0)]);
    stage.resize(Viewport::new(800, 600, false));
    assert_eq!(stage.renderer.resizes, 1);
}

#[test]
fn rectangular_mip_chains_stop_when_the_short_axis_reaches_one() {
    let valid = TextureData::rgba(&[0; 80], 4, 2, 2);
    assert_eq!(valid.levels(), 2);
    assert!(valid.valid());
    for data in [
        TextureData::rgba(&[0; 79], 4, 2, 2),
        TextureData::rgba(&[0; 81], 4, 2, 2),
        TextureData::rgba(&[], 0, 2, 1),
        TextureData::rgba(&[], 4, 2, 0),
    ] {
        assert!(!data.valid());
    }
}
