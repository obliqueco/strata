use super::*;

fn face(z: f32, id: u32) -> Triangle {
    Triangle::new(
        [Vec3::Z * z, Vec3::new(1., 0., z), Vec3::new(0., 1., z)],
        id,
    )
    .with_uvs([[0, 0], [65535, 0], [0, 65535]])
}

#[test]
fn independent_roots_share_storage_without_crossing_subtree_boundaries() {
    let mut group = Bvh::build([face(8., 1)]);
    assert!(group.append(Bvh::default()).is_none());
    let root = group
        .append(Bvh::build((1..18).map(|i| face(i as f32, i + 2))))
        .unwrap();
    let rear = group.append(Bvh::build([face(0.25, 42)])).unwrap();
    let pick = |root| {
        group
            .trace_from(root, Vec3::ZERO, Vec3::Z, 0.01..20.)
            .map(|h| h.triangle.material)
    };
    assert_eq!(pick(0), Some(1));
    assert_eq!(pick(root), Some(3));
    assert_eq!(pick(rear), Some(42));
    assert_eq!(pick(u32::MAX), None);
}

#[test]
fn closest_hit_is_double_sided_and_keeps_texture_coordinates() {
    let mesh = Bvh::build([face(2., 2), face(1., 1)]);
    let origin = Vec3::new(0.15, 0.42, 0.);
    let hit = mesh.trace(origin, Vec3::Z, 0.01..5.).unwrap();
    assert_eq!(hit.triangle.material, 1);
    assert_eq!(hit.distance, 1.);
    assert_eq!(hit.triangle.uv(hit.barycentric), Vec2::new(0.15, 0.42));
    let back = mesh
        .trace(origin + 3. * Vec3::Z, -Vec3::Z, 0.1..5.)
        .unwrap();
    assert_eq!(back.triangle.material, 2);
    assert_eq!(
        mesh.trace(origin, Vec3::Z, 1.001..5.)
            .unwrap()
            .triangle
            .material,
        2
    );
    assert!(mesh.trace(origin, Vec3::Z, 0.01..1.).is_none());
    assert!(mesh.trace(origin, Vec3::X, 0.01..5.).is_none());
    assert!(mesh.trace(Vec3::ZERO, Vec3::Z, 0.01..5.).is_some());
}

#[test]
fn invalid_and_coincident_primitives_cannot_break_traversal() {
    let empty = Bvh::build([Triangle::new([Vec3::ZERO; 3], 0), face(f32::NAN, 0)]);
    assert!(empty.trace(Vec3::ZERO, Vec3::Z, 0.01..10.).is_none());
    let mesh = Bvh::build((0..129).map(|i| face(1., i)));
    assert!(mesh.trace(Vec3::splat(0.1), Vec3::Z, 0.01..10.).is_some());
    assert!(
        mesh.trace(Vec3::splat(0.1), Vec3::ZERO, 0.01..10.)
            .is_none()
    );
    assert_eq!(size_of::<Node>(), 32);
    assert_eq!(size_of::<Triangle>(), 64);
    for (index, node) in mesh.nodes.iter().enumerate() {
        assert!(index < node.escape as usize && node.escape as usize <= mesh.nodes.len());
    }
}

#[test]
fn stackless_traversal_matches_brute_force() {
    let mut x = 0x12345u32;
    let mut sample = || {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        (x >> 8) as f32 / 8388608. - 1.
    };
    let mut point = || Vec3::new(sample(), sample(), sample());
    let triangles: Vec<_> = (0..512)
        .map(|id| {
            let p = point() * 3.;
            Triangle::new([p, p + point(), p + point()], id)
        })
        .collect();
    let bvh = Bvh::build(triangles.iter().copied());
    let mut hits = 0;
    for _ in 0..800 {
        let o = point() * 5.;
        let d = (point() - o).normalize();
        let nearest = triangles
            .iter()
            .filter_map(|tri| {
                tri.intersect(o, d, 0.03..8.)
                    .map(|(t, _)| (t, tri.material))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let result = bvh
            .trace(o, d, 0.03..8.)
            .map(|hit| (hit.distance, hit.triangle.material));
        assert_eq!(result, nearest);
        hits += usize::from(result.is_some());
    }
    assert!(hits > 300);
}
