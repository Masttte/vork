use super::*;

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn studio_contact_shadows_cover_partial_msaa_receivers() -> Result<()> {
    use serde_json::json;

    let renderer = crate::test_renderer()?;
    let readback = ReadbackOutputs {
        float: FloatOutputs {
            color: true,
            depth: true,
            ..FloatOutputs::NONE
        },
        ..ReadbackOutputs::default()
    };
    let render_grid = |portrait: bool, custom: bool, preview: bool, fused: bool, strength: f32, key_direction: [f32; 3], near_plane: bool, weak_caster: Option<bool>| -> Result<FrameOutput> {
        // At column 32 the receiver covers the right half of each pixel.
        // The nearer rectangle lies in the path of the camera-relative key
        // and covers only the right half of column 40. Sample zero misses
        // both silhouettes. A nearer noncaster fills the other half of column 40.
        // Sample positions follow Vulkan's standard 4x sample locations.
        // Binary-exact clip distances put the blocker at device depth zero.
        let blocker_z = if near_plane { 0.5 } else { 0.65 };
        let near = if near_plane { 4.5 } else { 1. };
        let mut fixture = json!({
            "version": 2,
            "render": {"resolution": [64,64], "settings": {
                "integrator": "raster", "samples": 4, "fast_gi": null,
                "reflections": "environment"
            }},
            "nodes": [
                {"name":"camera","type":"camera","translation":[0,0,5],
                 "material":{"program":"std/camera","inputs":{
                     "projection":"ortho","ortho_scale":4,"clip_start":near,"clip_end":(near+8.)
                 }}},
                {"name":"receiver","type":"mesh","geometry":"receiver","pass_index":11},
                {"name":"noncaster","type":"mesh","geometry":"blocker","translation":[-0.03125,0,0.1],"visible_shadow":false},
                {"name":"blocker","type":"mesh","geometry":"blocker","pass_index":12}
            ],
            "geometry": {
                "receiver":{"attributes":{"POSITION":"receiver"},"indices":"triangles"},
                "blocker":{"attributes":{"POSITION":"blocker"},"indices":"triangles"}
            },
            "buffers": {
                "triangles":{"type":"u32","data":[0,1,2,0,2,3]},
                "receiver":{"type":"vec3","data":[[0.03125,-1,0],[1.5,-1,0],[1.5,1,0],[0.03125,1,0]]},
                "blocker":{"type":"vec3","data":[[0.53125,-1,blocker_z],[0.5625,-1,blocker_z],[0.5625,1,blocker_z],[0.53125,1,blocker_z]]}
            }
        });
        if portrait {
            fixture["nodes"][3]["translation"] = json!([-0.25, 0, 0]);
            fixture["nodes"][2]["translation"] = json!([-0.28125, 0, 0.1]);
        }
        if custom {
            fixture["nodes"][0]["material"] = json!({"program":"fixed"});
            fixture["programs"] = json!({"fixed":{"source":r#"
                struct Inputs {};
                CameraRay camera(CameraContext ctx, Inputs i) {
                    CameraRay r;
                    r.origin = ctx.origin + (ctx.uv.x-.5)*ctx.right + (2.-4.*ctx.uv.y)*ctx.up;
                    r.direction = ctx.forward;
                    r.t_min = 1.;
                    r.t_max = 9.;
                    return r;
                }
                CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                    CameraCalibration c;
                    c.screen = float4(2., .5, 0., 0.);
                    c.clip = float4(1., 9., 1., 1.);
                    return c;
                }
            "#}});
        }
        if let Some(casts) = weak_caster {
            fixture["nodes"].as_array_mut().unwrap().push(json!({
                "name":"weak","type":"mesh","geometry":"blocker",
                "translation":[-0.375,0,-0.48],"visible_shadow":casts
            }));
        }
        let mut scene: Scene = vork_scene::v2::from_test_value(fixture)?;
        if portrait {
            scene.render.preview_film = preview.then_some(if custom { [64, 128] } else { [32, 128] });
            scene.render.resolution = [16, 32];
        }
        scene.render.settings.object_grey = true;
        scene.render.settings.clay_albedo = 0.5;
        scene.render.settings.base_color_emission = true;
        scene.render.settings.studio_clay = Some(vork_scene::v2::profile::StudioRig {
            key_direction,
            fill_direction: [0., 0., 1.],
            key_weight: 0.,
            fill_weight: 0.,
            ambient: 1.,
            background: [0.; 3],
            contact_radius: 0.45,
            contact_strength: strength,
        });
        let installed = renderer.install_with_options(
            scene,
            std::path::Path::new("."),
            InstallOptions {
                variants: VariantCompile::Inline,
                test_msaa4: true,
                test_standalone_controls: !fused,
                readback,
                ..Default::default()
            },
        )?;
        assert_eq!(installed.pipelines.raster_samples, 4);
        let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        assert_eq!(
            slot.view
                .steps
                .iter()
                .any(|s| s.pass == crate::graph::Pass::Controls),
            !fused
        );
        slot.submit_outputs(&installed, &renderer, 0., readback)?;
        slot.collect(&renderer)
    };
    let render = |fused, strength, key, near, weak| render_grid(false, false, false, fused, strength, key, near, weak);
    let key = [1., 0., 0.6];
    let unshadowed = render(false, 0., key, false, None)?;
    let standalone = render(false, 1., key, false, None)?;
    let fused = render(true, 1., key, false, None)?;
    let pixel = 32 * 64 + 32;
    let red = |frame: &FrameOutput, pixel: usize| frame.linear_rgba.as_ref().unwrap()[pixel][0];
    let reference = red(&unshadowed, pixel);
    assert!(
        reference > 0. && reference < red(&unshadowed, pixel + 1),
        "receiver is not partly covered"
    );
    let expected = red(&standalone, pixel);
    let actual = red(&fused, pixel);
    assert!(
        expected < reference - 0.01,
        "standalone did not shadow the edge: {expected} vs {reference}"
    );
    println!("4x silhouette red: fused {actual}, standalone {expected}, unshadowed {reference}");
    assert!(
        (actual - expected).abs() < 0.001,
        "fused {actual}, standalone {expected}, unshadowed {reference}"
    );
    crate::test_linear::assert_linear_eq(
        fused.linear_rgba.as_ref().unwrap(),
        standalone.linear_rgba.as_ref().unwrap(),
    );
    // Column 34 now crosses the soft depth ramp before the stronger caster at
    // column 40. Enabling that extra caster must never brighten the receiver.
    let without = render(true, 1., key, false, Some(false))?;
    let with = render(true, 1., key, false, Some(true))?;
    for y in 20..44 {
        let i = y * 64 + 32;
        assert!(red(&with, i) <= red(&without, i) + 0.0001,
            "weak caster erased the stronger shadow at row {y}");
    }
    // A perfectly tangent key has zero cosine at its centre. Only rays
    // drawn from a disk with nonzero spread can shadow the receiver.
    for (description, key, near_plane) in [
        ("parallel key", [0.22, 0.12, 0.], false),
        ("near-plane caster", key, true),
    ] {
        let lit = render(true, 0., key, near_plane, None)?;
        let shadow = render(true, 1., key, near_plane, None)?;
        let strongest = (20..44).flat_map(|y| (33..40).map(move |x| y * 64 + x))
            .map(|i| red(&lit, i) - red(&shadow, i)).fold(0_f32, f32::max);
        assert!(strongest > 0.001, "{description}: maximum receiver shadow {strongest}");
    }
    // A quarter-scale portrait hits the 16-column floor. The 4 m
    // vertical span still gives 1.8 m reach. Move the blocker inside the
    // 1 m wide film, keeping the key nearly tangent to the receiver.
    let preview = |strength| render_grid(true, false, true, true, strength, [1., 0., 0.12], false, None);
    let lit = preview(0.)?;
    let shadow = preview(1.)?;
    let strongest = (12..20).flat_map(|y| (8..12).map(move |x| y * 16 + x))
        .map(|i| red(&lit, i) - red(&shadow, i)).fold(0_f32, f32::max);
    assert!(strongest > 0., "portrait preview lost contact shadow");
    // The same projected rectangle on a 1:2 film has non-square pixels.
    // A proportional preview must reproduce the native grid, including
    // its horizontal 1/16 m spacing and 0.9 m reach.
    let fixed = |preview| render_grid(true, true, preview, true, 1., [1., 0., 0.12], false, None);
    let native = fixed(false)?;
    let reduced = fixed(true)?;
    crate::test_linear::assert_linear_eq(
        native.linear_rgba.as_ref().unwrap(),
        reduced.linear_rgba.as_ref().unwrap(),
    );
    Ok(())
}
