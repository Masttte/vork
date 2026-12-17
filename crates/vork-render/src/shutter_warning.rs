//! Cheap install diagnostics for the shared scene pose in each exposure stratum.
use std::collections::{BTreeMap, HashMap};

use glam::{Mat4, Vec2, Vec3};
use vork_scene::{LightShape, NodeKind};
use vork_time::Request;

use crate::{InstalledScene, buffers, constants, plan, values, warnings};

type Bounds = (Vec3, Vec3);

// A still or clip probes at most six frames. Cap both footprints and distinct
// phase evaluations per frame so this advisory stays cheap on large crowds.
const MAX_SUBJECTS: usize = 512;
const MAX_SHIFTED_GROUPS: usize = 8;

#[derive(Clone, Copy)]
enum Subject {
    Mesh(usize, Bounds),
    Light(usize),
}

impl Subject {
    fn node(self, scene: &InstalledScene) -> usize {
        match self {
            Self::Mesh(id, _) => scene.roots[id].node,
            Self::Light(slot) => scene.light_plan.nodes[slot],
        }
    }
}

impl InstalledScene {
    /// Run against this delivery's camera, time and budget, including when its
    /// installed geometry was reused. A failed probe never refuses a render.
    pub(crate) fn warn_shutter_copies(&self, profile_name: &str, requests: impl IntoIterator<Item = Request>) {
        let render = self.render();
        let animated_shutter = self.animation.has_shutter_animation();
        if render.motion_blur.is_none()
            || (!animated_shutter
                && render
                    .motion_blur
                    .as_ref()
                    .is_some_and(|blur| blur.shutter <= 0.))
        {
            return;
        }
        if !render.settings.pinhole_instant && !self.nodes.iter().any(|node| node.dynamic) {
            return;
        }
        let mut shutter_samples = animated_shutter.then(|| self.animation.samples());
        let mut worst = None;
        for request in requests {
            let Ok(time) = request.numeric() else {
                continue;
            };
            let render = if let Some(samples) = &mut shutter_samples {
                self.animation.sample_shutter(time, samples, render);
                samples.render.as_ref().unwrap_or(render)
            } else {
                render
            };
            let Some(shutter) = render
                .motion_blur
                .as_ref()
                .filter(|blur| blur.shutter.is_finite() && blur.shutter > 0.)
            else {
                continue;
            };
            if render.settings.pinhole_instant {
                warnings::dropped_once(
                    "previs_motion_blur",
                    serde_json::json!({"shutter": shutter.shutter}),
                    format!("{profile_name:?} draws a single instant, so motion blur is dropped; use std/final or std/path for motion blur."),
                );
                return;
            }
            let (copies, _) = plan::sampling_counts(render, true);
            let Ok(Some((name, required))) = self.estimate_shutter_copies(&request, shutter) else {
                continue;
            };
            if required >= f64::from(copies) * 1.5
                && worst
                    .as_ref()
                    .is_none_or(|&(_, _, previous)| required > previous)
            {
                worst = Some((name, copies, required));
            }
        }
        if let Some((name, copies, required)) = worst {
            let required = required.ceil() as u64;
            warnings::dropped_once(
                "motion_blur_copies",
                serde_json::json!({"node": name, "copies": copies, "samples": copies, "continuous_samples": required}),
                format!(
                    "motion blur on {name:?} will show about {copies} separate copies at {copies} samples; about {required} samples give a continuous streak, and the same count stops thin fast objects fading. For light trails, model the streak as an emissive ribbon along its path."
                ),
            );
        }
    }

    fn estimate_shutter_copies(
        &self,
        nominal: &Request,
        shutter: &vork_scene::MotionBlur,
    ) -> anyhow::Result<Option<(String, f64)>> {
        let camera = self.animation.camera_at_request(nominal, self.camera)?;
        let camera_moves = self.nodes[camera].dynamic;
        let subset = self.main_subset.as_ref();
        let mut groups = BTreeMap::<u32, Vec<Subject>>::new();
        let mut mesh_placements = HashMap::new();
        let mut subject_count = 0;
        let mut shifted_groups = 0;
        // Keep a deterministic prefix of eligible placements, and fold any
        // later material draws into the local bounds of already chosen copies.
        for (index, draw) in self.draws.iter().enumerate() {
            if !valid_bounds(draw.bounds)
                || self.compute.as_ref().is_some_and(|compute| compute.computed_draw(index))
            {
                continue;
            }
            let placements = draw.instances.clone().map(|id| id as usize);
            for id in placements.filter(|&id| subset.is_none_or(|subset| subset.objects[id])) {
                let root = &self.roots[id];
                if !camera_moves && !self.nodes[root.node].dynamic {
                    continue;
                }
                let placement = (root.node, root.placement_index(), draw.gltf_node.0);
                if let Some(&(offset, index)) = mesh_placements.get(&placement) {
                    if let Some(Subject::Mesh(_, bounds)) = groups.get_mut(&offset).and_then(|group| group.get_mut(index)) {
                        bounds.0 = bounds.0.min(draw.bounds.0);
                        bounds.1 = bounds.1.max(draw.bounds.1);
                    }
                    continue;
                }
                if subject_count == MAX_SUBJECTS {
                    continue;
                }
                let offset = if root.time_offset == 0. { 0 } else { root.time_offset.to_bits() };
                let subjects = match groups.entry(offset) {
                    std::collections::btree_map::Entry::Occupied(group) => group.into_mut(),
                    std::collections::btree_map::Entry::Vacant(group) => {
                        if offset != 0 {
                            if shifted_groups == MAX_SHIFTED_GROUPS {
                                continue;
                            }
                            shifted_groups += 1;
                        }
                        group.insert(Vec::new())
                    }
                };
                mesh_placements.insert(placement, (offset, subjects.len()));
                subjects.push(Subject::Mesh(id, draw.bounds));
                subject_count += 1;
            }
        }
        for (slot, &id) in self.light_plan.nodes.iter().enumerate() {
            if subject_count == MAX_SUBJECTS {
                break;
            }
            let node = &self.nodes[id];
            if (camera_moves || node.dynamic)
                && subset.is_none_or(|subset| subset.lights[slot])
                && matches!(&node.node.kind, NodeKind::Light { shape: LightShape::Point | LightShape::Spot, .. })
            {
                groups.entry(0).or_default().push(Subject::Light(slot));
                subject_count += 1;
            }
        }
        if groups.is_empty() {
            return Ok(None);
        }

        let requests = self.shutter_diagnostic_requests(nominal, shutter)?;
        let [width, height] = self.render().resolution;
        let film = Vec2::new(width as f32, height as f32) * 0.5;
        let mut samples = self.animation.samples();
        let mut sampled = values::sample_storage(&self.nodes);
        let mut worlds: Vec<_> = self.nodes.iter().map(|node| node.world).collect();
        let mut projections = [Mat4::IDENTITY; 5];
        let mut largest = None::<(Subject, f64)>;
        // Evaluate the camera on the delivery clock before sampling any
        // shifted object animation. An invalid probe skips this whole frame.
        groups.entry(0).or_default();
        let mut shifted_storage = (shifted_groups > 0).then(|| {
            (self.animation.samples(), values::sample_storage(&self.nodes), worlds.clone())
        });
        for (offset, subjects) in groups {
            let group = (offset != 0).then(|| {
                values::OffsetGroup::for_subjects(
                    self,
                    f32::from_bits(offset),
                    subjects.iter().map(|subject| subject.node(self)).collect(),
                    subjects.iter().filter_map(|subject| match subject {
                        Subject::Mesh(id, _) => self.roots[*id].imported_pose.map(|(asset, _)| asset),
                        Subject::Light(_) => None,
                    }).collect(),
                )
            });
            let mut previous = vec![None::<Footprint>; subjects.len()];
            for (index, request) in requests.iter().enumerate() {
                let mut poses = HashMap::new();
                let (samples, nodes, worlds) = if let Some(group) = &group {
                    let (samples, sampled, worlds) = shifted_storage.as_mut().unwrap();
                    group.sample(
                        self, request, request.numeric()?, samples, sampled, worlds, &mut poses,
                    )?;
                    (samples, values::SampledNodes::new(&self.nodes, sampled), worlds)
                } else {
                    values::sample_pose_inputs(
                        &self.nodes,
                        &self.assets,
                        &self.animation,
                        &self.targets,
                        request,
                        &mut samples,
                        &mut sampled,
                        &mut worlds,
                    )?;
                    if self.animation.absent(&samples, camera) {
                        return Ok(None);
                    }
                    if let Some(state) = sampled[camera].as_mut().and_then(|node| node.camera.as_mut()) {
                        values::sample_camera_inputs(state, &self.animation, &samples, request.numeric()?);
                    }
                    let nodes = values::SampledNodes::new(&self.nodes, &sampled);
                    let Some(projection) = values::try_camera_projection(&nodes[camera], self.render().camera_aspect())? else {
                        return Ok(None);
                    };
                    projections[index] = projection * values::node_view(camera, &nodes, &worlds)?;
                    if !projections[index].is_finite() {
                        return Ok(None);
                    }
                    (&mut samples, nodes, &mut worlds)
                };
                for (&subject, previous) in subjects.iter().zip(&mut previous) {
                    let footprint = self.shutter_footprint(
                        subject, samples, &nodes, worlds, &mut poses, projections[index], film,
                    );
                    if let (Some(before), Some(after)) = (*previous, footprint) {
                        let required =
                            before.sample_need(after, film) * (requests.len() - 1) as f64;
                        if required > 0. && largest.is_none_or(|(_, old)| required > old) {
                            largest = Some((subject, required));
                        }
                    }
                    *previous = footprint;
                }
            }
        }
        Ok(largest.map(|(subject, count)| {
            let name = &self.nodes[subject.node(self)].node.name;
            let name = match subject {
                Subject::Mesh(id, _) => self.roots[id]
                    .instance_index
                    .map_or_else(|| name.clone(), |index| format!("{name}[{index}]")),
                Subject::Light(_) => name.clone(),
            };
            (name, count)
        }))
    }

    fn shutter_footprint(
        &self,
        subject: Subject,
        samples: &crate::animation::Samples,
        nodes: &values::SampledNodes<'_>,
        worlds: &[Mat4],
        poses: &mut HashMap<usize, std::sync::Arc<crate::animation::Pose>>,
        projection: Mat4,
        film: Vec2,
    ) -> Option<Footprint> {
        let node = subject.node(self);
        let (model, bounds) = match subject {
            Subject::Mesh(id, bounds) => {
                let root = &self.roots[id];
                let (hidden, imported) = values::sampled_mesh_visibility(self, root, samples, nodes, worlds, poses);
                if hidden || buffers::node_visibility_mask(nodes, node) & imported & constants::RAY_CAMERA == 0 {
                    return None;
                }
                (root.world(worlds), bounds)
            }
            Subject::Light(slot) => {
                if self.animation.absent(samples, node) {
                    return None;
                }
                let light = self.light_plan.evaluate_one(slot, nodes, worlds, &self.links).ok()?;
                let half = Vec3::splat(light.camera_sphere_radius()?);
                (Mat4::from_translation(Vec3::from_slice(&light.position[..3])), (-half, half))
            }
        };
        Footprint::project(projection * model, bounds, film)
    }
}

fn valid_bounds((lo, hi): Bounds) -> bool {
    lo.is_finite() && hi.is_finite() && lo.cmple(hi).all()
}

#[derive(Clone, Copy)]
struct Footprint {
    center: Vec2,
    corners: [Vec2; 8],
    extremities: [Vec2; 6],
}

impl Footprint {
    fn project(matrix: Mat4, (lo, hi): Bounds, film: Vec2) -> Option<Self> {
        let project = |point: Vec3| {
            let clip = matrix * point.extend(1.);
            // Near-plane crossings make the projected extent unreliable.
            if !clip.is_finite() || clip.w <= 0. || clip.z < 0. || clip.z > clip.w {
                return None;
            }
            let pixel = Vec2::new(clip.x, clip.y) / clip.w * film;
            pixel.is_finite().then_some(pixel)
        };
        let midpoint = lo.lerp(hi, 0.5);
        let center = project(midpoint)?;
        let mut corners = [Vec2::ZERO; 8];
        for (index, corner) in corners.iter_mut().enumerate() {
            *corner = project(Vec3::new(
                if index & 1 == 0 { lo.x } else { hi.x },
                if index & 2 == 0 { lo.y } else { hi.y },
                if index & 4 == 0 { lo.z } else { hi.z },
            ))?;
        }
        let mut extremities = [center; 6];
        for axis in 0..3 {
            let mut point = midpoint;
            point[axis] = lo[axis];
            extremities[2 * axis] = project(point)?;
            point[axis] = hi[axis];
            extremities[2 * axis + 1] = project(point)?;
        }
        Some(Self { center, corners, extremities })
    }

    fn sample_need(self, next: Self, film: Vec2) -> f64 {
        let (lo, hi) = self.corners.iter().chain(&next.corners).fold(
            (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
            |(lo, hi), &corner| (lo.min(corner), hi.max(corner)),
        );
        if lo.cmpgt(film).any() || hi.cmplt(-film).any() {
            return 0.;
        }
        let delta = next.center - self.center;
        let mut required = delta.try_normalize().map_or(0., |direction| {
            delta.length() / self.mean_width(next, direction, direction)
        });
        for (before, after) in self.extremities.into_iter().zip(next.extremities) {
            let before = before - self.center;
            let after = after - next.center;
            let (Some(from), Some(to)) = (before.try_normalize(), after.try_normalize()) else {
                continue;
            };
            // A turning extremity moves along an arc. Using the chord's
            // direction for width would include the long axis of a turning bar.
            let travel = (to - from).length() * before.length().min(after.length());
            if travel > 0. {
                required = required.max(travel / self.mean_width(next, from.perp(), to.perp()));
            }
        }
        f64::from(required)
    }

    fn mean_width(self, next: Self, from: Vec2, to: Vec2) -> f32 {
        ((self.width(from) + next.width(to)) * 0.5).max(1.)
    }

    fn width(self, direction: Vec2) -> f32 {
        let (lo, hi) = self.corners
            .iter()
            .map(|corner| (*corner - self.center).dot(direction))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), n| (lo.min(n), hi.max(n)));
        hi - lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::{Value, json};

    fn warnings_for(scene: &Value, profile: &str) -> anyhow::Result<Vec<warnings::RenderWarning>> {
        let directory = tempfile::tempdir()?;
        let scene_path = directory.path().join("shutter.json");
        std::fs::write(&scene_path, serde_json::to_vec(scene)?)?;
        let collector = warnings::Collector::quiet();
        let _scope = collector.enter();
        let call = vork_scene::CallOverrides::resolve([("samples".to_owned(), json!(2))])?;
        crate::Renderer::check_with_overrides(&scene_path, &vork_scene::Profile::load(profile)?, false, &call)?;
        Ok(collector.snapshot())
    }

    #[test]
    fn invalid_calibration_at_shutter_endpoint_is_advisory() -> anyhow::Result<()> {
        let scene = json!({
            "version": 2,
            "render": {"resolution": [64, 64], "fps": 4, "duration": 0.5, "motion_blur": {"shutter": 1}},
            "programs": {"optics": {"source": r#"
                struct Inputs {};
                CameraRay camera(CameraContext ctx, Inputs i) {
                    CameraRay r;
                    r.origin = ctx.origin;
                    r.direction = normalize(ctx.forward + (2. * ctx.uv.x - 1.) * ctx.right
                        + (1. - 2. * ctx.uv.y) * ctx.up);
                    r.t_min = 0.1;
                    r.t_max = 100.;
                    return r;
                }
                CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                    CameraCalibration c;
                    c.screen = float4(1., 1., 0., 0.);
                    c.clip = float4(0.1, 100., 0., 1.);
                    if (focus == 3.125) c.clip.w = -1.;
                    c.aperture = float4(0., 3., 0., 0.);
                    c.shape = float4(1., 0., 0., 0.);
                    return c;
                }
            "#}},
            "nodes": [
                {"type": "camera", "name": "camera", "focus_object": "focus", "material": {"program": "optics"}},
                {"type": "node", "name": "focus", "translation": [0, 0, -3]},
                {"type": "mesh", "name": "subject", "geometry": {"std": "box"}, "translation": [0, 0, -3]}
            ],
            "animation": [{"tracks": [{
                "path": ["nodes", "focus", "translation"], "interpolation": "LINEAR",
                "keys": [[0, [0, 0, -3]], [1, [0, 0, -4]]]
            }]}]
        });
        // The focus distance hits 3.125 only at the probed shutter endpoint.
        // The nominal poses and both exposure midpoints have valid certificates.
        assert!(!warnings_for(&scene, "std/path")?.iter().any(|warning| warning.code == "motion_blur_copies"));
        Ok(())
    }

    #[test]
    fn bounds_work_for_distinct_instance_phases() -> anyhow::Result<()> {
        let mut offsets: Vec<_> = (0..4096).map(|phase| 1. + f64::from(phase) / 4096.).collect();
        // The only moving copy is beyond the prefix of distinct phases.
        *offsets.last_mut().unwrap() = 0.001;
        let mut scene = json!({
            "version": 2,
            "render": {"resolution": [480, 270], "fps": 4, "duration": 0.5, "motion_blur": {"shutter": 1}},
            "nodes": [
                {"type": "camera", "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 8}}},
                {"type": "mesh", "name": "crowd", "geometry": {"std": "box", "size": [0.015, 0.2, 0.2]},
                 "translation": [-2, 0, -4], "instances": {"attributes": {"time_offset": "phases"}}}
            ],
            "buffers": {"phases": {"type": "f32", "data": offsets}},
            "animation": [{"tracks": [{
                "path": ["nodes", "crowd", "translation"], "interpolation": "LINEAR",
                "keys": [[0, [-2, 0, -4]], [0.25, [2, 0, -4]]]
            }]}]
        });
        assert!(!warnings_for(&scene, "std/final")?.iter().any(|warning| warning.code == "motion_blur_copies"));

        // Moving the phase into the budget still evaluates its shifted track.
        let offsets = scene["buffers"]["phases"]["data"].as_array_mut().unwrap();
        let last = offsets.len() - 1;
        offsets.swap(0, last);
        let warnings = warnings_for(&scene, "std/final")?;
        let warning = warnings.iter().find(|warning| warning.code == "motion_blur_copies").unwrap();
        assert_eq!(warning.requested["node"], "crowd[0]");
        Ok(())
    }

    fn copies_for(scene: &Value, profile: &str) -> anyhow::Result<Option<Value>> {
        Ok(warnings_for(scene, profile)?.into_iter()
            .find(|warning| warning.code == "motion_blur_copies")
            .map(|warning| warning.requested))
    }

    #[test]
    fn root_scoped_shutter_warnings_only_count_included_meshes() -> anyhow::Result<()> {
        let mut scene = json!({
            "version": 2,
            "render": {"root": "view", "resolution": [480, 270], "fps": 4, "duration": 0.5,
                       "motion_blur": {"shutter": 1}},
            "nodes": [
                {"name": "outside", "children": [
                    {"type": "mesh", "name": "excluded", "geometry": {"std": "box", "size": [0.02, 0.2, 0.02]},
                     "translation": [-3, 0, -4]}
                ]},
                {"name": "view", "children": [
                    {"type": "camera", "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 8}}},
                    {"type": "mesh", "name": "included", "geometry": {"std": "box", "size": [0.02, 0.2, 0.02]},
                     "translation": [-3, 1, -4]}
                ]}
            ],
            "animation": [{"tracks": [{
                "path": ["nodes", "excluded", "translation"], "interpolation": "LINEAR",
                "keys": [[0, [-3, 0, -4]], [0.25, [3, 0, -4]]]
            }]}]
        });
        let only_excluded_moves = copies_for(&scene, "std/final")?;

        // The excluded instances come first and would fill the entire subject budget.
        scene["nodes"][0]["children"][0]["instances"] = json!({"attributes": {"TRANSLATION": "placements"}});
        scene["buffers"] = json!({"placements": {"type": "vec3", "data": vec![[0, 0, 0]; MAX_SUBJECTS]}});
        scene["animation"][0]["tracks"].as_array_mut().unwrap().push(json!({
            "path": ["nodes", "included", "translation"], "interpolation": "LINEAR",
            "keys": [[0, [-3, 1, -4]], [0.25, [3, 1, -4]]]
        }));
        let both_move = copies_for(&scene, "std/final")?;

        assert_eq!(only_excluded_moves, None);
        assert_eq!(both_move.as_ref().map(|warning| &warning["node"]), Some(&json!("included")));
        Ok(())
    }

    fn ortho_scene(subject: Value) -> Value {
        json!({
            "version": 2,
            "render": {"resolution": [480, 270], "fps": 4, "duration": 0.5, "motion_blur": {"shutter": 1}},
            "nodes": [
                {"type": "camera", "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 8}}},
                subject
            ]
        })
    }

    #[test]
    fn only_camera_visible_emitters_can_set_the_budget() -> anyhow::Result<()> {
        let mut scene = ortho_scene(json!({
            "type": "light", "name": "lamp", "shape": "point", "radius": 0.05, "energy": 30,
            "translation": [-3, 0, -4]
        }));
        scene["animation"] = json!([{"tracks": [{
            "path": ["nodes", "lamp", "translation"], "interpolation": "LINEAR",
            "keys": [[0, [-3, 0, -4]], [0.25, [3, 0, -4]]]
        }]}]);

        assert_eq!(copies_for(&scene, "std/path")?, None);
        scene["nodes"][1]["visible_camera"] = json!(true);
        let warning = copies_for(&scene, "std/path")?.unwrap();
        assert_eq!(warning["node"], "lamp");
        assert!(warning["continuous_samples"].as_u64().unwrap() > 15);
        Ok(())
    }

    #[test]
    fn animated_focal_length_moves_a_static_subject_in_screen_space() -> anyhow::Result<()> {
        let mut scene = ortho_scene(json!({
            "type": "mesh", "name": "subject", "geometry": {"std": "box", "size": [0.02, 0.2, 0.02]},
            "translation": [0.45, 0, -4]
        }));
        scene["nodes"][0]["material"] = json!("optics");
        scene["materials"] = json!({"optics": {"program": "std/camera", "inputs": {"lens": 15}}});
        assert_eq!(copies_for(&scene, "std/final")?, None);

        scene["animation"] = json!([{"tracks": [{
            "path": ["materials", "optics", "inputs", "lens"], "interpolation": "LINEAR",
            "keys": [[0, 15], [0.25, 140]]
        }]}]);
        let warning = copies_for(&scene, "std/final")?.unwrap();
        assert_eq!(warning["node"], "subject");
        assert!(warning["continuous_samples"].as_u64().unwrap() > 10);
        Ok(())
    }

    #[test]
    fn a_camera_without_a_projective_certificate_has_no_screen_space_estimate() -> anyhow::Result<()> {
        let mut scene = ortho_scene(json!({
            "type": "mesh", "name": "behind_camera", "geometry": {"std": "box", "size": [0.02, 0.2, 0.02]},
            "translation": [-0.5, 0, 0.5]
        }));
        scene["nodes"][0]["material"] = json!({"program": "custom"});
        scene["programs"] = json!({"custom": {"source": r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay r;
                r.origin = ctx.origin;
                r.direction = ctx.forward;
                r.t_min = 0.1;
                r.t_max = 100.;
                return r;
            }
        "#}});
        scene["animation"] = json!([{"tracks": [{
            "path": ["nodes", "behind_camera", "translation"], "interpolation": "LINEAR",
            "keys": [[0, [-0.5, 0, 0.5]], [0.25, [0.5, 0, 0.5]]]
        }]}]);
        assert_eq!(copies_for(&scene, "std/path")?, None);
        Ok(())
    }

    #[test]
    fn material_ranges_keep_one_footprint_per_rigid_copy() -> anyhow::Result<()> {
        let mut scene = ortho_scene(json!({
            "type": "mesh", "name": "panel", "geometry": "panel", "materials": ["first"],
            "translation": [-3, 0, -4]
        }));
        let mut vertices = Vec::new();
        let mut ranges = Vec::new();
        for strip in 0..8 {
            let x = strip as f32 / 8. - 0.5;
            let right = x + 0.125;
            ranges.push(json!({"start": vertices.len(), "count": 6, "material_index": strip % 2}));
            let a = [x, -0.4, 0.];
            let b = [right, -0.4, 0.];
            let c = [right, 0.4, 0.];
            let d = [x, 0.4, 0.];
            vertices.extend([a, b, c, a, c, d]);
        }
        scene["buffers"] = json!({"vertices": {"type": "vec3", "data": vertices}});
        scene["geometry"] = json!({"panel": {"attributes": {"POSITION": "vertices"}}});
        scene["materials"] = json!({"first": {"inputs": {}}, "second": {"inputs": {}}});
        scene["animation"] = json!([{"tracks": [{
            "path": ["nodes", "panel", "translation"], "interpolation": "LINEAR",
            "keys": [[0, [-3, 0, -4]], [0.25, [3, 0, -4]]]
        }]}]);
        let unsplit = copies_for(&scene, "std/final")?.unwrap();
        scene["geometry"]["panel"]["material_ranges"] = json!(ranges);
        scene["nodes"][1]["materials"] = json!(["first", "second"]);
        let split = copies_for(&scene, "std/final")?.unwrap();
        assert_eq!(unsplit, split);
        Ok(())
    }

    #[test]
    fn a_thin_bar_can_leave_copies_while_its_center_stays_fixed() -> anyhow::Result<()> {
        let mut scene = ortho_scene(json!({
            "type": "mesh", "name": "bar", "geometry": {"std": "box", "size": [3, 0.02, 0.02]},
            "translation": [0, 0, -4]
        }));
        assert_eq!(copies_for(&scene, "std/final")?, None);
        scene["animation"] = json!([{"tracks": [{
            "path": ["nodes", "bar", "rotation"], "interpolation": "LINEAR",
            "keys": [[0, [0, 0, 0, 1]], [0.25, [0, 0, 1, 0]]]
        }]}]);
        let warning = copies_for(&scene, "std/final")?.unwrap();
        assert_eq!(warning["node"], "bar");
        assert!(warning["continuous_samples"].as_u64().unwrap() > 20);
        Ok(())
    }

    #[test]
    fn travel_is_compared_with_width_in_the_direction_of_motion() {
        let film = Vec2::splat(100.);
        let half = Vec3::new(0.005, 0.25, 0.);
        let place = |x, y| {
            Footprint::project(
                Mat4::from_translation(Vec3::new(x, y, 0.5)),
                (-half, half),
                film,
            )
            .unwrap()
        };
        let start = place(0., 0.);
        assert!((start.sample_need(place(0.5, 0.), film) - 50.).abs() < 0.001);
        assert!((start.sample_need(place(0., 0.5), film) - 1.).abs() < 0.001);
        assert_eq!(start.sample_need(start, film), 0.);
        assert_eq!(place(2., 0.).sample_need(place(2.5, 0.), film), 0.);
    }
}
