//! Gaussian point assets and GPU packing. Traversal only consumes these packed
//! attributes; parsing, shape mathematics and radiance remain shared modules.
use crate::*;
use vork_splat::{Cloud, Metadata};
use std::{collections::BTreeMap, io::BufReader};

/// The radiance program the importer binds to a capture's SH attributes.
pub(crate) const PROGRAM: &str = "std/gaussian";

pub(crate) fn is_file(path: impl AsRef<Path>) -> bool {
    path.as_ref().extension().is_some_and(|e| e.eq_ignore_ascii_case("ply") || e.eq_ignore_ascii_case("spz"))
}
pub(crate) fn present(scene: &Scene) -> bool {
    fn visit(nodes: &[Node]) -> bool {
        nodes.iter().any(|node|matches!(&node.kind,NodeKind::Asset {file,..} if is_file(file)) || visit(&node.children))
    }
    visit(&scene.nodes)
}
pub(crate) fn inspect(path: &Path) -> Result<Metadata> {
    inspect_in(path, &Default::default())
}
pub(crate) fn inspect_in(path: &Path, inputs: &crate::asset_revision::SourceFiles) -> Result<Metadata> {
    let file = BufReader::new(inputs.source(path).open_regular().with_context(|| format!("open Gaussian splat {}", path.display()))?);
    if path.extension().is_some_and(|e|e.eq_ignore_ascii_case("spz")) {vork_splat::inspect_spz(file)} else {vork_splat::inspect_ply(file)}
}
pub(crate) fn read(path: &Path, available: u64) -> Result<Cloud> {
    read_in(path, &Default::default(), available)
}
pub(crate) fn read_in(path: &Path, inputs: &crate::asset_revision::SourceFiles, available: u64) -> Result<Cloud> {
    let file = BufReader::new(inputs.source(path).open_regular()?);
    if path.extension().is_some_and(|e|e.eq_ignore_ascii_case("spz")) {vork_splat::read_spz(file,available)} else {vork_splat::read_ply(file,available)}
}

pub(crate) fn material_capabilities(capabilities: &vork_slang::ProgramCapabilities) -> Result<()> {
    ensure!(!capabilities.spatial_subsurface,"Gaussian splats have no solid interior for subsurface scattering; use a triangle mesh or a thin-walled surface material");
    ensure!(!capabilities.hair,"Gaussian splats do not carry fibre geometry; use curves for hair materials");
    ensure!(!capabilities.lit,"Gaussian splats do not support lit callbacks; replace the surface material instead");
    Ok(())
}

fn chunk_size(device: &wgpu::Device, metadata: &Metadata) -> Result<u32> {
    let limits=device.limits();let stride=48+12*metadata.coefficient_count() as u64;
    let count=(limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)/stride)
        .min(u64::from(limits.max_blas_primitive_count)) as u32;
    ensure!(count>0,"Gaussian splat attributes exceed the device storage limit; use a device with larger storage bindings");
    Ok(count)
}
fn native_sizes<A: wgpu::hal::Api>(device: &wgpu::Device,bounds:&wgpu::Buffer,count:u32) -> Option<wgpu::hal::AccelerationStructureBuildSizes> {
    use wgpu::hal::Device as _;
    let native=unsafe {device.as_hal::<A>()}?;
    // A size query reads no buffer contents, offsets or lengths, but Metal's
    // geometry descriptor must still name a buffer (Vulkan ignores it). `bounds`
    // is any live buffer, as in wgpu-core's own size query inside `create_blas`.
    // These are exactly the flags/count used by upload.
    let bounds=unsafe {bounds.as_hal::<A>()}?;
    let entries=wgpu::hal::AccelerationStructureEntries::<A::Buffer>::AABBs(vec![wgpu::hal::AccelerationStructureAABBs {
        buffer:Some(&*bounds),offset:0,count,stride:24,flags:wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
    }]);
    Some(unsafe {native.get_acceleration_structure_build_sizes(&wgpu::hal::GetAccelerationStructureBuildSizesDescriptor {
        entries:&entries,flags:wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
    })})
}
fn sizes(device: &wgpu::Device,bounds:&wgpu::Buffer,count:u32) -> Result<wgpu::hal::AccelerationStructureBuildSizes> {
    #[cfg(any(target_os="linux",target_os="windows"))]
    if let Some(sizes)=native_sizes::<wgpu::hal::api::Vulkan>(device,bounds,count) {return Ok(sizes);}
    #[cfg(target_os="macos")]
    if let Some(sizes)=native_sizes::<wgpu::hal::api::Metal>(device,bounds,count) {return Ok(sizes);}
    // The existing CPU validation backend records the same AABB build without
    // opening a GPU driver. Its sizes describe validation storage only.
    if let Some(sizes)=native_sizes::<wgpu::hal::api::Noop>(device,bounds,count) {return Ok(sizes);}
    anyhow::bail!("Gaussian splats require native ray queries; use a Vulkan or Metal ray-tracing device")
}
/// One box of storage, the buffer that admission's size queries name.
fn size_query_bounds(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {label:Some("Gaussian size query"),size:24,
        usage:wgpu::BufferUsages::BLAS_INPUT,mapped_at_creation:false})
}
fn admit(r: &Renderer, metadata: impl Iterator<Item=Metadata>) -> Result<()> {
    let mut attributes=0u64;let mut acceleration=0u64;let mut transient=0u64;
    let bounds=size_query_bounds(&r.device);
    for m in metadata {
        // One packed alignment word and one stable point-identity word per row.
        attributes+=m.attribute_bytes()+u64::from(m.count)*8;
        let chunk=chunk_size(&r.device,&m)?;
        for first in (0..m.count).step_by(chunk as usize) {
            let count=(m.count-first).min(chunk);let sizes=sizes(&r.device,&bounds,count)?;
            acceleration+=sizes.acceleration_structure_size;
            transient=transient.max(sizes.build_scratch_size+u64::from(count)*24);
        }
    }
    let required=attributes+acceleration+transient;
    let available=residency::camera_budget(&r.device,r.device_memory,None).0;
    ensure!(required<=available,"Gaussian splats need {required} device bytes ({attributes} attributes, {acceleration} acceleration, {transient} build storage); only {available} available; use a device with more memory or a smaller capture");
    Ok(())
}

/// Bind the imported radiance as an ordinary program before material planning.
/// The generated names are installation-local, never a second authored surface.
pub(crate) fn prepare(r: &Renderer, scene: &mut Scene, base: &Path) -> Result<()> {
    if scene.render.settings.approximate_path_looks && !scene.render.settings.integrator.is_path() {
        if !present(scene) { return Ok(()); }
        let available = residency::camera_budget(&r.device, r.device_memory, None).0;
        return prepare_proxies(scene, base, available);
    }
    fn visit(nodes: &mut [Node], materials: &mut BTreeMap<String,vork_scene::v2::Material>, base: &Path,
        inputs: &crate::asset_revision::SourceFiles, seen: &mut BTreeMap<PathBuf,Metadata>) -> Result<()> {
        for node in nodes {
            if let NodeKind::Asset {file,materials: bindings,nodes: overrides}=&mut node.kind {
                if is_file(&*file) {
                    ensure!(overrides.is_empty(),"Gaussian splat assets have no imported nodes; transform the asset node instead");
                    let path=base.join(&*file);
                    if !seen.contains_key(&path) {seen.insert(path.clone(),inspect_in(&path, inputs)?);}
                    let metadata=&seen[&path];
                    if install::splat_material(bindings)?.is_none() {
                        let mut name=String::from("Gaussian radiance");
                        while materials.contains_key(&name) {name.push('_');}
                        let mut material: vork_scene::v2::Material=serde_json::from_value(serde_json::json!({"program":PROGRAM}))?;
                        for degree in 0..=3 {for coefficient in 0..=2*degree {
                            // Higher bands of a lower-degree expansion are zero.
                            // Express that through the ordinary binding factor,
                            // without adding fabricated columns to point storage.
                            let present=degree<=metadata.degree;
                            material.inputs.insert(format!("sh_{degree}_{coefficient}"),vork_scene::v2::Input::Attribute(vork_scene::v2::AttributeBinding {
                                attribute:if present {vork_splat::sh_attribute(degree,coefficient)} else {vork_splat::sh_attribute(0,0)},
                                channel:None,factor:(!present).then_some(vork_scene::v2::Factor::Number(0.)),
                            }));
                        }}
                        materials.insert(name.clone(),material);bindings.insert("*".into(),name);
                    }
                }
            }
            visit(&mut node.children,materials,base,inputs,seen)?;
        }
        Ok(())
    }
    let inputs = crate::asset_revision::SourceFiles::for_scene(scene);
    let mut seen=BTreeMap::new();
    let fields = scene.fields_mut();
    visit(&mut fields.nodes,&mut fields.materials,base,&inputs,&mut seen)?;
    if !seen.is_empty() {
        ensure!(r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),"Gaussian splats require native ray queries; use a ray-tracing-capable device");
        // Device admission precedes payload decompression and shader compilation.
        admit(r,seen.into_values())?;
    }
    Ok(())
}

/// A single octahedron mesh covers every Gaussian. Keep each capture's position,
/// orientation, axes and bound material columns on instances of that mesh.
fn prepare_proxies(scene: &mut Scene, base: &Path, available: u64) -> Result<()> {
    use vork_scene::v2::{Buffer, BufferType, Instances};
    fn unique<T>(table: &BTreeMap<String, T>, mut name: String) -> String {
        while table.contains_key(&name) { name.push('_'); }
        name
    }
    fn column(fields: &mut vork_scene::v2::SceneFields, name: String, element_type: BufferType,
        words: Vec<u32>) -> Result<String> {
        let name = unique(&fields.buffers, name);
        let count = u32::try_from(words.len() / element_type.width())?;
        fields.buffers.insert(name.clone(), Buffer {element_type, data: None, file: None,
            grid: None, dims: None, offset: 0, count: Some(count)});
        fields.generated_buffer_words.insert(name.clone(), words.into());
        Ok(name)
    }

    fn floats<const N: usize>(rows: impl IntoIterator<Item = [f32; N]>) -> Vec<u32> {
        rows.into_iter().flatten().map(f32::to_bits).collect()
    }

    fn default_material(fields: &mut vork_scene::v2::SceneFields, name: &str, attribute: &str) -> Result<()> {
        if !fields.materials.contains_key(name) {
            fields.materials.insert(name.into(), serde_json::from_value(serde_json::json!({
                "inputs":{"base_color":{"attribute":attribute}, "specular_weight":0}
            }))?);
        }
        Ok(())
    }

    type Capture = (Metadata, Instances);
    fn visit(nodes: &mut [Node], fields: &mut vork_scene::v2::SceneFields,
        captures: &mut BTreeMap<PathBuf, Capture>, mesh: &str, default: &str,
        color_attribute: &str, requested: &[String], base: &Path, inputs: &crate::asset_revision::SourceFiles, available: u64) -> Result<()> {
        for node in nodes {
            if let NodeKind::Asset {file, materials, nodes: overrides} = &node.kind && is_file(file) {
                ensure!(overrides.is_empty(), "Gaussian splat assets have no imported nodes; transform the asset node instead");
                let material = match install::splat_material(materials)? {
                    Some(name) => name,
                    None => {
                        default_material(fields, default, color_attribute)?;
                        default.into()
                    }
                };
                let path = base.join(file);
                if let std::collections::btree_map::Entry::Vacant(entry) = captures.entry(path.clone()) {
                    let cloud = read_in(&path, inputs, available)?;
                    let prefix = format!("{mesh} capture {}", fields.generated_buffer_words.len());
                    let position = column(fields, format!("{prefix} positions"), BufferType::Vec3, floats(cloud.positions))?;
                    let scale = column(fields, format!("{prefix} scales"), BufferType::Vec3, floats(cloud.scales))?;
                    let rotation = column(fields, format!("{prefix} rotations"), BufferType::Vec4, floats(cloud.rotations))?;
                    let color = column(fields, format!("{prefix} colours"), BufferType::Vec3,
                        floats(cloud.harmonics[0].iter().map(|rgb| rgb.map(|c| (0.5 + 0.2820948 * c).max(0.)))))?;
                    let mut attributes: BTreeMap<String, String> = [
                        ("TRANSLATION".into(), position), ("SCALE".into(), scale.clone()),
                        ("ROTATION".into(), rotation.clone()), (color_attribute.into(), color)
                    ].into();
                    for (attr, buffer) in [(vork_splat::SCALE, scale), (vork_splat::ROTATION, rotation)] {
                        if requested.iter().any(|a| a == attr) { attributes.insert(attr.into(), buffer); }
                    }
                    if requested.iter().any(|a| a == vork_splat::OPACITY) {
                        let opacity = column(fields, format!("{prefix} opacity"), BufferType::F32,
                            cloud.opacities.into_iter().map(f32::to_bits).collect())?;
                        attributes.insert(vork_splat::OPACITY.into(), opacity);
                    }
                    for degree in 0..=cloud.metadata.degree {
                        for coefficient in 0..=2*degree {
                            let name = vork_splat::sh_attribute(degree, coefficient);
                            if requested.contains(&name) {
                                let colors = &cloud.harmonics[usize::from(degree).pow(2) + usize::from(coefficient)];
                                let buffer = column(fields, format!("{prefix} {name}"), BufferType::Vec3, floats(colors.iter().copied()))?;
                                attributes.insert(name, buffer);
                            }
                        }
                    }
                    entry.insert((cloud.metadata, Instances { attributes, ..Default::default() }));
                }
                let (metadata, instances) = &captures[&path];
                if material != default {
                    for input in fields.materials[&material].inputs.values() {
                        if let Some(binding) = input.attribute_binding() {
                            attribute(metadata, &binding.attribute).with_context(|| format!("material {material} on Gaussian asset {file:?}"))?;
                        }
                    }
                }
                node.kind = NodeKind::Mesh {geometry: mesh.into(), materials: vec![material],
                    instances: Some(instances.clone()), skin: None, morph_weights: Default::default()};
            }
            visit(&mut node.children, fields, captures, mesh, default, color_attribute, requested, base, inputs, available)?;
        }
        Ok(())
    }

    let inputs = &crate::asset_revision::SourceFiles::for_scene(scene);
    let requested = attributes::names(scene)?;
    let mut color_attribute = String::from("Gaussian colour");
    while requested.contains(&color_attribute) { color_attribute.push('_'); }
    let fields = scene.fields_mut();
    let mesh = unique(&fields.geometry, "Gaussian proxy".into());
    let positions = column(fields, format!("{mesh} vertices"), BufferType::Vec3,
        floats([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[0.,0.,1.],[0.,0.,-1.]]))?;
    let indices = column(fields, format!("{mesh} indices"), BufferType::U32,
        vec![4,0,2, 4,2,1, 4,1,3, 4,3,0, 5,2,0, 5,1,2, 5,3,1, 5,0,3])?;
    fields.geometry.insert(mesh.clone(), vork_scene::v2::Geometry {
        attributes: [("POSITION".into(), positions)].into(), indices: Some(indices), ..Default::default()
    });
    fields.gaussian_proxy_geometry = Some(mesh.clone());
    let default = unique(&fields.materials, "Gaussian point colour".into());
    let mut nodes = std::mem::take(&mut fields.nodes);
    visit(&mut nodes, fields, &mut BTreeMap::new(), &mesh, &default, &color_attribute, &requested, base, inputs, available)?;
    fields.nodes = nodes;
    Ok(())
}

pub(crate) fn attribute(metadata: &Metadata, name: &str) -> Result<u32> {
    let (offset,width)=match name {
        vork_splat::POSITION=>(0,3), vork_splat::SCALE=>(4,3),
        vork_splat::ROTATION=>(8,4), vork_splat::OPACITY=>(3,1),
        _=> {
            let mut found=None;
            for degree in 0..=metadata.degree {for coefficient in 0..=2*degree {
                if name==vork_splat::sh_attribute(degree,coefficient) {found=Some((12+3*(u32::from(degree).pow(2)+u32::from(coefficient)),3));}
            }}
            found.with_context(||format!("Gaussian splat has no attribute {name:?}; bind an attribute present in this capture"))?
        }
    };
    Ok(offset | width<<24)
}

pub(crate) fn upload(import: &mut import::GeometryUpload<'_>, cloud: &Cloud) -> Result<()> {
    let d=&import.r.device;
    let first_draw=import.draws.len();
    let stride=12+3*cloud.metadata.coefficient_count() as u32;
    let chunk=chunk_size(d,&cloud.metadata)? as usize;
    // A scene's slots include attributes used by other meshes. Missing slots stay
    // zero; installation checks only the material actually bound to this asset.
    let offsets: Vec<u32>=import.attribute_names.iter().map(|name|attribute(&cloud.metadata,name).unwrap_or(u32::MAX)).collect();
    let offsets=init(d,"Gaussian attribute offsets",bytemuck::cast_slice(if offsets.is_empty() {&[u32::MAX]} else {&offsets}),wgpu::BufferUsages::STORAGE);
    for first in (0..cloud.metadata.count as usize).step_by(chunk) {
        let end=(first+chunk).min(cloud.metadata.count as usize);
        let mut points=Vec::<f32>::with_capacity((end-first)*stride as usize);
        let mut aabbs=Vec::<f32>::with_capacity((end-first)*6);
        let mut lo=Vec3::splat(f32::INFINITY);let mut hi=Vec3::splat(f32::NEG_INFINITY);
        for i in first..end {
            let shape=cloud.shape(i);
            let (a,b)=shape.bounds(3.)?;lo=lo.min(a);hi=hi.max(b);
            aabbs.extend(a.to_array());aabbs.extend(b.to_array());
            points.extend(cloud.positions[i]);points.push(cloud.opacities[i]);
            points.extend(cloud.scales[i]);points.push(0.);points.extend(cloud.rotations[i]);
            for column in &cloud.harmonics {points.extend(column[i]);}
        }
        crate::procedural_points::upload_chunk(import,crate::procedural_points::Primitive::Gaussian,first as u32,(end-first) as u32,stride,&offsets,&points,&aabbs,lo,hi)?;
    }
    // Storage chunks share the capture's generated-coordinate domain.
    for draw in &mut import.draws[first_draw..] {draw.generated_bounds=(*import.min,*import.max);}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Admission sizes a capture before any of its buffers exist. Metal's size
    /// query panicked on a geometry descriptor that named no buffer.
    #[test]
    #[ignore = "requires real Metal GPU; scripts/check-metal-contracts"]
    fn metal_contract_gaussian_admission_sizes_a_capture() -> anyhow::Result<()> {
        let r=crate::metal_contract_renderer()?;
        let bounds=super::size_query_bounds(&r.device);
        let (one,many)=(super::sizes(&r.device,&bounds,1)?,super::sizes(&r.device,&bounds,1<<20)?);
        assert!(one.acceleration_structure_size>0 && one.build_scratch_size>0,"{one:?}");
        assert!(many.acceleration_structure_size>one.acceleration_structure_size,"{one:?} {many:?}");
        Ok(())
    }

    #[test]
    fn gaussian_proxy_keeps_authored_remap_and_scopes_position_to_the_capture() -> Result<()> {
        use serde_json::json;
        let base = tempfile::tempdir()?;
        std::fs::write(base.path().join("point.ply"), include_bytes!("../tests/fixtures/splat-field/point.ply"))?;
        let doc = json!({
            "version":2,
            "buffers":{"p":{"type":"vec3","data":[[2,0,0],[3,0,0],[2,1,0]]}},
            "geometry":{"tri":{"attributes":{"POSITION":"p"}}},
            "materials":{"selected":{"inputs":{"base_color":{"attribute":"POSITION"}}},"unused":{}},
            "nodes":[{"type":"camera"},{"type":"mesh","geometry":"tri","materials":["selected"]},
                {"type":"asset","file":"point.ply","materials":{"*":"unused","#00":"selected"}},
                {"type":"asset","file":"point.ply"}]
        });
        let mut scene = Scene::from_json(&serde_json::to_vec(&doc)?)?;
        prepare_proxies(&mut scene, base.path(), u64::MAX)?;
        scene.validate()?;
        let (native, proxy, fallback) = (&scene.nodes[1], &scene.nodes[2], &scene.nodes[3]);
        let NodeKind::Mesh {materials, instances: Some(proxy_instances), ..} = &proxy.kind else { panic!("missing Gaussian proxy"); };
        let NodeKind::Mesh {materials: fallback_materials, instances: Some(fallback_instances), ..} = &fallback.kind else { panic!("missing Gaussian proxy"); };
        assert_eq!(materials, &["selected"]);
        assert_ne!(fallback_materials, materials);
        assert_eq!(proxy_instances.attributes, fallback_instances.attributes, "shared capture");
        let center = &proxy_instances.attributes["TRANSLATION"];
        assert!(scene.buffers[center].data.is_none());
        assert_eq!(attributes::resolve(&scene, proxy, "POSITION")?, center);
        assert_eq!(attributes::resolve(&scene, native, "POSITION")?, "p");
        let buffers = crate::buffers::SceneBuffers::decode(&scene, base.path())?;
        assert!(std::sync::Arc::ptr_eq(&buffers.data[center].words.shared(), &scene.generated_buffer_words[center]));
        let expected = read(&base.path().join("point.ply"), u64::MAX)?.positions[0];
        let actual = attributes::instance_value(&scene, proxy, Some(0), "POSITION", &buffers).unwrap();
        assert_eq!(&actual[..3], &expected);
        assert!(attributes::instance_value(&scene, native, Some(0), "POSITION", &buffers).is_none());
        Ok(())
    }

    #[test]
    fn gaussian_proxy_rejects_invalid_slot_selectors_before_opening_the_capture() -> Result<()> {
        use serde_json::json;
        for (materials, error) in [
            (json!({"#1":"red"}), "unknown imported material index #1"),
            (json!({"#0":"red","#00":"red"}), "multiple remaps target imported material #0"),
        ] {
            let doc = json!({"version":2,"materials":{"red":{}},
                "nodes":[{"type":"camera"},{"type":"asset","file":"missing.ply","materials":materials}]});
            let mut scene = Scene::from_json(&serde_json::to_vec(&doc)?)?;
            let err = prepare_proxies(&mut scene, Path::new("."), u64::MAX).unwrap_err();
            assert_eq!(err.to_string(), error);
        }
        Ok(())
    }
}
