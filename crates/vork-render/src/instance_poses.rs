//! Expand shared evaluated node poses into ordinary instance records. The track
//! evaluator supplies all shutter poses. Only the immutable local placement is
//! multiplied here, just as for the existing GPU-authored instance bridge.
use crate::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    local: Mat4,
    // object, pose, implicit flag, padding
    indices: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Pose {
    pub worlds: [Mat4; 3],
    // visibility and matte flags, followed by the three collapsed-pose flags
    pub flags: [u32; 4],
}

#[derive(Default)]
pub(super) struct Group {
    pub singles: Vec<usize>,
    pub shared: Vec<(usize, usize)>, // representative object, pose index
}

pub(super) struct Plan {
    pub groups: Vec<Group>,
    pub singles: Vec<usize>,
    members: Vec<(u32, u32)>,
    pose_count: usize,
    rows: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
}

pub(super) fn pipeline(r: &Renderer) -> wgpu::ComputePipeline {
    let source = crate::object_abi::wgsl("GpuObject") + include_str!("instance_poses.wgsl");
    crate::compute::pipeline_layout(
        r,
        &source,
        "expand instance poses",
        &[Some(true), Some(true), Some(false)],
        "main",
    )
}

impl Plan {
    pub fn new<'a>(
        s: &InstalledScene,
        r: &Renderer,
        groups: impl Iterator<Item = &'a [usize]> + Clone,
        compute: Option<&crate::compute::Slot>,
    ) -> Option<Self> {
        let same_pose = |a: &usize, b: &usize| {
            let a = &s.roots[*a];
            let b = &s.roots[*b];
            (a.node, a.frame(), a.imported_pose, a.imported_visibility)
                == (b.node, b.frame(), b.imported_pose, b.imported_visibility)
        };
        if !groups
            .clone()
            .any(|objects| objects.windows(2).any(|pair| same_pose(&pair[0], &pair[1])))
        {
            return None;
        }
        let mut layouts = Vec::new();
        let mut members = Vec::new();
        let mut rows = Vec::new();
        let mut pose_count = 0;
        let mut singles = Vec::new();
        for objects in groups {
            let mut layout = Group::default();
            for run in objects.chunk_by(same_pose) {
                // A complete pose costs more to publish than one packed object.
                // Computed parents feed their own existing instance bridge.
                if run.len() == 1
                    || run
                        .iter()
                        .any(|&i| compute.is_some_and(|c| c.parent_offset(i).is_some()))
                {
                    layout.singles.extend_from_slice(run);
                    singles.extend_from_slice(run);
                    continue;
                }
                layout.shared.push((run[0], pose_count));
                for &i in run {
                    let implicit = s.objects[i].metadata[1] & vork_slang::registry::OBJECT_IMPLICIT;
                    rows.push(Row {
                        local: s.roots[i].local,
                        indices: [i as u32, pose_count as u32, implicit, 0],
                    });
                    members.push((i as u32, pose_count as u32));
                }
                pose_count += 1;
            }
            layouts.push(layout);
        }
        if rows.is_empty() {
            return None;
        }
        singles.sort_unstable();
        let rows = init(
            &r.device,
            "immutable instance placements",
            bytemuck::cast_slice(&rows),
            wgpu::BufferUsages::STORAGE,
        );
        let pipeline = pipeline(r);
        Some(Self {
            groups: layouts,
            singles,
            members,
            pose_count,
            rows,
            pipeline,
        })
    }

    /// Objects expanded from one shared pose; members are stored in pose order.
    pub fn pose_members(&self, pose: usize) -> impl Iterator<Item = usize> + '_ {
        let start = self.members.partition_point(|&(_, p)| (p as usize) < pose);
        let end = self.members.partition_point(|&(_, p)| (p as usize) <= pose);
        self.members[start..end].iter().map(|&(object, _)| object as usize)
    }

    pub fn slot(&self, r: &Renderer, objects: &wgpu::Buffer) -> Slot {
        let values = vec![Pose::zeroed(); self.pose_count];
        let buffer = init(
            &r.device,
            "shared instance poses",
            bytemuck::cast_slice(&values),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let group = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instance pose expansion"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, self.rows.as_entire_binding()),
                entry(1, buffer.as_entire_binding()),
                entry(2, objects.as_entire_binding()),
            ],
        });
        let groups = (self.members.len() as u32).div_ceil(64);
        let width = groups.min(r.device.limits().max_compute_workgroups_per_dimension);
        Slot {
            values,
            buffer,
            group,
            dispatch: [width, groups.div_ceil(width)],
            host_dirty: true,
        }
    }

    pub fn materialize(&self, slot: &mut Slot, s: &InstalledScene, objects: &mut std::sync::Arc<Vec<Object>>) {
        if !slot.host_dirty {
            return;
        }
        let objects = std::sync::Arc::make_mut(objects);
        for &(i, p) in &self.members {
            let i = i as usize;
            let pose = &slot.values[p as usize];
            let model = |index: usize| {
                let mut world = pose.worlds[index] * s.roots[i].local;
                if pose.flags[index + 1] != 0 {
                    world.x_axis = glam::Vec4::ZERO;
                    world.y_axis = glam::Vec4::ZERO;
                    world.z_axis = glam::Vec4::ZERO;
                }
                world
            };
            let object = &mut objects[i];
            object.model = model(0);
            object.previous_model = model(1);
            object.next_model = model(2);
            object.metadata[1] = pose.flags[0];
            if object.metadata[1] != 0 {
                object.metadata[1] |=
                    s.objects[i].metadata[1] & vork_slang::registry::OBJECT_IMPLICIT;
            }
        }
        slot.host_dirty = false;
    }

    pub fn encode(&self, slot: &Slot, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &slot.group, &[]);
        pass.dispatch_workgroups(slot.dispatch[0], slot.dispatch[1], 1);
    }
}

pub(super) struct Slot {
    pub values: Vec<Pose>,
    pub buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    dispatch: [u32; 2],
    pub host_dirty: bool,
}
