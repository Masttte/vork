use anyhow::Result;
use wgpu::util::DeviceExt;

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn film_resolves_binary32_bits() -> Result<()> {
    let mut cases = Vec::new();
    for sign in [0u32, 0x80000000] {
        let max = sign | 0x7f7fffff;
        let opposite = max ^ 0x80000000;
        let inf = sign | 0x7f800000;
        cases.push((vec![max, opposite], 0));
        for (values, result) in [
            (vec![1], 1),
            (vec![0x007fffff, 1], 0x00800000),
            (vec![0x3f800000, 0x33800000], 0x3f800000),
            (vec![0x3f800001, 0x33800000], 0x3f800002),
            (vec![0x3f800000, 0x33800000, 1], 0x3f800001),
            (vec![0x7f7fffff, 0x73000000], 0x7f800000),
        ] {
            cases.push((
                values.into_iter().map(|v| v | sign).collect(),
                result | sign,
            ));
        }
        cases.push((vec![max; 64], inf));
        cases.push(([vec![max; 32], vec![opposite; 32]].concat(), 0));
        cases.push(([max, opposite].repeat(32), 0));
        cases.push((
            [vec![max; 32], vec![opposite; 31], vec![sign | 1]].concat(),
            max,
        ));
    }
    // Use the production functions with one contiguous twelve-word accumulator
    // per invocation. Store the result over digit zero after the final load.
    let stages = include_str!("../path_stages.slang");
    let arithmetic = &stages[stages.find("static const uint digit_mask").unwrap()
        ..stages.find("void publish_sample(").unwrap()];
    let source = format!(
        r#"
[[vk::binding(0,0)]] StructuredBuffer<uint> samples;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> path_pixels;
uint digit_address(uint address, uint channel) {{ return address * 12u; }}
uint film_capacity() {{ return 1u; }}
{arithmetic}
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    for (uint i=0u; i<64u; ++i)
        add_digit_sample(id.x, 0u, asfloat(samples[id.x*64u+i]));
    DeviceMemoryBarrier();
    path_pixels[id.x*12u] = asuint(resolve_digits(id.x, 0u));
}}"#
    );
    let r = crate::test_renderer()?;
    let entries = [0, 1].map(|binding| {
        crate::pipelines::buffer_entry(
            binding,
            wgpu::ShaderStages::COMPUTE,
            wgpu::BufferBindingType::Storage {
                read_only: binding == 0,
            },
        )
    });
    let pipeline =
        crate::medium::test_pipeline(&r, &source, &Default::default(), &entries, (1, 1, 1))?;
    let mut words = Vec::new();
    for (values, _) in &cases {
        words.extend_from_slice(values);
        words.resize(words.len() + 64 - values.len(), 0);
    }
    let input = r
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let size = cases.len() as u64 * 48;
    let buffer = |usage| {
        r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            crate::entry(0, input.as_entire_binding()),
            crate::entry(1, output.as_entire_binding()),
        ],
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    r.wait(Some(submission))?;
    rx.recv()??;
    let mapped = readback.get_mapped_range(..);
    for ((values, expected), row) in cases
        .iter()
        .zip(bytemuck::cast_slice::<_, u32>(&mapped).chunks_exact(12))
    {
        assert_eq!(row[0], *expected, "inputs {values:x?}");
    }
    Ok(())
}
