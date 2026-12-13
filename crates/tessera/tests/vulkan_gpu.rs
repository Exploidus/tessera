use ash::vk;
use naga::back::spv;
use naga::front::glsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use tessera::backend_spirv::SpirvGenerator;
use tessera::ir::{Activation, GemmConfig};

fn strip_subgroup_from_workgroup_barriers(block: &mut naga::Block) {
    for stmt in block.iter_mut() {
        match stmt {
            naga::Statement::ControlBarrier(flags) | naga::Statement::MemoryBarrier(flags) => {
                *flags &= !naga::Barrier::SUB_GROUP;
            }
            naga::Statement::Block(b) => strip_subgroup_from_workgroup_barriers(b),
            naga::Statement::If { accept, reject, .. } => {
                strip_subgroup_from_workgroup_barriers(accept);
                strip_subgroup_from_workgroup_barriers(reject);
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                strip_subgroup_from_workgroup_barriers(body);
                strip_subgroup_from_workgroup_barriers(continuing);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    strip_subgroup_from_workgroup_barriers(&mut c.body);
                }
            }
            _ => {}
        }
    }
}

fn compile_glsl_to_spirv(glsl_src: &str) -> Vec<u32> {
    let mut frontend = glsl::Frontend::default();
    let mut module = frontend
        .parse(&glsl::Options::from(naga::ShaderStage::Compute), glsl_src)
        .expect("naga GLSL parse failed");
    for (_, func) in module.functions.iter_mut() {
        strip_subgroup_from_workgroup_barriers(&mut func.body);
    }
    for ep in module.entry_points.iter_mut() {
        strip_subgroup_from_workgroup_barriers(&mut ep.function.body);
    }
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("naga SPIR-V validation failed");
    let opts = spv::Options {
        lang_version: (1, 5),
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..spv::Options::default()
    };
    spv::write_vec(&module, &info, &opts, None).expect("naga SPIR-V write failed")
}

#[test]
fn test_vulkan_spirv_gemm_on_gpu() {
    let entry = match unsafe { ash::Entry::load() } {
        Ok(e) => e,
        Err(err) => {
            if std::env::var("TESSERA_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("Vulkan loader unavailable: {err}");
            }
            eprintln!("skipping Vulkan GPU test: {err}");
            return;
        }
    };

    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = match unsafe { entry.create_instance(&inst_info, None) } {
        Ok(inst) => inst,
        Err(err) => {
            if std::env::var("TESSERA_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("vkCreateInstance failed: {err}");
            }
            eprintln!("skipping Vulkan GPU test (no driver/ICD): {err}");
            return;
        }
    };

    let pdevs =
        unsafe { instance.enumerate_physical_devices() }.expect("enumerate_physical_devices");
    let pdev = match pdevs.into_iter().next() {
        Some(p) => p,
        None => {
            unsafe { instance.destroy_instance(None) };
            return;
        }
    };

    let props = unsafe { instance.get_physical_device_properties(pdev) };
    let dev_name =
        unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    eprintln!("Vulkan GPU: {}", dev_name);

    let q_families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
    let q_family_idx = q_families
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .expect("no compute queue family") as u32;

    let queue_priorities = [1.0f32];
    let q_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(q_family_idx)
        .queue_priorities(&queue_priorities)];
    let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&q_info);
    let device = unsafe { instance.create_device(pdev, &dev_info, None) }.expect("create_device");
    let queue = unsafe { device.get_device_queue(q_family_idx, 0) };

    // Compile Tessera GLSL compute shader -> SPIR-V
    let cfg = GemmConfig {
        activation: Activation::ReLU,
        ..GemmConfig::default()
    };
    let glsl_src = SpirvGenerator::new().emit_vulkan_compute_shader("vk_gemm", &cfg);
    let spirv = compile_glsl_to_spirv(&glsl_src);

    let m: u32 = 32;
    let n: u32 = 32;
    let k: u32 = 32;
    let total = (m * n) as usize;
    let h_a: Vec<f32> = (0..total).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
    let h_b: Vec<f32> = (0..total).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let buf_bytes = (total * std::mem::size_of::<f32>()) as vk::DeviceSize;

    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    let find_mem_type = |type_bits: u32, flags: vk::MemoryPropertyFlags| -> u32 {
        (0..mem_props.memory_type_count)
            .find(|&i| {
                (type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .expect("no suitable Vulkan memory type")
    };

    let create_buf = |data: Option<&[f32]>| -> (vk::Buffer, vk::DeviceMemory) {
        let b_info = vk::BufferCreateInfo::default()
            .size(buf_bytes)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { device.create_buffer(&b_info, None) }.unwrap();
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let mem_idx = find_mem_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        let mem = unsafe { device.allocate_memory(&alloc_info, None) }.unwrap();
        unsafe { device.bind_buffer_memory(buf, mem, 0) }.unwrap();
        if let Some(src) = data {
            unsafe {
                let ptr = device
                    .map_memory(mem, 0, buf_bytes, vk::MemoryMapFlags::empty())
                    .unwrap() as *mut f32;
                std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
                device.unmap_memory(mem);
            }
        }
        (buf, mem)
    };

    let (buf_a, mem_a) = create_buf(Some(&h_a));
    let (buf_b, mem_b) = create_buf(Some(&h_b));
    let (buf_c, mem_c) = create_buf(None);

    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let ds_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )
    }
    .unwrap();
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(12)];
    let set_layouts = [ds_layout];
    let pipe_layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_ranges),
            None,
        )
    }
    .unwrap();

    let shader_mod = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None)
    }
    .unwrap();
    let entry_name = c"main";
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_mod)
        .name(entry_name);
    let pipe_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipe_layout)];
    let pipeline =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &pipe_info, None) }
            .unwrap()[0];

    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(3)];
    let desc_pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes),
            None,
        )
    }
    .unwrap();
    let desc_set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&set_layouts),
        )
    }
    .unwrap()[0];

    let info_a = [vk::DescriptorBufferInfo::default()
        .buffer(buf_a)
        .offset(0)
        .range(buf_bytes)];
    let info_b = [vk::DescriptorBufferInfo::default()
        .buffer(buf_b)
        .offset(0)
        .range(buf_bytes)];
    let info_c = [vk::DescriptorBufferInfo::default()
        .buffer(buf_c)
        .offset(0)
        .range(buf_bytes)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_a),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_b),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_c),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    let cmd_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(q_family_idx),
            None,
        )
    }
    .unwrap();
    let cmd_buf = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .unwrap()[0];

    let dims: [u32; 3] = [m, n, k];
    let dims_bytes: &[u8] = unsafe { std::slice::from_raw_parts(dims.as_ptr() as *const u8, 12) };
    unsafe {
        device
            .begin_command_buffer(
                cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
        device.cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(
            cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            pipe_layout,
            0,
            &[desc_set],
            &[],
        );
        device.cmd_push_constants(
            cmd_buf,
            pipe_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            dims_bytes,
        );
        device.cmd_dispatch(cmd_buf, n.div_ceil(16), m.div_ceil(16), 1);
        let mem_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        device.cmd_pipeline_barrier(
            cmd_buf,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &mem_barrier,
            &[],
            &[],
        );
        device.end_command_buffer(cmd_buf).unwrap();

        let cmd_bufs = [cmd_buf];
        let submits = [vk::SubmitInfo::default().command_buffers(&cmd_bufs)];
        device
            .queue_submit(queue, &submits, vk::Fence::null())
            .unwrap();
        device.queue_wait_idle(queue).unwrap();
    }

    let mut out = vec![0.0f32; total];
    unsafe {
        let ptr = device
            .map_memory(mem_c, 0, buf_bytes, vk::MemoryMapFlags::empty())
            .unwrap() as *const f32;
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), total);
        device.unmap_memory(mem_c);
    }

    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut acc = 0.0f32;
            for p in 0..k as usize {
                acc += h_a[r * k as usize + p] * h_b[p * n as usize + c];
            }
            let expected = acc.max(0.0);
            let diff = (out[r * n as usize + c] - expected).abs();
            assert!(
                diff < 1e-4,
                "Vulkan GEMM mismatch at ({}, {}): gpu={} cpu={} diff={}",
                r,
                c,
                out[r * n as usize + c],
                expected,
                diff
            );
        }
    }

    unsafe {
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_descriptor_pool(desc_pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_shader_module(shader_mod, None);
        device.destroy_pipeline_layout(pipe_layout, None);
        device.destroy_descriptor_set_layout(ds_layout, None);
        device.destroy_buffer(buf_a, None);
        device.free_memory(mem_a, None);
        device.destroy_buffer(buf_b, None);
        device.free_memory(mem_b, None);
        device.destroy_buffer(buf_c, None);
        device.free_memory(mem_c, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
}
