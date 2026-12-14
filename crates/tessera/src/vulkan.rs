use ash::vk;
use naga::back::spv;
use naga::front::glsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::slice;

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

pub fn compile_glsl_to_spirv(glsl_src: &str) -> Result<Vec<u32>, String> {
    let mut frontend = glsl::Frontend::default();
    let mut module = frontend
        .parse(&glsl::Options::from(naga::ShaderStage::Compute), glsl_src)
        .map_err(|e| format!("naga GLSL parse failed: {e:?}"))?;
    for (_, func) in module.functions.iter_mut() {
        strip_subgroup_from_workgroup_barriers(&mut func.body);
    }
    for ep in module.entry_points.iter_mut() {
        strip_subgroup_from_workgroup_barriers(&mut ep.function.body);
    }
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("naga SPIR-V validation failed: {e:?}"))?;
    let opts = spv::Options {
        lang_version: (1, 5),
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..spv::Options::default()
    };
    spv::write_vec(&module, &info, &opts, None)
        .map_err(|e| format!("naga SPIR-V write failed: {e:?}"))
}

pub struct VulkanBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    device: ash::Device,
}

impl VulkanBuffer {
    pub fn upload_bytes(&self, data: &[u8]) -> Result<(), String> {
        if data.len() as u64 > self.size {
            return Err(format!(
                "VulkanBuffer upload overflow: {} > {}",
                data.len(),
                self.size
            ));
        }
        unsafe {
            let ptr = self
                .device
                .map_memory(
                    self.memory,
                    0,
                    data.len() as u64,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| format!("vkMapMemory failed: {e}"))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            self.device.unmap_memory(self.memory);
        }
        Ok(())
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<(), String> {
        let bytes = unsafe { slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.upload_bytes(bytes)
    }

    pub fn upload_u16(&self, data: &[u16]) -> Result<(), String> {
        let bytes = unsafe { slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        self.upload_bytes(bytes)
    }

    pub fn download_f32(&self, out: &mut [f32]) -> Result<(), String> {
        let byte_len = (out.len() * 4) as u64;
        if byte_len > self.size {
            return Err(format!(
                "VulkanBuffer download overflow: {} > {}",
                byte_len, self.size
            ));
        }
        unsafe {
            let ptr = self
                .device
                .map_memory(self.memory, 0, byte_len, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("vkMapMemory failed: {e}"))?;
            std::ptr::copy_nonoverlapping(
                ptr as *const u8,
                out.as_mut_ptr() as *mut u8,
                byte_len as usize,
            );
            self.device.unmap_memory(self.memory);
        }
        Ok(())
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub struct VulkanPipeline {
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub shader_module: vk::ShaderModule,
    pub num_bindings: u32,
    device: ash::Device,
}

impl Drop for VulkanPipeline {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_shader_module(self.shader_module, None);
        }
    }
}

pub struct VulkanContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pub device_name: String,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
}

impl VulkanContext {
    pub fn init() -> Result<Self, String> {
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader unavailable: {e}"))?;
        let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;
        let pdev = pdevs
            .into_iter()
            .next()
            .ok_or_else(|| "No Vulkan physical device found".to_string())?;

        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        let q_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let q_family = q_props
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| "No Vulkan compute queue family found".to_string())?
            as u32;

        let priorities = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(q_family)
            .queue_priorities(&priorities)];
        let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&q_info);
        let device = unsafe { instance.create_device(pdev, &dev_info, None) }
            .map_err(|e| format!("vkCreateDevice failed: {e}"))?;
        let queue = unsafe { device.get_device_queue(q_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(q_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e}"))?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4096)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1024)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool failed: {e}"))?;

        Ok(Self {
            _entry: entry,
            instance,
            device,
            device_name,
            queue,
            cmd_pool,
            desc_pool,
            mem_props,
        })
    }

    pub fn alloc_buffer(&self, bytes: usize) -> Result<VulkanBuffer, String> {
        let size = (bytes.max(4) as u64 + 3) & !3;
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer failed: {e}"))?;
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_idx = (0..self.mem_props.memory_type_count)
            .find(|&i| {
                (reqs.memory_type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(want)
            })
            .ok_or_else(|| "No host-visible coherent Vulkan memory type found".to_string())?;

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_idx);
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| format!("vkAllocateMemory failed: {e}"))?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory failed: {e}"))?;

        Ok(VulkanBuffer {
            buffer,
            memory,
            size,
            device: self.device.clone(),
        })
    }

    pub fn compile_compute(
        &self,
        glsl_src: &str,
        num_bindings: u32,
        push_const_bytes: u32,
    ) -> Result<VulkanPipeline, String> {
        let spv_words = compile_glsl_to_spirv(glsl_src)?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        let shader_module = unsafe { self.device.create_shader_module(&sm_info, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e}"))?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..num_bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout failed: {e}"))?;

        let pc_ranges = if push_const_bytes > 0 {
            vec![vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_const_bytes)]
        } else {
            Vec::new()
        };
        let layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&pc_ranges);
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout failed: {e}"))?;

        let entry_name = c"main";
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_name);
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipeline = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None)
        }
        .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {e}"))?[0];

        Ok(VulkanPipeline {
            set_layout,
            layout,
            pipeline,
            shader_module,
            num_bindings,
            device: self.device.clone(),
        })
    }

    pub fn dispatch(
        &self,
        pipe: &VulkanPipeline,
        buffers: &[&VulkanBuffer],
        push_consts: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<(), String> {
        if buffers.len() as u32 != pipe.num_bindings {
            return Err(format!(
                "Vulkan dispatch binding mismatch: expected {}, got {}",
                pipe.num_bindings,
                buffers.len()
            ));
        }
        let layouts = [pipe.set_layout];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        let desc_set = unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e}"))?[0];

        let buf_infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(0)
                    .range(b.size)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&cb_alloc) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e}"))?[0];

        unsafe {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[desc_set],
                &[],
            );
            if !push_consts.is_empty() {
                self.device.cmd_push_constants(
                    cmd,
                    pipe.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_consts,
                );
            }
            self.device.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;

            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("vkCreateFence failed: {e}"))?;
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device
                .queue_submit(self.queue, &submit, fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences failed: {e}"))?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
            let _ = self
                .device
                .free_descriptor_sets(self.desc_pool, &[desc_set]);
        }
        Ok(())
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
