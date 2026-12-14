//go:build faust_vulkan

package vkbackend

import (
	"fmt"
	"unsafe"

	vk "github.com/bbredesen/go-vk"
)

const (
	// initialHostBytes is the starting capacity of the persistent
	// host-visible activation/output buffers. They grow on demand.
	initialHostBytes uint64 = 1 << 20
	// descriptorPoolSets bounds simultaneously live descriptor sets
	// (~170 weights per model); sets are freed per weight on Release.
	descriptorPoolSets          = 1024
	descriptorPoolStorageBuffer = 3072
)

// bufferAlloc is a VkBuffer + its VkDeviceMemory, optionally host-mapped.
type bufferAlloc struct {
	buf  vk.Buffer
	mem  vk.DeviceMemory
	ptr  *byte // non-nil only while host-mapped
	size vk.DeviceSize
}

// deviceState owns all Vulkan objects created at lazy init. It is only ever
// touched under gpuBackend.mu (or during single-threaded init), so no
// internal locking is needed.
type deviceState struct {
	inst     vk.Instance
	phys     vk.PhysicalDevice
	dev      vk.Device
	queue    vk.Queue
	qfam     uint32
	name     string
	budget   int64
	maxWG    uint32 // Limits.MaxComputeWorkGroupCount[0]
	memProps vk.PhysicalDeviceMemoryProperties

	setLayout      vk.DescriptorSetLayout
	pipelineLayout vk.PipelineLayout
	pool           vk.DescriptorPool
	pipeQ4         vk.Pipeline
	pipeQ6         vk.Pipeline
	pipeMMQ4       vk.Pipeline
	pipeMMQ6       vk.Pipeline

	cmdPool vk.CommandPool
	cmdBuf  vk.CommandBuffer
	fence   vk.Fence
	dead    bool // set on fence timeout/device loss; all dispatches then decline

	act      bufferAlloc // device-local activations (binding 1)
	dst      bufferAlloc // device-local output (binding 2)
	actStage bufferAlloc // host-visible staging for act uploads
	dstStage bufferAlloc // host-visible staging for dst readback
	actSet   vk.DescriptorSet
	dstSet   vk.DescriptorSet
}

func (d *deviceState) destroy() {
	if d.dev != 0 {
		_ = vk.DeviceWaitIdle(d.dev)
		if d.pipeQ4 != 0 {
			vk.DestroyPipeline(d.dev, d.pipeQ4, nil)
			d.pipeQ4 = 0
		}
		if d.pipeQ6 != 0 {
			vk.DestroyPipeline(d.dev, d.pipeQ6, nil)
			d.pipeQ6 = 0
		}
		if d.pipeMMQ4 != 0 {
			vk.DestroyPipeline(d.dev, d.pipeMMQ4, nil)
			d.pipeMMQ4 = 0
		}
		if d.pipeMMQ6 != 0 {
			vk.DestroyPipeline(d.dev, d.pipeMMQ6, nil)
			d.pipeMMQ6 = 0
		}
		if d.pipelineLayout != 0 {
			vk.DestroyPipelineLayout(d.dev, d.pipelineLayout, nil)
			d.pipelineLayout = 0
		}
		if d.pool != 0 {
			vk.DestroyDescriptorPool(d.dev, d.pool, nil)
			d.pool = 0
		}
		if d.setLayout != 0 {
			vk.DestroyDescriptorSetLayout(d.dev, d.setLayout, nil)
			d.setLayout = 0
		}
		destroyAlloc(d.dev, d.act)
		d.act = bufferAlloc{}
		destroyAlloc(d.dev, d.dst)
		d.dst = bufferAlloc{}
		destroyAlloc(d.dev, d.actStage)
		d.actStage = bufferAlloc{}
		destroyAlloc(d.dev, d.dstStage)
		d.dstStage = bufferAlloc{}
		if d.fence != 0 {
			vk.DestroyFence(d.dev, d.fence, nil)
			d.fence = 0
		}
		if d.cmdPool != 0 {
			vk.DestroyCommandPool(d.dev, d.cmdPool, nil)
			d.cmdPool = 0
		}
		vk.DestroyDevice(d.dev, nil)
		d.dev = 0
	}
	if d.inst != 0 {
		vk.DestroyInstance(d.inst, nil)
		d.inst = 0
	}
}

// deviceRank orders physical devices for compute dispatch: discrete first,
// then integrated, then anything else that has a compute queue family.
func deviceRank(t vk.PhysicalDeviceType) int {
	switch t {
	case vk.PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
		return 0
	case vk.PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
		return 1
	case vk.PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
		return 2
	case vk.PHYSICAL_DEVICE_TYPE_OTHER:
		return 3
	case vk.PHYSICAL_DEVICE_TYPE_CPU:
		return 4
	default:
		return 5
	}
}

func findMemoryType(props vk.PhysicalDeviceMemoryProperties, bits uint32, want vk.MemoryPropertyFlags) (uint32, bool) {
	for i := uint32(0); i < props.MemoryTypeCount; i++ {
		if bits&(1<<i) != 0 && props.MemoryTypes[i].PropertyFlags&want == want {
			return i, true
		}
	}
	return 0, false
}

func destroyAlloc(dev vk.Device, a bufferAlloc) {
	if dev == 0 {
		return
	}
	if a.ptr != nil {
		vk.UnmapMemory(dev, a.mem)
	}
	if a.buf != 0 {
		vk.DestroyBuffer(dev, a.buf, nil)
	}
	if a.mem != 0 {
		vk.FreeMemory(dev, a.mem, nil)
	}
}

func createBufferAlloc(dev vk.Device, props vk.PhysicalDeviceMemoryProperties, size uint64, usage vk.BufferUsageFlags, want vk.MemoryPropertyFlags, mapped bool) (bufferAlloc, error) {
	if size == 0 {
		return bufferAlloc{}, fmt.Errorf("vkbackend: zero-size buffer")
	}
	buf, r := vk.CreateBuffer(dev, &vk.BufferCreateInfo{
		Size:        vk.DeviceSize(size),
		Usage:       usage,
		SharingMode: vk.SHARING_MODE_EXCLUSIVE,
	}, nil)
	if r != vk.SUCCESS {
		return bufferAlloc{}, fmt.Errorf("vkbackend: CreateBuffer(%d): %w", size, r)
	}
	req := vk.GetBufferMemoryRequirements(dev, buf)
	ti, ok := findMemoryType(props, req.MemoryTypeBits, want)
	if !ok {
		vk.DestroyBuffer(dev, buf, nil)
		return bufferAlloc{}, fmt.Errorf("vkbackend: no memory type bits=0x%x want=0x%x", req.MemoryTypeBits, uint32(want))
	}
	mem, r := vk.AllocateMemory(dev, &vk.MemoryAllocateInfo{AllocationSize: req.Size, MemoryTypeIndex: ti}, nil)
	if r != vk.SUCCESS {
		vk.DestroyBuffer(dev, buf, nil)
		return bufferAlloc{}, fmt.Errorf("vkbackend: AllocateMemory(%d): %w", req.Size, r)
	}
	if r := vk.BindBufferMemory(dev, buf, mem, 0); r != vk.SUCCESS {
		vk.DestroyBuffer(dev, buf, nil)
		vk.FreeMemory(dev, mem, nil)
		return bufferAlloc{}, fmt.Errorf("vkbackend: BindBufferMemory: %w", r)
	}
	a := bufferAlloc{buf: buf, mem: mem, size: vk.DeviceSize(size)}
	if mapped {
		p, r := vk.MapMemory(dev, mem, 0, req.Size, 0)
		if r != vk.SUCCESS {
			destroyAlloc(dev, a)
			return bufferAlloc{}, fmt.Errorf("vkbackend: MapMemory: %w", r)
		}
		a.ptr = p
	}
	return a, nil
}

func (d *deviceState) makePipeline(spv []byte) (vk.Pipeline, error) {
	if len(spv) == 0 || len(spv)%4 != 0 {
		return 0, fmt.Errorf("vkbackend: embedded SPIR-V is %d bytes, want a non-empty multiple of 4", len(spv))
	}
	mod, r := vk.CreateShaderModule(d.dev, &vk.ShaderModuleCreateInfo{
		CodeSize: uintptr(len(spv)),
		PCode:    (*uint32)(unsafe.Pointer(&spv[0])),
	}, nil)
	if r != vk.SUCCESS {
		return 0, fmt.Errorf("vkbackend: CreateShaderModule: %w", r)
	}
	defer vk.DestroyShaderModule(d.dev, mod, nil)
	pipes, r := vk.CreateComputePipelines(d.dev, 0, []vk.ComputePipelineCreateInfo{{
		Stage: vk.PipelineShaderStageCreateInfo{
			Stage:  vk.SHADER_STAGE_COMPUTE_BIT,
			Module: mod,
			PName:  "main",
		},
		Layout:            d.pipelineLayout,
		BasePipelineIndex: -1,
	}}, nil)
	if r != vk.SUCCESS || len(pipes) == 0 {
		return 0, fmt.Errorf("vkbackend: CreateComputePipelines: %w", r)
	}
	return pipes[0], nil
}

func updateBufferDescriptor(dev vk.Device, set vk.DescriptorSet, binding uint32, a bufferAlloc) {
	vk.UpdateDescriptorSets(dev, []vk.WriteDescriptorSet{
		{DstSet: set, DstBinding: binding, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: a.buf, Offset: 0, Rang: a.size}}},
	}, nil)
}

// initDevice creates instance/device/queues/pipelines and the persistent
// host buffers. On any failure it destroys whatever it created.
func initDevice() (*deviceState, error) {
	st := &deviceState{}
	fail := func(err error) (*deviceState, error) {
		st.destroy()
		return nil, err
	}

	ver, err := vk.EnumerateInstanceVersion()
	if err != nil && err != vk.SUCCESS {
		return nil, fmt.Errorf("vkbackend: loader version: %w", err)
	}
	appInfo := vk.ApplicationInfo{
		PApplicationName:   "faust",
		ApplicationVersion: vk.MAKE_VERSION(0, 1, 0),
		PEngineName:        "faust",
		EngineVersion:      vk.MAKE_VERSION(0, 1, 0),
		// 1.0 is enough for the GLSL450 compute shaders; mirrors probe.go.
		ApiVersion: min(ver, vk.MAKE_VERSION(1, 0, 0)),
	}
	inst, r := vk.CreateInstance(&vk.InstanceCreateInfo{PApplicationInfo: &appInfo}, nil)
	if r != vk.SUCCESS {
		return nil, fmt.Errorf("vkbackend: CreateInstance: %w", r)
	}
	st.inst = inst

	pds, r := vk.EnumeratePhysicalDevices(inst)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: EnumeratePhysicalDevices: %w", r))
	}
	bestRank := 1 << 30
	var best vk.PhysicalDevice
	var bestQfam uint32
	var bestProps vk.PhysicalDeviceProperties
	found := false
	for _, pd := range pds {
		fams := vk.GetPhysicalDeviceQueueFamilyProperties(pd)
		qfam := -1
		for i, f := range fams {
			if f.QueueFlags&vk.QueueFlags(vk.QUEUE_COMPUTE_BIT) != 0 {
				qfam = i
				break
			}
		}
		if qfam < 0 {
			continue
		}
		props := vk.GetPhysicalDeviceProperties(pd)
		if rank := deviceRank(props.DeviceType); rank < bestRank {
			bestRank = rank
			best = pd
			bestQfam = uint32(qfam)
			bestProps = props
			found = true
		}
	}
	if !found {
		return fail(fmt.Errorf("vkbackend: no physical device with a compute queue family"))
	}
	st.phys = best
	st.qfam = bestQfam
	st.name = bestProps.DeviceName
	st.maxWG = bestProps.Limits.MaxComputeWorkGroupCount[0]
	if st.maxWG == 0 {
		st.maxWG = 65535 // spec minimum; guards the chunk loop against div-by-zero-like stalls
	}
	st.memProps = vk.GetPhysicalDeviceMemoryProperties(best)
	{
		var total uint64
		for i := uint32(0); i < st.memProps.MemoryHeapCount; i++ {
			h := st.memProps.MemoryHeaps[i]
			if h.Flags&vk.MemoryHeapFlags(vk.MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
				total += uint64(h.Size)
			}
		}
		st.budget = int64(total * 85 / 100)
	}

	dev, r := vk.CreateDevice(best, &vk.DeviceCreateInfo{
		PQueueCreateInfos: []vk.DeviceQueueCreateInfo{{
			QueueFamilyIndex: bestQfam,
			PQueuePriorities: []float32{1.0},
		}},
	}, nil)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: CreateDevice: %w", r))
	}
	st.dev = dev
	st.queue = vk.GetDeviceQueue(dev, bestQfam, 0)

	layout, r := vk.CreateDescriptorSetLayout(dev, &vk.DescriptorSetLayoutCreateInfo{
		PBindings: []vk.DescriptorSetLayoutBinding{
			{Binding: 0, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 1, StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT)},
			{Binding: 1, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 1, StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT)},
			{Binding: 2, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 1, StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT)},
		},
	}, nil)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: CreateDescriptorSetLayout: %w", r))
	}
	st.setLayout = layout

	pl, r := vk.CreatePipelineLayout(dev, &vk.PipelineLayoutCreateInfo{
		PSetLayouts: []vk.DescriptorSetLayout{layout},
		PPushConstantRanges: []vk.PushConstantRange{{
			StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT),
			Offset:     0,
			Size:       20, // cols, rowBytes, rowOffset, tokens, dstRows (5x uint32; matvec shaders read only the first 12)
		}},
	}, nil)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: CreatePipelineLayout: %w", r))
	}
	st.pipelineLayout = pl

	pool, r := vk.CreateDescriptorPool(dev, &vk.DescriptorPoolCreateInfo{
		Flags:      vk.DescriptorPoolCreateFlags(vk.DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT),
		MaxSets:    descriptorPoolSets,
		PPoolSizes: []vk.DescriptorPoolSize{{Typ: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: descriptorPoolStorageBuffer}},
	}, nil)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: CreateDescriptorPool: %w", r))
	}
	st.pool = pool

	pipe, err := st.makePipeline(matvecQ4SPV)
	if err != nil {
		return fail(err)
	}
	st.pipeQ4 = pipe
	pipe, err = st.makePipeline(matvecQ6SPV)
	if err != nil {
		return fail(err)
	}
	st.pipeQ6 = pipe
	pipe, err = st.makePipeline(matmulQ4SPV)
	if err != nil {
		return fail(err)
	}
	st.pipeMMQ4 = pipe
	pipe, err = st.makePipeline(matmulQ6SPV)
	if err != nil {
		return fail(err)
	}
	st.pipeMMQ6 = pipe

	cp, r := vk.CreateCommandPool(dev, &vk.CommandPoolCreateInfo{
		Flags:            vk.CommandPoolCreateFlags(vk.COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT),
		QueueFamilyIndex: bestQfam,
	}, nil)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: CreateCommandPool: %w", r))
	}
	st.cmdPool = cp
	cbs, r := vk.AllocateCommandBuffers(dev, &vk.CommandBufferAllocateInfo{
		CommandPool: cp, Level: vk.COMMAND_BUFFER_LEVEL_PRIMARY, CommandBufferCount: 1,
	})
	if r != vk.SUCCESS || len(cbs) == 0 {
		return fail(fmt.Errorf("vkbackend: AllocateCommandBuffers: %w", r))
	}
	st.cmdBuf = cbs[0]

	fence, r := vk.CreateFence(dev, &vk.FenceCreateInfo{}, nil)
	if r != vk.SUCCESS {
		return fail(fmt.Errorf("vkbackend: CreateFence: %w", r))
	}
	st.fence = fence

	hostFlags := vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT)
	storage := vk.BufferUsageFlags(vk.BUFFER_USAGE_STORAGE_BUFFER_BIT)
	// Activations/outputs live in device-local buffers: every row
	// workgroup reads the full activation vector, and host-visible
	// (PCIe BAR) memory is not cached in GPU L2, so kernels reading
	// activations straight from host memory re-fetch them over PCIe
	// once per row. Host staging buffers hold the CPU-side copies;
	// dispatch() copies staging<->device in the same command buffer.
	act, err := createBufferAlloc(dev, st.memProps, initialHostBytes, storage,
		vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT), false)
	if err != nil {
		return fail(fmt.Errorf("vkbackend: activation buffer: %w", err))
	}
	st.act = act
	dst, err := createBufferAlloc(dev, st.memProps, initialHostBytes, storage,
		vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT), false)
	if err != nil {
		return fail(fmt.Errorf("vkbackend: output buffer: %w", err))
	}
	st.dst = dst
	transfer := vk.BufferUsageFlags(vk.BUFFER_USAGE_TRANSFER_SRC_BIT | vk.BUFFER_USAGE_TRANSFER_DST_BIT)
	actStage, err := createBufferAlloc(dev, st.memProps, initialHostBytes, transfer, hostFlags, true)
	if err != nil {
		return fail(fmt.Errorf("vkbackend: activation staging buffer: %w", err))
	}
	st.actStage = actStage
	dstStage, err := createBufferAlloc(dev, st.memProps, initialHostBytes, transfer, hostFlags, true)
	if err != nil {
		return fail(fmt.Errorf("vkbackend: output staging buffer: %w", err))
	}
	st.dstStage = dstStage

	sets, r := vk.AllocateDescriptorSets(dev, &vk.DescriptorSetAllocateInfo{
		DescriptorPool: pool,
		PSetLayouts:    []vk.DescriptorSetLayout{layout, layout},
	})
	if r != vk.SUCCESS || len(sets) < 2 {
		return fail(fmt.Errorf("vkbackend: AllocateDescriptorSets(act/dst): %w", r))
	}
	st.actSet = sets[0]
	st.dstSet = sets[1]
	updateBufferDescriptor(dev, st.actSet, 1, st.act)
	updateBufferDescriptor(dev, st.dstSet, 2, st.dst)

	return st, nil
}
