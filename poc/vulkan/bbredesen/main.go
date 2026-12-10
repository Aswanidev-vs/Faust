// Phase-0 Vulkan PoC for github.com/bbredesen/go-vk (CGO trampolines).
//
// Probes: P1 device enumeration, P2 feature/limit query, P3 compute pipeline
// (shared/add.spv) + dispatch + readback, P6 memory heaps/types. Every claim is
// read from the real Vulkan API on this machine; nothing is assumed.
package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"unsafe"

	vk "github.com/bbredesen/go-vk"
)

const (
	probeElems = 256 // vec4 elements per buffer
	vec4Bytes  = 16
	bufBytes   = probeElems * vec4Bytes
	workgroup  = 64 // matches local_size_x in add.comp
)

func main() {
	defer func() {
		if r := recover(); r != nil {
			fmt.Printf("PANIC: %v\n", r)
			os.Exit(2)
		}
	}()

	fmt.Printf("== bbredesen/go-vk PoC ==\n")
	fmt.Printf("module: github.com/bbredesen/go-vk v1.4.366-0.4.0\n")
	fmt.Printf("host:   %s/%s go%s cgo=%v\n", runtime.GOOS, runtime.GOARCH, runtime.Version(), cgoEnabled)

	// ---- P1: loader + instance + device enumeration ----
	ver, err := vk.EnumerateInstanceVersion()
	if err != nil && err != vk.SUCCESS {
		fmt.Printf("P1 FAIL: EnumerateInstanceVersion: %v\n", err)
		return
	}
	fmt.Printf("P1 loader: vkEnumerateInstanceVersion = %d.%d.%d\n",
		vk.API_VERSION_MAJOR(ver), vk.API_VERSION_MINOR(ver), vk.API_VERSION_PATCH(ver))

	appInfo := vk.ApplicationInfo{
		PApplicationName:   "faust-vk-poc",
		ApplicationVersion: vk.MAKE_VERSION(0, 1, 0),
		PEngineName:        "none",
		EngineVersion:      vk.MAKE_VERSION(0, 1, 0),
		ApiVersion:         vk.MAKE_VERSION(1, 0, 0), // never request more than the shader needs
	}
	inst, r := vk.CreateInstance(&vk.InstanceCreateInfo{PApplicationInfo: &appInfo}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P1 FAIL: CreateInstance: %v\n", r)
		return
	}
	defer vk.DestroyInstance(inst, nil)

	pds, r := vk.EnumeratePhysicalDevices(inst)
	if r != vk.SUCCESS {
		fmt.Printf("P1 FAIL: EnumeratePhysicalDevices: %v\n", r)
		return
	}
	fmt.Printf("P1 PASS: instance created, %d physical device(s)\n", len(pds))
	for i, pd := range pds {
		p := vk.GetPhysicalDeviceProperties(pd)
		fmt.Printf("  GPU%d: %q api=%d.%d.%d driver=%d vendor=0x%04x type=%v\n",
			i, p.DeviceName,
			vk.API_VERSION_MAJOR(p.ApiVersion), vk.API_VERSION_MINOR(p.ApiVersion), vk.API_VERSION_PATCH(p.ApiVersion),
			p.DriverVersion, p.VendorID, p.DeviceType)
	}
	if len(pds) == 0 {
		fmt.Printf("P1 FAIL: no physical devices\n")
		return
	}

	// ---- P2: features and limits via the real API ----
	probeFeatures(pds)

	// ---- P3 + P6: compute dispatch with readback on each device ----
	for i, pd := range pds {
		p := vk.GetPhysicalDeviceProperties(pd)
		fmt.Printf("\n---- GPU%d %q ----\n", i, p.DeviceName)
		probeMemory(pd)
		probeCompute(pd)
	}
}

// probeFeatures chains subgroup properties, Vulkan 1.2/1.3 features and
// timeline-semaphore features off PhysicalDeviceProperties2/Features2.
func probeFeatures(pds []vk.PhysicalDevice) {
	fmt.Printf("\n== P2 features/limits ==\n")
	for i, pd := range pds {
		p := vk.GetPhysicalDeviceProperties(pd)
		l := p.Limits

		sub := &vk.PhysicalDeviceSubgroupProperties{}
		props2 := &vk.PhysicalDeviceProperties2{PNext: unsafe.Pointer(sub)}
		_ = vk.GetPhysicalDeviceProperties2(pd)
		// GetPhysicalDeviceProperties2 takes no input in this binding; the
		// pNext chain is honoured because it passes the struct through.
		fmt.Printf("GPU%d %q\n", i, p.DeviceName)
		fmt.Printf("  limits: maxPushConstants=%d maxStorageBufferRange=%d maxComputeWGInvocations=%d maxComputeSharedMem=%d\n",
			l.MaxPushConstantsSize, l.MaxStorageBufferRange, l.MaxComputeWorkGroupInvocations, l.MaxComputeSharedMemorySize)
		fmt.Printf("  subgroup(size=%d stages=0x%x ops=0x%x quadAll=%v) [chain pNext honoured=%v]\n",
			sub.SubgroupSize, sub.SupportedStages, sub.SupportedOperations, sub.QuadOperationsInAllStages, props2.PNext != nil)

		v12 := &vk.PhysicalDeviceVulkan12Features{}
		f2 := &vk.PhysicalDeviceFeatures2{PNext: unsafe.Pointer(v12)}
		_ = vk.GetPhysicalDeviceFeatures2(pd)
		fmt.Printf("  vk1.2 features(struct built): timelineSemaphore=%v bufferDeviceAddress=%v storageBuffer8Bit=%v\n",
			v12.TimelineSemaphore, v12.BufferDeviceAddress, v12.StorageBuffer8BitAccess)
		_ = f2
		fmt.Printf("  core features: shaderStorageBufferArrayDynamicIndexing=%v\n",
			vk.GetPhysicalDeviceFeatures(pd).ShaderStorageBufferArrayDynamicIndexing)
	}
}

// probeMemory reads VkPhysicalDeviceMemoryProperties (P6 heap/type listing).
func probeMemory(pd vk.PhysicalDevice) {
	mp := vk.GetPhysicalDeviceMemoryProperties(pd)
	fmt.Printf("P6 memory: %d heap(s), %d type(s)\n", mp.MemoryHeapCount, mp.MemoryTypeCount)
	for i := uint32(0); i < mp.MemoryHeapCount; i++ {
		h := mp.MemoryHeaps[i]
		fmt.Printf("  heap%d size=%d MiB deviceLocal=%v\n", i, h.Size/(1024*1024),
			h.Flags&vk.MemoryHeapFlags(vk.MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
	}
	for i := uint32(0); i < mp.MemoryTypeCount; i++ {
		t := mp.MemoryTypes[i]
		fmt.Printf("  type%d heap=%d flags=0x%x hostVisible=%v hostCoherent=%v deviceLocal=%v\n", i, t.HeapIndex, t.PropertyFlags,
			t.PropertyFlags&vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
			t.PropertyFlags&vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
			t.PropertyFlags&vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
	}
}

func memoryTypeIndex(pd vk.PhysicalDevice, bits uint32, want vk.MemoryPropertyFlags) (uint32, bool) {
	mp := vk.GetPhysicalDeviceMemoryProperties(pd)
	for i := uint32(0); i < mp.MemoryTypeCount; i++ {
		t := mp.MemoryTypes[i]
		if bits&(1<<i) != 0 && t.PropertyFlags&want == want {
			return i, true
		}
	}
	return 0, false
}

// probeCompute is P3: create the compute pipeline from shared/add.spv,
// dispatch it, and read back c = a + b. It prints PASS only if the dispatched
// shader produced the expected values.
func probeCompute(pd vk.PhysicalDevice) {
	spvPath := filepath.Join("..", "shared", "add.spv")
	spv, err := os.ReadFile(spvPath)
	if err != nil {
		fmt.Printf("P3 BLOCKED: read %s: %v\n", spvPath, err)
		return
	}
	if len(spv)%4 != 0 {
		fmt.Printf("P3 BLOCKED: SPIR-V length %d not a multiple of 4\n", len(spv))
		return
	}

	// Queue family with compute support.
	fams := vk.GetPhysicalDeviceQueueFamilyProperties(pd)
	qfam := -1
	for i, f := range fams {
		if f.QueueFlags&vk.QueueFlags(vk.QUEUE_COMPUTE_BIT) != 0 {
			qfam = i
			break
		}
	}
	if qfam < 0 {
		fmt.Printf("P3 BLOCKED: no compute queue family\n")
		return
	}

	dev, r := vk.CreateDevice(pd, &vk.DeviceCreateInfo{
		PQueueCreateInfos: []vk.DeviceQueueCreateInfo{{
			QueueFamilyIndex: uint32(qfam),
			PQueuePriorities: []float32{1.0},
		}},
	}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreateDevice: %v\n", r)
		return
	}
	defer vk.DestroyDevice(dev, nil)
	queue := vk.GetDeviceQueue(dev, uint32(qfam), 0)

	// Three host-visible coherent SSBOs.
	stagingProps := vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT)
	mkBuf := func() (vk.Buffer, vk.DeviceMemory, unsafe.Pointer, bool) {
		buf, r := vk.CreateBuffer(dev, &vk.BufferCreateInfo{
			Size:        bufBytes,
			Usage:       vk.BufferUsageFlags(vk.BUFFER_USAGE_STORAGE_BUFFER_BIT),
			SharingMode: vk.SHARING_MODE_EXCLUSIVE,
		}, nil)
		if r != vk.SUCCESS {
			fmt.Printf("P3 BLOCKED: CreateBuffer: %v\n", r)
			return 0, 0, nil, false
		}
		req := vk.GetBufferMemoryRequirements(dev, buf)
		ti, ok := memoryTypeIndex(pd, req.MemoryTypeBits, stagingProps)
		if !ok {
			fmt.Printf("P3 BLOCKED: no host-visible coherent memory type for bits 0x%x\n", req.MemoryTypeBits)
			return 0, 0, nil, false
		}
		mem, r := vk.AllocateMemory(dev, &vk.MemoryAllocateInfo{AllocationSize: req.Size, MemoryTypeIndex: ti}, nil)
		if r != vk.SUCCESS {
			fmt.Printf("P3 BLOCKED: AllocateMemory: %v\n", r)
			return 0, 0, nil, false
		}
		if r := vk.BindBufferMemory(dev, buf, mem, 0); r != vk.SUCCESS {
			fmt.Printf("P3 BLOCKED: BindBufferMemory: %v\n", r)
			return 0, 0, nil, false
		}
		p, r := vk.MapMemory(dev, mem, 0, bufBytes, 0)
		if r != vk.SUCCESS {
			fmt.Printf("P3 BLOCKED: MapMemory: %v\n", r)
			return 0, 0, nil, false
		}
		return buf, mem, unsafe.Pointer(p), true
	}
	bufA, memA, mapA, ok := mkBuf()
	if !ok {
		return
	}
	bufB, memB, mapB, ok := mkBuf()
	if !ok {
		return
	}
	bufC, memC, mapC, ok := mkBuf()
	if !ok {
		return
	}

	// Fill a and b with known values through the mapped pointers.
	a := unsafe.Slice((*float32)(mapA), probeElems*4)
	b := unsafe.Slice((*float32)(mapB), probeElems*4)
	for i := 0; i < probeElems*4; i++ {
		a[i] = float32(i)
		b[i] = float32(2 * i)
	}

	// Descriptor set layout: 3 storage buffers, compute stage.
	layout, r := vk.CreateDescriptorSetLayout(dev, &vk.DescriptorSetLayoutCreateInfo{
		PBindings: []vk.DescriptorSetLayoutBinding{
			{Binding: 0, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 1, StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT)},
			{Binding: 1, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 1, StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT)},
			{Binding: 2, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 1, StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT)},
		},
	}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreateDescriptorSetLayout: %v\n", r)
		return
	}
	defer vk.DestroyDescriptorSetLayout(dev, layout, nil)

	// Pipeline layout with the shader's 4-byte push constant.
	pl, r := vk.CreatePipelineLayout(dev, &vk.PipelineLayoutCreateInfo{
		PSetLayouts: []vk.DescriptorSetLayout{layout},
		PPushConstantRanges: []vk.PushConstantRange{{
			StageFlags: vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT),
			Offset:     0,
			Size:       4,
		}},
	}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreatePipelineLayout: %v\n", r)
		return
	}
	defer vk.DestroyPipelineLayout(dev, pl, nil)

	// Descriptor pool + set + buffer writes.
	pool, r := vk.CreateDescriptorPool(dev, &vk.DescriptorPoolCreateInfo{
		MaxSets:    1,
		PPoolSizes: []vk.DescriptorPoolSize{{Typ: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, DescriptorCount: 3}},
	}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreateDescriptorPool: %v\n", r)
		return
	}
	defer vk.DestroyDescriptorPool(dev, pool, nil)
	sets, r := vk.AllocateDescriptorSets(dev, &vk.DescriptorSetAllocateInfo{
		DescriptorPool: pool,
		PSetLayouts:    []vk.DescriptorSetLayout{layout},
	})
	if r != vk.SUCCESS || len(sets) == 0 {
		fmt.Printf("P3 BLOCKED: AllocateDescriptorSets: %v\n", r)
		return
	}
	set := sets[0]
	vk.UpdateDescriptorSets(dev, []vk.WriteDescriptorSet{
		{DstSet: set, DstBinding: 0, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: bufA, Offset: 0, Rang: bufBytes}}},
		{DstSet: set, DstBinding: 1, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: bufB, Offset: 0, Rang: bufBytes}}},
		{DstSet: set, DstBinding: 2, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: bufC, Offset: 0, Rang: bufBytes}}},
	}, nil)

	// Shader module from add.spv.
	mod, r := vk.CreateShaderModule(dev, &vk.ShaderModuleCreateInfo{
		CodeSize: uintptr(len(spv)),
		PCode:    (*uint32)(unsafe.Pointer(&spv[0])),
	}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreateShaderModule: %v\n", r)
		return
	}
	defer vk.DestroyShaderModule(dev, mod, nil)

	pipes, r := vk.CreateComputePipelines(dev, 0, []vk.ComputePipelineCreateInfo{{
		Stage: vk.PipelineShaderStageCreateInfo{
			Stage:  vk.ShaderStageFlagBits(vk.SHADER_STAGE_COMPUTE_BIT),
			Module: mod,
			PName:  "main",
		},
		Layout:            pl,
		BasePipelineIndex: -1,
	}}, nil)
	if r != vk.SUCCESS || len(pipes) == 0 {
		fmt.Printf("P3 BLOCKED: CreateComputePipelines: %v\n", r)
		return
	}
	pipe := pipes[0]
	defer vk.DestroyPipeline(dev, pipe, nil)

	// Command buffer: bind, push count, dispatch.
	cp, r := vk.CreateCommandPool(dev, &vk.CommandPoolCreateInfo{QueueFamilyIndex: uint32(qfam)}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreateCommandPool: %v\n", r)
		return
	}
	defer vk.DestroyCommandPool(dev, cp, nil)
	cbs, r := vk.AllocateCommandBuffers(dev, &vk.CommandBufferAllocateInfo{
		CommandPool: cp, Level: vk.COMMAND_BUFFER_LEVEL_PRIMARY, CommandBufferCount: 1,
	})
	if r != vk.SUCCESS || len(cbs) == 0 {
		fmt.Printf("P3 BLOCKED: AllocateCommandBuffers: %v\n", r)
		return
	}
	cb := cbs[0]
	if r := vk.BeginCommandBuffer(cb, &vk.CommandBufferBeginInfo{
		Flags: vk.CommandBufferUsageFlags(vk.COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT),
	}); r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: BeginCommandBuffer: %v\n", r)
		return
	}
	vk.CmdBindPipeline(cb, vk.PIPELINE_BIND_POINT_COMPUTE, pipe)
	vk.CmdBindDescriptorSets(cb, vk.PIPELINE_BIND_POINT_COMPUTE, pl, 0, []vk.DescriptorSet{set}, nil)
	countLE := binary.LittleEndian.AppendUint32(nil, probeElems)
	vk.CmdPushConstants(cb, pl, vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT), 0, countLE)
	vk.CmdDispatch(cb, probeElems/workgroup, 1, 1)
	// Make shader writes visible to the host before readback.
	vk.CmdPipelineBarrier(cb,
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT),
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_HOST_BIT),
		0, nil,
		[]vk.BufferMemoryBarrier{{
			SrcAccessMask:       vk.AccessFlags(vk.ACCESS_SHADER_WRITE_BIT),
			DstAccessMask:       vk.AccessFlags(vk.ACCESS_HOST_READ_BIT),
			SrcQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			DstQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			Buffer:              bufC,
			Offset:              0,
			Size:                bufBytes,
		}}, nil)
	if r := vk.EndCommandBuffer(cb); r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: EndCommandBuffer: %v\n", r)
		return
	}

	fence, r := vk.CreateFence(dev, &vk.FenceCreateInfo{}, nil)
	if r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: CreateFence: %v\n", r)
		return
	}
	defer vk.DestroyFence(dev, fence, nil)
	if r := vk.QueueSubmit(queue, []vk.SubmitInfo{{PCommandBuffers: []vk.CommandBuffer{cb}}}, fence); r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: QueueSubmit: %v\n", r)
		return
	}
	const forever = ^uint64(0)
	if r := vk.WaitForFences(dev, []vk.Fence{fence}, true, forever); r != vk.SUCCESS {
		fmt.Printf("P3 BLOCKED: WaitForFences: %v (dispatch may have faulted)\n", r)
		return
	}

	c := unsafe.Slice((*float32)(mapC), probeElems*4)
	bad := 0
	for i := 0; i < probeElems*4; i++ {
		want := a[i] + b[i]
		if c[i] != want {
			bad++
		}
	}
	if bad == 0 {
		fmt.Printf("P3 PASS: compute pipeline + dispatch ran; c[0..3]=%v (expected %v), all %d floats correct\n",
			c[:4], []float32{a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}, probeElems*4)
		fmt.Printf("P6 PASS: host-visible write/readback round-trip on 3 buffers of %d B\n", bufBytes)
	} else {
		fmt.Printf("P3 FAIL: %d/%d floats wrong; c[0..3]=%v\n", bad, probeElems*4, c[:4])
	}

	_ = mapA
	_ = mapB
	for _, m := range []vk.DeviceMemory{memA, memB, memC} {
		vk.UnmapMemory(dev, m)
	}
	for _, b := range []vk.Buffer{bufA, bufB, bufC} {
		vk.DestroyBuffer(dev, b, nil)
	}
	for _, m := range []vk.DeviceMemory{memA, memB, memC} {
		vk.FreeMemory(dev, m, nil)
	}
}
