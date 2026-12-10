//go:build linux

package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"unsafe"

	vk "github.com/christerso/vulkan-go/vk"
	vulkan "github.com/christerso/vulkan-go/vulkan"
)

const (
	probeElems = 256 // vec4 elements per buffer
	vec4Bytes  = 16
	bufBytes   = probeElems * vec4Bytes
	workgroup  = 64 // matches local_size_x in add.comp
)

// run executes the probes in order and returns 0 (all PASS), 1 (any FAIL) or
// 2 (any BLOCKED).
func run(shaderPath string) int {
	if err := vk.Load(); err != nil {
		fmt.Printf("P0 loader: BLOCKED: %v\n", err)
		fmt.Printf("P1..P6: BLOCKED (no Vulkan loader)\n")
		return 2
	}
	var loaderVer uint32
	if vulkan.VkEnumerateInstanceVersion != nil {
		if res := vulkan.VkEnumerateInstanceVersion(unsafe.Pointer(&loaderVer)); int32(res) != 0 {
			fmt.Printf("P0 loader: BLOCKED: vkEnumerateInstanceVersion: VkResult(%d)\n", int32(res))
			fmt.Printf("P1..P6: BLOCKED (no loader version)\n")
			return 2
		}
	} else {
		loaderVer = vk.MakeAPIVersion(0, 1, 0, 0)
	}
	fmt.Printf("P0 loader: libvulkan.so.1 loaded; loader API %d.%d.%d\n",
		vk.VersionMajor(loaderVer), vk.VersionMinor(loaderVer), vk.VersionPatch(loaderVer))

	api := loaderVer
	if api > vk.APIVersion12 { // the probes only need Vulkan 1.2 structures
		api = vk.APIVersion12
	}
	inst, err := vk.CreateInstance(vk.InstanceConfig{
		ApplicationName: "faust-vk-poc",
		EngineName:      "faust",
		APIVersion:      api,
	})
	if err != nil {
		fmt.Printf("P1 FAIL: vkCreateInstance: %v\n", err)
		fmt.Printf("P2..P6: BLOCKED (no instance)\n")
		return 1
	}
	defer inst.Destroy()

	// ---- P1: enumerate physical devices ----
	devs, err := inst.EnumeratePhysicalDevices()
	if err != nil {
		fmt.Printf("P1 FAIL: %v\n", err)
		fmt.Printf("P2..P6: BLOCKED (enumeration failed)\n")
		return 1
	}
	if len(devs) == 0 {
		fmt.Printf("P1 FAIL: vkEnumeratePhysicalDevices returned 0 devices\n")
		fmt.Printf("P2..P6: BLOCKED (no physical device)\n")
		return 1
	}
	pd := devs[0]
	for i, d := range devs {
		info := d.Info()
		fmt.Printf("  [%d] %q type=%s api=%d.%d.%d vendor=0x%04x device=0x%04x driver=0x%08x\n",
			i, info.Name, info.Type,
			vk.VersionMajor(info.APIVersion), vk.VersionMinor(info.APIVersion), vk.VersionPatch(info.APIVersion),
			info.VendorID, info.DeviceID, info.DriverVersion)
		if info.Type == vk.DeviceTypeDiscreteGPU {
			pd = d
		}
	}
	fmt.Printf("P1 PASS: %d physical device(s); probing %q\n", len(devs), pd.Info().Name)

	computeFamily, haveCompute := uint32(0), false
	for i, f := range pd.QueueFamilies() {
		fmt.Printf("  queue family %d: count=%d flags=0x%02x%s\n", i, f.QueueCount, f.QueueFlags, queueFlagStr(f.QueueFlags))
		if !haveCompute && f.QueueFlags&vk.QueueComputeBit != 0 {
			computeFamily, haveCompute = uint32(i), true
		}
	}

	// ---- P2: features / limits via the real API ----
	var props vulkan.VkPhysicalDeviceProperties
	vulkan.VkGetPhysicalDeviceProperties(vulkan.VkPhysicalDevice(pd), unsafe.Pointer(&props))

	sub := vulkan.VkPhysicalDeviceSubgroupProperties{
		SType: vulkan.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
	}
	props2 := vulkan.VkPhysicalDeviceProperties2{
		SType: vulkan.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
		PNext: unsafe.Pointer(&sub),
	}
	vulkan.VkGetPhysicalDeviceProperties2(vulkan.VkPhysicalDevice(pd), unsafe.Pointer(&props2))

	query12 := props.ApiVersion >= vk.APIVersion12 && api >= vk.APIVersion12
	v12 := vulkan.VkPhysicalDeviceVulkan12Features{
		SType: vulkan.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
	}
	f2 := vulkan.VkPhysicalDeviceFeatures2{
		SType: vulkan.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
	}
	if query12 {
		f2.PNext = unsafe.Pointer(&v12)
	}
	vulkan.VkGetPhysicalDeviceFeatures2(vulkan.VkPhysicalDevice(pd), unsafe.Pointer(&f2))

	lim := props.Limits
	fmt.Printf("P2 PASS: queried via vkGetPhysicalDeviceProperties/Properties2/Features2\n")
	fmt.Printf("  subgroup: size=%d supportedStages=0x%x supportedOps=0x%x computeStage=%v\n",
		sub.SubgroupSize, uint32(sub.SupportedStages), uint32(sub.SupportedOperations),
		sub.SupportedStages&vulkan.VK_SHADER_STAGE_COMPUTE_BIT != 0)
	if query12 {
		fmt.Printf("  timelineSemaphore: %v\n", v12.TimelineSemaphore == vulkan.VK_TRUE)
		fmt.Printf("  storageBuffer8BitAccess: %v storagePushConstant8: %v\n",
			v12.StorageBuffer8BitAccess == vulkan.VK_TRUE, v12.StoragePushConstant8 == vulkan.VK_TRUE)
	} else {
		fmt.Printf("  timelineSemaphore: UNKNOWN (device api %d.%d or instance api below 1.2)\n",
			vk.VersionMajor(props.ApiVersion), vk.VersionMinor(props.ApiVersion))
	}
	fmt.Printf("  pushConstants: maxPushConstantsSize=%d\n", lim.MaxPushConstantsSize)
	fmt.Printf("  storage: maxStorageBufferRange=%d maxPerStageStorageBuffers=%d maxDescriptorSetStorageBuffers=%d\n",
		lim.MaxStorageBufferRange, lim.MaxPerStageDescriptorStorageBuffers, lim.MaxDescriptorSetStorageBuffers)
	fmt.Printf("  compute: maxWorkGroupCount=%v maxInvocations=%d maxWorkGroupSize=%v\n",
		lim.MaxComputeWorkGroupCount, lim.MaxComputeWorkGroupInvocations, lim.MaxComputeWorkGroupSize)

	worst := 0
	record := func(c int) {
		if c > worst {
			worst = c
		}
	}
	if haveCompute {
		record(probeCompute(pd, computeFamily, shaderPath))
	} else {
		fmt.Printf("P3 BLOCKED: no queue family with VK_QUEUE_COMPUTE_BIT\n")
		record(2)
	}
	record(probeMemory(pd))
	return worst
}

// probeCompute runs add.spv (c = a + b) over probeElems vec4 elements and
// verifies the readback. PASS requires the dispatch to actually execute and
// every component to match.
func probeCompute(pd vk.PhysicalDevice, family uint32, shaderPath string) int {
	dev, queue, err := pd.CreateDevice(vk.DeviceConfig{GraphicsFamily: family})
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreateDevice: %v\n", err)
		return 2
	}
	defer dev.Destroy()

	code, err := os.ReadFile(shaderPath)
	if err != nil {
		fmt.Printf("P3 BLOCKED: read shader: %v\n", err)
		return 2
	}
	if len(code) == 0 || len(code)%4 != 0 {
		fmt.Printf("P3 BLOCKED: shader %s: %d bytes is not SPIR-V word aligned\n", shaderPath, len(code))
		return 2
	}
	if magic := binary.LittleEndian.Uint32(code); magic != 0x07230203 {
		fmt.Printf("P3 BLOCKED: shader %s: bad SPIR-V magic 0x%08x\n", shaderPath, magic)
		return 2
	}

	mod, err := dev.CreateShaderModule(code)
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreateShaderModule: %v\n", err)
		return 2
	}
	defer dev.DestroyShaderModule(mod)

	stageFlags := uint32(vulkan.VK_SHADER_STAGE_COMPUTE_BIT)
	dsl, err := dev.CreateDescriptorSetLayout([]vk.DescriptorBinding{
		{Binding: 0, Type: vk.DescriptorStorageBuffer, Count: 1, Stages: stageFlags},
		{Binding: 1, Type: vk.DescriptorStorageBuffer, Count: 1, Stages: stageFlags},
		{Binding: 2, Type: vk.DescriptorStorageBuffer, Count: 1, Stages: stageFlags},
	})
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreateDescriptorSetLayout: %v\n", err)
		return 2
	}
	defer dev.DestroyDescriptorSetLayout(dsl)

	layout, err := dev.CreatePipelineLayout([]vk.DescriptorSetLayout{dsl}, stageFlags, 4) // uint count
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreatePipelineLayout: %v\n", err)
		return 2
	}
	defer dev.DestroyPipelineLayout(layout)

	entry := append([]byte("main"), 0)
	stage := vulkan.VkPipelineShaderStageCreateInfo{
		SType:  vulkan.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		Stage:  vulkan.VK_SHADER_STAGE_COMPUTE_BIT,
		Module: vulkan.VkShaderModule(mod),
		PName:  unsafe.Pointer(&entry[0]),
	}
	cpi := vulkan.VkComputePipelineCreateInfo{
		SType:             vulkan.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		Stage:             stage,
		Layout:            vulkan.VkPipelineLayout(layout),
		BasePipelineIndex: -1,
	}
	var pipeline vulkan.VkPipeline
	if res := vulkan.VkCreateComputePipelines(vulkan.VkDevice(dev), 0, 1, unsafe.Pointer(&cpi), nil, unsafe.Pointer(&pipeline)); int32(res) != 0 {
		fmt.Printf("P3 BLOCKED: vkCreateComputePipelines: VkResult(%d)\n", int32(res))
		return 2
	}
	defer vulkan.VkDestroyPipeline(vulkan.VkDevice(dev), pipeline, nil)

	newBuf := func() (vk.AllocBuffer, error) {
		return dev.CreateBuffer(pd, vk.BufferConfig{
			Size:       bufBytes,
			Usage:      vk.BufferUsageStorageBuffer,
			Properties: vk.MemoryHostVisible | vk.MemoryHostCoherent,
			Map:        true,
		})
	}
	bufA, err := newBuf()
	if err != nil {
		fmt.Printf("P3 BLOCKED: buffer A: %v\n", err)
		return 2
	}
	defer dev.DestroyBuffer(bufA)
	bufB, err := newBuf()
	if err != nil {
		fmt.Printf("P3 BLOCKED: buffer B: %v\n", err)
		return 2
	}
	defer dev.DestroyBuffer(bufB)
	bufC, err := newBuf()
	if err != nil {
		fmt.Printf("P3 BLOCKED: buffer C: %v\n", err)
		return 2
	}
	defer dev.DestroyBuffer(bufC)

	fa := unsafe.Slice((*float32)(bufA.Mapped), probeElems*4)
	fb := unsafe.Slice((*float32)(bufB.Mapped), probeElems*4)
	fc := unsafe.Slice((*float32)(bufC.Mapped), probeElems*4)
	for i := 0; i < probeElems; i++ {
		for j := 0; j < 4; j++ {
			k := i*4 + j
			fa[k] = float32(i%7) + 1
			fb[k] = float32(j) + 0.5
			fc[k] = 0
		}
	}

	pool, err := dev.CreateDescriptorPool(1, map[vk.DescriptorType]uint32{vk.DescriptorStorageBuffer: 3})
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreateDescriptorPool: %v\n", err)
		return 2
	}
	defer dev.DestroyDescriptorPool(pool)
	set, err := dev.AllocateDescriptorSet(pool, dsl)
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkAllocateDescriptorSets: %v\n", err)
		return 2
	}
	dev.UpdateBufferDescriptor(set, 0, vk.DescriptorStorageBuffer, bufA.Buffer, 0, vk.WholeSize)
	dev.UpdateBufferDescriptor(set, 1, vk.DescriptorStorageBuffer, bufB.Buffer, 0, vk.WholeSize)
	dev.UpdateBufferDescriptor(set, 2, vk.DescriptorStorageBuffer, bufC.Buffer, 0, vk.WholeSize)

	cmdPool, err := dev.CreateCommandPool(family)
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreateCommandPool: %v\n", err)
		return 2
	}
	defer dev.DestroyCommandPool(cmdPool)
	cmds, err := dev.AllocateCommandBuffers(cmdPool, 1)
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkAllocateCommandBuffers: %v\n", err)
		return 2
	}
	cmd := cmds[0]
	rawCmd := vulkan.VkCommandBuffer(cmd)
	if err := cmd.Begin(vk.CommandBufferOneTimeSubmit); err != nil {
		fmt.Printf("P3 BLOCKED: vkBeginCommandBuffer: %v\n", err)
		return 2
	}

	pre := vulkan.VkMemoryBarrier{
		SType:         vulkan.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		SrcAccessMask: vulkan.VK_ACCESS_HOST_WRITE_BIT,
		DstAccessMask: vulkan.VK_ACCESS_SHADER_READ_BIT | vulkan.VK_ACCESS_SHADER_WRITE_BIT,
	}
	vulkan.VkCmdPipelineBarrier(rawCmd, vulkan.VK_PIPELINE_STAGE_HOST_BIT, vulkan.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
		1, unsafe.Pointer(&pre), 0, nil, 0, nil)

	vulkan.VkCmdBindPipeline(rawCmd, vulkan.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
	rawSet := vulkan.VkDescriptorSet(set)
	vulkan.VkCmdBindDescriptorSets(rawCmd, vulkan.VK_PIPELINE_BIND_POINT_COMPUTE, vulkan.VkPipelineLayout(layout),
		0, 1, unsafe.Pointer(&rawSet), 0, nil)
	count := uint32(probeElems)
	vulkan.VkCmdPushConstants(rawCmd, vulkan.VkPipelineLayout(layout), vulkan.VK_SHADER_STAGE_COMPUTE_BIT,
		0, 4, unsafe.Pointer(&count))
	vulkan.VkCmdDispatch(rawCmd, probeElems/workgroup, 1, 1)

	post := vulkan.VkMemoryBarrier{
		SType:         vulkan.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		SrcAccessMask: vulkan.VK_ACCESS_SHADER_WRITE_BIT,
		DstAccessMask: vulkan.VK_ACCESS_HOST_READ_BIT,
	}
	vulkan.VkCmdPipelineBarrier(rawCmd, vulkan.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vulkan.VK_PIPELINE_STAGE_HOST_BIT, 0,
		1, unsafe.Pointer(&post), 0, nil, 0, nil)

	if err := cmd.End(); err != nil {
		fmt.Printf("P3 BLOCKED: vkEndCommandBuffer: %v\n", err)
		return 2
	}

	fence, err := dev.CreateFence(false)
	if err != nil {
		fmt.Printf("P3 BLOCKED: vkCreateFence: %v\n", err)
		return 2
	}
	defer dev.DestroyFence(fence)
	if err := queue.Submit(vk.SubmitConfig{Command: cmd, Fence: fence}); err != nil {
		fmt.Printf("P3 BLOCKED: vkQueueSubmit: %v\n", err)
		return 2
	}
	if err := dev.WaitFence(fence, 10_000_000_000); err != nil { // 10 s
		fmt.Printf("P3 BLOCKED: vkWaitForFences: %v\n", err)
		return 2
	}

	mismatch, firstBad := 0, -1
	for k := range fc {
		if fc[k] != fa[k]+fb[k] {
			if firstBad < 0 {
				firstBad = k
			}
			mismatch++
		}
	}
	if mismatch != 0 {
		fmt.Printf("P3 FAIL: %d/%d components wrong; first at %d: got %v want %v\n",
			mismatch, len(fc), firstBad, fc[firstBad], fa[firstBad]+fb[firstBad])
		return 1
	}
	fmt.Printf("P3 PASS: dispatched %d groups of %d; readback verified %d vec4 (c=a+b)\n",
		probeElems/workgroup, workgroup, probeElems)
	return 0
}

// probeMemory reports the physical device's memory heaps and types.
func probeMemory(pd vk.PhysicalDevice) int {
	var mp vulkan.VkPhysicalDeviceMemoryProperties
	vulkan.VkGetPhysicalDeviceMemoryProperties(vulkan.VkPhysicalDevice(pd), unsafe.Pointer(&mp))
	if mp.MemoryHeapCount == 0 || mp.MemoryTypeCount == 0 {
		fmt.Printf("P6 FAIL: heaps=%d types=%d\n", mp.MemoryHeapCount, mp.MemoryTypeCount)
		return 1
	}
	fmt.Printf("P6 PASS: %d memory heap(s), %d memory type(s)\n", mp.MemoryHeapCount, mp.MemoryTypeCount)
	for i := 0; i < int(mp.MemoryHeapCount); i++ {
		h := mp.MemoryHeaps[i]
		fmt.Printf("  heap %d: %d MiB flags=0x%x%s\n", i, h.Size/(1024*1024), uint32(h.Flags), heapFlagStr(uint32(h.Flags)))
	}
	for i := 0; i < int(mp.MemoryTypeCount); i++ {
		t := mp.MemoryTypes[i]
		fmt.Printf("  type %d: heap=%d flags=0x%x%s\n", i, t.HeapIndex, uint32(t.PropertyFlags), memFlagStr(uint32(t.PropertyFlags)))
	}
	return 0
}

func queueFlagStr(f uint32) string {
	s := ""
	if f&vk.QueueGraphicsBit != 0 {
		s += " GRAPHICS"
	}
	if f&vk.QueueComputeBit != 0 {
		s += " COMPUTE"
	}
	if f&vk.QueueTransferBit != 0 {
		s += " TRANSFER"
	}
	return s
}

func heapFlagStr(f uint32) string {
	if f&vulkan.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0 {
		return " DEVICE_LOCAL"
	}
	return ""
}

func memFlagStr(f uint32) string {
	s := ""
	if f&vk.MemoryDeviceLocal != 0 {
		s += " DEVICE_LOCAL"
	}
	if f&vk.MemoryHostVisible != 0 {
		s += " HOST_VISIBLE"
	}
	if f&vk.MemoryHostCoherent != 0 {
		s += " HOST_COHERENT"
	}
	return s
}
