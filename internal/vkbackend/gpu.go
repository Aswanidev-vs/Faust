//go:build faust_vulkan

// Vulkan compute backend for quant.GPUBackend: Q4_0/Q6_K matvecs dispatched
// to a single compute queue. All Vulkan work is serialized by the backend
// mutex; every public entry point recovers instead of panicking, because the
// caller falls back to CPU kernels on a false/error return.
package vkbackend

import (
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"faust/internal/quant"
	vk "github.com/bbredesen/go-vk"
)

//go:embed shaders/matvec_q4.spv
var matvecQ4SPV []byte

//go:embed shaders/matvec_q6.spv
var matvecQ6SPV []byte

//go:embed shaders/matmul_q4.spv
var matmulQ4SPV []byte

//go:embed shaders/matmul_q6.spv
var matmulQ6SPV []byte

const (
	kindQ4_0 = iota
	kindQ6_K
)

var errInitPanicked = errors.New("vkbackend: device init panicked")

type gpuBackend struct {
	mu        sync.Mutex
	dev       *deviceState
	initErr   error
	attempted bool
	liveBytes int64 // device bytes held by live weights (budget accounting)
}

var (
	_ quant.GPUBackend = (*gpuBackend)(nil)
	_ quant.GPUWeight  = (*gpuWeight)(nil)
)

// NewGPUBackend returns a lazy Vulkan backend. No Vulkan object is created
// (and no loader call is made) until first use.
func NewGPUBackend() quant.GPUBackend { return &gpuBackend{} }

// ensureLocked initializes the device on first use. The failure (if any) is
// cached so a GPU-less machine pays the probe cost once. b.mu must be held.
func (b *gpuBackend) ensureLocked() error {
	if b.dev != nil {
		return nil
	}
	if b.initErr != nil {
		return b.initErr
	}
	if b.attempted {
		return errInitPanicked
	}
	b.attempted = true
	dev, err := initDevice()
	if err != nil {
		b.initErr = err
		return err
	}
	b.dev = dev
	return nil
}

func (b *gpuBackend) BudgetBytes() (budget int64) {
	defer func() {
		if recover() != nil {
			budget = 0
		}
	}()
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLocked(); err != nil {
		return 0
	}
	// Remaining budget: the static heap-derived budget minus what live
	// weights already hold, so repeated offload calls cannot overcommit.
	if rem := b.dev.budget - b.liveBytes; rem > 0 {
		return rem
	}
	return 0
}

func (b *gpuBackend) DeviceName() (name string) {
	defer func() {
		if recover() != nil {
			name = ""
		}
	}()
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLocked(); err != nil {
		return ""
	}
	return b.dev.name
}

func (b *gpuBackend) UploadQ4_0(w []byte, rows, cols int) (h quant.GPUWeight, err error) {
	defer func() {
		if recover() != nil {
			h, err = nil, fmt.Errorf("vkbackend: UploadQ4_0 panicked")
		}
	}()
	if rows <= 0 || cols <= 0 || cols%quant.Q4_0BlockValues != 0 {
		return nil, fmt.Errorf("%w: vkbackend: Q4_0 rows %d cols %d (cols must be a positive multiple of %d)", quant.ErrLayout, rows, cols, quant.Q4_0BlockValues)
	}
	rowBytes := cols / quant.Q4_0BlockValues * quant.Q4_0BlockBytes
	if len(w) != rows*rowBytes {
		return nil, fmt.Errorf("%w: vkbackend: Q4_0 weights %d bytes, want %d (rows %d cols %d)", quant.ErrLayout, len(w), rows*rowBytes, rows, cols)
	}
	return b.upload(kindQ4_0, w, rows, cols, rowBytes)
}

func (b *gpuBackend) UploadQ6_K(w []byte, rows, cols int) (h quant.GPUWeight, err error) {
	defer func() {
		if recover() != nil {
			h, err = nil, fmt.Errorf("vkbackend: UploadQ6_K panicked")
		}
	}()
	if rows <= 0 || cols <= 0 || cols%quant.Q6_KBlockValues != 0 {
		return nil, fmt.Errorf("%w: vkbackend: Q6_K rows %d cols %d (cols must be a positive multiple of %d)", quant.ErrLayout, rows, cols, quant.Q6_KBlockValues)
	}
	rowBytes := cols / quant.Q6_KBlockValues * quant.Q6_KBlockBytes
	if len(w) != rows*rowBytes {
		return nil, fmt.Errorf("%w: vkbackend: Q6_K weights %d bytes, want %d (rows %d cols %d)", quant.ErrLayout, len(w), rows*rowBytes, rows, cols)
	}
	return b.upload(kindQ6_K, w, rows, cols, rowBytes)
}

// upload copies w into a fresh device-local buffer via a host-visible
// staging buffer and a one-time command buffer. b.mu is not held on entry.
func (b *gpuBackend) upload(kind int, w []byte, rows, cols, rowBytes int) (quant.GPUWeight, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLocked(); err != nil {
		return nil, err
	}
	d := b.dev
	hostFlags := vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT)
	staging, err := createBufferAlloc(d.dev, d.memProps, uint64(len(w)),
		vk.BufferUsageFlags(vk.BUFFER_USAGE_TRANSFER_SRC_BIT), hostFlags, true)
	if err != nil {
		return nil, fmt.Errorf("vkbackend: staging buffer: %w", err)
	}
	copy(unsafe.Slice(staging.ptr, len(w)), w)

	weightUsage := vk.BufferUsageFlags(vk.BUFFER_USAGE_TRANSFER_DST_BIT | vk.BUFFER_USAGE_STORAGE_BUFFER_BIT)
	// Pad the allocation (and descriptor range) to a multiple of 4 bytes:
	// block sizes 18/210 are 2 mod 4, so the final block's trailing loads
	// touch the last word; an exact-size range could read back zeroed by
	// robust access on some drivers.
	allocSize := uint64((len(w) + 3) &^ 3)
	weight, err := createBufferAlloc(d.dev, d.memProps, allocSize, weightUsage,
		vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT), false)
	if err != nil {
		// Some integrated parts expose no device-local type for a plain
		// buffer; fall back to any compatible type rather than failing.
		weight, err = createBufferAlloc(d.dev, d.memProps, allocSize, weightUsage, 0, false)
	}
	if err != nil {
		destroyAlloc(d.dev, staging)
		return nil, fmt.Errorf("vkbackend: weight buffer: %w", err)
	}
	destAlloc := weight
	cleanup := func(e error) (quant.GPUWeight, error) {
		destroyAlloc(d.dev, destAlloc)
		destroyAlloc(d.dev, staging)
		return nil, e
	}

	if err := d.beginLocked(); err != nil {
		return cleanup(fmt.Errorf("vkbackend: upload begin: %w", err))
	}
	vk.CmdCopyBuffer(d.cmdBuf, staging.buf, weight.buf, []vk.BufferCopy{
		{SrcOffset: 0, DstOffset: 0, Size: vk.DeviceSize(len(w))},
	})
	vk.CmdPipelineBarrier(d.cmdBuf,
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_TRANSFER_BIT),
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT),
		0, nil,
		[]vk.BufferMemoryBarrier{{
			SrcAccessMask:       vk.AccessFlags(vk.ACCESS_TRANSFER_WRITE_BIT),
			DstAccessMask:       vk.AccessFlags(vk.ACCESS_SHADER_READ_BIT),
			SrcQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			DstQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			Buffer:              weight.buf,
			Offset:              0,
			Size:                weight.size,
		}}, nil)
	if err := d.endAndSubmitLocked(); err != nil {
		return cleanup(fmt.Errorf("vkbackend: upload submit: %w", err))
	}
	// Fence already waited in endAndSubmitLocked; wait idle again before
	// freeing staging so no copy can still be reading it.
	if r := vk.DeviceWaitIdle(d.dev); r != vk.SUCCESS {
		return cleanup(fmt.Errorf("vkbackend: upload DeviceWaitIdle: %w", r))
	}
	destroyAlloc(d.dev, staging)

	sets, r := vk.AllocateDescriptorSets(d.dev, &vk.DescriptorSetAllocateInfo{
		DescriptorPool: d.pool,
		PSetLayouts:    []vk.DescriptorSetLayout{d.setLayout},
	})
	if r != vk.SUCCESS || len(sets) == 0 {
		destroyAlloc(d.dev, destAlloc)
		return nil, fmt.Errorf("vkbackend: AllocateDescriptorSets(weight): %w", r)
	}
	h := &gpuWeight{
		backend: b, kind: kind, alloc: weight, set: sets[0],
		rows: rows, cols: cols, rowBytes: rowBytes,
	}
	b.liveBytes += int64(weight.size)
	// Bindings 1/2 are rewritten per MatVec (act/dst buffers grow); writing
	// them now keeps the set fully defined from the start.
	vk.UpdateDescriptorSets(d.dev, []vk.WriteDescriptorSet{
		{DstSet: h.set, DstBinding: 0, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: weight.buf, Offset: 0, Rang: weight.size}}},
		{DstSet: h.set, DstBinding: 1, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: d.act.buf, Offset: 0, Rang: d.act.size}}},
		{DstSet: h.set, DstBinding: 2, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: d.dst.buf, Offset: 0, Rang: d.dst.size}}},
	}, nil)
	return h, nil
}

func (b *gpuBackend) MatVecQ4_0(h quant.GPUWeight, dst, x []float32) (ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	return b.matVec(kindQ4_0, h, dst, x)
}

func (b *gpuBackend) MatVecQ6_K(h quant.GPUWeight, dst, x []float32) (ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	return b.matVec(kindQ6_K, h, dst, x)
}

func (b *gpuBackend) MatMulQ4_0(h quant.GPUWeight, dst, x []float32, tokens, rows, cols int) (ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	return b.dispatch(kindQ4_0, h, dst, x, tokens, rows, cols)
}

func (b *gpuBackend) MatMulQ6_K(h quant.GPUWeight, dst, x []float32, tokens, rows, cols int) (ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	return b.dispatch(kindQ6_K, h, dst, x, tokens, rows, cols)
}

func (b *gpuBackend) matVec(kind int, h quant.GPUWeight, dst, x []float32) bool {
	return b.dispatch(kind, h, dst, x, 1, 0, 0)
}

// dispatch runs one synchronized submit. tokens==1 uses the matvec
// pipelines (x is one activation vector); tokens>1 uses the matmul
// pipelines (x holds tokens vectors, all tokens in one dispatch).
func (b *gpuBackend) dispatch(kind int, h quant.GPUWeight, dst, x []float32, tokens, rows, cols int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()

	hw, isHW := h.(*gpuWeight)
	if !isHW || hw == nil || hw.backend != b || hw.kind != kind || hw.released {
		return false
	}
	if tokens <= 0 {
		return false
	}
	if tokens == 1 {
		rows, cols = hw.rows, hw.cols
	} else if rows != hw.rows || cols != hw.cols {
		return false
	}
	if len(dst) < tokens*rows || len(x) < tokens*cols {
		return false
	}
	if err := b.ensureLocked(); err != nil || b.dev == nil || b.dev.dead {
		return false
	}
	d := b.dev
	if !d.ensureActLocked(uint64(tokens*cols)*4) || !d.ensureDstLocked(uint64(tokens*rows)*4) {
		return false
	}
	// Point this weight's set at the current act/dst buffers (they may have
	// just been reallocated). Dispatches are serialized by b.mu, so the
	// update cannot race a submission.
	vk.UpdateDescriptorSets(d.dev, []vk.WriteDescriptorSet{
		{DstSet: hw.set, DstBinding: 1, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: d.act.buf, Offset: 0, Rang: d.act.size}}},
		{DstSet: hw.set, DstBinding: 2, DescriptorType: vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, PBufferInfo: []vk.DescriptorBufferInfo{{Buffer: d.dst.buf, Offset: 0, Rang: d.dst.size}}},
	}, nil)

	actStageF32 := unsafe.Slice((*float32)(unsafe.Pointer(d.actStage.ptr)), tokens*cols)
	copy(actStageF32, x[:tokens*cols])

	if err := d.beginLocked(); err != nil {
		return false
	}
	cb := d.cmdBuf
	// Upload activations staging -> device-local, then make them visible
	// to the compute stage. Every row workgroup reads the full activation
	// matrix, so it must live in device memory (L2-cached), not host BAR
	// memory re-fetched over PCIe per row.
	actBytes := vk.DeviceSize(tokens * cols)
	actBytes *= 4
	vk.CmdPipelineBarrier(cb,
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_HOST_BIT),
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_TRANSFER_BIT),
		0, nil,
		[]vk.BufferMemoryBarrier{{
			SrcAccessMask:       vk.AccessFlags(vk.ACCESS_HOST_WRITE_BIT),
			DstAccessMask:       vk.AccessFlags(vk.ACCESS_TRANSFER_READ_BIT),
			SrcQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			DstQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			Buffer:              d.actStage.buf,
			Offset:              0,
			Size:                actBytes,
		}}, nil)
	vk.CmdCopyBuffer(cb, d.actStage.buf, d.act.buf, []vk.BufferCopy{{SrcOffset: 0, DstOffset: 0, Size: actBytes}})
	vk.CmdPipelineBarrier(cb,
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_TRANSFER_BIT),
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT),
		0, nil,
		[]vk.BufferMemoryBarrier{{
			SrcAccessMask:       vk.AccessFlags(vk.ACCESS_TRANSFER_WRITE_BIT),
			DstAccessMask:       vk.AccessFlags(vk.ACCESS_SHADER_READ_BIT),
			SrcQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			DstQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			Buffer:              d.act.buf,
			Offset:              0,
			Size:                actBytes,
		}}, nil)

	pipe := d.pipeQ4
	if kind == kindQ6_K {
		pipe = d.pipeQ6
	}
	if tokens > 1 {
		pipe = d.pipeMMQ4
		if kind == kindQ6_K {
			pipe = d.pipeMMQ6
		}
	}
	vk.CmdBindPipeline(cb, vk.PIPELINE_BIND_POINT_COMPUTE, pipe)
	vk.CmdBindDescriptorSets(cb, vk.PIPELINE_BIND_POINT_COMPUTE, d.pipelineLayout, 0, []vk.DescriptorSet{hw.set}, nil)
	// One workgroup computes one row (row = rowOffset + WorkGroupID.x in the
	// shaders), so chunking by MaxComputeWorkGroupCount[0] is exact.
	var pc [20]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(cols))
	binary.LittleEndian.PutUint32(pc[4:8], uint32(hw.rowBytes))
	binary.LittleEndian.PutUint32(pc[12:16], uint32(tokens))
	binary.LittleEndian.PutUint32(pc[16:20], uint32(rows))
	pushLen := pc[:12]
	if tokens > 1 {
		pushLen = pc[:]
	}
	for off, remaining := uint32(0), uint32(rows); remaining > 0; {
		n := min(remaining, d.maxWG)
		binary.LittleEndian.PutUint32(pc[8:12], off)
		vk.CmdPushConstants(cb, d.pipelineLayout, vk.ShaderStageFlags(vk.SHADER_STAGE_COMPUTE_BIT), 0, pushLen)
		vk.CmdDispatch(cb, n, 1, 1)
		off += n
		remaining -= n
	}
	// Copy outputs device -> staging, then make them host-visible.
	dstBytes := vk.DeviceSize(tokens * rows)
	dstBytes *= 4
	vk.CmdPipelineBarrier(cb,
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT),
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_TRANSFER_BIT),
		0, nil,
		[]vk.BufferMemoryBarrier{{
			SrcAccessMask:       vk.AccessFlags(vk.ACCESS_SHADER_WRITE_BIT),
			DstAccessMask:       vk.AccessFlags(vk.ACCESS_TRANSFER_READ_BIT),
			SrcQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			DstQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			Buffer:              d.dst.buf,
			Offset:              0,
			Size:                dstBytes,
		}}, nil)
	vk.CmdCopyBuffer(cb, d.dst.buf, d.dstStage.buf, []vk.BufferCopy{{SrcOffset: 0, DstOffset: 0, Size: dstBytes}})
	vk.CmdPipelineBarrier(cb,
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_TRANSFER_BIT),
		vk.PipelineStageFlags(vk.PIPELINE_STAGE_HOST_BIT),
		0, nil,
		[]vk.BufferMemoryBarrier{{
			SrcAccessMask:       vk.AccessFlags(vk.ACCESS_TRANSFER_WRITE_BIT),
			DstAccessMask:       vk.AccessFlags(vk.ACCESS_HOST_READ_BIT),
			SrcQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			DstQueueFamilyIndex: vk.QUEUE_FAMILY_IGNORED,
			Buffer:              d.dstStage.buf,
			Offset:              0,
			Size:                dstBytes,
		}}, nil)
	if err := d.endAndSubmitLocked(); err != nil {
		return false
	}
	dstStageF32 := unsafe.Slice((*float32)(unsafe.Pointer(d.dstStage.ptr)), tokens*rows)
	copy(dst[:tokens*rows], dstStageF32)
	return true
}

// beginLocked resets the shared command buffer and begins a one-time
// recording. The command pool was created with
// COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, so ResetCommandBuffer is
// valid here (verified in go-vk v1.4.366-0.4.0 command.go).
func (d *deviceState) beginLocked() error {
	if r := vk.ResetCommandBuffer(d.cmdBuf, 0); r != vk.SUCCESS {
		return fmt.Errorf("vkbackend: ResetCommandBuffer: %w", r)
	}
	if r := vk.BeginCommandBuffer(d.cmdBuf, &vk.CommandBufferBeginInfo{
		Flags: vk.CommandBufferUsageFlags(vk.COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT),
	}); r != vk.SUCCESS {
		return fmt.Errorf("vkbackend: BeginCommandBuffer: %w", r)
	}
	return nil
}

// endAndSubmitLocked ends the shared command buffer, submits it with the
// shared fence (reset immediately before submit), and waits forever.
func (d *deviceState) endAndSubmitLocked() error {
	if r := vk.EndCommandBuffer(d.cmdBuf); r != vk.SUCCESS {
		return fmt.Errorf("vkbackend: EndCommandBuffer: %w", r)
	}
	if r := vk.ResetFences(d.dev, []vk.Fence{d.fence}); r != vk.SUCCESS {
		return fmt.Errorf("vkbackend: ResetFences: %w", r)
	}
	if r := vk.QueueSubmit(d.queue, []vk.SubmitInfo{{PCommandBuffers: []vk.CommandBuffer{d.cmdBuf}}}, d.fence); r != vk.SUCCESS {
		return fmt.Errorf("vkbackend: QueueSubmit: %w", r)
	}
	// Finite wait (2s): a wedged device must degrade to CPU fallback,
	// not hang the process forever.
	if r := vk.WaitForFences(d.dev, []vk.Fence{d.fence}, true, 2_000_000_000); r != vk.SUCCESS {
		d.dead = true
		return fmt.Errorf("vkbackend: WaitForFences: %w", r)
	}
	return nil
}

func growSize(cur, need uint64) uint64 {
	if cur == 0 {
		cur = initialHostBytes
	}
	for cur < need {
		cur *= 2
	}
	return cur
}

// hostStageFlags is the memory type for CPU-side staging buffers.
const hostStageFlags = vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT

// ensureActLocked grows the device-local activation buffer and its host
// staging partner when need exceeds capacity. Old buffers are freed only
// after DeviceWaitIdle; the dedicated act descriptor set is repointed
// (per-weight sets are repointed per dispatch). Returns false on Vulkan
// error; the old buffers stay valid.
func (d *deviceState) ensureActLocked(need uint64) bool {
	if d.act.buf != 0 && uint64(d.act.size) >= need {
		return true
	}
	storage := vk.BufferUsageFlags(vk.BUFFER_USAGE_STORAGE_BUFFER_BIT)
	fresh, err := createBufferAlloc(d.dev, d.memProps, growSize(uint64(d.act.size), need),
		storage, vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT), false)
	if err != nil {
		return false
	}
	transfer := vk.BufferUsageFlags(vk.BUFFER_USAGE_TRANSFER_SRC_BIT | vk.BUFFER_USAGE_TRANSFER_DST_BIT)
	stage, err := createBufferAlloc(d.dev, d.memProps, growSize(uint64(d.actStage.size), need),
		transfer, vk.MemoryPropertyFlags(hostStageFlags), true)
	if err != nil {
		destroyAlloc(d.dev, fresh)
		return false
	}
	_ = vk.DeviceWaitIdle(d.dev)
	destroyAlloc(d.dev, d.act)
	destroyAlloc(d.dev, d.actStage)
	d.act = fresh
	d.actStage = stage
	updateBufferDescriptor(d.dev, d.actSet, 1, d.act)
	return true
}

func (d *deviceState) ensureDstLocked(need uint64) bool {
	if d.dst.buf != 0 && uint64(d.dst.size) >= need {
		return true
	}
	storage := vk.BufferUsageFlags(vk.BUFFER_USAGE_STORAGE_BUFFER_BIT)
	fresh, err := createBufferAlloc(d.dev, d.memProps, growSize(uint64(d.dst.size), need),
		storage, vk.MemoryPropertyFlags(vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT), false)
	if err != nil {
		return false
	}
	transfer := vk.BufferUsageFlags(vk.BUFFER_USAGE_TRANSFER_SRC_BIT | vk.BUFFER_USAGE_TRANSFER_DST_BIT)
	stage, err := createBufferAlloc(d.dev, d.memProps, growSize(uint64(d.dstStage.size), need),
		transfer, vk.MemoryPropertyFlags(hostStageFlags), true)
	if err != nil {
		destroyAlloc(d.dev, fresh)
		return false
	}
	_ = vk.DeviceWaitIdle(d.dev)
	destroyAlloc(d.dev, d.dst)
	destroyAlloc(d.dev, d.dstStage)
	d.dst = fresh
	d.dstStage = stage
	updateBufferDescriptor(d.dev, d.dstSet, 2, d.dst)
	return true
}

// gpuWeight is a device-resident quantized weight. Release frees the
// descriptor set back to the pool (pool created with
// FREE_DESCRIPTOR_SET_BIT) and returns its bytes to the budget.
type gpuWeight struct {
	backend  *gpuBackend
	kind     int
	alloc    bufferAlloc
	set      vk.DescriptorSet
	rows     int
	cols     int
	rowBytes int
	released bool
}

func (h *gpuWeight) Release() {
	defer func() { _ = recover() }()
	if h == nil || h.backend == nil {
		return
	}
	b := h.backend
	b.mu.Lock()
	defer b.mu.Unlock()
	if h.released {
		return
	}
	h.released = true
	if b.dev == nil {
		return
	}
	_ = vk.DeviceWaitIdle(b.dev.dev)
	if h.set != 0 {
		// Pool was created with FREE_DESCRIPTOR_SET_BIT, so released
		// weights return their set instead of leaking it.
		_ = vk.FreeDescriptorSets(b.dev.dev, b.dev.pool, []vk.DescriptorSet{h.set})
		h.set = 0
	}
	b.liveBytes -= int64(h.alloc.size)
	if b.liveBytes < 0 {
		b.liveBytes = 0
	}
	destroyAlloc(b.dev.dev, h.alloc)
	h.alloc = bufferAlloc{}
}
