package session

import (
	"fmt"
	"math"

	"faust/internal/quant"
	"faust/internal/tensor"
)

// uploadMat uploads mw's compressed bytes to the registered GPU backend and
// records the handle on mw. Only Q4_0/Q6_K weights are eligible (there is no
// GPU F32 kernel); any other dtype — including a zero weight — is a no-op
// returning (0, nil). A weight already resident is left in place and its byte
// count reported, so repeat offload calls never leak the previous handle.
// rows/cols are the matrix shape the step/prefill call sites pass to MatVec.
func uploadMat(mw *matWeight, rows, cols int) (int64, error) {
	if mw == nil || mw.IsZero() {
		return 0, nil
	}
	if mw.dtype != tensor.Q4_0 && mw.dtype != tensor.Q6_K {
		return 0, nil
	}
	if mw.gpu != nil {
		return int64(len(mw.q)), nil
	}
	b := quant.GPU()
	if b == nil {
		return 0, fmt.Errorf("session: GPU offload requested but no GPU backend registered (build with -tags faust_vulkan)")
	}
	var (
		h   quant.GPUWeight
		err error
	)
	switch mw.dtype {
	case tensor.Q4_0:
		h, err = b.UploadQ4_0(mw.q, rows, cols)
	case tensor.Q6_K:
		h, err = b.UploadQ6_K(mw.q, rows, cols)
	}
	if err != nil {
		return 0, err
	}
	if h == nil {
		return 0, fmt.Errorf("session: GPU backend returned a nil weight for %s", mw.dtype)
	}
	mw.gpu = h
	return int64(len(mw.q)), nil
}

// releaseGPUWeights releases every device handle held by m and nils the
// fields so a second pass (or a dispatch racing Close) cannot double-release.
func (m *Model) releaseGPUWeights() {
	if m == nil {
		return
	}
	release := func(mw *matWeight) {
		if mw != nil && mw.gpu != nil {
			mw.gpu.Release()
			mw.gpu = nil
		}
	}
	release(&m.emb)
	release(&m.lmHead)
	for i := range m.layers {
		lw := &m.layers[i]
		release(&lw.q)
		release(&lw.k)
		release(&lw.v)
		release(&lw.o)
		release(&lw.gate)
		release(&lw.up)
		release(&lw.down)
		release(&lw.gProj)
		release(&lw.inProj)
		release(&lw.outProj)
	}
}

// OffloadGPULayers uploads quantized layer weights to the registered GPU
// backend so subsequent MatVec calls dispatch to the GPU (falling back to CPU
// whenever the backend declines). n==0 is a no-op; n<0 offloads as many layers
// as fit the backend's byte budget; n>0 offloads the last n layers (still
// budget-capped). Layers are taken from last to first and upload stops at the
// first layer that does not fit, keeping the layers nearest the output.
// F32 and Q8_0 matrices stay on the CPU. The output matrix (lmHead, or emb
// when tied) is uploaded afterwards if it fits the remaining budget; its
// bytes count toward bytes but not layers. EmbRow always reads the CPU
// store, so embedding lookups are unaffected. Any upload error releases
// everything uploaded by this call and returns a wrapped error.
func (m *Model) OffloadGPULayers(n int) (layers int, bytes int64, err error) {
	if n == 0 {
		return 0, 0, nil
	}
	if m == nil {
		return 0, 0, fmt.Errorf("session: nil model")
	}
	b := quant.GPU()
	if b == nil {
		return 0, 0, fmt.Errorf("session: GPU offload requested but no GPU backend registered (build with -tags faust_vulkan)")
	}
	remaining := b.BudgetBytes()
	if remaining < 0 {
		remaining = math.MaxInt64 // codebase convention: negative budget = unbounded
	}

	// uploaded tracks handles created by this call, for rollback. Handles
	// resident from an earlier successful call are neither tracked nor
	// released on failure.
	var uploaded []*matWeight
	rollback := func() {
		for _, mw := range uploaded {
			if mw.gpu != nil {
				mw.gpu.Release()
				mw.gpu = nil
			}
		}
		uploaded = nil
	}
	upload := func(mw *matWeight, rows, cols int) (int64, error) {
		was := mw.gpu
		sz, uerr := uploadMat(mw, rows, cols)
		if uerr != nil {
			return 0, uerr
		}
		if was == nil && mw.gpu != nil {
			uploaded = append(uploaded, mw)
		}
		return sz, nil
	}

	// Matrix shapes, as passed at the MatVec/MatMul call sites. For LFM3 the
	// attention width is heads*headDim: q rows and o cols use it (see
	// prefillLFM3's qW; stepLFM3 passes hidden, which equals qW whenever
	// heads*headDim == hidden, and always does for llama by construction).
	qWidth := m.heads * m.headDim
	if qWidth <= 0 {
		qWidth = m.hidden
	}
	kvRows := m.kvHeads * m.headDim
	if kvRows <= 0 {
		kvRows = m.hidden
	}

	total := len(m.layers)
	start := 0
	if n > 0 && n < total {
		start = total - n
	}
	for li := total - 1; li >= start; li-- {
		lw := &m.layers[li]
		mats := []struct {
			mw         *matWeight
			rows, cols int
		}{
			{&lw.q, qWidth, m.hidden},
			{&lw.k, kvRows, m.hidden},
			{&lw.v, kvRows, m.hidden},
			{&lw.o, m.hidden, qWidth},
			{&lw.gate, m.inter, m.hidden},
			{&lw.up, m.inter, m.hidden},
			{&lw.down, m.hidden, m.inter},
			{&lw.gProj, m.heads, m.hidden},
			{&lw.inProj, 3 * m.hidden, m.hidden},
			{&lw.outProj, m.hidden, m.hidden},
		}
		var layerBytes int64
		for _, e := range mats {
			if e.mw.dtype == tensor.Q4_0 || e.mw.dtype == tensor.Q6_K {
				layerBytes += int64(len(e.mw.q))
			}
		}
		if layerBytes > remaining {
			break
		}
		for _, e := range mats {
			if _, uerr := upload(e.mw, e.rows, e.cols); uerr != nil {
				rollback()
				return 0, 0, fmt.Errorf("session: GPU offload layer %d: %w", li, uerr)
			}
		}
		if layerBytes > 0 {
			layers++
			bytes += layerBytes
			remaining -= layerBytes
		}
	}

	// Output matrix: lmHead when present, else the (tied) embedding. Only
	// its MatVec (logits) is affected; EmbRow keeps reading the CPU store.
	out := &m.emb
	if !m.lmHead.IsZero() {
		out = &m.lmHead
	}
	if (out.dtype == tensor.Q4_0 || out.dtype == tensor.Q6_K) && !out.IsZero() {
		outBytes := int64(len(out.q))
		if outBytes <= remaining {
			if _, uerr := upload(out, m.vocab, m.hidden); uerr != nil {
				rollback()
				return 0, 0, fmt.Errorf("session: GPU offload output matrix: %w", uerr)
			}
			if out.gpu != nil {
				bytes += outBytes
				remaining -= outBytes
			}
		}
	}
	return layers, bytes, nil
}
