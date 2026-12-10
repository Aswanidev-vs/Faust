// Package plan assigns device placements and scratch offsets to IR values.
// Phase 1 is CPU-only, but offsets are still laid out from liveness so the
// executor can hand kernels buffers that never overlap while both are live.
package plan

import (
	"fmt"
	"math"

	"faust/internal/ir"
	"faust/internal/ir/opt"
	"faust/internal/tensor"
)

// Device names a backend that can execute a node.
type Device uint8

const (
	CPU Device = iota
	Vulkan
)

// ValuePlan is one value's slot in the scratch buffer.
type ValuePlan struct {
	Value  int // index into g.Values
	Offset int // byte offset into the scratch buffer
	Bytes  int // 4 * Numel, overflow-checked
}

// Plan is the result of Build: one placement per node and one buffer per value
// that needs storage.
type Plan struct {
	Placements []Device
	Buffers    []ValuePlan
	PeakBytes  int
}

// Build plans g. It validates first, fills missing output shapes with shape
// propagation, and assigns offsets so a value's storage can be handed to a
// later value once every node that reads the first one has run.
func Build(g *ir.Graph) (*Plan, error) {
	if g == nil {
		return nil, fmt.Errorf("plan: build: nil graph")
	}
	if err := g.Validate(); err != nil {
		return nil, fmt.Errorf("plan: build: %w", err)
	}

	// Propagation overwrites every output shape, so run it only when a
	// producer actually left a hole; precomputed shapes must survive.
	for i := range g.Nodes {
		if g.Values[g.Nodes[i].Output].Shape == nil {
			if err := opt.ShapePropagate(g); err != nil {
				return nil, fmt.Errorf("plan: build: %w", err)
			}
			break
		}
	}

	nv := len(g.Values)
	sizes := make([]int, nv)
	for i := range g.Values {
		v := &g.Values[i]
		if v.Shape == nil {
			return nil, fmt.Errorf("plan: value %d (%q): unknown shape", i, v.Name)
		}
		if v.DT != tensor.F32 {
			return nil, fmt.Errorf("plan: value %d (%q): dtype %s, want F32", i, v.Name, v.DT)
		}
		numel, err := v.Shape.Numel()
		if err != nil {
			return nil, fmt.Errorf("plan: value %d (%q): %w", i, v.Name, err)
		}
		// Numel stops at int64; the byte multiply needs its own guard before
		// narrowing to int, and the wrapped sentinel lets callers tell a
		// size overflow apart from a malformed shape.
		if uint64(numel) > uint64(math.MaxInt)/4 {
			return nil, fmt.Errorf("plan: value %d (%q): %w: %d elements * 4 bytes", i, v.Name, tensor.ErrOverflow, numel)
		}
		sizes[i] = int(numel) * 4
	}

	n := len(g.Nodes)
	start := make([]int, nv)
	for i := range start {
		start[i] = -1
	}
	for _, in := range g.Inputs {
		start[in] = 0
	}
	for i := range g.Nodes {
		start[g.Nodes[i].Output] = i
	}

	lastUse := make([]int, nv)
	for i := range lastUse {
		lastUse[i] = -1
	}
	for i := range g.Nodes {
		for _, in := range g.Nodes[i].Inputs {
			lastUse[in] = i
		}
	}
	isOutput := make([]bool, nv)
	for _, out := range g.Outputs {
		isOutput[out] = true
	}

	// Definition order is graph inputs first, then producers in node order;
	// that order is also non-decreasing in start, which is what makes the
	// first-fit reuse below safe. Leftover values keep index order so even a
	// graph with unused values gets a reproducible layout.
	order := make([]int, 0, nv)
	seen := make([]bool, nv)
	for _, in := range g.Inputs {
		if !seen[in] {
			seen[in] = true
			order = append(order, in)
		}
	}
	for i := range g.Nodes {
		out := g.Nodes[i].Output
		if !seen[out] {
			seen[out] = true
			order = append(order, out)
		}
	}
	for i := range g.Values {
		if !seen[i] {
			order = append(order, i)
		}
	}

	type span struct {
		offset int
		bytes  int
		until  int // last node index whose computation still needs this range
	}
	spans := make([]span, 0, nv)
	buffers := make([]ValuePlan, 0, nv)
	peak := 0
	for _, v := range order {
		b := sizes[v]
		if b == 0 {
			continue
		}
		s := start[v]
		if s < 0 {
			s = 0
		}
		e := s
		if lastUse[v] > e {
			e = lastUse[v]
		}
		// A graph output is read by nobody but must survive past the last
		// node, so no later producer may take its bytes.
		if isOutput[v] && e < n {
			e = n
		}
		off := -1
		// First fit in allocation order keeps offsets stable across builds.
		// until < s means the previous reader has already run; at until == s
		// the producer of v would still be reading that range, so it stays
		// occupied for this node.
		for i := range spans {
			if spans[i].until < s && spans[i].bytes >= b {
				off = spans[i].offset
				spans[i].until = e
				break
			}
		}
		if off < 0 {
			off = peak
			spans = append(spans, span{offset: off, bytes: b, until: e})
		}
		// The end offset must stay representable too: several individually
		// legal values can still exhaust the addressable scratch range.
		if uint64(off) > uint64(math.MaxInt)-uint64(b) {
			return nil, fmt.Errorf("plan: value %d (%q): %w: offset %d + %d bytes",
				v, g.Values[v].Name, tensor.ErrOverflow, off, b)
		}
		if end := off + b; end > peak {
			peak = end
		}
		buffers = append(buffers, ValuePlan{Value: v, Offset: off, Bytes: b})
	}

	placements := make([]Device, n)
	for i := range placements {
		placements[i] = CPU
	}
	return &Plan{Placements: placements, Buffers: buffers, PeakBytes: peak}, nil
}
