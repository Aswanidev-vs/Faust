package plan

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"faust/internal/ir"
	"faust/internal/tensor"
)

func mustBuild(t *testing.T, g *ir.Graph, wantNodes int) *Plan {
	t.Helper()
	p, err := Build(g)
	if err != nil {
		t.Fatalf("Build() = %v", err)
	}
	if len(p.Placements) != wantNodes {
		t.Fatalf("len(Placements) = %d, want %d", len(p.Placements), wantNodes)
	}
	for i, d := range p.Placements {
		if d != CPU {
			t.Errorf("Placements[%d] = %v, want CPU", i, d)
		}
	}
	return p
}

func checkBuffers(t *testing.T, p *Plan, want []ValuePlan) {
	t.Helper()
	if len(p.Buffers) != len(want) {
		t.Fatalf("len(Buffers) = %d, want %d: %+v", len(p.Buffers), len(want), p.Buffers)
	}
	for i := range want {
		if p.Buffers[i] != want[i] {
			t.Errorf("Buffers[%d] = %+v, want %+v", i, p.Buffers[i], want[i])
		}
	}
}

func TestBuildLinearChainReusesBuffers(t *testing.T) {
	// x is read only by node 0, t0 only by node 1; both ranges are free by
	// the time nodes 1 and 2 produce their outputs.
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{4}},
			{Name: "w", DT: tensor.F32, Shape: tensor.Shape{4}},
			{Name: "t0", DT: tensor.F32},
			{Name: "t1", DT: tensor.F32},
			{Name: "t2", DT: tensor.F32},
			{Name: "out", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSiLU, Inputs: []int{2}, Output: 3},
			{Op: ir.OpGELU, Inputs: []int{1}, Output: 4},
			{Op: ir.OpMul, Inputs: []int{3, 4}, Output: 5},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{5},
	}
	p := mustBuild(t, g, 4)
	checkBuffers(t, p, []ValuePlan{
		{Value: 0, Offset: 0, Bytes: 16},
		{Value: 1, Offset: 16, Bytes: 16},
		{Value: 2, Offset: 32, Bytes: 16},
		{Value: 3, Offset: 0, Bytes: 16},
		{Value: 4, Offset: 32, Bytes: 16},
		{Value: 5, Offset: 16, Bytes: 16},
	})
	if p.PeakBytes != 48 {
		t.Errorf("PeakBytes = %d, want 48 (3 live values * 16)", p.PeakBytes)
	}
	for _, v := range []int{2, 3, 4, 5} {
		if want := (tensor.Shape{4}); !slices.Equal(g.Values[v].Shape, want) {
			t.Errorf("Values[%d].Shape = %v, want %v (propagation)", v, g.Values[v].Shape, want)
		}
	}
}

func TestBuildBranchKeepsLiveValuesApart(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{8}},
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{8}},
			{Name: "b", DT: tensor.F32, Shape: tensor.Shape{8}},
			{Name: "out", DT: tensor.F32, Shape: tensor.Shape{8}},
		},
		Nodes: []ir.Node{
			{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1},
			{Op: ir.OpGELU, Inputs: []int{0}, Output: 2},
			{Op: ir.OpMul, Inputs: []int{1, 2}, Output: 3},
		},
		Inputs:  []int{0},
		Outputs: []int{3},
	}
	p := mustBuild(t, g, 3)
	checkBuffers(t, p, []ValuePlan{
		{Value: 0, Offset: 0, Bytes: 32},
		{Value: 1, Offset: 32, Bytes: 32},
		{Value: 2, Offset: 64, Bytes: 32},
		{Value: 3, Offset: 0, Bytes: 32},
	})
	// x is still read at node 1 when b is produced, and a is live there too.
	if p.Buffers[1].Offset == p.Buffers[2].Offset {
		t.Error("branch outputs a and b share an offset while both are live")
	}
	if p.Buffers[2].Offset < p.Buffers[1].Offset+p.Buffers[1].Bytes {
		t.Errorf("b range [%d,%d) overlaps a range [%d,%d)",
			p.Buffers[2].Offset, p.Buffers[2].Offset+p.Buffers[2].Bytes,
			p.Buffers[1].Offset, p.Buffers[1].Offset+p.Buffers[1].Bytes)
	}
	if p.PeakBytes != 96 {
		t.Errorf("PeakBytes = %d, want 96", p.PeakBytes)
	}
}

func TestBuildInputsCountedAndOutputsKeptLive(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{4}},
			{Name: "o1", DT: tensor.F32},
			{Name: "o2", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1},
			{Op: ir.OpGELU, Inputs: []int{0}, Output: 2},
		},
		Inputs:  []int{0},
		Outputs: []int{1},
	}
	p := mustBuild(t, g, 2)
	checkBuffers(t, p, []ValuePlan{
		{Value: 0, Offset: 0, Bytes: 16},
		{Value: 1, Offset: 16, Bytes: 16},
		{Value: 2, Offset: 32, Bytes: 16},
	})
	// o1 is a graph output, so o2 could not reuse its range at node 1.
	if p.Buffers[1].Offset == p.Buffers[2].Offset {
		t.Error("later node reused a graph output's offset")
	}
	if p.Buffers[0].Bytes != 16 || p.Buffers[0].Offset != 0 {
		t.Errorf("graph input buffer = %+v, want offset 0 bytes 16", p.Buffers[0])
	}
	if p.PeakBytes != 48 {
		t.Errorf("PeakBytes = %d, want 48", p.PeakBytes)
	}
}

func TestBuildOutputOnlyInput(t *testing.T) {
	g := &ir.Graph{
		Values:  []ir.Value{{Name: "x", DT: tensor.F32, Shape: tensor.Shape{2, 3}}},
		Inputs:  []int{0},
		Outputs: []int{0},
	}
	p := mustBuild(t, g, 0)
	checkBuffers(t, p, []ValuePlan{{Value: 0, Offset: 0, Bytes: 24}})
	if p.PeakBytes != 24 {
		t.Errorf("PeakBytes = %d, want 24", p.PeakBytes)
	}
}

func TestBuildSkipsZeroByteValues(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{0}},
			{Name: "b", DT: tensor.F32, Shape: tensor.Shape{0}},
			{Name: "out", DT: tensor.F32},
		},
		Nodes:   []ir.Node{{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	p := mustBuild(t, g, 1)
	if len(p.Buffers) != 0 {
		t.Errorf("Buffers = %+v, want none for zero-element values", p.Buffers)
	}
	if p.PeakBytes != 0 {
		t.Errorf("PeakBytes = %d, want 0", p.PeakBytes)
	}
}

func TestBuildErrors(t *testing.T) {
	tests := []struct {
		name string
		g    *ir.Graph
	}{
		{"invalid graph", &ir.Graph{
			Values: []ir.Value{{Shape: tensor.Shape{2}}},
			Nodes:  []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 5}},
		}},
		{"nil input shape", &ir.Graph{
			Values:  []ir.Value{{Name: "x", DT: tensor.F32}, {Name: "y", DT: tensor.F32, Shape: tensor.Shape{2}}},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}},
		{"symbolic shape", &ir.Graph{
			Values:  []ir.Value{{DT: tensor.F32, Shape: tensor.Shape{-1, 4}}, {DT: tensor.F32, Shape: tensor.Shape{4}}},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}},
		{"negative shape", &ir.Graph{
			Values:  []ir.Value{{DT: tensor.F32, Shape: tensor.Shape{-2}}, {DT: tensor.F32, Shape: tensor.Shape{2}}},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}},
		{"non-F32 dtype", &ir.Graph{
			Values:  []ir.Value{{DT: tensor.I16, Shape: tensor.Shape{2}}, {DT: tensor.F32, Shape: tensor.Shape{2}}},
			Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}},
		{"unknown op with nil shape", &ir.Graph{
			Values:  []ir.Value{{DT: tensor.F32, Shape: tensor.Shape{2}}, {DT: tensor.F32}},
			Nodes:   []ir.Node{{Op: ir.OpID("Bogus"), Inputs: []int{0}, Output: 1}},
			Inputs:  []int{0},
			Outputs: []int{1},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Build(tt.g); err == nil {
				t.Fatal("Build() = nil error, want error")
			}
		})
	}
	if _, err := Build(nil); err == nil {
		t.Fatal("Build(nil) = nil error, want error")
	}

	nonF32 := &ir.Graph{
		Values:  []ir.Value{{DT: tensor.I16, Shape: tensor.Shape{2}}, {DT: tensor.F32, Shape: tensor.Shape{2}}},
		Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
		Inputs:  []int{0},
		Outputs: []int{1},
	}
	if _, err := Build(nonF32); err == nil || !strings.Contains(err.Error(), "F32") {
		t.Fatalf("non-F32 error = %v, want it to name F32", err)
	}
}

func TestBuildOverflow(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{DT: tensor.F32, Shape: tensor.Shape{math.MaxInt64}},
			{DT: tensor.F32, Shape: tensor.Shape{math.MaxInt64}},
		},
		Nodes:   []ir.Node{{Op: ir.OpSiLU, Inputs: []int{0}, Output: 1}},
		Inputs:  []int{0},
		Outputs: []int{1},
	}
	if _, err := Build(g); !errors.Is(err, tensor.ErrOverflow) {
		t.Fatalf("Build() error = %v, want tensor.ErrOverflow", err)
	}
}

func TestBuildCumulativeOverflow(t *testing.T) {
	const half = int64(math.MaxInt / 4)
	g := &ir.Graph{
		Values: []ir.Value{
			{DT: tensor.F32, Shape: tensor.Shape{half}},
			{DT: tensor.F32, Shape: tensor.Shape{half}},
			{DT: tensor.F32},
		},
		Nodes:   []ir.Node{{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2}},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	if _, err := Build(g); !errors.Is(err, tensor.ErrOverflow) {
		t.Fatalf("Build() error = %v, want tensor.ErrOverflow", err)
	}
}
