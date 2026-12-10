package opt

import (
	"reflect"
	"testing"

	"faust/internal/ir"
	"faust/internal/tensor"
)

func TestDeadCodeElimRenumber(t *testing.T) {
	// Values are deliberately not in produce order: node 0 writes value 0 from
	// inputs 1 and 3, node 2 is an orphan.
	//
	//	Values: 0 t0  1 a(in)  2 dead  3 b(in)  4 out
	//	Nodes:  Add [1,3] -> 0 ;  Mul [0,0] -> 4 ;  SiLU [3] -> 2 (orphan)
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "t0", DT: tensor.F32, Shape: tensor.Shape{2}},
			{Name: "a", DT: tensor.F32, Shape: tensor.Shape{2}},
			{Name: "dead", DT: tensor.F32},
			{Name: "b", DT: tensor.F32, Shape: tensor.Shape{2}},
			{Name: "out", DT: tensor.F32},
		},
		Nodes: []ir.Node{
			{Op: ir.OpAdd, Inputs: []int{1, 3}, Output: 0},
			{Op: ir.OpMul, Inputs: []int{0, 0}, Output: 4},
			{Op: ir.OpSiLU, Inputs: []int{3}, Output: 2},
		},
		Inputs:  []int{1, 3},
		Outputs: []int{4},
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("input graph invalid: %v", err)
	}
	got := DeadCodeElim(g)
	if err := got.Validate(); err != nil {
		t.Fatalf("DCE result invalid: %v", err)
	}

	wantNames := []string{"t0", "a", "b", "out"}
	if len(got.Values) != len(wantNames) {
		t.Fatalf("values = %d, want %d (%v)", len(got.Values), len(wantNames), got.Values)
	}
	for i, name := range wantNames {
		if got.Values[i].Name != name {
			t.Errorf("Values[%d].Name = %q, want %q", i, got.Values[i].Name, name)
		}
	}
	// Kept nodes preserve execute order, inputs and outputs are renumbered.
	wantNodes := []ir.Node{
		{Op: ir.OpAdd, Inputs: []int{1, 2}, Output: 0},
		{Op: ir.OpMul, Inputs: []int{0, 0}, Output: 3},
	}
	if !reflect.DeepEqual(got.Nodes, wantNodes) {
		t.Fatalf("nodes = %+v, want %+v", got.Nodes, wantNodes)
	}
	if !reflect.DeepEqual(got.Inputs, []int{1, 2}) {
		t.Fatalf("inputs = %v, want [1 2]", got.Inputs)
	}
	if !reflect.DeepEqual(got.Outputs, []int{3}) {
		t.Fatalf("outputs = %v, want [3]", got.Outputs)
	}

	// The source graph is untouched.
	if len(g.Values) != 5 || len(g.Nodes) != 3 || g.Nodes[2].Output != 2 {
		t.Fatalf("DeadCodeElim mutated its input: %+v", g)
	}
}

func TestDeadCodeElimOrphanChain(t *testing.T) {
	// b feeds a two-node chain that nothing consumes.
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "a", Shape: tensor.Shape{2}},
			{Name: "b", Shape: tensor.Shape{2}},
			{Name: "sum"},
			{Name: "dead1"},
			{Name: "dead2"},
		},
		Nodes: []ir.Node{
			{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSiLU, Inputs: []int{1}, Output: 3},
			{Op: ir.OpGELU, Inputs: []int{3}, Output: 4},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{2},
	}
	got := DeadCodeElim(g)
	if err := got.Validate(); err != nil {
		t.Fatalf("DCE result invalid: %v", err)
	}
	if len(got.Nodes) != 1 || got.Nodes[0].Op != ir.OpAdd {
		t.Fatalf("nodes = %+v, want just Add", got.Nodes)
	}
	if len(got.Values) != 3 { // a, b, sum; graph inputs are preserved
		t.Fatalf("values = %d, want 3", len(got.Values))
	}
}

func TestDeadCodeElimAllLiveIsIdentity(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{
			{Name: "x", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "y", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "sum", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
			{Name: "out", DT: tensor.F32, Shape: tensor.Shape{2, 3}},
		},
		Nodes: []ir.Node{
			{Op: ir.OpAdd, Inputs: []int{0, 1}, Output: 2},
			{Op: ir.OpSiLU, Inputs: []int{2}, Output: 3},
		},
		Inputs:  []int{0, 1},
		Outputs: []int{3},
	}
	got := DeadCodeElim(g)
	if !reflect.DeepEqual(got, g) {
		t.Fatalf("DCE of fully live graph = %+v, want %+v", got, g)
	}
}

func TestDeadCodeElimOutputIsInput(t *testing.T) {
	g := &ir.Graph{
		Values:  []ir.Value{{Name: "x", Shape: tensor.Shape{3}}},
		Inputs:  []int{0},
		Outputs: []int{0},
	}
	got := DeadCodeElim(g)
	if err := got.Validate(); err != nil {
		t.Fatalf("DCE result invalid: %v", err)
	}
	if len(got.Nodes) != 0 || len(got.Values) != 1 || !reflect.DeepEqual(got.Inputs, []int{0}) || !reflect.DeepEqual(got.Outputs, []int{0}) {
		t.Fatalf("got %+v, want single passthrough value", got)
	}
}

func TestDeadCodeElimAttrsIsolated(t *testing.T) {
	g := &ir.Graph{
		Values: []ir.Value{{Shape: tensor.Shape{4}}, {}},
		Nodes: []ir.Node{{
			Op: ir.OpRMSNorm, Inputs: []int{0}, Output: 1,
			Attrs: map[string]any{"eps": 1e-5},
		}},
		Inputs:  []int{0},
		Outputs: []int{1},
	}
	got := DeadCodeElim(g)
	got.Nodes[0].Attrs["eps"] = 1.0
	if g.Nodes[0].Attrs["eps"] != 1e-5 {
		t.Fatal("DCE result shares Attrs map with source graph")
	}
}

func TestDeadCodeElimNilGraph(t *testing.T) {
	got := DeadCodeElim(nil)
	if got == nil || len(got.Values) != 0 || len(got.Nodes) != 0 {
		t.Fatalf("DeadCodeElim(nil) = %+v, want empty graph", got)
	}
}
