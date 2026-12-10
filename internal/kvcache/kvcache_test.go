package kvcache

import (
	"errors"
	"testing"
)

func TestAppendGatherAcrossBlocks(t *testing.T) {
	c, err := New(1, 2, 2, 40, 16)
	if err != nil {
		t.Fatal(err)
	}
	for pos := 0; pos < 20; pos++ {
		k := []float32{float32(pos), 1, 2, 3}
		v := []float32{float32(100 + pos), 0, 0, 0}
		if p, err := c.Append(0, k, v); err != nil || p != pos {
			t.Fatalf("Append(%d) = %d, %v", pos, p, err)
		}
	}
	kOut := make([]float32, 2*20*2)
	vOut := make([]float32, 2*20*2)
	if err := c.Gather(0, 20, kOut, vOut); err != nil {
		t.Fatal(err)
	}
	// Layout [kvHead][pos][headDim]: head 0 holds pos in its first lane.
	for pos := 0; pos < 20; pos++ {
		if got := kOut[pos*2]; float32(pos) != got {
			t.Fatalf("K head0 pos %d = %g, want %d", pos, got, pos)
		}
		if got := vOut[pos*2]; float32(100+pos) != got {
			t.Fatalf("V head0 pos %d = %g", pos, got)
		}
		if got := kOut[(20+pos)*2]; got != 2 {
			t.Fatalf("K head1 pos %d = %g, want 2", pos, got)
		}
	}
	if err := c.Gather(0, 21, kOut, vOut); err == nil {
		t.Fatal("Gather accepted positions beyond stored tokens")
	}
}

func TestForkCopyOnWrite(t *testing.T) {
	c, err := New(1, 1, 1, 40, 2) // blockTokens=2: positions 0,1 share a block
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Append(0, []float32{7}, []float32{70}); err != nil {
		t.Fatal(err)
	}
	child, err := c.Fork()
	if err != nil {
		t.Fatal(err)
	}
	// Child writes at position 1 into the shared block: must clone first.
	if _, err := child.Append(0, []float32{8}, []float32{80}); err != nil {
		t.Fatal(err)
	}
	// Parent still has length 1 and its own block untouched.
	if c.Len(0) != 1 {
		t.Fatalf("parent Len = %d, want 1", c.Len(0))
	}
	kOut := make([]float32, 2)
	if err := c.Gather(0, 1, kOut, kOut[1:2]); err != nil {
		t.Fatal(err)
	}
	if kOut[0] != 7 {
		t.Fatalf("parent K[0] = %g, want 7", kOut[0])
	}
	// Child inherited position 0 and added position 1.
	out, outV := make([]float32, 2), make([]float32, 2)
	if err := child.Gather(0, 2, out, outV); err != nil {
		t.Fatal(err)
	}
	if out[0] != 7 || out[1] != 8 || outV[0] != 70 {
		t.Fatalf("child K/V = %v/%v, want [7 8]/[70 80]", out, outV)
	}
	child.Close()
	// Parent still usable after child close.
	if _, err := c.Append(0, []float32{9}, []float32{90}); err != nil {
		t.Fatal(err)
	}
}

func TestFullAndValidation(t *testing.T) {
	if _, err := New(0, 1, 1, 4, 0); err == nil {
		t.Fatal("New accepted zero layers")
	}
	c, err := New(1, 1, 2, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if _, err := c.Append(0, []float32{1, 2}, []float32{3, 4}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := c.Append(0, []float32{1, 2}, []float32{3, 4}); !errors.Is(err, ErrFull) {
		t.Fatalf("third append = %v, want ErrFull", err)
	}
	if _, err := c.Append(0, []float32{1}, []float32{3, 4}); err == nil {
		t.Fatal("accepted short K")
	}
	if _, err := c.Append(9, []float32{1, 2}, []float32{3, 4}); err == nil {
		t.Fatal("accepted bad layer")
	}
}
