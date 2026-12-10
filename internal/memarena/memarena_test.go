package memarena

import (
	"errors"
	"testing"
	"unsafe"
)

// TestAllocAlign64 is the contract-level alignment guarantee: every Alloc
// result starts on a 64 B boundary, across sizes and across slab refills.
func TestAllocAlign64(t *testing.T) {
	a := New(1 << 20)
	defer a.Free()
	for i, n := range []int{1, 3, 7, 8, 63, 64, 65, 127, 128, 1000, 4096, 4097, 65536} {
		b, err := a.Alloc(n)
		if err != nil {
			t.Fatalf("Alloc(%d) #%d: %v", n, i, err)
		}
		if len(b) != n {
			t.Fatalf("Alloc(%d) len = %d", n, len(b))
		}
		if p := uintptr(unsafe.Pointer(&b[0])); p%64 != 0 {
			t.Fatalf("Alloc(%d) #%d address %% 64 = %d, want 0", n, i, p%64)
		}
	}
}

func TestBytesCustomAlign(t *testing.T) {
	a := New(1 << 20)
	defer a.Free()
	for _, align := range []int{1, 2, 4, 8, 16, 32, 64, 128, 256} {
		b, err := a.Bytes(17, align)
		if err != nil {
			t.Fatalf("Bytes(17, %d): %v", align, err)
		}
		if p := uintptr(unsafe.Pointer(&b[0])); p%uintptr(align) != 0 {
			t.Errorf("Bytes(17, %d) address %% %d = %d, want 0", align, align, p%uintptr(align))
		}
	}
}

func TestBytesRejectsBadAlign(t *testing.T) {
	a := New(1024)
	defer a.Free()
	for _, align := range []int{0, -1, 3, 6, 100} {
		if _, err := a.Bytes(1, align); err == nil {
			t.Errorf("Bytes(1, %d) succeeded, want error", align)
		}
	}
	if _, err := a.Bytes(-1, 64); err == nil {
		t.Error("Bytes(-1, 64) succeeded, want error")
	}
}

// TestCapErrorNotPanic: asking past the cap returns ErrCapExceeded and the
// arena never exceeds its cap.
func TestCapErrorNotPanic(t *testing.T) {
	a := New(4096)
	defer a.Free()
	if _, err := a.Alloc(4097); !errors.Is(err, ErrCapExceeded) {
		t.Fatalf("Alloc past cap err = %v, want ErrCapExceeded", err)
	}
	// Fill it exactly, then one more byte must fail cleanly.
	if _, err := a.Alloc(4096); err != nil {
		t.Fatalf("Alloc(4096) = %v", err)
	}
	if _, err := a.Alloc(1); !errors.Is(err, ErrCapExceeded) {
		t.Fatalf("Alloc after full: err = %v, want ErrCapExceeded", err)
	}
	used, capacity, _ := a.Stats()
	if used > capacity || capacity != 4096 {
		t.Fatalf("Stats used=%d capacity=%d, want used<=4096 capacity=4096", used, capacity)
	}
}

func TestZeroCap(t *testing.T) {
	a := New(0)
	defer a.Free()
	if b, err := a.Alloc(0); err != nil || len(b) != 0 {
		t.Fatalf("Alloc(0) = %v, %v; want empty, nil", b, err)
	}
	if _, err := a.Alloc(1); !errors.Is(err, ErrCapExceeded) {
		t.Fatalf("Alloc(1) on zero-cap = %v, want ErrCapExceeded", err)
	}
}

// TestResetReuse: after Reset the same slabs serve the same requests, the
// generation advances, and steady-state Reset+Alloc does not grow the slab set.
func TestResetReuse(t *testing.T) {
	a := New(1 << 20)
	defer a.Free()
	fill := func() {
		for i := 0; i < 100; i++ {
			if _, err := a.Alloc(1000); err != nil {
				t.Fatalf("Alloc: %v", err)
			}
		}
	}
	fill()
	_, _, slabs := a.Stats()
	if slabs == 0 {
		t.Fatal("no slabs after allocations")
	}
	g0 := a.Gen()
	a.Reset()
	if g := a.Gen(); g != g0+1 {
		t.Fatalf("Gen after Reset = %d, want %d", g, g0+1)
	}
	if used, _, _ := a.Stats(); used != 0 {
		t.Fatalf("used after Reset = %d, want 0", used)
	}
	// Warm the slabs back up, then measure: further cycles must not add slabs.
	fill()
	_, _, warm := a.Stats()
	for i := 0; i < 5; i++ {
		a.Reset()
		fill()
	}
	_, _, after := a.Stats()
	if after != warm {
		t.Fatalf("slabs grew across Reset cycles: %d -> %d", warm, after)
	}
	if g := a.Gen(); g != g0+6 {
		t.Fatalf("Gen = %d after 6 Resets, want %d", g, g0+6)
	}
}

// TestAllocsPerRunSteadyState: in steady state (slabs warm) Alloc and Reset
// allocate nothing, which is the hot-path property ARCH §8 point 3 requires.
func TestAllocsPerRunSteadyState(t *testing.T) {
	a := New(1 << 20)
	defer a.Free()
	cycle := func() {
		for i := 0; i < 32; i++ {
			if _, err := a.Alloc(256); err != nil {
				t.Fatalf("Alloc: %v", err)
			}
		}
		a.Reset()
	}
	cycle() // warm: create every slab the steady state needs
	if n := testing.AllocsPerRun(100, cycle); n != 0 {
		t.Fatalf("AllocsPerRun = %v, want 0", n)
	}
}

func TestFreeIdempotent(t *testing.T) {
	a := New(1024)
	if _, err := a.Alloc(10); err != nil {
		t.Fatal(err)
	}
	a.Free()
	a.Free() // idempotent
	if _, err := a.Alloc(1); !errors.Is(err, ErrClosed) {
		t.Fatalf("Alloc after Free = %v, want ErrClosed", err)
	}
	if _, err := a.Bytes(1, 64); !errors.Is(err, ErrClosed) {
		t.Fatalf("Bytes after Free = %v, want ErrClosed", err)
	}
	g := a.Gen()
	a.Reset() // no-op on a closed arena
	if a.Gen() != g {
		t.Fatal("Reset changed Gen on a closed arena")
	}
	if used, _, slabs := a.Stats(); used != 0 || slabs != 0 {
		t.Fatalf("Stats after Free = %d, %d; want 0, 0", used, slabs)
	}
}

// TestSlabCapacityBounded: total slab capacity never exceeds the cap and the
// arena stays aligned under mixed sizes/alignments.
func TestSlabCapacityBounded(t *testing.T) {
	const capBytes = 4096
	for _, tc := range []struct{ n, align int }{
		{4000, 64}, {4096, 64}, {1, 64}, {3000, 32}, {64, 64},
	} {
		a := New(capBytes)
		b, err := a.Bytes(tc.n, tc.align)
		if err != nil {
			a.Free()
			t.Fatalf("Bytes(%d, %d) = %v, want success within cap", tc.n, tc.align, err)
		}
		if p := uintptr(unsafe.Pointer(&b[0])); p%uintptr(tc.align) != 0 {
			t.Errorf("Bytes(%d, %d) misaligned: %d", tc.n, tc.align, p)
		}
		used, capacity, _ := a.Stats()
		if capacity != capBytes {
			t.Errorf("capacity = %d, want %d", capacity, capBytes)
		}
		if used > capBytes {
			t.Errorf("Bytes(%d, %d): used %d exceeds cap %d", tc.n, tc.align, used, capBytes)
		}
		a.Free()
	}
}

// TestOverAlignedNearCap is conservative by design: for alignment above 64 B
// the arena reserves worst-case padding, so a request close to the cap may be
// refused rather than risk exceeding it. Either it succeeds aligned, or it
// fails with ErrCapExceeded; the cap holds in both cases.
func TestOverAlignedNearCap(t *testing.T) {
	a := New(4096)
	defer a.Free()
	b, err := a.Bytes(4000, 256)
	if err != nil {
		if !errors.Is(err, ErrCapExceeded) {
			t.Fatalf("Bytes(4000, 256) = %v, want ErrCapExceeded or success", err)
		}
	} else if p := uintptr(unsafe.Pointer(&b[0])); p%256 != 0 {
		t.Fatalf("Bytes(4000, 256) misaligned: %d", p)
	}
	if used, capacity, _ := a.Stats(); used > capacity {
		t.Fatalf("used %d > capacity %d", used, capacity)
	}
}

// TestManyOddSizesNeverExceedCap hammers mixed sizes and alignments and checks
// the cap holds after every step.
func TestManyOddSizesNeverExceedCap(t *testing.T) {
	a := New(10000)
	defer a.Free()
	sizes := []int{1, 63, 64, 65, 100, 1000, 1023, 1024, 2048, 333}
	for i := 0; ; i++ {
		n := sizes[i%len(sizes)]
		align := 64 << (i % 4) // 64, 128, 256, 512
		_, err := a.Bytes(n, align)
		used, capacity, _ := a.Stats()
		if used > capacity {
			t.Fatalf("step %d: used %d > capacity %d", i, used, capacity)
		}
		if errors.Is(err, ErrCapExceeded) {
			break
		}
		if err != nil {
			t.Fatalf("step %d: unexpected error %v", i, err)
		}
		if i > 10000 {
			t.Fatal("allocation never hit the cap")
		}
	}
}
