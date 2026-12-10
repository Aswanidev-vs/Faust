package tensorpool

import (
	"sync"
	"testing"
)

func TestNewPreallocates(t *testing.T) {
	p := New(8, 4)
	if got := p.Len(); got != 4 {
		t.Fatalf("Len after New = %d, want 4", got)
	}
	hits, misses, drops := p.Stats()
	if hits != 0 || misses != 0 || drops != 0 {
		t.Fatalf("Stats after New = %d, %d, %d; want zeros", hits, misses, drops)
	}
}

func TestGetHitAndMiss(t *testing.T) {
	p := New(8, 2)
	a, b := p.Get(), p.Get()
	if len(a) != 8 || len(b) != 8 {
		t.Fatalf("Get lengths = %d, %d; want 8, 8", len(a), len(b))
	}
	if got := p.Len(); got != 0 {
		t.Fatalf("Len = %d after draining, want 0", got)
	}
	c := p.Get() // miss: stack empty
	if len(c) != 8 {
		t.Fatalf("miss Get len = %d, want 8", len(c))
	}
	hits, misses, _ := p.Stats()
	if hits != 2 || misses != 1 {
		t.Fatalf("Stats = hits %d misses %d, want 2, 1", hits, misses)
	}
}

func TestGetZeroed(t *testing.T) {
	p := New(4, 1)
	b := p.Get()
	for i := range b {
		b[i] = float32(i + 1)
	}
	p.Put(b)
	again := p.Get()
	for i, v := range again {
		if v != 0 {
			t.Fatalf("recycled buffer[%d] = %v, want 0 (Put must clear)", i, v)
		}
	}
}

func TestPutCapDrops(t *testing.T) {
	p := New(4, 2)
	// New starts full; drain it so the puts below are the ones being counted.
	p.Get()
	p.Get()
	x, y, z := make([]float32, 4), make([]float32, 4), make([]float32, 4)
	p.Put(x)
	p.Put(y)
	p.Put(z) // pool full: dropped
	if got := p.Len(); got != 2 {
		t.Fatalf("Len = %d, want 2 (cap)", got)
	}
	_, _, drops := p.Stats()
	if drops != 1 {
		t.Fatalf("drops = %d, want 1", drops)
	}
}

func TestPutWrongLenDrops(t *testing.T) {
	p := New(4, 2)
	p.Get()
	p.Get()
	p.Put(make([]float32, 3))
	p.Put(make([]float32, 5))
	p.Put(nil)
	if got := p.Len(); got != 0 {
		t.Fatalf("Len = %d, want 0 (wrong lengths dropped)", got)
	}
	_, _, drops := p.Stats()
	if drops != 3 {
		t.Fatalf("drops = %d, want 3", drops)
	}
}

func TestZeroLimit(t *testing.T) {
	p := New(4, 0)
	p.Put(make([]float32, 4)) // always dropped
	if got := p.Len(); got != 0 {
		t.Fatalf("Len = %d, want 0", got)
	}
	if b := p.Get(); len(b) != 4 {
		t.Fatalf("Get len = %d, want 4", len(b))
	}
}

// TestConcurrent is the -race target: many goroutines cycling buffers must not
// corrupt the stack, and the cap must hold afterwards.
func TestConcurrent(t *testing.T) {
	const workers, iters = 8, 200
	p := New(16, 3)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				b := p.Get()
				if len(b) != 16 {
					t.Errorf("len = %d, want 16", len(b))
					return
				}
				for j := range b {
					if b[j] != 0 {
						t.Errorf("buffer not zeroed at %d: %v", j, b[j])
						return
					}
					b[j] = float32(w + 1)
				}
				p.Put(b)
			}
		}(w)
	}
	wg.Wait()
	if got := p.Len(); got > 3 {
		t.Fatalf("Len = %d exceeds cap 3", got)
	}
	hits, misses, drops := p.Stats()
	if hits+misses != workers*iters {
		t.Fatalf("hits+misses = %d, want %d", hits+misses, workers*iters)
	}
	if hits+drops < hits || drops < 0 {
		t.Fatalf("bad stats %d %d %d", hits, misses, drops)
	}
}

// TestGetAllocsAfterWarmup: a warmed pool serves Get with zero allocations.
func TestGetAllocsAfterWarmup(t *testing.T) {
	p := New(64, 1)
	b := p.Get()
	p.Put(b)
	if n := testing.AllocsPerRun(100, func() { p.Put(p.Get()) }); n != 0 {
		t.Fatalf("AllocsPerRun = %v, want 0", n)
	}
}
