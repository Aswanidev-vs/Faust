package misc

import "testing"

// Correctness gates for B4/B5 before any timing is trusted.

func TestB4ArenaBumpsAndResets(t *testing.T) {
	a := NewArena(1 << 20)
	v1, err := a.Alloc(1000)
	if err != nil {
		t.Fatal(err)
	}
	v2, err := a.Alloc(2000)
	if err != nil {
		t.Fatal(err)
	}
	if &v1[0] == &v2[0] {
		t.Fatal("arena handed out overlapping views")
	}
	if _, err := a.Alloc(1 << 20); err == nil {
		t.Fatal("expected ErrArenaFull past capacity")
	}
	if _, err := a.Alloc(0); err == nil {
		t.Fatal("expected ErrBadSize for zero-length alloc")
	}
	a.Reset()
	st := a.Stats()
	if st.Used != 0 || st.Cap != 1<<20 {
		t.Fatalf("after Reset: %+v", st)
	}
	if st.Peak < 3000 {
		t.Fatalf("peak %d did not record the high-water mark", st.Peak)
	}
	if _, err := a.Alloc(1 << 20); err != nil {
		t.Fatalf("reset arena should accept full capacity: %v", err)
	}
}

func TestB4ArenaNoAllocsInSteadyState(t *testing.T) {
	a := NewArena(64 << 20)
	n := testing.AllocsPerRun(1000, func() {
		if _, err := a.Alloc(1 << 20); err != nil {
			panic(err)
		}
		a.Reset()
	})
	if n != 0 {
		t.Fatalf("arena steady-state allocs/run = %v, want 0", n)
	}
}

func TestB5BoundedPoolRetention(t *testing.T) {
	const limit = 4
	p := NewBoundedPool(1024, limit)
	for i := 0; i < limit; i++ {
		p.Get() // drain preallocated buffers so retention is observable
	}
	for i := 0; i < limit*4; i++ {
		p.Put(make([]byte, 1024))
	}
	if got := p.Len(); got != limit {
		t.Fatalf("retained %d buffers, want hard cap %d", got, limit)
	}
	_, _, drops := p.Stats()
	if drops != limit*3 {
		t.Fatalf("drops = %d, want %d", drops, limit*3)
	}
	buf := p.Get()
	if len(buf) != 1024 {
		t.Fatalf("Get len = %d", len(buf))
	}
	for i, v := range buf {
		if v != 0 {
			t.Fatalf("Get returned dirty buffer at %d", i)
		}
	}
}

func TestB5BoundedPoolZeroesRecycled(t *testing.T) {
	p := NewBoundedPool(64, 1)
	b := p.Get()
	for i := range b {
		b[i] = 0xff
	}
	p.Put(b)
	got := p.Get()
	for i, v := range got {
		if v != 0 {
			t.Fatalf("recycled buffer not zeroed at %d", i)
		}
	}
}
