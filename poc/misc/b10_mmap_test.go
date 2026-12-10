package misc

import (
	"os"
	"path/filepath"
	"testing"
)

// B10: mmap vs os.ReadFile on a 256 MiB weights-like file.
//
// The file is created once per test run in the temp dir (never committed).
// First-touch isolates page-fault cost; sequential isolates streaming cost.

func weightsPath(tb testing.TB) string {
	tb.Helper()
	path := filepath.Join(tb.TempDir(), "weights.bin")
	if err := WriteWeightsFile(path); err != nil {
		tb.Fatal(err)
	}
	st, err := os.Stat(path)
	if err != nil {
		tb.Fatal(err)
	}
	if st.Size() != MapSize {
		tb.Fatalf("weights file is %d bytes, want %d", st.Size(), MapSize)
	}
	return path
}

func TestB10PathsAgree(t *testing.T) {
	path := weightsPath(t)
	mm, err := MMapSequential(path)
	if err != nil {
		t.Fatal(err)
	}
	rf, err := ReadFileSequential(path)
	if err != nil {
		t.Fatal(err)
	}
	if mm != rf {
		t.Errorf("mmap sum %d != ReadFile sum %d", mm, rf)
	}
	ft, err := MMapFirstTouch(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("sums: mmap=%d readfile=%d first_touch=%d", mm, rf, ft)
}

func BenchmarkB10MMapFirstTouch(b *testing.B) {
	path := weightsPath(b)
	b.SetBytes(MapSize)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := MMapFirstTouch(path); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkB10MMapSequential(b *testing.B) {
	path := weightsPath(b)
	b.SetBytes(MapSize)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := MMapSequential(path); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkB10ReadFile(b *testing.B) {
	path := weightsPath(b)
	b.SetBytes(MapSize)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ReadFileSequential(path); err != nil {
			b.Fatal(err)
		}
	}
}
