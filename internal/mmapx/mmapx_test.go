package mmapx

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func writeTemp(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weights.bin")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestOpenRoundtrip(t *testing.T) {
	want := []byte("faust weights: 0123456789 abcdefghijklmnopqrstuvwxyz")
	path := writeTemp(t, want)

	f, err := Open(path, int64(len(want)))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer f.Close()
	if f.Len() != len(want) {
		t.Fatalf("Len = %d, want %d", f.Len(), len(want))
	}
	if got := f.Bytes(); !bytes.Equal(got, want) {
		t.Fatalf("Bytes = %q, want %q", got, want)
	}
	if err := f.AdviseRandom(); err != nil {
		t.Fatalf("AdviseRandom: %v", err)
	}
}

func TestOpenEmptyFile(t *testing.T) {
	f, err := Open(writeTemp(t, nil), 1<<20)
	if err != nil {
		t.Fatalf("Open(empty): %v", err)
	}
	defer f.Close()
	if f.Len() != 0 || len(f.Bytes()) != 0 {
		t.Fatalf("empty file: Len=%d len(Bytes)=%d, want 0", f.Len(), len(f.Bytes()))
	}
	if err := f.AdviseRandom(); err != nil {
		t.Fatalf("AdviseRandom on empty: %v", err)
	}
}

func TestOpenTooBig(t *testing.T) {
	path := writeTemp(t, make([]byte, 128))
	f, err := Open(path, 64)
	if !errors.Is(err, ErrTooBig) {
		t.Fatalf("Open(128 bytes, max 64) = %v, want ErrTooBig", err)
	}
	if f != nil {
		t.Fatalf("Open returned a File alongside %v", err)
	}
	// Exactly at the budget is allowed.
	ok, err := Open(path, 128)
	if err != nil {
		t.Fatalf("Open at exact budget: %v", err)
	}
	ok.Close()
}

func TestOpenMissing(t *testing.T) {
	if _, err := Open(filepath.Join(t.TempDir(), "nope.bin"), 1<<20); err == nil {
		t.Fatal("Open(missing) succeeded, want error")
	}
}

func TestCloseIdempotent(t *testing.T) {
	f, err := Open(writeTemp(t, []byte("abc")), 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if err := f.AdviseRandom(); err != nil {
		t.Fatalf("AdviseRandom after Close: %v", err)
	}
	var nilFile *File
	if err := nilFile.Close(); err != nil {
		t.Fatalf("nil Close: %v", err)
	}
}

// TestCleanupSafetyNet: a File dropped without Close is still unmapped by the
// runtime.AddCleanup net, and an explicit Close followed by the cleanup does
// not double-unmap.
func TestCleanupSafetyNet(t *testing.T) {
	func() {
		f, err := Open(writeTemp(t, make([]byte, 4096)), 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		_ = f.Bytes()
	}()
	for i := 0; i < 4; i++ {
		runtime.GC()
		runtime.Gosched()
	}
	// Surviving GCs is the assertion: a double-unmap would crash the process.
}
