package kern

import (
	"strings"
	"testing"

	"faust/internal/ir"
)

func TestRegisterRejectsNilAndDuplicate(t *testing.T) {
	const op = ir.OpID("TestOpRegisterDuplicate")
	if err := Register(op, nil); err == nil {
		t.Fatal("Register(nil) = nil, want error")
	}

	called := false
	fn := func(dst []float32, inputs [][]float32, attrs Attrs) error {
		called = true
		return nil
	}
	if err := Register(op, fn); err != nil {
		t.Fatalf("Register() = %v", err)
	}
	got, ok := Lookup(op)
	if !ok || got == nil {
		t.Fatalf("Lookup() = (%v, %v), want registered func", got, ok)
	}
	if err := got(make([]float32, 1), nil, Attrs{}); err != nil || !called {
		t.Fatalf("Lookup returned wrong func: err = %v, called = %v", err, called)
	}

	err := Register(op, fn)
	if err == nil || !strings.Contains(err.Error(), "already registered") {
		t.Errorf("Register(duplicate) = %v, want duplicate error", err)
	}
	// The scalar oracle tier must never be replaceable.
	if err := Register(ir.OpMatVec, fn); err == nil {
		t.Error("Register(default op) = nil, want error")
	}
}

func TestLookupUnknown(t *testing.T) {
	if fn, ok := Lookup(ir.OpID("TestOpNeverRegistered")); ok || fn != nil {
		t.Errorf("Lookup(unknown) = (%v, %v), want (nil, false)", fn, ok)
	}
}

func TestLookupDefaults(t *testing.T) {
	for _, op := range []ir.OpID{
		ir.OpMatVec, ir.OpMatMul, ir.OpAdd, ir.OpMul, ir.OpRMSNorm,
		ir.OpLayerNorm, ir.OpSoftmax, ir.OpRoPE, ir.OpSiLU, ir.OpGELU,
	} {
		if fn, ok := Lookup(op); !ok || fn == nil {
			t.Errorf("Lookup(%s) = (%v, %v), want registered kernel", op, fn, ok)
		}
	}
}
