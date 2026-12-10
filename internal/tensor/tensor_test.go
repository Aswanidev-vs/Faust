package tensor

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

func f32Bytes(vals ...float32) []byte {
	out := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func TestTensorValidateOK(t *testing.T) {
	tests := []struct {
		name string
		t    Tensor
	}{
		{"f32 contiguous nil stride", Tensor{DT: F32, Shape: Shape{2, 3}, Data: make([]byte, 24)}},
		{"f32 explicit stride", Tensor{DT: F32, Shape: Shape{2, 3}, Stride: []int64{3, 1}, Data: make([]byte, 24)}},
		{"scalar f32", Tensor{DT: F32, Shape: Shape{}, Data: make([]byte, 4)}},
		{"zero dim", Tensor{DT: F32, Shape: Shape{0, 3}, Data: []byte{}}},
		{"i8", Tensor{DT: I8, Shape: Shape{5}, Data: make([]byte, 5)}},
		{"bool", Tensor{DT: Bool, Shape: Shape{2, 2}, Data: make([]byte, 4)}},
		{"quant q8_0", Tensor{DT: Q8_0, Shape: Shape{32}, Quant: &QuantInfo{Type: Q8_0, BlockSize: 32}, Data: make([]byte, 34)}},
		{"quant two blocks", Tensor{DT: Q4_0, Shape: Shape{64}, Quant: &QuantInfo{Type: Q4_0, BlockSize: 32}, Data: make([]byte, 36)}},
		{"quant k block", Tensor{DT: Q4_K, Shape: Shape{256}, Quant: &QuantInfo{Type: Q4_K, BlockSize: 256}, Data: make([]byte, 144)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.t.Validate(); err != nil {
				t.Fatalf("Validate() = %v, want nil", err)
			}
		})
	}
}

func TestTensorValidateBad(t *testing.T) {
	tests := []struct {
		name string
		t    Tensor
	}{
		{"short data", Tensor{DT: F32, Shape: Shape{2, 3}, Data: make([]byte, 20)}},
		{"long data", Tensor{DT: F32, Shape: Shape{2, 3}, Data: make([]byte, 28)}},
		{"wrong dtype size", Tensor{DT: I16, Shape: Shape{3}, Data: make([]byte, 3)}},
		{"quant without info", Tensor{DT: Q8_0, Shape: Shape{32}, Data: make([]byte, 34)}},
		{"quant zero block", Tensor{DT: Q8_0, Shape: Shape{32}, Quant: &QuantInfo{Type: Q8_0}, Data: make([]byte, 34)}},
		{"quant negative block", Tensor{DT: Q8_0, Shape: Shape{32}, Quant: &QuantInfo{Type: Q8_0, BlockSize: -32}, Data: make([]byte, 34)}},
		{"quant no data", Tensor{DT: Q8_0, Shape: Shape{32}, Quant: &QuantInfo{Type: Q8_0, BlockSize: 32}}},
		{"quant partial block", Tensor{DT: Q8_0, Shape: Shape{33}, Quant: &QuantInfo{Type: Q8_0, BlockSize: 32}, Data: make([]byte, 34)}},
		{"stride rank mismatch", Tensor{DT: F32, Shape: Shape{2, 3}, Stride: []int64{3}, Data: make([]byte, 24)}},
		{"stride not contiguous", Tensor{DT: F32, Shape: Shape{2, 3}, Stride: []int64{1, 3}, Data: make([]byte, 24)}},
		{"symbolic shape", Tensor{DT: F32, Shape: Shape{-1, 4}, Data: make([]byte, 16)}},
		{"negative shape", Tensor{DT: F32, Shape: Shape{-2}, Data: make([]byte, 16)}},
		{"overflow shape", Tensor{DT: F32, Shape: Shape{math.MaxInt64, 2}, Data: make([]byte, 8)}},
		{"unknown dtype", Tensor{DT: DType(200), Shape: Shape{2}, Data: make([]byte, 2)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.t.Validate(); err == nil {
				t.Fatalf("Validate() = nil, want error")
			}
		})
	}
}

func TestTensorValidateSymbolicIsExplicit(t *testing.T) {
	tf := Tensor{DT: F32, Shape: Shape{-1, 4}, Data: make([]byte, 16)}
	if err := tf.Validate(); !errors.Is(err, ErrSymbolic) {
		t.Fatalf("Validate() = %v, want ErrSymbolic", err)
	}
}

func TestContiguous(t *testing.T) {
	tests := []struct {
		name string
		t    Tensor
		want bool
	}{
		{"nil stride", Tensor{Shape: Shape{2, 3}}, true},
		{"empty stride", Tensor{Shape: Shape{2, 3}, Stride: []int64{}}, true},
		{"row major", Tensor{Shape: Shape{2, 3}, Stride: []int64{3, 1}}, true},
		{"rank 1", Tensor{Shape: Shape{7}, Stride: []int64{1}}, true},
		{"scalar", Tensor{Shape: Shape{}, Stride: []int64{}}, true},
		{"zero dim", Tensor{Shape: Shape{2, 0, 3}, Stride: []int64{0, 3, 1}}, true},
		{"row major reversed", Tensor{Shape: Shape{2, 3}, Stride: []int64{1, 3}}, false},
		{"rank mismatch", Tensor{Shape: Shape{2, 3}, Stride: []int64{6, 3, 1}}, false},
		{"symbolic", Tensor{Shape: Shape{-1, 3}, Stride: []int64{3, 1}}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.t.Contiguous(); got != tt.want {
				t.Fatalf("Contiguous() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestF32sRoundtrip(t *testing.T) {
	want := []float32{0, 1, -2.5, 3.25e10, math.MaxFloat32, math.SmallestNonzeroFloat32}
	tf := Tensor{DT: F32, Shape: Shape{int64(len(want))}, Data: f32Bytes(want...), Name: "x"}
	if err := tf.Validate(); err != nil {
		t.Fatalf("Validate() = %v", err)
	}
	got, err := tf.F32s()
	if err != nil {
		t.Fatalf("F32s() = %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("len = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestF32sErrors(t *testing.T) {
	notF32 := Tensor{DT: I8, Shape: Shape{4}, Data: make([]byte, 4)}
	if _, err := notF32.F32s(); err == nil {
		t.Fatal("F32s() on I8 = nil error, want error")
	}
	ragged := Tensor{DT: F32, Shape: Shape{1}, Data: make([]byte, 3)}
	if _, err := ragged.F32s(); err == nil {
		t.Fatal("F32s() on ragged data = nil error, want error")
	}
}

func TestF32sReturnsCopy(t *testing.T) {
	tf := Tensor{DT: F32, Shape: Shape{2}, Data: f32Bytes(1, 2)}
	got, err := tf.F32s()
	if err != nil {
		t.Fatalf("F32s() = %v", err)
	}
	got[0] = 99
	again, err := tf.F32s()
	if err != nil {
		t.Fatalf("F32s() = %v", err)
	}
	if again[0] != 1 {
		t.Fatalf("F32s aliases backing data: got %v after mutation, want 1", again[0])
	}
}
