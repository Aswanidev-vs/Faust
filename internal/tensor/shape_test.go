package tensor

import (
	"errors"
	"math"
	"testing"
)

func TestShapeNumel(t *testing.T) {
	tests := []struct {
		name    string
		shape   Shape
		want    int64
		wantErr error
	}{
		{"nil is scalar", nil, 1, nil},
		{"empty is scalar", Shape{}, 1, nil},
		{"rank 3", Shape{2, 3, 4}, 24, nil},
		{"zero dim", Shape{2, 0, 3}, 0, nil},
		{"zero dim then huge", Shape{0, math.MaxInt64, math.MaxInt64}, 0, nil},
		{"max int64", Shape{math.MaxInt64}, math.MaxInt64, nil},
		{"max int64 times one", Shape{math.MaxInt64, 1}, math.MaxInt64, nil},
		{"symbolic", Shape{2, -1, 3}, 0, ErrSymbolic},
		{"negative", Shape{2, -3}, 0, ErrShape},
		{"overflow by 2", Shape{math.MaxInt64, 2}, 0, ErrOverflow},
		{"overflow int64 boundary", Shape{1 << 62, 4}, 0, ErrOverflow},
		{"u64 wrap", Shape{1 << 32, 1 << 32}, 0, ErrOverflow},
		{"fits below boundary", Shape{1 << 31, 1 << 31}, 1 << 62, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.shape.Numel()
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Numel(%v) err = %v, want %v", tt.shape, err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Numel(%v) unexpected err = %v", tt.shape, err)
			}
			if got != tt.want {
				t.Fatalf("Numel(%v) = %d, want %d", tt.shape, got, tt.want)
			}
		})
	}
}

func TestShapeNumelNeverWraps(t *testing.T) {
	// Any product that exceeds int64 must error, never return a small
	// wrapped value. Sweep dims around powers of two.
	dims := []int64{1 << 15, 1 << 31, 1 << 32, 1 << 62, math.MaxInt64}
	for _, a := range dims {
		for _, b := range dims {
			got, err := Shape{a, b}.Numel()
			if err == nil && (a != 0 && b != 0) {
				if got/a != b || got%a != 0 {
					t.Fatalf("Numel{%d,%d} = %d wraps", a, b, got)
				}
			}
			if err == nil && got < 0 {
				t.Fatalf("Numel{%d,%d} = %d is negative", a, b, got)
			}
		}
	}
}
