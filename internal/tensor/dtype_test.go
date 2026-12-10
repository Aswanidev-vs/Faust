package tensor

import "testing"

func TestDTypeSize(t *testing.T) {
	tests := []struct {
		d    DType
		want int
	}{
		{F32, 4}, {F16, 2}, {BF16, 2},
		{I8, 1}, {I16, 2}, {I32, 4}, {I64, 8},
		{U8, 1}, {U16, 2}, {U32, 4}, {U64, 8},
		{Bool, 1},
		{Q8_0, 0}, {Q4_0, 0}, {Q4_1, 0}, {Q5_0, 0}, {Q5_1, 0},
		{Q4_K, 0}, {Q5_K, 0}, {Q6_K, 0},
		{DType(200), 0},
	}
	for _, tt := range tests {
		if got := tt.d.Size(); got != tt.want {
			t.Errorf("%v.Size() = %d, want %d", tt.d, got, tt.want)
		}
	}
}

func TestDTypeString(t *testing.T) {
	tests := []struct {
		d    DType
		want string
	}{
		{F32, "F32"}, {BF16, "BF16"}, {Bool, "Bool"}, {Q4_K, "Q4_K"}, {Q6_K, "Q6_K"},
		{DType(200), "DType(200)"},
	}
	for _, tt := range tests {
		if got := tt.d.String(); got != tt.want {
			t.Errorf("DType(%d).String() = %q, want %q", uint8(tt.d), got, tt.want)
		}
	}
}
