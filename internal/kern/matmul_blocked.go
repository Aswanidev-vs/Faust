package kern

import "fmt"

// MatMulBlocked is MatMul with k-blocking: the i-k-j loop order streams B by
// row, so each B row is read once per outer row and stays in cache while the
// whole dst row is updated (ARCH §7, cache-aware blocking). kBlock <= 0 uses
// the whole k; results equal ScalarMatMul within float32 tolerance because
// the accumulation order over k is unchanged.
func MatMulBlocked(dst, a, b []float32, m, k, n, kBlock int) error {
	if m <= 0 || k <= 0 || n <= 0 {
		return fmt.Errorf("MatMulBlocked: dims %dx%dx%d: %w", m, k, n, ErrShape)
	}
	if len(a) != m*k || len(b) != k*n || len(dst) != m*n {
		return fmt.Errorf("MatMulBlocked: lengths a=%d b=%d dst=%d, want %d/%d/%d: %w",
			len(a), len(b), len(dst), m*k, k*n, m*n, ErrShape)
	}
	if kBlock <= 0 || kBlock > k {
		kBlock = k
	}
	for i := 0; i < m; i++ {
		row := dst[i*n : (i+1)*n]
		clear(row)
		for kk := 0; kk < k; kk += kBlock {
			end := min(kk+kBlock, k)
			for k2 := kk; k2 < end; k2++ {
				aik := a[i*k+k2]
				brow := b[k2*n : (k2+1)*n]
				for j := 0; j < n; j++ {
					row[j] += aik * brow[j]
				}
			}
		}
	}
	return nil
}
