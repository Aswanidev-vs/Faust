//go:build !((windows || linux || darwin) && amd64)

package native

// The kernels are AVX2 amd64 code, so every other target has no native path
// and keeps the pure-Go kernels in internal/quant.

const (
	platformSupported = false
	libFileName       = ""
)

func cpuSupported() bool { return false }

func openLib(string) error { return nil }
