//go:build goexperiment.simd && !amd64

package main

func archFeatures() []feature {
	return nil
}

func dotArch(x, y []float32) (float32, bool) {
	return 0, false
}
