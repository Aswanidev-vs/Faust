package media

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// writeWAV writes a 16-bit PCM mono WAV of a 440 Hz sine.
func writeWAV(t *testing.T, path string, sampleRate, samples int) {
	t.Helper()
	var data []byte
	for i := 0; i < samples; i++ {
		v := int16(12000 * math.Sin(2*math.Pi*440*float64(i)/float64(sampleRate)))
		data = binary.LittleEndian.AppendUint16(data, uint16(v))
	}
	hdr := make([]byte, 44)
	copy(hdr[0:], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:], uint32(36+len(data)))
	copy(hdr[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(hdr[16:], 16)
	binary.LittleEndian.PutUint16(hdr[20:], 1) // PCM
	binary.LittleEndian.PutUint16(hdr[22:], 1) // mono
	binary.LittleEndian.PutUint32(hdr[24:], uint32(sampleRate))
	binary.LittleEndian.PutUint32(hdr[28:], uint32(sampleRate*2))
	binary.LittleEndian.PutUint16(hdr[32:], 2)
	binary.LittleEndian.PutUint16(hdr[34:], 16)
	copy(hdr[36:], "data")
	binary.LittleEndian.PutUint32(hdr[40:], uint32(len(data)))
	if err := os.WriteFile(path, append(hdr, data...), 0o644); err != nil {
		t.Fatal(err)
	}
}

func requireTools(t *testing.T) Bin {
	t.Helper()
	b, err := Find()
	if err != nil {
		t.Skipf("FFmpeg not installed: %v", err)
	}
	return b
}

func TestProbeAndDecode(t *testing.T) {
	b := requireTools(t)
	const sr, samples = 8000, 8000
	path := filepath.Join(t.TempDir(), "tone.wav")
	writeWAV(t, path, sr, samples)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	info, err := Probe(ctx, b, path)
	if err != nil {
		t.Fatal(err)
	}
	if info.SampleRate != sr || info.Channels != 1 || info.DurationMS < 900 {
		t.Fatalf("Probe = %+v", info)
	}

	pcm, err := DecodePCM(ctx, b, path, sr, 1, samples)
	if err != nil {
		t.Fatal(err)
	}
	if len(pcm) != samples {
		t.Fatalf("decoded %d samples, want %d", len(pcm), samples)
	}
	var sum float64
	for _, v := range pcm {
		sum += float64(v) * float64(v)
	}
	if rms := math.Sqrt(sum / float64(len(pcm))); rms < 0.2 || rms > 0.5 {
		t.Fatalf("RMS = %g, want ~0.35 for a 12000/32768 sine", rms)
	}

	// The cap must be enforced on the pipe, not after buffering.
	if _, err := DecodePCM(ctx, b, path, sr, 1, samples/2); !errors.Is(err, ErrTooLong) {
		t.Fatalf("cap err = %v, want ErrTooLong", err)
	}
}

func TestErrors(t *testing.T) {
	b := requireTools(t)
	ctx := context.Background()
	if _, err := Probe(ctx, b, filepath.Join(t.TempDir(), "missing.wav")); err == nil {
		t.Fatal("Probe accepted a missing file")
	}
	path := filepath.Join(t.TempDir(), "empty.wav")
	if err := os.WriteFile(path, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Probe(ctx, b, path); err == nil {
		t.Fatal("Probe accepted an empty file")
	}
	if _, err := DecodePCM(ctx, b, path, 8000, 1, 100); err == nil {
		t.Fatal("DecodePCM accepted an empty file")
	}
	if _, err := DecodePCM(ctx, b, path, 0, 1, 100); err == nil {
		t.Fatal("DecodePCM accepted invalid parameters")
	}
	// Cancelled context kills the subprocess and reports the context error.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	wav := filepath.Join(t.TempDir(), "tone.wav")
	writeWAV(t, wav, 8000, 8000)
	if _, err := DecodePCM(cctx, b, wav, 8000, 1, 8000); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled decode err = %v, want context.Canceled", err)
	}
}
