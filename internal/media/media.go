// Package media is Faust's out-of-process media boundary (ARCHITECTURE.md §12,
// PRD §7): FFmpeg/FFprobe run as subprocesses and hand the engine decoded PCM
// or frames. No FFmpeg library is ever linked into the engine, so GPL stays at
// the process boundary, and every call is context-bounded.
package media

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"strconv"
)

// ErrTooLong reports decoded output past the caller's sample cap.
var ErrTooLong = errors.New("media: decoded output exceeds cap")

// Bin is a resolved toolchain pair. Discovery is explicit (PATH or
// FAUST_FFMPEG/FAUST_FFPROBE) so a missing binary is a clear error, not a
// mysterious decode failure.
type Bin struct {
	FFmpeg  string
	FFprobe string
}

// Find resolves the tools from the environment.
func Find() (Bin, error) {
	ff := os.Getenv("FAUST_FFMPEG")
	if ff == "" {
		ff = "ffmpeg"
	}
	fp := os.Getenv("FAUST_FFPROBE")
	if fp == "" {
		fp = "ffprobe"
	}
	var b Bin
	var err error
	if b.FFmpeg, err = exec.LookPath(ff); err != nil {
		return Bin{}, fmt.Errorf("media: ffmpeg not found (%q): %w", ff, err)
	}
	if b.FFprobe, err = exec.LookPath(fp); err != nil {
		return Bin{}, fmt.Errorf("media: ffprobe not found (%q): %w", fp, err)
	}
	return b, nil
}

// Info is the first audio stream's metadata.
type Info struct {
	Codec      string
	SampleRate int
	Channels   int
	DurationMS int64
}

type probeJSON struct {
	Streams []struct {
		CodecName  string `json:"codec_name"`
		SampleRate string `json:"sample_rate"`
		Channels   int    `json:"channels"`
		Duration   string `json:"duration"`
	} `json:"streams"`
}

// Probe reads the first audio stream via ffprobe. The context bounds the
// subprocess; on cancellation the process is killed.
func Probe(ctx context.Context, b Bin, path string) (Info, error) {
	cmd := exec.CommandContext(ctx, b.FFprobe,
		"-v", "error", "-select_streams", "a:0",
		"-show_entries", "stream=codec_name,sample_rate,channels,duration",
		"-of", "json", path)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return Info{}, ctx.Err()
		}
		return Info{}, fmt.Errorf("media: ffprobe %q: %w: %s", path, err, stderr.String())
	}
	var p probeJSON
	if err := json.Unmarshal(stdout.Bytes(), &p); err != nil {
		return Info{}, fmt.Errorf("media: ffprobe JSON: %w", err)
	}
	if len(p.Streams) == 0 {
		return Info{}, fmt.Errorf("media: %q has no audio stream", path)
	}
	st := p.Streams[0]
	info := Info{Codec: st.CodecName, Channels: st.Channels}
	info.SampleRate, _ = strconv.Atoi(st.SampleRate)
	if d, err := strconv.ParseFloat(st.Duration, 64); err == nil {
		info.DurationMS = int64(math.Round(d * 1000))
	}
	if info.SampleRate <= 0 || info.Channels <= 0 {
		return Info{}, fmt.Errorf("media: %q has invalid stream metadata %+v", path, st)
	}
	return info, nil
}

// DecodePCM decodes the first audio stream to interleaved float32 PCM at
// sampleRate/channels, refusing output longer than maxSamples per channel
// (hostile files cannot exhaust memory). The cap is enforced on the pipe, not
// after buffering everything.
func DecodePCM(ctx context.Context, b Bin, path string, sampleRate, channels, maxSamples int) ([]float32, error) {
	if sampleRate <= 0 || channels <= 0 || maxSamples <= 0 {
		return nil, fmt.Errorf("media: invalid decode parameters sr=%d ch=%d max=%d", sampleRate, channels, maxSamples)
	}
	cmd := exec.CommandContext(ctx, b.FFmpeg,
		"-v", "error", "-i", path,
		"-f", "f32le", "-acodec", "pcm_f32le",
		"-ac", strconv.Itoa(channels), "-ar", strconv.Itoa(sampleRate),
		"-")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("media: ffmpeg stdout: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("media: ffmpeg start: %w", err)
	}
	maxBytes := int64(maxSamples) * int64(channels) * 4
	raw, readErr := io.ReadAll(io.LimitReader(stdout, maxBytes+1))
	if int64(len(raw)) > maxBytes {
		// Stop reading at the cap: ffmpeg would block on the full pipe until
		// the context kills it, so terminate it explicitly and reap it.
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("%w: more than %d samples/channel", ErrTooLong, maxSamples)
	}
	waitErr := cmd.Wait()
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if readErr != nil {
		return nil, fmt.Errorf("media: read ffmpeg output: %w", readErr)
	}
	if waitErr != nil {
		return nil, fmt.Errorf("media: ffmpeg %q: %w: %s", path, waitErr, stderr.String())
	}
	if len(raw)%4 != 0 {
		return nil, fmt.Errorf("media: ffmpeg returned %d bytes, not whole f32 samples", len(raw))
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out, nil
}
