package misc

// B9: stdlib PNG/JPEG decode timing for a 1024x1024 image.
//
// The images are synthesised in-process and encoded with the same stdlib, so
// the benchmark measures decode cost only and ships no binary fixtures.
// image/draw scaling is measured alongside because ARCH §12.2 routes resize
// through it as a bootstrap until Faust preprocessing kernels exist.

import (
	"bytes"
	"image"
	"image/color"

	"image/jpeg"
	"image/png"
)

// ImageSize is the edge length of the synthetic test image.
const ImageSize = 1024

// SyntheticImage builds a deterministic 1024x1024 RGBA image with enough
// structure (gradients + a checkerboard) to keep encoders honest.
func SyntheticImage() *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, ImageSize, ImageSize))
	for y := 0; y < ImageSize; y++ {
		for x := 0; x < ImageSize; x++ {
			check := uint8(0)
			if (x/32+y/32)%2 == 0 {
				check = 96
			}
			img.SetRGBA(x, y, color.RGBA{
				R: uint8(x*255/ImageSize) + check,
				G: uint8(y*255/ImageSize) + check,
				B: uint8((x ^ y) % 256),
				A: 255,
			})
		}
	}
	return img
}

// EncodePNG returns the PNG encoding of img.
func EncodePNG(img image.Image) ([]byte, error) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// EncodeJPEG returns the JPEG encoding of img at quality 90.
func EncodeJPEG(img image.Image) ([]byte, error) {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// DecodePNG decodes PNG bytes.
func DecodePNG(b []byte) (image.Image, error) { return png.Decode(bytes.NewReader(b)) }

// DecodeJPEG decodes JPEG bytes.
func DecodeJPEG(b []byte) (image.Image, error) { return jpeg.Decode(bytes.NewReader(b)) }

// Halve downscales src to half size with nearest-neighbour sampling.
//
// image/draw has no general scaler (verified: only Draw/DrawMask plus Op and
// Drawer), so this is the stdlib-only bootstrap path ARCH §12.2 refers to: the
// cost of the naive loop is exactly what a Faust preprocessing kernel must beat.
func Halve(src image.Image) *image.RGBA {
	b := src.Bounds()
	w, h := b.Dx()/2, b.Dy()/2
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dst.Set(x, y, src.At(b.Min.X+2*x, b.Min.Y+2*y))
		}
	}
	return dst
}
