// Package safetensors reads Hugging Face Safetensors weight files and their
// sharded index.json form into validated, zero-copy format.Store views over
// caller-owned bytes (ARCHITECTURE.md §6.3, docs/research/R3-model-formats.md
// §3.5 and §7.1).
//
// Why a custom reader: the format is tiny (an 8-byte little-endian header
// length, a JSON object, and offset-addressed tensor bytes), but Faust needs
// three things no Go candidate supplies — sharded weight_map resolution,
// an explicit dtype reject-list (F4/F6/F8/C64/F64 are recognized, then
// refused, never silently treated as F32), and engine-grade validation of
// every offset against shape×dtype with u64 overflow and non-overlap checks.
// nlpodyssey/safetensors (the best Go candidate read in R3) is dormant and
// single-file-only; reiver/go-safetensors has an unverified view API. Owning
// the reader removes a dormant dependency and keeps view lifetimes tied to
// the caller's mmap-backed buffer: Close is deliberately a no-op.
package safetensors
