// Package tokenizer implements the Phase 2 pure-Go tokenizer subset: a
// validated token vocabulary plus GGUF-metadata, HuggingFace tokenizer.json
// and SentencePiece-model readers, and a bounded greedy BPE encoder/decoder.
// It uses only the Go standard library and performs no network access.
//
// Scope / honesty notes (ARCHITECTURE.md §6.5, R3-model-formats.md §5, §7.3):
//
//   - tokenizer.json accepts only "BPE" and "WordPiece" model types. Unigram,
//     WordLevel and unknown types are rejected explicitly, never guessed.
//   - The HF normalizer / pre-tokenizer / post-processor pipeline is NOT
//     applied. No conformance with the Rust `tokenizers` reference is claimed;
//     a CGO-isolated oracle is a later-phase concern.
//   - SentencePiece parsing covers ModelProto.pieces (field 4) with piece,
//     score and type; Unigram models are not implemented by this subset.
//   - Byte fallback recognises single-byte pieces and, as a second candidate,
//     the standard GPT-2 byte-to-unicode piece spelling. Decode simply joins
//     pieces; it does not reverse that spelling.
//   - Merge ranks come from the caller or from the BPE merges parsed by
//     FromHFJSON. tiktoken / OpenAI BPE is out of scope here.
//
// All inputs are untrusted: byte sizes and counts are capped before
// allocation, malformed wire/JSON is rejected, merge loops are bounded, and
// every parser has a fuzz target.
package tokenizer
