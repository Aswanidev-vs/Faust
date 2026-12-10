// Package hfconfig reads the Hugging Face config.json subset Faust adapters
// need. It uses only encoding/json with explicit presence and type checks:
// a schema-freezing dependency is not worth a config file (R3 §6).
package hfconfig

import (
	"encoding/json"
	"fmt"
)

// Config is the validated subset shared by model adapters. Optional fields
// carry their Hugging Face defaults after Load; required fields must be present
// and positive.
type Config struct {
	ModelType         string  `json:"model_type"`
	HiddenSize        int     `json:"hidden_size"`
	IntermediateSize  int     `json:"intermediate_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKeyValueHeads  int     `json:"num_key_value_heads"`
	RMSNormEps        float64 `json:"rms_norm_eps"`
	RopeTheta         float64 `json:"rope_theta"`
	VocabSize         int     `json:"vocab_size"`
	BOS               int     `json:"bos_token_id"`
	EOS               int     `json:"eos_token_id"`
	TieWordEmbeddings bool    `json:"tie_word_embeddings"`
	// LFM3-specific (optional).
	LayerTypes       []string `json:"layer_types"`
	HeadDim          int      `json:"head_dim"`
	SlidingWindow    int      `json:"sliding_window"`
	ConvLCache       int      `json:"conv_L_cache"`
	ConvBias         bool     `json:"conv_bias"`
	UseSandwichNorm  *bool    `json:"use_sandwich_norm"`
	UseAttentionGate *bool    `json:"use_attention_gate"`
}

// Load decodes config JSON, rejecting wrong field types instead of silently
// zeroing them. Unknown keys are ignored: configs carry many adapter-irrelevant
// fields and new ones must not break import.
func Load(data []byte) (*Config, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("hfconfig: empty config")
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("hfconfig: invalid JSON: %w", err)
	}
	c := &Config{
		NumKeyValueHeads: -1,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		BOS:              -1,
		EOS:              -1,
	}
	decode := func(key string, dst any) error {
		v, ok := raw[key]
		if !ok {
			return nil
		}
		if err := json.Unmarshal(v, dst); err != nil {
			return fmt.Errorf("hfconfig: field %q: %w", key, err)
		}
		return nil
	}
	fields := []struct {
		key string
		dst any
	}{
		{"model_type", &c.ModelType},
		{"hidden_size", &c.HiddenSize},
		{"intermediate_size", &c.IntermediateSize},
		{"num_hidden_layers", &c.NumHiddenLayers},
		{"num_attention_heads", &c.NumAttentionHeads},
		{"num_key_value_heads", &c.NumKeyValueHeads},
		{"rms_norm_eps", &c.RMSNormEps},
		{"rope_theta", &c.RopeTheta},
		{"vocab_size", &c.VocabSize},
		{"bos_token_id", &c.BOS},
		{"eos_token_id", &c.EOS},
		{"tie_word_embeddings", &c.TieWordEmbeddings},
		{"layer_types", &c.LayerTypes},
		{"head_dim", &c.HeadDim},
		{"head_size", &c.HeadDim},
		{"attention_head_dim", &c.HeadDim},
		{"sliding_window", &c.SlidingWindow},
		{"sliding_window_size", &c.SlidingWindow},
		{"conv_l_cache", &c.ConvLCache},
		{"conv_L_cache", &c.ConvLCache},
		{"conv_bias", &c.ConvBias},
		{"use_sandwich_norm", &c.UseSandwichNorm},
		{"use_attention_gate", &c.UseAttentionGate},
	}
	for _, f := range fields {
		if err := decode(f.key, f.dst); err != nil {
			return nil, err
		}
	}
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 ||
		c.NumAttentionHeads <= 0 || c.VocabSize <= 0 {
		return nil, fmt.Errorf("hfconfig: required positive fields missing: hidden_size=%d intermediate_size=%d layers=%d heads=%d vocab=%d",
			c.HiddenSize, c.IntermediateSize, c.NumHiddenLayers, c.NumAttentionHeads, c.VocabSize)
	}
	if c.NumKeyValueHeads <= 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("hfconfig: num_attention_heads %d is not a multiple of num_key_value_heads %d",
			c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.ModelType != "" && c.ModelType != "llama" && c.ModelType != "lfm3" {
		return nil, fmt.Errorf("hfconfig: unsupported model_type %q", c.ModelType)
	}
	if c.ModelType == "lfm3" {
		if c.HeadDim <= 0 {
			c.HeadDim = c.HiddenSize / c.NumAttentionHeads
		}
		if c.SlidingWindow <= 0 {
			c.SlidingWindow = 256
		}
		if c.ConvLCache <= 0 {
			c.ConvLCache = 7
		}
		if c.LayerTypes == nil {
			c.LayerTypes = make([]string, c.NumHiddenLayers)
			for i := 0; i < c.NumHiddenLayers; i++ {
				if i%4 == 2 {
					c.LayerTypes[i] = "full_attention"
				} else if i%4 == 0 && i > 0 {
					c.LayerTypes[i] = "sliding_attention"
				} else {
					c.LayerTypes[i] = "conv"
				}
			}
		}
		if c.UseSandwichNorm == nil {
			v := true
			c.UseSandwichNorm = &v
		}
		if c.UseAttentionGate == nil {
			v := true
			c.UseAttentionGate = &v
		}
	}
	return c, nil
}
