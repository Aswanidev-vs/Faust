package hfconfig

import (
	"strings"
	"testing"
)

const tiny = `{
  "model_type": "llama",
  "hidden_size": 8, "intermediate_size": 16,
  "num_hidden_layers": 1, "num_attention_heads": 2,
  "vocab_size": 32, "rms_norm_eps": 1e-6,
  "unused_future_field": {"anything": true}
}`

func TestLoadDefaults(t *testing.T) {
	c, err := Load([]byte(tiny))
	if err != nil {
		t.Fatalf("Load() = %v", err)
	}
	if c.HiddenSize != 8 || c.IntermediateSize != 16 || c.NumHiddenLayers != 1 ||
		c.NumAttentionHeads != 2 || c.VocabSize != 32 || c.ModelType != "llama" {
		t.Fatalf("Load() = %+v", c)
	}
	if c.NumKeyValueHeads != 2 || c.RMSNormEps != 1e-6 || c.RopeTheta != 10000 || c.BOS != -1 || c.EOS != -1 {
		t.Fatalf("defaults wrong: %+v", c)
	}
}

func TestLoadErrors(t *testing.T) {
	for name, data := range map[string]string{
		"wrong type":   `{"hidden_size": "eight"}`,
		"missing size": `{"intermediate_size": 16}`,
		"zero layers":  strings.Replace(tiny, `"num_hidden_layers": 1`, `"num_hidden_layers": 0`, 1),
		"bad kv heads": strings.Replace(tiny, `"num_attention_heads": 2`, `"num_attention_heads": 3, "num_key_value_heads": 2`, 1),
		"other model":  strings.Replace(tiny, `"model_type": "llama"`, `"model_type": "gemma"`, 1),
		"invalid json": `{`,
		"empty":        ``,
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := Load([]byte(data)); err == nil {
				t.Fatal("Load() = nil, want error")
			}
		})
	}
}
