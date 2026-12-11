package session

import (
	"fmt"

	"faust/internal/format"
	"faust/internal/format/hfconfig"
)

func loadLFM3Model(cfg *hfconfig.Config, store format.Store) (m *Model, err error) {
	defer func() {
		if err != nil {
			m = nil
			if store != nil {
				_ = store.Close()
			}
		}
	}()
	hidden := cfg.HiddenSize
	if hidden <= 0 || cfg.NumAttentionHeads <= 0 || hidden%cfg.NumAttentionHeads != 0 {
		return nil, fmt.Errorf("session: hidden_size %d not divisible by num_attention_heads %d", hidden, cfg.NumAttentionHeads)
	}
	kvHeads := cfg.NumKeyValueHeads
	if kvHeads <= 0 {
		kvHeads = cfg.NumAttentionHeads
	}
	if cfg.NumAttentionHeads%kvHeads != 0 {
		return nil, fmt.Errorf("session: heads %d not a multiple of kv heads %d", cfg.NumAttentionHeads, kvHeads)
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = hidden / cfg.NumAttentionHeads
	}
	m = &Model{
		modelType:     "lfm3",
		store:         store,
		cfg:           cfg,
		hidden:        hidden,
		inter:         cfg.IntermediateSize,
		heads:         cfg.NumAttentionHeads,
		kvHeads:       kvHeads,
		headDim:       headDim,
		eos:           cfg.EOS,
		layerTypes:    cfg.LayerTypes,
		useSandwich:   true,
		useAttnGate:   true,
		convLCache:    cfg.ConvLCache,
		convBias:      cfg.ConvBias,
		slidingWindow: cfg.SlidingWindow,
	}
	if cfg.UseSandwichNorm != nil {
		m.useSandwich = *cfg.UseSandwichNorm
	}
	if cfg.UseAttentionGate != nil {
		m.useAttnGate = *cfg.UseAttentionGate
	}
	if m.convLCache <= 0 {
		m.convLCache = 7
	}
	if m.slidingWindow <= 0 {
		m.slidingWindow = 256
	}
	m.eps = float32(cfg.RMSNormEps)
	if m.eps == 0 {
		m.eps = 1e-5
	}

	embW, err := lookup(store, []string{"model.embed_tokens.weight", "token_embd.weight"})
	if err != nil {
		return nil, err
	}
	if len(embW.Shape) == 2 {
		m.vocab = int(embW.Shape[1])
	} else {
		m.vocab = int(embW.Shape[0])
	}
	if cfg.VocabSize > 0 && cfg.VocabSize != m.vocab {
		// allow
	}
	embMw, err := matWeightFrom(embW)
	if err != nil {
		return nil, fmt.Errorf("session: embedding: %w", err)
	}
	m.emb = embMw

	fn, err := lookup(store, []string{"model.norm.weight", "output_norm.weight"})
	if err != nil {
		return nil, err
	}
	finalNorm, err := weightToF32(fn)
	if err != nil {
		return nil, fmt.Errorf("session: final norm: %w", err)
	}
	m.finalNorm = finalNorm

	if w, ok := lookupOK(store, []string{"lm_head.weight", "output.weight"}); ok {
		lh, err := matWeightFrom(w)
		if err == nil {
			m.lmHead = lh
		}
	}

	m.layers = make([]layerWeights, cfg.NumHiddenLayers)
	for li := 0; li < cfg.NumHiddenLayers; li++ {
		lw := layerWeights{}
		lt := "conv"
		if li < len(m.layerTypes) {
			lt = m.layerTypes[li]
		}
		lw.layerType = lt
		isAttn := lt != "conv"

		nw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.input_layernorm.weight", li), fmt.Sprintf("blk.%d.attn_norm.weight", li)})
		if err != nil {
			return nil, err
		}
		norm, err := weightToF32(nw)
		if err != nil {
			return nil, fmt.Errorf("session: layer %d norm: %w", li, err)
		}
		lw.norm = norm

		fw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.post_attention_layernorm.weight", li), fmt.Sprintf("blk.%d.ffn_norm.weight", li)})
		if err != nil {
			return nil, err
		}
		ffnNorm, err := weightToF32(fw)
		if err != nil {
			return nil, fmt.Errorf("session: layer %d ffn norm: %w", li, err)
		}
		lw.ffnNorm = ffnNorm

		if pw, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.post_attention_norm.weight", li)}); ok {
			pn, err := weightToF32(pw)
			if err != nil {
				return nil, fmt.Errorf("session: layer %d post op norm: %w", li, err)
			}
			lw.postOpNorm = pn
		}
		if pw, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.post_ffw_norm.weight", li)}); ok {
			pn, err := weightToF32(pw)
			if err != nil {
				return nil, fmt.Errorf("session: layer %d post ffn norm: %w", li, err)
			}
			lw.postFfnNorm = pn
		}

		if isAttn {
			qw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.self_attn.q_proj.weight", li), fmt.Sprintf("blk.%d.attn_q.weight", li)})
			if err != nil {
				return nil, err
			}
			q, err := matWeightFrom(qw)
			if err != nil {
				return nil, err
			}
			lw.q = q
			kw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.self_attn.k_proj.weight", li), fmt.Sprintf("blk.%d.attn_k.weight", li)})
			if err != nil {
				return nil, err
			}
			k, err := matWeightFrom(kw)
			if err != nil {
				return nil, err
			}
			lw.k = k
			vw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.self_attn.v_proj.weight", li), fmt.Sprintf("blk.%d.attn_v.weight", li)})
			if err != nil {
				return nil, err
			}
			v, err := matWeightFrom(vw)
			if err != nil {
				return nil, err
			}
			lw.v = v
			ow, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.self_attn.o_proj.weight", li), fmt.Sprintf("blk.%d.attn_output.weight", li)})
			if err != nil {
				return nil, err
			}
			o, err := matWeightFrom(ow)
			if err != nil {
				return nil, err
			}
			lw.o = o
			if qn, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.attn_q_norm.weight", li)}); ok {
				qnorm, err := weightToF32(qn)
				if err != nil {
					return nil, err
				}
				lw.qNorm = qnorm
			}
			if kn, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.attn_k_norm.weight", li)}); ok {
				knorm, err := weightToF32(kn)
				if err != nil {
					return nil, err
				}
				lw.kNorm = knorm
			}
			if m.useAttnGate {
				if gw, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.attn_gate.weight", li)}); ok {
					gp, err := matWeightFrom(gw)
					if err != nil {
						return nil, err
					}
					lw.gProj = gp
				}
			}
		} else {
			if cw, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.shortconv.conv.weight", li)}); ok {
				cv, err := weightToF32(cw)
				if err != nil {
					return nil, err
				}
				lw.convW = cv
			}
			if ip, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.shortconv.in_proj.weight", li)}); ok {
				iv, err := matWeightFrom(ip)
				if err != nil {
					return nil, err
				}
				lw.inProj = iv
			}
			if op, ok := lookupOK(store, []string{fmt.Sprintf("blk.%d.shortconv.out_proj.weight", li)}); ok {
				ov, err := matWeightFrom(op)
				if err != nil {
					return nil, err
				}
				lw.outProj = ov
			}
		}

		gw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.mlp.gate_proj.weight", li), fmt.Sprintf("blk.%d.ffn_gate.weight", li)})
		if err != nil {
			return nil, err
		}
		gate, err := matWeightFrom(gw)
		if err != nil {
			return nil, err
		}
		lw.gate = gate
		uw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.mlp.up_proj.weight", li), fmt.Sprintf("blk.%d.ffn_up.weight", li)})
		if err != nil {
			return nil, err
		}
		up, err := matWeightFrom(uw)
		if err != nil {
			return nil, err
		}
		lw.up = up
		dw, err := lookup(store, []string{fmt.Sprintf("model.layers.%d.mlp.down_proj.weight", li), fmt.Sprintf("blk.%d.ffn_down.weight", li)})
		if err != nil {
			return nil, err
		}
		down, err := matWeightFrom(dw)
		if err != nil {
			return nil, err
		}
		lw.down = down

		m.layers[li] = lw
	}
	prefaultStore(store)
	return m, nil
}
