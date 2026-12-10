// Package kvcache holds per-session K/V activations in fixed-size blocks
// (ARCHITECTURE.md §11.3). Blocks are the unit of sharing: Fork shares every
// block with refcounting, and the first write into a shared block copies it
// (copy-on-write), so a forked session can diverge without disturbing the
// prefix it inherited. Cache blocks never escape the session that owns them.
package kvcache

import (
	"errors"
	"fmt"
)

// ErrFull reports an Append past the cache capacity. The cache is unchanged.
var ErrFull = errors.New("kvcache: capacity exceeded")

// DefaultBlockTokens is the block size used when New is given zero.
const DefaultBlockTokens = 16

// block stores blockTokens tokens of one layer: K and V each hold
// blockTokens*kvWidth floats. refs counts caches sharing this block.
type block struct {
	k    []float32
	v    []float32
	refs int
}

// Cache is a per-session, block-paged KV store (ARCH §11.3).
type Cache struct {
	layers      int
	kvHeads     int
	headDim     int
	kvWidth     int // kvHeads * headDim
	blockTokens int
	maxTokens   int
	blocks      [][]*block // per layer, in position order
	lengths     []int      // tokens stored, per layer
}

// New returns an empty cache. blockTokens <= 0 selects DefaultBlockTokens.
func New(layers, kvHeads, headDim, maxTokens, blockTokens int) (*Cache, error) {
	if layers <= 0 || kvHeads <= 0 || headDim <= 0 || maxTokens <= 0 {
		return nil, fmt.Errorf("kvcache: layers/kvHeads/headDim/maxTokens must be positive: got %d/%d/%d/%d",
			layers, kvHeads, headDim, maxTokens)
	}
	if blockTokens <= 0 {
		blockTokens = DefaultBlockTokens
	}
	return &Cache{
		layers:      layers,
		kvHeads:     kvHeads,
		headDim:     headDim,
		kvWidth:     kvHeads * headDim,
		blockTokens: blockTokens,
		maxTokens:   maxTokens,
		blocks:      make([][]*block, layers),
		lengths:     make([]int, layers),
	}, nil
}

// Len returns the number of tokens stored for layer.
func (c *Cache) Len(layer int) int {
	if layer < 0 || layer >= c.layers {
		return 0
	}
	return c.lengths[layer]
}

// blockFor returns the block holding position pos, creating (or COW-cloning)
// it as needed for a write at pos.
func (c *Cache) blockForWrite(layer, pos int) *block {
	idx := pos / c.blockTokens
	blocks := c.blocks[layer]
	for len(blocks) <= idx {
		blocks = append(blocks, &block{
			k:    make([]float32, c.blockTokens*c.kvWidth),
			v:    make([]float32, c.blockTokens*c.kvWidth),
			refs: 1,
		})
	}
	c.blocks[layer] = blocks
	b := blocks[idx]
	if b.refs > 1 {
		// Shared with a fork: clone before writing so the other cache's
		// prefix stays intact.
		nb := &block{
			k:    append([]float32(nil), b.k...),
			v:    append([]float32(nil), b.v...),
			refs: 1,
		}
		b.refs--
		blocks[idx] = nb
		b = nb
	}
	return b
}

// Append stores one token's K and V (each kvHeads*headDim floats) at the next
// position of layer and returns that position. Beyond maxTokens it returns
// ErrFull and stores nothing.
func (c *Cache) Append(layer int, k, v []float32) (int, error) {
	if layer < 0 || layer >= c.layers {
		return 0, fmt.Errorf("kvcache: layer %d out of range [0,%d)", layer, c.layers)
	}
	if len(k) != c.kvWidth || len(v) != c.kvWidth {
		return 0, fmt.Errorf("kvcache: K/V width got %d/%d, want %d", len(k), len(v), c.kvWidth)
	}
	pos := c.lengths[layer]
	if pos >= c.maxTokens {
		return 0, ErrFull
	}
	b := c.blockForWrite(layer, pos)
	off := (pos % c.blockTokens) * c.kvWidth
	copy(b.k[off:off+c.kvWidth], k)
	copy(b.v[off:off+c.kvWidth], v)
	c.lengths[layer]++
	return pos, nil
}

// Gather copies the first positions tokens of layer into kOut/vOut in the
// attention layout [kvHeads][positions][headDim]: (kvHead, pos) contiguous.
// Callers typically own these scratch buffers (session), so Gather itself
// allocates nothing.
func (c *Cache) Gather(layer, positions int, kOut, vOut []float32) error {
	if layer < 0 || layer >= c.layers {
		return fmt.Errorf("kvcache: layer %d out of range [0,%d)", layer, c.layers)
	}
	if positions < 0 || positions > c.lengths[layer] {
		return fmt.Errorf("kvcache: positions %d out of range [0,%d]", positions, c.lengths[layer])
	}
	want := c.kvHeads * positions * c.headDim
	if len(kOut) < want || len(vOut) < want {
		return fmt.Errorf("kvcache: gather buffers got %d/%d, want >= %d", len(kOut), len(vOut), want)
	}
	for pos := 0; pos < positions; pos++ {
		b := c.blocks[layer][pos/c.blockTokens]
		off := (pos % c.blockTokens) * c.kvWidth
		for h := 0; h < c.kvHeads; h++ {
			dst := (h*positions + pos) * c.headDim
			src := off + h*c.headDim
			copy(kOut[dst:dst+c.headDim], b.k[src:src+c.headDim])
			copy(vOut[dst:dst+c.headDim], b.v[src:src+c.headDim])
		}
	}
	return nil
}

// Fork returns a cache holding the same stored tokens. Blocks are shared
// (refcounted) until one side writes into them (copy-on-write).
func (c *Cache) Fork() (*Cache, error) {
	n := &Cache{
		layers:      c.layers,
		kvHeads:     c.kvHeads,
		headDim:     c.headDim,
		kvWidth:     c.kvWidth,
		blockTokens: c.blockTokens,
		maxTokens:   c.maxTokens,
		blocks:      make([][]*block, c.layers),
		lengths:     append([]int(nil), c.lengths...),
	}
	for l := range c.blocks {
		bs := make([]*block, len(c.blocks[l]))
		for i, b := range c.blocks[l] {
			b.refs++
			bs[i] = b
		}
		n.blocks[l] = bs
	}
	return n, nil
}

// Close releases this cache's block references. Blocks shared with a fork
// stay alive for the other cache. Close is idempotent in effect: a second
// call finds no blocks left to release.
func (c *Cache) Close() {
	for l := range c.blocks {
		for _, b := range c.blocks[l] {
			b.refs--
		}
		c.blocks[l] = nil
		c.lengths[l] = 0
	}
}
