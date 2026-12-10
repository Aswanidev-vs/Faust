// Package vkbackend is Faust's Vulkan backend (ARCHITECTURE.md §9). It is the
// only package allowed to import Vulkan bindings (docs/contract.md §3 rule 5)
// and builds only under the faust_vulkan tag; the default build stays
// CPU-only. Phase 5 starts with the device manager: enumeration and the
// feature/limit probe that internal/hw exposes through its probe facade.
package vkbackend
