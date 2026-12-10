# Faust — Windows-first. Requires GNU make (chocolatey/MSYS2 present on host).
# Fallback without make: scripts/build.ps1 <target>. SHELL=cmd for native tools.
SHELL := cmd.exe
GO    ?= go
TAGS  ?= 

.PHONY: fmt vet test test-race bench-p0 vulkan-p0 build

fmt:
	$(GO) fmt ./...
	$(GO) vet ./...

# fmt-check is inlined in CI (ci.yml); `make fmt` formats in place.

vet:
	$(GO) vet ./...

test:
	set CGO_ENABLED=1 && $(GO) test ./...

test-race:
	set CGO_ENABLED=1 && $(GO) test -race ./...

bench-p0:
	set CGO_ENABLED=1 && $(GO) test -run=NONE -bench=. -benchmem ./internal/bench/...

vulkan-p0:
	set CGO_ENABLED=1 && $(GO) test -tags faust_vulkan -run=Vulkan -v ./internal/vkbackend/... ./poc/vulkan/...

build:
	set CGO_ENABLED=1 && $(GO) build ./...
