# Faust build helper (Windows-first fallback when `make` is absent).
# Usage: .\scripts\build.ps1 <target>
#   fmt | vet | test | test-race | bench-p0 | vulkan-p0 | build
param([Parameter(Mandatory=$true)][string]$Target)

$ErrorActionPreference = 'Stop'
$env:CGO_ENABLED = '1'

switch ($Target) {
    'fmt'       { go fmt ./...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    'vet'       { go vet ./...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    'test'      { go test ./...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    'test-race' { go test -race ./...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    'bench-p0'  { go test -run=NONE -bench=. -benchmem ./internal/bench/...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    'vulkan-p0' { go test -tags faust_vulkan -run=Vulkan -v ./internal/vkbackend/... ./poc/vulkan/...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    'build'     { go build ./...; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    default     { Write-Error "unknown target '$Target' (fmt|vet|test|test-race|bench-p0|vulkan-p0|build)"; exit 2 }
}
