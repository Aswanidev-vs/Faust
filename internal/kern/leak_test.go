package kern

import (
	"testing"

	"go.uber.org/goleak"
)

// TestMain fails the package if any test leaves a goroutine behind. The only
// goroutine spawn site in the engine is the parallel MatVec row split, and
// every worker is joined before it returns, so the package must be leak-free
// by construction (this is the regression net for that claim).
func TestMain(m *testing.M) {
	goleak.VerifyTestMain(m)
}
