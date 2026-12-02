//go:build !windows

package atomicfile

import (
	"io/fs"
	"os"
	"path/filepath"
)

func createForTarget(path string, perm fs.FileMode) (*os.File, error) {
	return create(filepath.Dir(path), perm)
}
