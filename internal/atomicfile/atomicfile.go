// Package atomicfile replaces files so readers never observe a partial write.
package atomicfile

import (
	"errors"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"syscall"
)

// Write replaces path with data through a temporary file in the same
// directory. If path is a symlink, its target is replaced so the link remains
// intact. An existing file keeps its permissions and security descriptor; a new
// one gets perm filtered by the umask, as os.WriteFile would.
func Write(path string, data []byte, perm fs.FileMode) error {
	return writeFile(path, data, perm, nil)
}

func writeFile(path string, data []byte, perm fs.FileMode, afterWrite func(string)) error {
	target, err := resolveTarget(path)
	if err != nil {
		return err
	}
	existing, statErr := os.Stat(target)
	hasExisting := statErr == nil
	createPerm := perm
	if hasExisting {
		createPerm = (existing.Mode().Perm() & 0o600) | 0o200
	}
	f, err := createForTarget(target, createPerm)
	if err != nil {
		return err
	}
	tmp := f.Name()
	cleanup := true
	defer func() {
		if cleanup {
			os.Remove(tmp)
		}
	}()
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if afterWrite != nil {
		afterWrite(tmp)
	}
	var finalPerm fs.FileMode
	if hasExisting {
		finalPerm = existing.Mode().Perm()
		if runtime.GOOS != "windows" {
			if err := f.Chmod(finalPerm); err != nil {
				f.Close()
				return err
			}
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	readOnlyWindows := hasExisting && runtime.GOOS == "windows" && finalPerm&0o222 == 0
	if readOnlyWindows {
		if err := os.Chmod(target, finalPerm|0o200); err != nil {
			return err
		}
	}
	if err := os.Rename(tmp, target); err != nil {
		if readOnlyWindows {
			_ = os.Chmod(target, finalPerm)
		}
		return err
	}
	cleanup = false
	if readOnlyWindows {
		return os.Chmod(target, finalPerm)
	}
	return nil
}

func resolveTarget(path string) (string, error) {
	cur := path
	for range 40 {
		info, err := os.Lstat(cur)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return cur, nil
			}
			return "", err
		}
		if info.Mode()&fs.ModeSymlink == 0 {
			return cur, nil
		}
		next, err := os.Readlink(cur)
		if err != nil {
			return "", err
		}
		if !filepath.IsAbs(next) {
			next = filepath.Join(filepath.Dir(cur), next)
		}
		cur = next
	}
	return "", &os.PathError{Op: "lstat", Path: path, Err: syscall.ELOOP}
}

// create opens a new temporary file with perm; unlike os.CreateTemp, whose
// mode is always 0600, the umask decides the final permissions.
func create(dir string, perm fs.FileMode) (*os.File, error) {
	for {
		name := filepath.Join(dir, ".bntok-tmp-"+strconv.FormatUint(rand.Uint64(), 36))
		f, err := os.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
		if !errors.Is(err, fs.ErrExist) {
			return f, err
		}
	}
}
