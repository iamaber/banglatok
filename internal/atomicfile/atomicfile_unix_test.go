//go:build unix

package atomicfile

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestWriteKeepsRestrictivePermissions(t *testing.T) {
	old := syscall.Umask(0o077)
	defer syscall.Umask(old)
	dir := t.TempDir()
	fresh := filepath.Join(dir, "fresh.json")
	if err := Write(fresh, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	existing := filepath.Join(dir, "existing.json")
	if err := os.WriteFile(existing, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	syscall.Umask(0o022)
	if err := Write(existing, []byte("new"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{fresh, existing} {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if mode := info.Mode().Perm(); mode != 0o600 {
			t.Errorf("%s: mode %v, want 0600", filepath.Base(path), mode)
		}
	}
	if b, err := os.ReadFile(existing); err != nil || string(b) != "new" {
		t.Fatalf("existing: %q, %v", b, err)
	}
}

func TestWriteUpdatesSymlinkTarget(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "real.json")
	if err := os.WriteFile(target, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "current.json")
	if err := os.Symlink("real.json", link); err != nil {
		t.Fatal(err)
	}
	if err := Write(link, []byte("new"), 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := os.Lstat(link)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("expected %s to remain a symlink", link)
	}
	got, err := os.ReadFile(target)
	if err != nil || string(got) != "new" {
		t.Fatalf("symlink target got %q, err=%v", got, err)
	}
}

func TestWriteTempFileNeverBroaderThanExisting(t *testing.T) {
	old := syscall.Umask(0o022)
	defer syscall.Umask(old)
	dir := t.TempDir()
	target := filepath.Join(dir, "secret.json")
	if err := os.WriteFile(target, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	var seen bool
	err := writeFile(target, []byte("secret"), 0o644, func(tmp string) {
		seen = true
		info, err := os.Stat(tmp)
		if err != nil {
			t.Fatalf("stat temp file: %v", err)
		}
		if mode := info.Mode().Perm(); mode != 0o600 {
			t.Errorf("temp file mode during write = %#o, want 0600", mode)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if !seen {
		t.Fatal("afterWrite hook was not called")
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if mode := info.Mode().Perm(); mode != 0o600 {
		t.Errorf("final mode = %#o, want 0600", mode)
	}
}

func TestWriteReplacesReadOnlyFile(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "readonly.json")
	if err := os.WriteFile(target, []byte("old"), 0o444); err != nil {
		t.Fatal(err)
	}
	var seen bool
	err := writeFile(target, []byte("new"), 0o644, func(tmp string) {
		seen = true
		info, err := os.Stat(tmp)
		if err != nil {
			t.Fatalf("stat temp file: %v", err)
		}
		if mode := info.Mode().Perm(); mode&0o077 != 0 {
			t.Errorf("temp file mode during write = %#o, want no group/other bits", mode)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if !seen {
		t.Fatal("afterWrite hook was not called")
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if mode := info.Mode().Perm(); mode != 0o444 {
		t.Errorf("final mode = %#o, want 0444", mode)
	}
	if got, err := os.ReadFile(target); err != nil || string(got) != "new" {
		t.Fatalf("content = %q, err = %v", got, err)
	}
}
