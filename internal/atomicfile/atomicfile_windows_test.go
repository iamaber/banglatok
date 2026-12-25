//go:build windows

package atomicfile

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"unsafe"
)

const sddlRevision1 = 1

var (
	procSetNamedSecurityInfoW             = advapi32.NewProc("SetNamedSecurityInfoW")
	procConvertStringSecurityDescriptorW  = advapi32.NewProc("ConvertStringSecurityDescriptorToSecurityDescriptorW")
	procConvertSecurityDescriptorToString = advapi32.NewProc("ConvertSecurityDescriptorToStringSecurityDescriptorW")
)

func TestWritePreservesProtectedDACLOnWindows(t *testing.T) {
	tok, err := syscall.OpenCurrentProcessToken()
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	tu, err := tok.GetTokenUser()
	if err != nil {
		t.Fatal(err)
	}
	sidStr, err := tu.User.Sid.String()
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	target := filepath.Join(dir, "private.json")
	if err := os.WriteFile(target, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}

	sddl, err := syscall.UTF16PtrFromString("D:P(A;;FA;;;" + sidStr + ")")
	if err != nil {
		t.Fatal(err)
	}
	var sd uintptr
	ok, _, err := procConvertStringSecurityDescriptorW.Call(
		uintptr(unsafe.Pointer(sddl)),
		sddlRevision1,
		uintptr(unsafe.Pointer(&sd)),
		0,
	)
	if ok == 0 {
		t.Fatalf("ConvertStringSecurityDescriptorToSecurityDescriptorW: %v", err)
	}
	defer syscall.LocalFree(syscall.Handle(sd))

	var control uint16
	var revision uint32
	if ok, _, err := procGetSecurityDescriptorCtrl.Call(sd, uintptr(unsafe.Pointer(&control)), uintptr(unsafe.Pointer(&revision))); ok == 0 {
		t.Fatalf("GetSecurityDescriptorControl: %v", err)
	}

	// Extract the DACL from sd via GetSecurityDescriptorDacl is unnecessary if we
	// query the target after setting via SetNamedSecurityInfoW with our parsed DACL.
	targetUTF16, err := syscall.UTF16PtrFromString(target)
	if err != nil {
		t.Fatal(err)
	}
	var daclPresent, daclDefaulted uint32
	var dacl uintptr
	procGetSecurityDescriptorDacl := advapi32.NewProc("GetSecurityDescriptorDacl")
	if ok, _, err := procGetSecurityDescriptorDacl.Call(
		sd,
		uintptr(unsafe.Pointer(&daclPresent)),
		uintptr(unsafe.Pointer(&dacl)),
		uintptr(unsafe.Pointer(&daclDefaulted)),
	); ok == 0 || daclPresent == 0 {
		t.Fatalf("GetSecurityDescriptorDacl: %v", err)
	}
	if r1, _, _ := procSetNamedSecurityInfoW.Call(
		uintptr(unsafe.Pointer(targetUTF16)),
		seFileObject,
		daclSecurityInformation|protectedDaclSecurityInfo,
		0,
		0,
		dacl,
		0,
	); r1 != 0 {
		t.Fatalf("SetNamedSecurityInfoW: %v", syscall.Errno(r1))
	}

	if err := Write(target, []byte("new"), 0o644); err != nil {
		t.Fatalf("Write: %v", err)
	}

	var gotSD, gotDACL uintptr
	if r1, _, _ := procGetNamedSecurityInfoW.Call(
		uintptr(unsafe.Pointer(targetUTF16)),
		seFileObject,
		daclSecurityInformation,
		0,
		0,
		uintptr(unsafe.Pointer(&gotDACL)),
		0,
		uintptr(unsafe.Pointer(&gotSD)),
	); r1 != 0 {
		t.Fatalf("GetNamedSecurityInfoW after Write: %v", syscall.Errno(r1))
	}
	defer syscall.LocalFree(syscall.Handle(gotSD))

	var gotControl uint16
	if ok, _, err := procGetSecurityDescriptorCtrl.Call(
		gotSD,
		uintptr(unsafe.Pointer(&gotControl)),
		uintptr(unsafe.Pointer(&revision)),
	); ok == 0 {
		t.Fatalf("GetSecurityDescriptorControl after Write: %v", err)
	}
	if gotControl&seDaclProtected == 0 {
		t.Fatalf("SE_DACL_PROTECTED was lost across atomic Write (control=%#x)", gotControl)
	}

	var sddlOut *uint16
	if ok, _, err := procConvertSecurityDescriptorToString.Call(
		gotSD,
		sddlRevision1,
		daclSecurityInformation,
		uintptr(unsafe.Pointer(&sddlOut)),
		0,
	); ok == 0 {
		t.Fatalf("ConvertSecurityDescriptorToStringSecurityDescriptorW: %v", err)
	}
	defer syscall.LocalFree(syscall.Handle(uintptr(unsafe.Pointer(sddlOut))))
	gotSDDL := syscall.UTF16ToString((*[1 << 16]uint16)(unsafe.Pointer(sddlOut))[:])
	if !strings.HasPrefix(gotSDDL, "D:P(") || strings.Count(gotSDDL, "(") != 1 {
		t.Fatalf("unexpected DACL after Write (inherited ACEs leaked?): %s", gotSDDL)
	}
}

func TestWriteReplacesReadOnlyFileOnWindows(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "readonly.json")
	if err := os.WriteFile(target, []byte("old"), 0o444); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(target, 0o644) })
	if err := Write(target, []byte("new"), 0o644); err != nil {
		t.Fatalf("Write read-only file: %v", err)
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if mode := info.Mode().Perm(); mode&0o222 != 0 {
		t.Fatalf("final mode = %#o, want read-only", mode)
	}
	if got, err := os.ReadFile(target); err != nil || string(got) != "new" {
		t.Fatalf("content = %q, err = %v", got, err)
	}
}
