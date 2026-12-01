//go:build windows

package atomicfile

import (
	"errors"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"unsafe"
)

const (
	seFileObject              = 1
	daclSecurityInformation   = 0x00000004
	protectedDaclSecurityInfo = 0x80000000
	seDaclProtected           = 0x1000
	writeDAC                  = 0x00040000
	errorInvalidFunction      = syscall.Errno(1)
	errorNotSupported         = syscall.Errno(50)
)

var (
	advapi32                      = syscall.NewLazyDLL("advapi32.dll")
	procGetNamedSecurityInfoW     = advapi32.NewProc("GetNamedSecurityInfoW")
	procGetSecurityDescriptorCtrl = advapi32.NewProc("GetSecurityDescriptorControl")
	procSetSecurityInfo           = advapi32.NewProc("SetSecurityInfo")
)

func createForTarget(path string, perm fs.FileMode) (*os.File, error) {
	pathUTF16, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	var dacl, sd uintptr
	r1, _, _ := procGetNamedSecurityInfoW.Call(
		uintptr(unsafe.Pointer(pathUTF16)),
		seFileObject,
		daclSecurityInformation,
		0,
		0,
		uintptr(unsafe.Pointer(&dacl)),
		0,
		uintptr(unsafe.Pointer(&sd)),
	)
	if r1 != 0 {
		errno := syscall.Errno(r1)
		if errno == syscall.ERROR_FILE_NOT_FOUND ||
			errno == syscall.ERROR_PATH_NOT_FOUND ||
			errno == errorInvalidFunction ||
			errno == errorNotSupported {
			return create(filepath.Dir(path), perm)
		}
		return nil, &os.PathError{Op: "getsecurityinfo", Path: path, Err: errno}
	}
	if sd == 0 {
		return create(filepath.Dir(path), perm)
	}
	defer syscall.LocalFree(syscall.Handle(sd))

	var control uint16
	var revision uint32
	ok, _, err := procGetSecurityDescriptorCtrl.Call(
		sd,
		uintptr(unsafe.Pointer(&control)),
		uintptr(unsafe.Pointer(&revision)),
	)
	if ok == 0 {
		return nil, &os.PathError{Op: "getsecuritydescriptorcontrol", Path: path, Err: err}
	}

	dir := filepath.Dir(path)
	sa := syscall.SecurityAttributes{
		Length:             uint32(unsafe.Sizeof(syscall.SecurityAttributes{})),
		SecurityDescriptor: sd,
	}
	access := uint32(syscall.GENERIC_WRITE)
	protected := control&seDaclProtected != 0
	if protected {
		access |= writeDAC
	}
	for {
		name := filepath.Join(dir, ".bntok-tmp-"+strconv.FormatUint(rand.Uint64(), 36))
		nameUTF16, err := syscall.UTF16PtrFromString(name)
		if err != nil {
			return nil, err
		}
		handle, err := syscall.CreateFile(
			nameUTF16,
			access,
			0,
			&sa,
			syscall.CREATE_NEW,
			syscall.FILE_ATTRIBUTE_NORMAL,
			0,
		)
		if errors.Is(err, syscall.ERROR_FILE_EXISTS) || errors.Is(err, syscall.ERROR_ALREADY_EXISTS) {
			continue
		}
		if err != nil {
			return nil, &os.PathError{Op: "open", Path: name, Err: err}
		}
		if protected {
			if r1, _, _ := procSetSecurityInfo.Call(
				uintptr(handle),
				seFileObject,
				daclSecurityInformation|protectedDaclSecurityInfo,
				0,
				0,
				dacl,
				0,
			); r1 != 0 {
				syscall.CloseHandle(handle)
				syscall.DeleteFile(nameUTF16)
				return nil, &os.PathError{Op: "setsecurityinfo", Path: name, Err: syscall.Errno(r1)}
			}
		}
		return os.NewFile(uintptr(handle), name), nil
	}
}
