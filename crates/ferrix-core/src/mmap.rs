//! Zero-dependency cross-platform read-only memory-mapped file wrapper.

use std::fs::File;
use std::io;
use std::path::Path;
use std::slice;

/// Read-only memory-mapped view of an immutable file.
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
    _file: File,
}

// SAFETY: The mapping is strictly read-only over an immutable segment file and is unmapped on Drop.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    /// Open `path` and map its entire contents read-only.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        let len_u64 = meta.len();
        if len_u64 == 0 {
            return Ok(Self {
                ptr: std::ptr::null(),
                len: 0,
                #[cfg(windows)]
                mapping_handle: std::ptr::null_mut(),
                _file: file,
            });
        }
        let len = usize::try_from(len_u64)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file too large to mmap"))?;

        Self::map_file(file, len)
    }

    #[cfg(windows)]
    fn map_file(file: File, len: usize) -> io::Result<Self> {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;

        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x0004;

        extern "system" {
            fn CreateFileMappingW(
                h_file: *mut c_void,
                lp_file_mapping_attributes: *const c_void,
                fl_protect: u32,
                dw_maximum_size_high: u32,
                dw_maximum_size_low: u32,
                lp_name: *const u16,
            ) -> *mut c_void;

            fn MapViewOfFile(
                h_file_mapping_object: *mut c_void,
                dw_desired_access: u32,
                dw_file_offset_high: u32,
                dw_file_offset_low: u32,
                dw_number_of_bytes_to_map: usize,
            ) -> *mut c_void;

            fn CloseHandle(h_object: *mut c_void) -> i32;
        }

        let handle = file.as_raw_handle() as *mut c_void;
        // SAFETY: `handle` is valid for the lifetime of `file`; `len > 0`.
        let mapping = unsafe {
            CreateFileMappingW(
                handle,
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        if ptr.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(mapping);
            }
            return Err(err);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            mapping_handle: mapping,
            _file: file,
        })
    }

    #[cfg(unix)]
    fn map_file(file: File, len: usize) -> io::Result<Self> {
        use std::ffi::c_void;
        use std::os::unix::io::AsRawFd;

        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

        extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut c_void;
        }

        let fd = file.as_raw_fd();
        // SAFETY: `fd` is valid and `len > 0`.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            _file: file,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `ptr` points to `len` valid read-only mapped bytes until Drop.
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len == 0 || self.ptr.is_null() {
            return;
        }
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            extern "system" {
                fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }
            unsafe {
                UnmapViewOfFile(self.ptr as *const c_void);
                if !self.mapping_handle.is_null() {
                    CloseHandle(self.mapping_handle);
                }
            }
        }
        #[cfg(unix)]
        {
            use std::ffi::c_void;
            extern "C" {
                fn munmap(addr: *mut c_void, length: usize) -> i32;
            }
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}
