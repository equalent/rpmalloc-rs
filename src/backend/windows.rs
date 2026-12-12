//! `VirtualAlloc` based backend for Windows (feature `windows`), as the default `os_*` functions of rpmalloc.

use super::{Mapping, MemoryBackend};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

/// Reserves address space with `VirtualAlloc` and commits pages on demand, so the process commit charge only
/// covers memory in use.
#[derive(Debug, Default)]
pub struct WindowsBackend {
    page_size: AtomicUsize,
    disable_decommit: bool,
}

impl WindowsBackend {
    /// A backend that reserves address space and commits pages on demand.
    pub const fn new() -> Self {
        Self {
            page_size: AtomicUsize::new(0),
            disable_decommit: false,
        }
    }

    /// A backend that commits whole mappings up front and never decommits.
    pub const fn without_decommit() -> Self {
        Self {
            page_size: AtomicUsize::new(0),
            disable_decommit: true,
        }
    }
}

unsafe impl MemoryBackend for WindowsBackend {
    fn page_size(&self) -> usize {
        let size = self.page_size.load(Ordering::Relaxed);
        if size != 0 {
            return size;
        }
        let mut info: SYSTEM_INFO = unsafe { core::mem::zeroed() };
        unsafe { GetSystemInfo(&mut info) };
        let size = if info.dwPageSize != 0 {
            info.dwPageSize as usize
        } else {
            4096
        };
        self.page_size.store(size, Ordering::Relaxed);
        size
    }

    unsafe fn map(&self, size: usize, alignment: usize) -> Option<Mapping> {
        let map_size = size.checked_add(alignment)?;
        let commit = if self.disable_decommit { MEM_COMMIT } else { 0 };
        // Over-allocate and offset for alignment; the whole reservation is released at once on unmap
        let base =
            VirtualAlloc(ptr::null(), map_size, MEM_RESERVE | commit, PAGE_READWRITE) as *mut u8;
        if base.is_null() {
            return None;
        }
        let mut padding = 0;
        if alignment != 0 {
            padding = (base as usize) & (alignment - 1);
            if padding != 0 {
                padding = alignment - padding;
            }
        }
        Some(Mapping {
            ptr: NonNull::new_unchecked(base.add(padding)),
            offset: padding,
            mapped_size: map_size,
        })
    }

    unsafe fn unmap(&self, ptr: NonNull<u8>, offset: usize, _mapped_size: usize) {
        let ok = VirtualFree(ptr.as_ptr().sub(offset) as *mut _, 0, MEM_RELEASE);
        debug_assert!(ok != 0, "failed to unmap virtual memory block");
    }

    fn commit_on_demand(&self) -> bool {
        !self.disable_decommit
    }

    unsafe fn commit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        !VirtualAlloc(ptr.as_ptr() as *const _, size, MEM_COMMIT, PAGE_READWRITE).is_null()
    }

    unsafe fn decommit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        VirtualFree(ptr.as_ptr() as *mut _, size, MEM_DECOMMIT) != 0
    }

    fn decommit_zeroes(&self) -> bool {
        true
    }
}
