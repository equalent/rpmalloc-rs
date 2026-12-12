//! `mmap` based backend for Unix-like systems (feature `unix`), as the default `os_*` functions of rpmalloc.

use super::{Mapping, MemoryBackend};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicUsize, Ordering};

/// Maps memory with `mmap`, decommits with `madvise`.
///
/// Mappings reserve address space and commit on first touch, so `commit` is a no-op except on Apple
/// platforms, where pages decommitted with `MADV_FREE_REUSABLE` are marked for reuse again.
#[derive(Debug, Default)]
pub struct UnixBackend {
    page_size: AtomicUsize,
    disable_decommit: bool,
}

impl UnixBackend {
    /// A backend that decommits unused pages.
    pub const fn new() -> Self {
        Self {
            page_size: AtomicUsize::new(0),
            disable_decommit: false,
        }
    }

    /// A backend that keeps all pages committed until they are unmapped.
    pub const fn without_decommit() -> Self {
        Self {
            page_size: AtomicUsize::new(0),
            disable_decommit: true,
        }
    }
}

#[cfg(target_vendor = "apple")]
const MMAP_FD: libc::c_int = 240 << 24; // VM_MAKE_TAG(240), tags the regions as rpmalloc in vmmap
#[cfg(not(target_vendor = "apple"))]
const MMAP_FD: libc::c_int = -1;

fn errno_is_eagain() -> bool {
    #[cfg(any(target_os = "linux", target_os = "emscripten"))]
    let errno = unsafe { *libc::__errno_location() };
    #[cfg(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "dragonfly"
    ))]
    let errno = unsafe { *libc::__error() };
    #[cfg(any(target_os = "netbsd", target_os = "openbsd", target_os = "android"))]
    let errno = unsafe { *libc::__errno() };
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "emscripten",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd"
    )))]
    let errno = 0;
    errno == libc::EAGAIN
}

unsafe impl MemoryBackend for UnixBackend {
    fn page_size(&self) -> usize {
        let size = self.page_size.load(Ordering::Relaxed);
        if size != 0 {
            return size;
        }
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let size = if size > 0 { size as usize } else { 4096 };
        self.page_size.store(size, Ordering::Relaxed);
        size
    }

    unsafe fn map(&self, size: usize, alignment: usize) -> Option<Mapping> {
        let map_size = size.checked_add(alignment)?;
        let ptr = libc::mmap(
            ptr::null_mut(),
            map_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            MMAP_FD,
            0,
        );
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return None;
        }
        let mut ptr = ptr as *mut u8;
        if alignment != 0 {
            // Unmap the alignment padding head and tail to avoid holding on to unusable address space
            let mut padding = (ptr as usize) & (alignment - 1);
            if padding != 0 {
                padding = alignment - padding;
                libc::munmap(ptr as *mut _, padding);
            }
            ptr = ptr.add(padding);
            if alignment - padding != 0 {
                libc::munmap(ptr.add(size) as *mut _, alignment - padding);
            }
        }
        Some(Mapping {
            ptr: NonNull::new_unchecked(ptr),
            offset: 0,
            mapped_size: size,
        })
    }

    unsafe fn unmap(&self, ptr: NonNull<u8>, offset: usize, mapped_size: usize) {
        let rc = libc::munmap(ptr.as_ptr().sub(offset) as *mut _, mapped_size);
        debug_assert_eq!(rc, 0, "failed to unmap virtual memory block");
    }

    fn commit_on_demand(&self) -> bool {
        !self.disable_decommit
    }

    #[allow(unused_variables)]
    unsafe fn commit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        // Pages decommitted with MADV_FREE_REUSABLE must be marked for reuse to be accounted to the process
        // again. Failures are ignored, the pages are accessible either way
        #[cfg(target_vendor = "apple")]
        while libc::madvise(ptr.as_ptr() as *mut _, size, libc::MADV_FREE_REUSE) == -1
            && errno_is_eagain()
        {}
        true
    }

    unsafe fn decommit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        if self.disable_decommit {
            return false;
        }
        // Apple platforms only deactivate pages given MADV_DONTNEED; reusable pages are taken off the footprint
        #[cfg(target_vendor = "apple")]
        let advice = libc::MADV_FREE_REUSABLE;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let advice = libc::MADV_DONTNEED;
        #[cfg(any(
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        let advice = libc::MADV_FREE;
        #[cfg(not(any(
            target_vendor = "apple",
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        )))]
        let advice = libc::MADV_DONTNEED;
        loop {
            if libc::madvise(ptr.as_ptr() as *mut _, size, advice) == 0 {
                return true;
            }
            if !errno_is_eagain() {
                return false;
            }
        }
    }

    fn decommit_zeroes(&self) -> bool {
        // Linux discards private anonymous pages with MADV_DONTNEED; other platforms may keep the old content
        cfg!(any(target_os = "linux", target_os = "android"))
    }
}
