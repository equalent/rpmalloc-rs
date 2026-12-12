//! Memory backends: where the allocator gets its virtual memory from.
//!
//! The allocator core only talks to the [`MemoryBackend`] trait, the Rust counterpart of
//! `rpmalloc_interface_t`. The OS backends are behind cargo features (`unix`, `windows`, or `os` for
//! whichever matches the target); with default features off you provide your own.

use core::ptr::NonNull;

#[cfg(all(unix, feature = "unix"))]
mod unix;
#[cfg(all(unix, feature = "unix"))]
pub use unix::UnixBackend;

#[cfg(all(windows, feature = "windows"))]
mod windows;
#[cfg(all(windows, feature = "windows"))]
pub use windows::WindowsBackend;

/// The memory backend for the host OS, if its feature is enabled.
#[cfg(all(unix, feature = "unix"))]
pub type OsBackend = UnixBackend;
/// The memory backend for the host OS, if its feature is enabled.
#[cfg(all(windows, feature = "windows"))]
pub type OsBackend = WindowsBackend;

/// A region returned by [`MemoryBackend::map`].
#[derive(Clone, Copy, Debug)]
pub struct Mapping {
    /// Start of the usable region, aligned to the requested alignment.
    pub ptr: NonNull<u8>,
    /// Bytes between the start of the actual mapping and `ptr`, handed back to [`MemoryBackend::unmap`]
    /// (for backends that over-allocate to align and cannot trim).
    pub offset: usize,
    /// Size of the whole mapping starting `offset` bytes before `ptr`; at least `offset + size`.
    pub mapped_size: usize,
}

/// Source of virtual memory for the allocator.
///
/// The allocator maps two kinds of regions: spans of [`SPAN_SIZE`](crate::SPAN_SIZE) bytes aligned to
/// `SPAN_SIZE` (holding pages of blocks, or one huge block of any multiple of the page size), and small
/// unaligned regions for heap control structures.
///
/// # Safety
///
/// Implementations must uphold:
/// * `map` returns a region of at least `size` bytes, aligned to [`page_size`](Self::page_size) and to `alignment`
///   when it is non-zero, that reads
///   as zero and is not used by anything else until passed to `unmap`.
/// * If [`commit_on_demand`](Self::commit_on_demand) returns `false`, the mapped region is immediately readable
///   and writable, and `commit`/`decommit` are never called. If it returns `true`, the allocator calls `commit`
///   on a range before touching it, and the range must then be readable and writable.
/// * Every method is thread safe, and none may allocate through the allocator using this backend
///   (the allocator may hold internal spin locks while calling it).
/// * `commit_on_demand` and `page_size` return the same value every time.
pub unsafe trait MemoryBackend: Sync {
    /// Granularity of `map`, `commit` and `decommit`: a power of two. Sizes passed to `map` are multiples of it.
    fn page_size(&self) -> usize;

    /// Map `size` bytes of memory aligned to `page_size()` and to `alignment` (zero or [`SPAN_SIZE`](crate::SPAN_SIZE)).
    /// Returns `None` when out of memory.
    ///
    /// # Safety
    /// `size` is a non-zero multiple of `page_size()`.
    unsafe fn map(&self, size: usize, alignment: usize) -> Option<Mapping>;

    /// Release a whole region previously returned by `map`.
    ///
    /// # Safety
    /// `ptr`, `offset` and `mapped_size` are exactly the values of a [`Mapping`] returned by `map`, not yet unmapped.
    unsafe fn unmap(&self, ptr: NonNull<u8>, offset: usize, mapped_size: usize);

    /// Whether `map` only reserves address space, which must be committed with `commit` before use.
    /// Also enables decommitting unused pages. Defaults to `false`.
    fn commit_on_demand(&self) -> bool {
        false
    }

    /// Commit a page aligned range of a mapped region. Returns `false` on failure.
    ///
    /// # Safety
    /// The range lies within a region returned by `map`.
    unsafe fn commit(&self, _ptr: NonNull<u8>, _size: usize) -> bool {
        true
    }

    /// Decommit a page aligned range of a mapped region, giving its physical memory back while keeping the
    /// address range reserved. Returns `false` if the range was left committed (which is always allowed).
    ///
    /// # Safety
    /// The range lies within a region returned by `map`.
    unsafe fn decommit(&self, _ptr: NonNull<u8>, _size: usize) -> bool {
        false
    }

    /// Whether a decommitted range reads as zero once committed again, letting zeroed allocations skip clearing.
    fn decommit_zeroes(&self) -> bool {
        false
    }
}

unsafe impl<B: MemoryBackend + ?Sized> MemoryBackend for &B {
    #[inline]
    fn page_size(&self) -> usize {
        (**self).page_size()
    }
    #[inline]
    unsafe fn map(&self, size: usize, alignment: usize) -> Option<Mapping> {
        (**self).map(size, alignment)
    }
    #[inline]
    unsafe fn unmap(&self, ptr: NonNull<u8>, offset: usize, mapped_size: usize) {
        (**self).unmap(ptr, offset, mapped_size)
    }
    #[inline]
    fn commit_on_demand(&self) -> bool {
        (**self).commit_on_demand()
    }
    #[inline]
    unsafe fn commit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        (**self).commit(ptr, size)
    }
    #[inline]
    unsafe fn decommit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        (**self).decommit(ptr, size)
    }
    #[inline]
    fn decommit_zeroes(&self) -> bool {
        (**self).decommit_zeroes()
    }
}
