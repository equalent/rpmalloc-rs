//! A `no_std` Rust port of [rpmalloc](https://github.com/mjansson/rpmalloc), the lock free thread caching
//! memory allocator by Mattias Jansson.
//!
//! The allocator is generic over where its memory comes from and how a thread finds its heap:
//!
//! * a [`MemoryBackend`] maps, commits, decommits and unmaps virtual memory (`rpmalloc_interface_t`). The
//!   `unix` (mmap) and `windows` (VirtualAlloc) backends are behind cargo features; with default features off
//!   you bring your own.
//! * a [`ThreadBinding`] stores the per-thread heap. [`StdThreadBinding`] (feature `std`) uses std thread
//!   locals and releases the heap when the thread exits; [`NoThreadBinding`] shares one locked heap, for targets
//!   without thread local storage. You can implement it on top of your own TLS.
//!
//! # As the global allocator
//!
//! ```no_run
//! # #[cfg(all(feature = "os", feature = "std"))] {
//! use rpmalloc_rs::{OsBackend, RpMalloc, StdThreadBinding};
//!
//! #[global_allocator]
//! static GLOBAL: RpMalloc<OsBackend, StdThreadBinding> = RpMalloc::new(OsBackend::new(), StdThreadBinding);
//! # }
//! ```
//!
//! # With a custom backend
//!
//! ```ignore
//! struct MyBackend;
//! unsafe impl rpmalloc_rs::MemoryBackend for MyBackend { /* page_size, map, unmap, ... */ }
//!
//! #[global_allocator]
//! static GLOBAL: rpmalloc_rs::RpMalloc<MyBackend, rpmalloc_rs::NoThreadBinding> =
//!     rpmalloc_rs::RpMalloc::new(MyBackend, rpmalloc_rs::NoThreadBinding);
//! ```
//!
//! An `RpMalloc` must not be moved after its first allocation (heaps point back to it); keep it in a `static`
//! or otherwise pinned.

#![no_std]
#![warn(missing_docs)]
#![allow(clippy::missing_safety_doc, clippy::not_unsafe_ptr_arg_deref)]

#[cfg(feature = "std")]
extern crate std;

mod backend;
mod binding;
mod consts;
mod core;
mod sync;

#[cfg(any(all(unix, feature = "unix"), all(windows, feature = "windows")))]
pub use crate::backend::OsBackend;
#[cfg(all(unix, feature = "unix"))]
pub use crate::backend::UnixBackend;
#[cfg(all(windows, feature = "windows"))]
pub use crate::backend::WindowsBackend;
pub use crate::backend::{Mapping, MemoryBackend};
#[cfg(feature = "std")]
pub use crate::binding::StdThreadBinding;
pub use crate::binding::{NoThreadBinding, ThreadBinding, ThreadExitFn};
pub use crate::consts::{MAX_ALIGNMENT, SPAN_SIZE};

use crate::core::{release_thread_heap, Context, Heap};
use ::core::alloc::{GlobalAlloc, Layout};
use ::core::ffi::c_void;
use ::core::marker::PhantomData;
use ::core::ptr::null_mut;

/// Flag to [`RpMalloc::aligned_realloc`] to not preserve content in reallocation (`RPMALLOC_NO_PRESERVE`).
pub const NO_PRESERVE: u32 = 1;
/// Flag to [`RpMalloc::aligned_realloc`] to fail and return null if the block cannot be grown in place, leaving
/// the original block valid (`RPMALLOC_GROW_OR_FAIL`).
pub const GROW_OR_FAIL: u32 = 2;

/// Largest request accepted, to keep size arithmetic from overflowing.
const MAX_ALLOC_SIZE: usize = isize::MAX as usize - SPAN_SIZE;

/// The rpmalloc allocator, over memory backend `B` and thread binding `T`.
///
/// Implements [`GlobalAlloc`], and offers the rpmalloc C API as methods (`malloc`, `free`, `realloc`, ...).
pub struct RpMalloc<B: MemoryBackend, T: ThreadBinding> {
    ctx: Context<B>,
    binding: T,
}

impl<B: MemoryBackend, T: ThreadBinding> RpMalloc<B, T> {
    /// Create an allocator. Nothing is mapped until the first allocation.
    pub const fn new(backend: B, binding: T) -> Self {
        Self {
            ctx: Context::new(backend),
            binding,
        }
    }

    /// The memory backend.
    pub fn backend(&self) -> &B {
        &self.ctx.backend
    }

    #[inline(always)]
    fn key(&self) -> *const c_void {
        &self.ctx as *const Context<B> as *const c_void
    }

    /// Run `f` with the heap of the calling thread, binding a new heap or falling back to the shared heap.
    #[inline(always)]
    fn with_heap<R>(&self, f: impl FnOnce(*mut Heap) -> R) -> R {
        let heap = self.binding.get(self.key()) as *mut Heap;
        if !heap.is_null() {
            return f(heap);
        }
        self.with_heap_slow(f)
    }

    #[cold]
    fn with_heap_slow<R>(&self, f: impl FnOnce(*mut Heap) -> R) -> R {
        let key = self.key();
        if self.binding.can_set(key) {
            unsafe {
                let heap = self.ctx.heap_acquire(false);
                if !heap.is_null() {
                    if self
                        .binding
                        .set(key, heap as *mut c_void, release_thread_heap::<B>)
                    {
                        return f(heap);
                    }
                    self.ctx.heap_release(heap);
                }
            }
        }
        // No thread local heap (none supported, or the thread is exiting): use the shared heap
        let _guard = self.ctx.shared_lock.lock();
        let heap = unsafe { self.ctx.shared_heap_locked() };
        if heap.is_null() {
            // Out of memory for the heap structure itself; allocation paths handle a null heap by failing
            return f(null_mut());
        }
        f(heap)
    }

    /// Whether the calling thread has a heap bound (`rpmalloc_is_thread_initialized`).
    pub fn is_thread_initialized(&self) -> bool {
        !self.binding.get(self.key()).is_null()
    }

    /// Allocate a block of at least `size` bytes, aligned to 16 bytes (`rpmalloc`).
    pub fn malloc(&self, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.with_heap(|heap| {
            if heap.is_null() {
                null_mut()
            } else {
                unsafe { self.ctx.heap_allocate(heap, size, 0) }
            }
        })
    }

    /// Allocate a block of at least `size` bytes with the first `size` bytes zeroed (`rpzalloc`).
    pub fn zalloc(&self, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.with_heap(|heap| {
            if heap.is_null() {
                null_mut()
            } else {
                unsafe { self.ctx.heap_allocate(heap, size, size) }
            }
        })
    }

    /// Allocate a zeroed block of `num * size` bytes (`rpcalloc`).
    pub fn calloc(&self, num: usize, size: usize) -> *mut u8 {
        match num.checked_mul(size) {
            Some(total) => self.zalloc(total),
            None => null_mut(),
        }
    }

    /// Allocate a block of at least `size` bytes aligned to `alignment`, a power of two below
    /// [`MAX_ALIGNMENT`] (`rpaligned_alloc`).
    pub fn aligned_alloc(&self, alignment: usize, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.with_heap(|heap| {
            if heap.is_null() {
                null_mut()
            } else {
                unsafe { self.ctx.heap_allocate_aligned(heap, alignment, size, false) }
            }
        })
    }

    /// Allocate a zeroed block of at least `size` bytes aligned to `alignment` (`rpaligned_zalloc`).
    pub fn aligned_zalloc(&self, alignment: usize, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.with_heap(|heap| {
            if heap.is_null() {
                null_mut()
            } else {
                unsafe { self.ctx.heap_allocate_aligned(heap, alignment, size, true) }
            }
        })
    }

    /// Free a block (`rpfree`). Null is ignored. Blocks may be freed from any thread.
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated by this allocator.
    pub unsafe fn free(&self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        let heap = self.binding.get(self.key()) as *mut Heap;
        if !heap.is_null() {
            self.ctx.free(ptr, heap);
            return;
        }
        self.free_without_heap(ptr);
    }

    #[cold]
    unsafe fn free_without_heap(&self, ptr: *mut u8) {
        let shared = self
            .ctx
            .shared_heap
            .load(::core::sync::atomic::Ordering::Acquire);
        if !shared.is_null() && Context::<B>::block_heap(ptr) == shared {
            let _guard = self.ctx.shared_lock.lock();
            self.ctx.free(ptr, shared);
        } else {
            self.ctx.free(ptr, null_mut());
        }
    }

    /// Reallocate a block to at least `size` bytes (`rprealloc`). A null `ptr` allocates.
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated by this allocator.
    pub unsafe fn realloc(&self, ptr: *mut u8, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.with_heap(|heap| {
            if heap.is_null() {
                null_mut()
            } else {
                self.ctx.heap_reallocate(heap, ptr, size, 0)
            }
        })
    }

    /// Reallocate a block to at least `size` bytes aligned to `alignment`, with [`NO_PRESERVE`] and
    /// [`GROW_OR_FAIL`] flags (`rpaligned_realloc`).
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated by this allocator.
    pub unsafe fn aligned_realloc(
        &self,
        ptr: *mut u8,
        alignment: usize,
        size: usize,
        flags: u32,
    ) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.with_heap(|heap| {
            if heap.is_null() {
                null_mut()
            } else {
                self.ctx
                    .heap_reallocate_aligned(heap, ptr, alignment, size, flags)
            }
        })
    }

    /// Usable size of a block, from `ptr` to the end of the block (`rpmalloc_usable_size`). Zero for null.
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated by this allocator.
    pub unsafe fn usable_size(&self, ptr: *mut u8) -> usize {
        if ptr.is_null() {
            0
        } else {
            Context::<B>::usable_size(ptr)
        }
    }

    /// Collect the blocks other threads freed into the calling thread's heap, and decommit its free pages beyond
    /// the few it keeps for reuse (`rpmalloc_thread_collect`).
    pub fn thread_collect(&self) {
        let heap = self.binding.get(self.key()) as *mut Heap;
        if !heap.is_null() {
            unsafe { self.ctx.heap_collect(heap) };
        }
    }

    /// Acquire a first class heap (`rpmalloc_heap_acquire`), or `None` when out of memory.
    pub fn heap_acquire(&self) -> Option<FirstClassHeap<'_, B, T>> {
        let heap = unsafe { self.ctx.heap_acquire(true) };
        if heap.is_null() {
            None
        } else {
            Some(FirstClassHeap {
                alloc: self,
                heap,
                _not_sync: PhantomData,
            })
        }
    }
}

unsafe impl<B: MemoryBackend, T: ThreadBinding> Sync for RpMalloc<B, T> {}
unsafe impl<B: MemoryBackend + Send, T: ThreadBinding + Send> Send for RpMalloc<B, T> {}

unsafe impl<B: MemoryBackend, T: ThreadBinding> GlobalAlloc for RpMalloc<B, T> {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= 16 {
            self.malloc(layout.size())
        } else {
            self.aligned_alloc(layout.align(), layout.size())
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= 16 {
            self.zalloc(layout.size())
        } else {
            self.aligned_zalloc(layout.align(), layout.size())
        }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        self.free(ptr)
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.align() <= 16 {
            RpMalloc::realloc(self, ptr, new_size)
        } else {
            self.aligned_realloc(ptr, layout.align(), new_size, 0)
        }
    }
}

/// A first class heap (`rpmalloc_heap_t`): a heap used explicitly instead of the thread heap.
///
/// Only one thread may use a heap at a time (it is `Send` but not `Sync`). Its small and medium blocks may be
/// freed by any thread through [`RpMalloc::free`]; huge blocks (above 2MiB) must be freed through the heap or
/// released with [`free_all`](Self::free_all). Dropping the heap releases it for reuse by threads without
/// freeing the memory it holds, as `rpmalloc_heap_release`.
pub struct FirstClassHeap<'a, B: MemoryBackend, T: ThreadBinding> {
    alloc: &'a RpMalloc<B, T>,
    heap: *mut Heap,
    _not_sync: PhantomData<::core::cell::Cell<()>>,
}

unsafe impl<B: MemoryBackend, T: ThreadBinding> Send for FirstClassHeap<'_, B, T> {}

impl<B: MemoryBackend, T: ThreadBinding> FirstClassHeap<'_, B, T> {
    /// Allocate a block of at least `size` bytes (`rpmalloc_heap_alloc`).
    pub fn alloc(&mut self, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        unsafe { self.alloc.ctx.heap_allocate(self.heap, size, 0) }
    }

    /// Allocate a block aligned to `alignment` (`rpmalloc_heap_aligned_alloc`).
    pub fn aligned_alloc(&mut self, alignment: usize, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        unsafe {
            self.alloc
                .ctx
                .heap_allocate_aligned(self.heap, alignment, size, false)
        }
    }

    /// Allocate a zeroed block of `num * size` bytes (`rpmalloc_heap_calloc`).
    pub fn calloc(&mut self, num: usize, size: usize) -> *mut u8 {
        match num.checked_mul(size) {
            Some(total) if total <= MAX_ALLOC_SIZE => unsafe {
                self.alloc.ctx.heap_allocate(self.heap, total, total)
            },
            _ => null_mut(),
        }
    }

    /// Allocate a zeroed block aligned to `alignment` (`rpmalloc_heap_aligned_zalloc`).
    pub fn aligned_zalloc(&mut self, alignment: usize, size: usize) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        unsafe {
            self.alloc
                .ctx
                .heap_allocate_aligned(self.heap, alignment, size, true)
        }
    }

    /// Reallocate a block of this heap (`rpmalloc_heap_realloc`).
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated from this heap.
    pub unsafe fn realloc(&mut self, ptr: *mut u8, size: usize, flags: u32) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.alloc.ctx.heap_reallocate(self.heap, ptr, size, flags)
    }

    /// Reallocate a block of this heap with alignment (`rpmalloc_heap_aligned_realloc`).
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated from this heap.
    pub unsafe fn aligned_realloc(
        &mut self,
        ptr: *mut u8,
        alignment: usize,
        size: usize,
        flags: u32,
    ) -> *mut u8 {
        if size > MAX_ALLOC_SIZE {
            return null_mut();
        }
        self.alloc
            .ctx
            .heap_reallocate_aligned(self.heap, ptr, alignment, size, flags)
    }

    /// Free a block of this heap (`rpmalloc_heap_free`).
    ///
    /// # Safety
    /// `ptr` is null or a live block allocated from this heap.
    pub unsafe fn free(&mut self, ptr: *mut u8) {
        if !ptr.is_null() {
            self.alloc.ctx.free(ptr, self.heap);
        }
    }

    /// Free all memory allocated by the heap at once (`rpmalloc_heap_free_all`), unmapping it. The heap stays
    /// usable. Takes `&mut self`, but nothing stops raw pointers into the heap from outliving the call: using
    /// them afterwards is undefined behavior.
    ///
    /// # Safety
    /// No block of the heap is used afterwards, including by other threads.
    pub unsafe fn free_all(&mut self) {
        self.alloc.ctx.heap_free_all(self.heap);
    }

    /// Whether `ptr` was allocated from this heap (`rpmalloc_get_heap_for_ptr`).
    ///
    /// # Safety
    /// `ptr` is a live block allocated by the allocator of this heap.
    pub unsafe fn owns(&self, ptr: *mut u8) -> bool {
        Context::<B>::block_heap(ptr) == self.heap
    }
}

impl<B: MemoryBackend, T: ThreadBinding> Drop for FirstClassHeap<'_, B, T> {
    fn drop(&mut self) {
        unsafe { self.alloc.ctx.heap_release(self.heap) };
    }
}
