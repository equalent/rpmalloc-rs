//! Thread bindings: how a thread finds its own heap.
//!
//! rpmalloc keeps one heap per thread in thread local storage and releases it when the thread exits. `core` has
//! no thread locals, so this is a trait: [`StdThreadBinding`] (feature `std`) uses std thread locals, and
//! [`NoThreadBinding`] shares one heap behind a spin lock, for targets without threads or thread local storage.

use core::ffi::c_void;

/// Called with the heap of an exiting thread, to hand it back to the allocator.
pub type ThreadExitFn = unsafe fn(heap: *mut c_void);

/// Per-thread storage of a heap pointer, with a callback on thread exit.
///
/// `key` identifies the allocator instance, so several allocators can share one binding without mixing heaps.
///
/// # Safety
///
/// * `get` returns, on the calling thread, the `heap` last stored by `set` for the same `key` on that same
///   thread, or null. It must never return a heap stored by another thread.
/// * When a thread with a stored heap exits, `on_exit(heap)` is called exactly once on that thread (or the
///   heap is leaked, which is safe), after which `get` returns null on it.
/// * No method may allocate through the allocator using this binding in a way that reenters it for the same
///   thread (allocations from the system allocator are fine).
pub unsafe trait ThreadBinding: Sync {
    /// Heap of the calling thread for `key`, or null.
    fn get(&self, key: *const c_void) -> *mut c_void;

    /// Whether `set` can store a heap for `key` on the calling thread right now. Checked before a heap is
    /// taken from the pool, so returning `false` (no storage, or storage being torn down) is cheap.
    fn can_set(&self, key: *const c_void) -> bool;

    /// Store the heap of the calling thread for `key`. Returns `false` if it could not be stored, in which case
    /// `on_exit` is not called for it.
    fn set(&self, key: *const c_void, heap: *mut c_void, on_exit: ThreadExitFn) -> bool;
}

/// No per-thread heaps: every allocation goes to one heap shared behind a spin lock.
///
/// Suitable for single threaded or interrupt-free `no_std` targets. Blocks can still be freed from any thread.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoThreadBinding;

unsafe impl ThreadBinding for NoThreadBinding {
    #[inline]
    fn get(&self, _key: *const c_void) -> *mut c_void {
        core::ptr::null_mut()
    }
    #[inline]
    fn can_set(&self, _key: *const c_void) -> bool {
        false
    }
    #[inline]
    fn set(&self, _key: *const c_void, _heap: *mut c_void, _on_exit: ThreadExitFn) -> bool {
        false
    }
}

#[cfg(feature = "std")]
pub use self::std_binding::StdThreadBinding;

#[cfg(feature = "std")]
mod std_binding {
    use super::{ThreadBinding, ThreadExitFn};
    use core::cell::Cell;
    use core::ffi::c_void;
    use core::ptr::null_mut;

    /// Per-thread heaps in std thread local storage, released when the thread exits.
    ///
    /// Each thread holds one slot, the first allocator instance to bind a heap on a thread takes it; other
    /// instances using this binding on the same thread fall back to their shared heap.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct StdThreadBinding;

    struct Slot {
        key: Cell<*const c_void>,
        heap: Cell<*mut c_void>,
        on_exit: Cell<Option<ThreadExitFn>>,
    }

    impl Drop for Slot {
        fn drop(&mut self) {
            let heap = self.heap.replace(null_mut());
            if let Some(on_exit) = self.on_exit.take() {
                if !heap.is_null() {
                    unsafe { on_exit(heap) };
                }
            }
        }
    }

    std::thread_local! {
        static SLOT: Slot = const { Slot { key: Cell::new(core::ptr::null()), heap: Cell::new(null_mut()), on_exit: Cell::new(None) } };
    }

    unsafe impl ThreadBinding for StdThreadBinding {
        #[inline]
        fn get(&self, key: *const c_void) -> *mut c_void {
            SLOT.try_with(|slot| {
                if slot.key.get() == key {
                    slot.heap.get()
                } else {
                    null_mut()
                }
            })
            .unwrap_or(null_mut())
        }

        fn can_set(&self, key: *const c_void) -> bool {
            SLOT.try_with(|slot| slot.heap.get().is_null() || slot.key.get() == key)
                .unwrap_or(false)
        }

        fn set(&self, key: *const c_void, heap: *mut c_void, on_exit: ThreadExitFn) -> bool {
            SLOT.try_with(|slot| {
                if !slot.heap.get().is_null() && slot.key.get() != key {
                    return false;
                }
                slot.key.set(key);
                slot.heap.set(heap);
                slot.on_exit.set(Some(on_exit));
                true
            })
            .unwrap_or(false)
        }
    }
}
