//! Minimal synchronization primitives usable without std.

use core::sync::atomic::{AtomicBool, Ordering};

/// Spin wait with exponential backoff, as `wait_spin` in rpmalloc.
#[inline]
pub(crate) fn wait_spin(spin: &mut u32) {
    if *spin < 10 {
        for _ in 0..(1u32 << *spin) {
            core::hint::spin_loop();
        }
        *spin += 1;
    } else {
        #[cfg(feature = "std")]
        std::thread::yield_now();
        #[cfg(not(feature = "std"))]
        for _ in 0..1024 {
            core::hint::spin_loop();
        }
    }
}

/// A test-and-test-and-set spin lock.
pub(crate) struct SpinLock {
    locked: AtomicBool,
}

impl SpinLock {
    pub const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn lock(&self) -> SpinGuard<'_> {
        let mut spin = 0;
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                wait_spin(&mut spin);
            }
        }
        SpinGuard { lock: self }
    }
}

pub(crate) struct SpinGuard<'a> {
    lock: &'a SpinLock,
}

impl Drop for SpinGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}
