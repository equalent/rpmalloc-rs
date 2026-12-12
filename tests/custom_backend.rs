//! A fully custom backend and the lock based `NoThreadBinding`, which work with `--no-default-features`.
#![cfg(unix)]

use rpmalloc_rs::{Mapping, MemoryBackend, NoThreadBinding, RpMalloc, SPAN_SIZE};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

const PROT_READ_WRITE: i32 = 0x1 | 0x2;
#[cfg(target_vendor = "apple")]
const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x1000;
#[cfg(not(target_vendor = "apple"))]
const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;

/// Over-allocates to align and keeps the padding, reporting it through `offset` to exercise that path.
struct CountingBackend {
    commit_on_demand: bool,
    maps: AtomicUsize,
    unmaps: AtomicUsize,
    commits: AtomicUsize,
    decommits: AtomicUsize,
    mapped_bytes: AtomicUsize,
}

impl CountingBackend {
    const fn new(commit_on_demand: bool) -> Self {
        Self {
            commit_on_demand,
            maps: AtomicUsize::new(0),
            unmaps: AtomicUsize::new(0),
            commits: AtomicUsize::new(0),
            decommits: AtomicUsize::new(0),
            mapped_bytes: AtomicUsize::new(0),
        }
    }
}

unsafe impl MemoryBackend for CountingBackend {
    fn page_size(&self) -> usize {
        16384
    }

    unsafe fn map(&self, size: usize, alignment: usize) -> Option<Mapping> {
        // Mappings must be aligned to at least the page size, which here may be larger than the OS page size
        let alignment = alignment.max(self.page_size());
        let mapped_size = size + alignment;
        let base = mmap(
            std::ptr::null_mut(),
            mapped_size,
            PROT_READ_WRITE,
            MAP_PRIVATE_ANON,
            -1,
            0,
        );
        if base as isize == -1 {
            return None;
        }
        let offset = (alignment - (base as usize & (alignment - 1))) & (alignment - 1);
        self.maps.fetch_add(1, Ordering::Relaxed);
        self.mapped_bytes.fetch_add(mapped_size, Ordering::Relaxed);
        Some(Mapping {
            ptr: NonNull::new((base as *mut u8).add(offset))?,
            offset,
            mapped_size,
        })
    }

    unsafe fn unmap(&self, ptr: NonNull<u8>, offset: usize, mapped_size: usize) {
        assert_eq!(
            munmap(ptr.as_ptr().sub(offset) as *mut c_void, mapped_size),
            0
        );
        self.unmaps.fetch_add(1, Ordering::Relaxed);
        self.mapped_bytes.fetch_sub(mapped_size, Ordering::Relaxed);
    }

    fn commit_on_demand(&self) -> bool {
        self.commit_on_demand
    }

    unsafe fn commit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        assert!(self.commit_on_demand);
        assert_eq!(ptr.as_ptr() as usize % self.page_size(), 0);
        assert_eq!(size % self.page_size(), 0);
        self.commits.fetch_add(1, Ordering::Relaxed);
        true
    }

    unsafe fn decommit(&self, ptr: NonNull<u8>, size: usize) -> bool {
        assert!(self.commit_on_demand);
        // Scribble over the "decommitted" memory: the allocator must not rely on content of decommitted pages
        std::ptr::write_bytes(ptr.as_ptr(), 0xCD, size);
        self.decommits.fetch_add(1, Ordering::Relaxed);
        true
    }
}

static ON_DEMAND: RpMalloc<CountingBackend, NoThreadBinding> =
    RpMalloc::new(CountingBackend::new(true), NoThreadBinding);
static UP_FRONT: RpMalloc<CountingBackend, NoThreadBinding> =
    RpMalloc::new(CountingBackend::new(false), NoThreadBinding);

fn exercise(alloc: &'static RpMalloc<CountingBackend, NoThreadBinding>) {
    // Many medium-large blocks across many pages, all freed: pages beyond the retain count get decommitted
    let mut ptrs = Vec::new();
    for i in 0..400 {
        let size = 200_000 + (i % 7) * 1000;
        let p = alloc.zalloc(size);
        assert!(!p.is_null());
        assert!(unsafe { std::slice::from_raw_parts(p, size) }
            .iter()
            .step_by(97)
            .all(|&b| b == 0));
        unsafe { p.write_bytes(i as u8, size) };
        ptrs.push(p as usize);
    }
    for p in ptrs.drain(..) {
        unsafe { alloc.free(p as *mut u8) };
    }
    // Reuse after decommit must still hand out zeroed memory for zalloc
    for _ in 0..400 {
        let p = alloc.zalloc(200_000);
        assert!(unsafe { std::slice::from_raw_parts(p, 200_000) }
            .iter()
            .step_by(97)
            .all(|&b| b == 0));
        ptrs.push(p as usize);
    }
    // Free from several threads at once: with NoThreadBinding they all share one locked heap
    let chunks: Vec<Vec<usize>> = ptrs.chunks(50).map(|c| c.to_vec()).collect();
    thread::scope(|s| {
        for chunk in chunks {
            s.spawn(move || {
                for p in chunk {
                    unsafe { alloc.free(p as *mut u8) };
                }
                let mut mine = Vec::new();
                for i in 0..1000 {
                    let p = alloc.malloc(1 + i % 3000);
                    unsafe { p.write_bytes(1, 1 + i % 3000) };
                    mine.push(p);
                }
                for p in mine {
                    unsafe { alloc.free(p) };
                }
            });
        }
    });
}

#[test]
fn custom_backend_commit_on_demand() {
    exercise(&ON_DEMAND);
    let b = ON_DEMAND.backend();
    assert!(b.commits.load(Ordering::Relaxed) > 0);
    assert!(
        b.decommits.load(Ordering::Relaxed) > 0,
        "free pages beyond the retain count should be decommitted"
    );

    // Huge blocks are mapped and unmapped directly
    let unmaps = b.unmaps.load(Ordering::Relaxed);
    let p = ON_DEMAND.malloc(SPAN_SIZE + 12345);
    assert!(!p.is_null());
    unsafe { p.add(SPAN_SIZE + 12344).write(9) };
    unsafe { ON_DEMAND.free(p) };
    assert_eq!(b.unmaps.load(Ordering::Relaxed), unmaps + 1);
}

#[test]
fn custom_backend_committed_up_front() {
    exercise(&UP_FRONT);
    let b = UP_FRONT.backend();
    assert_eq!(b.commits.load(Ordering::Relaxed), 0);
    assert_eq!(b.decommits.load(Ordering::Relaxed), 0);
}

#[test]
fn first_class_heap_free_all_unmaps() {
    static ALLOC: RpMalloc<CountingBackend, NoThreadBinding> =
        RpMalloc::new(CountingBackend::new(true), NoThreadBinding);
    let mut heap = ALLOC.heap_acquire().unwrap();
    for i in 0..5000 {
        heap.alloc(1 + i % 100_000);
    }
    heap.alloc(5 << 20);
    heap.alloc(30 << 20);
    let b = ALLOC.backend();
    let before = b.mapped_bytes.load(Ordering::Relaxed);
    unsafe { heap.free_all() };
    let after = b.mapped_bytes.load(Ordering::Relaxed);
    // Only the heap control block mapping remains
    assert!(after < before, "{after} < {before}");
    assert!(after <= 1 << 20, "{after}");
    drop(heap);
}
