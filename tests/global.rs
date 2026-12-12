//! Runs the test harness itself on rpmalloc as the global allocator, with OS backend and std thread binding.
#![cfg(all(feature = "os", feature = "std"))]

use rpmalloc_rs::{OsBackend, RpMalloc, StdThreadBinding};
use std::alloc::{GlobalAlloc, Layout};
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::thread;

#[global_allocator]
static GLOBAL: RpMalloc<OsBackend, StdThreadBinding> =
    RpMalloc::new(OsBackend::new(), StdThreadBinding);

/// Small deterministic PRNG so the tests need no dependencies.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn fill(ptr: *mut u8, len: usize, seed: u8) {
    for i in (0..len).step_by(61).chain(len.checked_sub(1)) {
        unsafe { *ptr.add(i) = seed.wrapping_add(i as u8) };
    }
}

fn check(ptr: *mut u8, len: usize, seed: u8) {
    for i in (0..len).step_by(61).chain(len.checked_sub(1)) {
        assert_eq!(
            unsafe { *ptr.add(i) },
            seed.wrapping_add(i as u8),
            "corrupted block at {i} of {len}"
        );
    }
}

#[test]
fn collections_work() {
    let mut v: Vec<u64> = (0..100_000).collect();
    v.retain(|x| x % 3 != 0);
    let mut map = HashMap::new();
    let mut tree = BTreeMap::new();
    for (i, x) in v.iter().enumerate() {
        map.insert(*x, format!("value {i}"));
        tree.insert(i, vec![*x; i % 17]);
    }
    assert_eq!(map.len(), v.len());
    assert_eq!(map[&4], "value 2");
    assert_eq!(tree[&100].len(), 100 % 17);
    let s: String = (0..10_000)
        .map(|i| char::from(b'a' + (i % 26) as u8))
        .collect();
    assert_eq!(s.len(), 10_000);
}

#[test]
fn sizes_across_all_classes_and_huge() {
    let mut rng = Rng(0x1234_5678);
    let mut live = Vec::new();
    let sizes: Vec<usize> = (0..=4096)
        .chain((4096..300_000).step_by(997))
        .chain([
            1 << 20,
            (2 << 20) - 1,
            2 << 20,
            (2 << 20) + 1,
            5 << 20,
            33 << 20,
            300 << 20,
        ])
        .collect();
    for (i, &size) in sizes.iter().enumerate() {
        let ptr = GLOBAL.malloc(size);
        assert!(!ptr.is_null(), "allocation of {size} failed");
        assert_eq!(ptr as usize % 16, 0);
        let usable = unsafe { GLOBAL.usable_size(ptr) };
        assert!(usable >= size, "usable {usable} < {size}");
        fill(ptr, size, i as u8);
        live.push((ptr, size, i as u8));
        if rng.below(3) == 0 {
            let (p, s, seed) = live.swap_remove(rng.below(live.len()));
            check(p, s, seed);
            unsafe { GLOBAL.free(p) };
        }
    }
    for (p, s, seed) in live {
        check(p, s, seed);
        unsafe { GLOBAL.free(p) };
    }
}

#[test]
fn zeroed_allocations() {
    for round in 0..3 {
        let mut blocks = Vec::new();
        for size in [1, 16, 100, 1000, 4000, 40_000, 400_000, 3_000_000] {
            let ptr = GLOBAL.calloc(1, size);
            assert!(
                unsafe { std::slice::from_raw_parts(ptr, size) }
                    .iter()
                    .all(|&b| b == 0),
                "round {round} size {size}"
            );
            unsafe { ptr.write_bytes(0xAB, size) };
            blocks.push(ptr);
        }
        for ptr in blocks {
            unsafe { GLOBAL.free(ptr) };
        }
    }
    assert!(GLOBAL.calloc(usize::MAX, 2).is_null());
}

#[test]
fn aligned_allocations() {
    let mut live = Vec::new();
    let mut align = 32;
    while align < rpmalloc_rs::MAX_ALIGNMENT {
        for size in [
            1,
            7,
            align - 1,
            align,
            align + 1,
            3 * align,
            5000,
            70_000,
            3 << 20,
        ] {
            let ptr = GLOBAL.aligned_alloc(align, size);
            assert!(!ptr.is_null());
            assert_eq!(ptr as usize % align, 0, "align {align} size {size}");
            assert!(unsafe { GLOBAL.usable_size(ptr) } >= size);
            fill(ptr, size, align as u8);
            live.push((ptr, size, align as u8));
        }
        align *= 2;
    }
    for (p, s, seed) in live {
        check(p, s, seed);
        unsafe { GLOBAL.free(p) };
    }
    assert!(GLOBAL
        .aligned_alloc(rpmalloc_rs::MAX_ALIGNMENT, 8)
        .is_null());

    // Through the GlobalAlloc interface, freed from other threads
    let layouts: Vec<Layout> = (5..17)
        .map(|s| Layout::from_size_align(100 << (s % 5), 1 << s).unwrap())
        .collect();
    let ptrs: Vec<usize> = layouts
        .iter()
        .map(|l| unsafe { GLOBAL.alloc(*l) } as usize)
        .collect();
    for (p, l) in ptrs.iter().zip(&layouts) {
        assert_eq!(p % l.align(), 0);
    }
    thread::spawn(move || {
        for (p, l) in ptrs.into_iter().zip(layouts) {
            unsafe { GLOBAL.dealloc(p as *mut u8, l) };
        }
    })
    .join()
    .unwrap();
}

#[test]
fn realloc_preserves_content() {
    let full_fill = |ptr: *mut u8, len: usize| unsafe {
        for i in 0..len {
            *ptr.add(i) = (i % 251) as u8;
        }
    };
    let mut ptr = GLOBAL.malloc(10);
    full_fill(ptr, 10);
    let mut size = 10;
    for new_size in [20, 100, 1000, 100_000, 3 << 20, 9 << 20, 4 << 20, 1000, 10] {
        let new_ptr = unsafe { GLOBAL.realloc(ptr, new_size) };
        assert!(!new_ptr.is_null());
        let keep = size.min(new_size);
        assert!(
            (0..keep).all(|i| unsafe { *new_ptr.add(i) } == (i % 251) as u8),
            "{size} -> {new_size}"
        );
        full_fill(new_ptr, new_size);
        ptr = new_ptr;
        size = new_size;
    }
    unsafe { GLOBAL.free(ptr) };

    let mut v = Vec::new();
    for i in 0..1_000_000u32 {
        v.push(i);
    }
    assert!(v.iter().enumerate().all(|(i, &x)| i as u32 == x));
}

#[test]
fn cross_thread_free_stress() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 40;
    let barrier = Arc::new(Barrier::new(THREADS));
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..THREADS)
        .map(|_| mpsc::channel::<Vec<(usize, usize, u8)>>())
        .unzip();
    let senders = Arc::new(senders);
    let handles: Vec<_> = receivers
        .into_iter()
        .enumerate()
        .map(|(t, rx)| {
            let barrier = barrier.clone();
            let senders = senders.clone();
            thread::spawn(move || {
                let mut rng = Rng(0x9E37_79B9 + t as u64 * 7919);
                barrier.wait();
                for round in 0..ROUNDS {
                    // Allocate a batch, some kept locally, most sent to another thread to free
                    let mut batch = Vec::new();
                    let mut local = Vec::new();
                    for _ in 0..500 {
                        let size = match rng.below(100) {
                            0 => 100_000 + rng.below(3 << 20),
                            1..=10 => 1024 + rng.below(30_000),
                            _ => 1 + rng.below(1024),
                        };
                        let ptr = GLOBAL.malloc(size);
                        assert!(!ptr.is_null());
                        let seed = (t * 31 + round) as u8;
                        fill(ptr, size, seed);
                        if rng.below(4) == 0 {
                            local.push((ptr as usize, size, seed));
                        } else {
                            batch.push((ptr as usize, size, seed));
                        }
                    }
                    senders[(t + 1 + round) % THREADS].send(batch).unwrap();
                    while let Ok(blocks) = rx.try_recv() {
                        for (p, s, seed) in blocks {
                            check(p as *mut u8, s, seed);
                            unsafe { GLOBAL.free(p as *mut u8) };
                        }
                    }
                    for (p, s, seed) in local {
                        check(p as *mut u8, s, seed);
                        unsafe { GLOBAL.free(p as *mut u8) };
                    }
                }
                barrier.wait();
                // Everyone has sent everything; drain the rest
                while let Ok(blocks) = rx.try_recv() {
                    for (p, s, seed) in blocks {
                        check(p as *mut u8, s, seed);
                        unsafe { GLOBAL.free(p as *mut u8) };
                    }
                }
                GLOBAL.thread_collect();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn heaps_of_exited_threads_are_reused() {
    // Blocks outlive the thread that allocated them; later threads adopt the released heaps
    let mut survivors = Vec::new();
    for gen in 0..20u8 {
        let handle = thread::spawn(move || {
            let mut keep = Vec::new();
            for i in 0..2000 {
                let v = vec![gen; 1 + i % 300];
                if i % 10 == 0 {
                    keep.push(v);
                }
            }
            keep
        });
        survivors.push((gen, handle.join().unwrap()));
    }
    for (gen, vecs) in &survivors {
        assert!(vecs.iter().all(|v| v.iter().all(|b| b == gen)));
    }
    drop(survivors);
}

#[test]
fn first_class_heap() {
    let mut heap = GLOBAL.heap_acquire().unwrap();
    let mut ptrs = Vec::new();
    for i in 0..10_000 {
        let size = 1 + (i * 37) % 5000;
        let ptr = heap.alloc(size);
        assert!(!ptr.is_null());
        assert!(unsafe { heap.owns(ptr) });
        fill(ptr, size, i as u8);
        ptrs.push((ptr, size, i as u8));
    }
    let huge = heap.alloc(10 << 20);
    fill(huge, 10 << 20, 1);
    let aligned = heap.aligned_alloc(4096, 100);
    assert_eq!(aligned as usize % 4096, 0);
    for (p, s, seed) in ptrs.drain(..5000) {
        check(p, s, seed);
        unsafe { heap.free(p) };
    }
    for (p, s, seed) in &ptrs {
        check(*p, *s, *seed);
    }
    unsafe { heap.free_all() };
    // The heap is usable again after free_all
    let p = heap.calloc(10, 10);
    assert!(unsafe { std::slice::from_raw_parts(p, 100) }
        .iter()
        .all(|&b| b == 0));
    let huge = heap.alloc(5 << 20);
    unsafe { heap.free(huge) };
    unsafe { heap.free(p) };
    drop(heap);

    // A first class heap moved to another thread
    let mut heap = GLOBAL.heap_acquire().unwrap();
    let p = heap.alloc(64) as usize;
    thread::scope(|s| {
        s.spawn(|| {
            let q = heap.alloc(64);
            unsafe { heap.free(q) };
            unsafe { heap.free(p as *mut u8) };
        });
    });
}

#[test]
fn realloc_flags() {
    unsafe {
        let p = GLOBAL.aligned_alloc(64, 100);
        let usable = GLOBAL.usable_size(p);
        // Fits in place
        assert_eq!(
            GLOBAL.aligned_realloc(p, 64, usable, rpmalloc_rs::GROW_OR_FAIL),
            p
        );
        // Cannot grow in place
        assert!(GLOBAL
            .aligned_realloc(p, 64, usable * 4, rpmalloc_rs::GROW_OR_FAIL)
            .is_null());
        let q = GLOBAL.aligned_realloc(p, 64, usable * 4, rpmalloc_rs::NO_PRESERVE);
        assert_eq!(q as usize % 64, 0);
        GLOBAL.free(q);
    }
}
