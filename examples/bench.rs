//! Rough multithreaded throughput comparison: `cargo run --release --example bench`.
use rpmalloc_rs::{OsBackend, RpMalloc, StdThreadBinding};
use std::alloc::{GlobalAlloc, Layout, System};
use std::time::Instant;

static RP: RpMalloc<OsBackend, StdThreadBinding> =
    RpMalloc::new(OsBackend::new(), StdThreadBinding);

fn run(name: &str, alloc: &'static (dyn GlobalAlloc + Sync), threads: usize) {
    let start = Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || {
                let mut seed = 0x2545F4914F6CDD1Du64 ^ t as u64;
                let mut slots = vec![(std::ptr::null_mut::<u8>(), Layout::new::<u8>()); 4096];
                for _ in 0..4_000_000 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let i = (seed as usize >> 8) % slots.len();
                    let (p, l) = slots[i];
                    if !p.is_null() {
                        unsafe { alloc.dealloc(p, l) };
                    }
                    let size = if seed % 64 == 0 {
                        1 + (seed as usize >> 20) % 65536
                    } else {
                        1 + (seed as usize >> 20) % 512
                    };
                    let layout = Layout::from_size_align(size, 8).unwrap();
                    let p = unsafe { alloc.alloc(layout) };
                    unsafe { *p = 1 };
                    slots[i] = (p, layout);
                }
                for (p, l) in slots {
                    unsafe { alloc.dealloc(p, l) };
                }
            });
        }
    });
    println!(
        "{name:>8} {threads:>2} threads: {:>7.1} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

fn main() {
    for threads in [1, 4, 8] {
        run("system", &System, threads);
        run("rpmalloc", &RP, threads);
    }
}
