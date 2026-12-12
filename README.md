# rpmalloc-rs

A `#![no_std]` Rust port of [rpmalloc](https://github.com/mjansson/rpmalloc) (2.x `develop`), the lock free
thread caching allocator by Mattias Jansson. The OS backends and std thread locals are behind cargo features,
so you can run it on fully custom memory backends.

```rust
use rpmalloc_rs::{OsBackend, RpMalloc, StdThreadBinding};

#[global_allocator]
static GLOBAL: RpMalloc<OsBackend, StdThreadBinding> = RpMalloc::new(OsBackend::new(), StdThreadBinding);
```

## Features

| feature   | default | provides |
|-----------|---------|----------|
| `unix`    | via `os` | `UnixBackend` (`mmap`/`madvise`, uses `libc`) |
| `windows` | via `os` | `WindowsBackend` (`VirtualAlloc`, uses `windows-sys`) |
| `os`      | yes     | both of the above, each compiled only on its own target; `OsBackend` aliases the one that applies |
| `std`     | yes     | `StdThreadBinding` (per-thread heaps in std thread locals, released on thread exit) |

With `default-features = false` the crate depends on nothing but `core`.

## Custom backends

Two traits make the allocator generic:

* **`MemoryBackend`** (the counterpart of `rpmalloc_interface_t`): `page_size`, `map(size, alignment)`,
  `unmap`, plus optional `commit_on_demand`/`commit`/`decommit`/`decommit_zeroes`. `map` is asked for 256MiB
  regions aligned to 256MiB (spans) and for small unaligned regions (heap control blocks), all of which must
  read as zero.
* **`ThreadBinding`**: how a thread finds its heap. Use `StdThreadBinding`, implement it over your own thread
  local storage, or use `NoThreadBinding`, which routes every thread through one heap behind a spin lock (for
  single core / no TLS targets).

```rust
struct MyBackend;
unsafe impl rpmalloc_rs::MemoryBackend for MyBackend {
    fn page_size(&self) -> usize { 4096 }
    unsafe fn map(&self, size: usize, alignment: usize) -> Option<rpmalloc_rs::Mapping> { /* ... */ }
    unsafe fn unmap(&self, ptr: core::ptr::NonNull<u8>, offset: usize, mapped_size: usize) { /* ... */ }
}

#[global_allocator]
static GLOBAL: rpmalloc_rs::RpMalloc<MyBackend, rpmalloc_rs::NoThreadBinding> =
    rpmalloc_rs::RpMalloc::new(MyBackend, rpmalloc_rs::NoThreadBinding);
```

`tests/custom_backend.rs` has a complete one, built on raw `mmap` without the `libc` crate.

## API

`RpMalloc` implements `GlobalAlloc` and has the rpmalloc entry points as methods: `malloc`, `zalloc`, `calloc`,
`aligned_alloc`, `aligned_zalloc`, `realloc`, `aligned_realloc` (with `NO_PRESERVE` / `GROW_OR_FAIL`), `free`,
`usable_size`, `thread_collect`, `is_thread_initialized`. First class heaps (`rpmalloc_heap_*`) come from
`heap_acquire()`, which returns a `FirstClassHeap` with `alloc`, `calloc`, `aligned_*`, `realloc`, `free`,
`free_all` and `owns`; dropping it releases the heap.

## What is ported

The core data structures and algorithms follow `rpmalloc.c`:

* the 109 size classes and their lookup, the four page types (64KiB, 1MiB, 4MiB, 16MiB pages) and huge blocks;
* 256MiB spans with the slot table mapping every 64KiB slot to its page, the packed page metadata and the
  slot "fast free key" that lets a same-thread free skip ownership and state checks;
* per-heap free lists taken whole from a page, page local free lists, the atomic page thread free token
  (offset + count, with the full-page flag) and the per-heap lists for frees into full pages;
* available / full / free page transitions, keeping the last available page of a class;
* aligned allocation (natural alignment or over-allocation with block realignment on free), realloc with
  in-place reuse;
* commit on demand of span metadata and pages (in growing parts), and decommit of free pages beyond a retain
  count;
* heap pools (heaps carved from shared mappings, released heaps reused by new threads) and first class heaps.

## What is simplified or left out

Upstream 2.x has a lot of policy around the core; this port keeps the mechanism and drops or simplifies these:

* **Orphan pages / pending page queue**: a released thread heap keeps its pages until a new thread adopts the
  heap, instead of handing them to global orphan lists after a delay.
* **Thread free chains**: cross-thread frees are pushed one CAS each instead of being batched per thread.
* **Decommit timing**: count thresholds (decommit beyond the retain count once the overflow count is reached)
  instead of time windows and epochs; there is no clock in `core`.
* **Huge blocks**: mapped and unmapped directly; no huge mapping cache, no in-place grow/shrink/remap.
* **Not ported**: idle heap reaping, transparent/huge page support, statistics, `rpmalloc_finalize` /
  `unmap_on_finalize`, `malloc`/`new` overrides.

## Caveats

* Assumes a 64-bit address space: every span reserves 256MiB of address space (only what is used gets
  committed). Backends without virtual memory need a 256MiB-aligned arena per span.
* An `RpMalloc` must not move after its first allocation (heaps point back to it); keep it in a `static`.
* Backends and bindings must not allocate through the allocator they serve.
* `StdThreadBinding` relies on std registering thread local destructors natively (Linux, macOS, Windows, ...).
* The Windows backend type-checks but has not been run here; tests ran on macOS (aarch64), including under
  ThreadSanitizer.

## License

MIT or Unlicense, like rpmalloc (see `LICENSE-UPSTREAM`).
