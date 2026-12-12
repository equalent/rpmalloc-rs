//! The allocator core: spans, pages, blocks and heaps, ported from `rpmalloc.c`.
//!
//! Memory layout (as rpmalloc 2.x):
//!
//! * A **span** is a [`SPAN_SIZE`] (256MiB) region aligned to its size. It holds pages of one page type, or a
//!   single huge block. It starts with a slot table mapping every 64KiB slot to the page holding it, so the page of
//!   any block is found with one load from an address computed from the block address alone. The page structures
//!   are packed after the slot table, and the span header overlays the first, never looked up, slot entries.
//! * A **page** (64KiB, 1MiB, 4MiB or 16MiB) holds blocks of one size class. It has a local free list for frees by
//!   the owning thread, and an atomic thread free list (a packed token of head offset and count) for frees by
//!   other threads.
//! * A **heap** is owned by one thread at a time. It holds a free list per size class taken whole from a page, the
//!   available (non-full) pages per size class, free pages per page type and the partially used span per page
//!   type. Blocks freed by other threads into full pages go to an atomic list in the heap.
//! * Blocks above the largest size class (2MiB) get a span of their own.

use crate::backend::{Mapping, MemoryBackend};
use crate::consts::*;
use crate::sync::{wait_spin, SpinLock};
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::size_of;
use core::ptr::{self, null_mut, NonNull};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// A memory block, linked through its first word while free.
#[repr(C)]
pub(crate) struct Block {
    next: *mut Block,
}

/// The fields of a page the owning heap writes, padded to a cache line so that threads freeing into the page do
/// not take the line from the owner on every free.
#[repr(C, align(64))]
struct PageOwner {
    /// Block used count, including blocks handed to the heap free list
    block_used: u32,
    /// Block initialized count
    block_initialized: u32,
    /// Local free list
    local_free: *mut Block,
    /// Next page in list
    next: *mut Page,
    /// Previous page in list (the head's prev is the tail of the available list)
    prev: *mut Page,
    /// Block count
    block_count: u32,
    /// Bytes of page memory committed from the page start
    commit_size: u32,
    /// Part of heap full pages (not in any list)
    is_full: bool,
    /// Part of heap free page list
    is_free: bool,
    /// Uninitialized blocks are known to be zero
    is_zero: bool,
    /// Memory pages have been decommitted
    is_decommitted: bool,
    /// Header of a huge block span tracked in the huge span list of a first class heap
    is_tracked: bool,
}

/// A page contains blocks of a given size. The page structures are packed in the metadata of the span holding
/// the pages, not stored in the pages, so the blocks start at the page start.
#[repr(C)]
pub(crate) struct Page {
    o: PageOwner,
    /// Multithreaded free list, block offset in the low 32 bits, list count in bits 32..62, full flag in bit 63
    thread_free: AtomicU64,
    /// Start of the page memory, where the first block starts
    block_start: *mut u8,
    /// Owning heap
    heap: *mut Heap,
    /// Block size
    block_size: u32,
    /// Size class of blocks
    size_class: u16,
    /// Page type
    page_type: u16,
    /// Set if the page holds blocks handed out at an offset for alignment; read on the cross-thread free path
    has_aligned_block: AtomicBool,
    /// The span maps reserve-only (pages commit on demand, may be decommitted)
    commit_on_demand: bool,
    /// log2 of the commit granularity
    commit_shift: u8,
}

/// An entry of the span slot table.
#[repr(C, align(16))]
struct Slot {
    /// Page holding the slot
    page: *mut Page,
    /// Fast free key: the owning heap with the low bit set while the page takes the fast free path (not full,
    /// not huge and holding no aligned blocks), zero otherwise
    key: AtomicUsize,
}

const PAGE_KEY_GENERIC: usize = 0;

/// A span contains pages of a given type, or a single huge block.
#[repr(C)]
pub(crate) struct Span {
    /// Slot table entries overlaid by the span header, only set in a huge block span
    slot_head: [Slot; SPAN_HEAD_SLOT_COUNT],
    /// Owning heap
    heap: *mut Heap,
    /// Mapped size and offset, as returned by the backend
    mapped_size: usize,
    offset: usize,
    /// Next span in list
    next: *mut Span,
    /// Number of pages initialized, including the pages holding metadata
    page_initialized: u32,
    /// Number of pages in the span
    page_count: u32,
    /// Number of bytes per page (the backend page size for a huge block span)
    page_size: u32,
    /// Page type
    page_type: u32,
    /// Number of pages requested for a huge block, its usable size
    page_request: u32,
    /// Bytes of metadata committed, for spans committing on demand
    metadata_commit: u32,
    commit_on_demand: bool,
    commit_shift: u8,
}

/// Heap fields other threads write, kept on their own cache line.
#[repr(C, align(128))]
struct HeapRemote {
    /// Blocks freed by other threads into full pages, per page type
    thread_free: [AtomicPtr<Block>; 4],
}

/// Control structure for a heap, either a thread heap or a first class heap.
#[repr(C, align(128))]
pub(crate) struct Heap {
    remote: HeapRemote,
    /// Heap local free list per size class
    local_free: [*mut Block; SIZE_CLASS_COUNT],
    /// Available non-full pages per size class
    page_available: [*mut Page; SIZE_CLASS_COUNT],
    /// Free pages per page type, committed pages first
    page_free: [*mut Page; 4],
    /// Free but still committed page count per page type
    page_free_commit_count: [u32; 4],
    /// Partially initialized span per page type
    span_partial: [*mut Span; 4],
    /// Spans in full use per page type, and tracked huge spans of a first class heap
    span_used: [*mut Span; 5],
    /// Next heap in pool list
    next: *mut Heap,
    /// Owning allocator context (type erased)
    pub(crate) ctx: *const c_void,
    /// Heap ID, non-zero
    id: u32,
    /// First class heap: tracks huge spans so `free_all` can release them
    first_class: bool,
}

const _: () = {
    assert!(size_of::<Page>() <= PAGE_HEADER_SIZE);
    assert!(size_of::<Span>() <= SPAN_HEADER_SIZE);
    assert!(size_of::<Slot>() == SPAN_SLOT_ENTRY_SIZE);
    assert!(size_of::<Heap>() <= 4096);
    assert!(HUGE_HEADER_SIZE <= SPAN_HEAD_SLOT_COUNT << SPAN_SLOT_SHIFT);
};

// ---------------------------------------------------------------------------------------------------------------
// Address helpers
// ---------------------------------------------------------------------------------------------------------------

#[inline(always)]
fn page_key(heap: *mut Heap) -> usize {
    heap as usize | 1
}

#[inline(always)]
fn block_get_slot(block: *const u8) -> *mut Slot {
    let table = (block as usize & SPAN_MASK) as *mut Slot;
    table.wrapping_add((block as usize >> SPAN_SLOT_SHIFT) & (SPAN_SLOT_COUNT - 1))
}

#[inline(always)]
unsafe fn block_get_page(block: *const u8) -> *mut Page {
    (*block_get_slot(block)).page
}

#[inline(always)]
fn block_get_span(block: *const u8) -> *mut Span {
    (block as usize & SPAN_MASK) as *mut Span
}

#[inline(always)]
fn page_get_span(page: *mut Page) -> *mut Span {
    (page as usize & SPAN_MASK) as *mut Span
}

#[inline(always)]
unsafe fn span_get_page(span: *mut Span, page_index: u32) -> *mut Page {
    (span as *mut u8).add(SPAN_PAGE_ARRAY_OFFSET + page_index as usize * PAGE_HEADER_SIZE)
        as *mut Page
}

#[inline(always)]
unsafe fn span_first_page(span: *mut Span) -> u32 {
    if (*span).page_type == PAGE_SMALL {
        SPAN_SMALL_FIRST_PAGE
    } else {
        SPAN_FIRST_PAGE
    }
}

#[inline(always)]
unsafe fn span_get_huge_page(span: *mut Span) -> *mut Page {
    (span as *mut u8).add(SPAN_HEADER_SIZE) as *mut Page
}

/// Map the slots a huge block can start in to the huge block page, which takes the generic free path.
unsafe fn span_set_huge_slots(span: *mut Span) {
    let page = span_get_huge_page(span);
    for slot in (*span).slot_head.iter_mut() {
        slot.page = page;
        slot.key.store(PAGE_KEY_GENERIC, Ordering::Relaxed);
    }
}

/// Set the fast free key in the slot table entries of every slot of the page.
#[inline]
unsafe fn page_set_key(page: *mut Page, key: usize) {
    let slot = block_get_slot((*page).block_start);
    if (*page).page_type as u32 == PAGE_SMALL {
        (*slot).key.store(key, Ordering::Relaxed);
        return;
    }
    let slot_count = 1usize << (2 + 2 * (*page).page_type as usize);
    for islot in 0..slot_count {
        (*slot.add(islot)).key.store(key, Ordering::Relaxed);
    }
}

#[inline]
unsafe fn page_get_size(page: *mut Page) -> usize {
    let page_type = (*page).page_type as u32;
    if page_type == PAGE_HUGE {
        (*page_get_span(page)).page_size as usize
    } else {
        page_type_size(page_type)
    }
}

#[inline(always)]
unsafe fn page_block_offset(page: *mut Page, block: *const u8) -> u32 {
    (block as usize - (*page).block_start as usize) as u32
}

#[inline]
unsafe fn page_block_realign(page: *mut Page, block: *mut u8) -> *mut u8 {
    let offset = page_block_offset(page, block);
    block.sub((offset % (*page).block_size) as usize)
}

/// Set in the thread free token of a full page, whose list is empty.
const THREAD_FREE_FULL: u64 = 1 << 63;
/// Mask of the list count in the thread free token.
const THREAD_FREE_COUNT_MASK: u64 = 0x3FFF_FFFF;

#[inline(always)]
unsafe fn thread_free_decode(page: *mut Page, token: u64) -> (u32, *mut Block) {
    let count = ((token >> 32) & THREAD_FREE_COUNT_MASK) as u32;
    let block = if count != 0 {
        (*page).block_start.add((token & 0xFFFF_FFFF) as usize) as *mut Block
    } else {
        null_mut()
    };
    (count, block)
}

#[inline(always)]
fn thread_free_encode(block_offset: u32, count: u32) -> u64 {
    ((count as u64) << 32) | block_offset as u64
}

// ---------------------------------------------------------------------------------------------------------------
// Allocator context
// ---------------------------------------------------------------------------------------------------------------

/// Global state of one allocator instance (the globals of `rpmalloc.c`).
pub(crate) struct Context<B> {
    pub(crate) backend: B,
    /// Lock for the heap pools
    heap_lock: SpinLock,
    /// Released heaps available for reuse by threads (may hold pages)
    heap_queue: UnsafeCell<*mut Heap>,
    /// Pristine, never used heaps
    heap_pristine: UnsafeCell<*mut Heap>,
    heap_id: AtomicU32,
    /// Backend page size, zero until initialized
    page_size: AtomicUsize,
    /// Heap shared by threads without a heap of their own, behind `shared_lock`
    pub(crate) shared_lock: SpinLock,
    pub(crate) shared_heap: AtomicPtr<Heap>,
}

unsafe impl<B: Sync> Sync for Context<B> {}
unsafe impl<B: Send> Send for Context<B> {}

impl<B> Context<B> {
    pub(crate) const fn new(backend: B) -> Self {
        Self {
            backend,
            heap_lock: SpinLock::new(),
            heap_queue: UnsafeCell::new(null_mut()),
            heap_pristine: UnsafeCell::new(null_mut()),
            heap_id: AtomicU32::new(1),
            page_size: AtomicUsize::new(0),
            shared_lock: SpinLock::new(),
            shared_heap: AtomicPtr::new(null_mut()),
        }
    }
}

/// Release the heap of an exiting thread back to the pool of the context it belongs to.
pub(crate) unsafe fn release_thread_heap<B: MemoryBackend>(heap: *mut c_void) {
    let heap = heap as *mut Heap;
    let ctx = &*((*heap).ctx as *const Context<B>);
    ctx.heap_release(heap);
}

impl<B: MemoryBackend> Context<B> {
    #[inline]
    pub(crate) fn page_size(&self) -> usize {
        let size = self.page_size.load(Ordering::Relaxed);
        if size != 0 {
            return size;
        }
        let size = self.backend.page_size();
        assert!(
            size.is_power_of_two() && size <= SMALL_PAGE_SIZE,
            "invalid backend page size"
        );
        self.page_size.store(size, Ordering::Relaxed);
        size
    }

    #[inline]
    fn page_aligned(&self, size: usize) -> usize {
        let mask = self.page_size() - 1;
        (size + mask) & !mask
    }

    #[inline]
    unsafe fn commit(&self, ptr: *mut u8, size: usize) -> bool {
        self.backend.commit(NonNull::new_unchecked(ptr), size)
    }

    #[inline]
    unsafe fn unmap_span(&self, span: *mut Span) {
        self.backend.unmap(
            NonNull::new_unchecked(span as *mut u8),
            (*span).offset,
            (*span).mapped_size,
        );
    }

    // -----------------------------------------------------------------------------------------------------------
    // Page commit
    // -----------------------------------------------------------------------------------------------------------

    /// Commit the memory of a page committing on demand up to at least `end` bytes from the page start, in whole
    /// parts and at least doubling the committed memory.
    #[cold]
    unsafe fn page_commit_extend(&self, page: *mut Page, end: usize) -> bool {
        let page_size = page_get_size(page);
        let mut part = page_size >> PAGE_COMMIT_PART_SHIFT;
        part = part
            .max(SMALL_PAGE_SIZE)
            .max(1 << (*page).commit_shift)
            .min(page_size);
        let commit_size = (*page).o.commit_size as usize;
        let commit_end = ((end + (part - 1)) & !(part - 1))
            .max(commit_size << 1)
            .min(page_size);
        if !self.commit(
            (*page).block_start.add(commit_size),
            commit_end - commit_size,
        ) {
            return false;
        }
        (*page).o.commit_size = commit_end as u32;
        true
    }

    unsafe fn page_decommit_memory(&self, page: *mut Page) {
        if (*page).o.is_decommitted || !(*page).commit_on_demand {
            return;
        }
        let page_size = page_get_size(page);
        if page_size < (1usize << (*page).commit_shift) {
            return;
        }
        let commit_size = (*page).o.commit_size as usize;
        if commit_size != 0
            && !self
                .backend
                .decommit(NonNull::new_unchecked((*page).block_start), commit_size)
        {
            return;
        }
        (*page).o.commit_size = 0;
        (*page).o.is_decommitted = true;
    }

    // -----------------------------------------------------------------------------------------------------------
    // Page lists
    // -----------------------------------------------------------------------------------------------------------

    /// Unlink a page that is not the head from the available list. The head prev pointer is the tail.
    #[inline]
    unsafe fn page_available_unlink(heap: *mut Heap, page: *mut Page) {
        (*(*page).o.prev).o.next = (*page).o.next;
        if !(*page).o.next.is_null() {
            (*(*page).o.next).o.prev = (*page).o.prev;
        } else {
            (*(*heap).page_available[(*page).size_class as usize])
                .o
                .prev = (*page).o.prev;
        }
    }

    /// Put a page without used blocks, unlinked from the available list, in the free pages of the heap.
    #[inline]
    unsafe fn heap_page_free(&self, heap: *mut Heap, page: *mut Page) {
        let page_type = (*page).page_type as usize;
        (*page).o.is_free = true;
        (*page).o.is_zero = false;
        (*page).o.next = (*heap).page_free[page_type];
        (*heap).page_free[page_type] = page;
        (*heap).page_free_commit_count[page_type] += 1;
        if (*heap).page_free_commit_count[page_type] > PAGE_FREE_OVERFLOW[page_type] {
            self.heap_page_free_decommit(heap, page_type, PAGE_FREE_RETAIN[page_type]);
        }
    }

    /// Decommit the free committed pages of a page type beyond the retain count. The committed pages are a prefix
    /// of the free list, so the walk stops at the first decommitted page.
    #[cold]
    unsafe fn heap_page_free_decommit(&self, heap: *mut Heap, page_type: usize, mut retain: u32) {
        let mut page = (*heap).page_free[page_type];
        while !page.is_null() && retain != 0 {
            page = (*page).o.next;
            retain -= 1;
        }
        while !page.is_null() && !(*page).o.is_decommitted {
            self.page_decommit_memory(page);
            if !(*page).o.is_decommitted {
                break;
            }
            (*heap).page_free_commit_count[page_type] -= 1;
            page = (*page).o.next;
        }
    }

    unsafe fn page_available_to_free(&self, page: *mut Page) {
        debug_assert!(!(*page).o.is_full && !(*page).o.is_decommitted);
        let heap = (*page).heap;
        let class = (*page).size_class as usize;
        if (*heap).page_available[class] == page {
            // Keep the last available page of a size class in place, retiring it would make an alternating
            // allocate/free pattern reinitialize the page on every pair
            if (*page).o.next.is_null() {
                return;
            }
            (*heap).page_available[class] = (*page).o.next;
            (*(*page).o.next).o.prev = (*page).o.prev;
        } else {
            Self::page_available_unlink(heap, page);
        }
        self.heap_page_free(heap, page);
    }

    unsafe fn page_full_to_available(page: *mut Page) {
        debug_assert!((*page).o.is_full && !(*page).o.is_decommitted);
        let heap = (*page).heap;
        let class = (*page).size_class as usize;
        let head = (*heap).page_available[class];
        (*page).o.next = head;
        (*page).o.prev = if head.is_null() { page } else { (*head).o.prev };
        if !head.is_null() {
            (*head).o.prev = page;
        }
        (*heap).page_available[class] = page;
        (*page).o.is_full = false;
        if !(*page).has_aligned_block.load(Ordering::Relaxed) {
            page_set_key(page, page_key(heap));
        }
        // Other threads do not modify the token of a page flagged full
        (*page).thread_free.store(0, Ordering::Release);
    }

    unsafe fn page_available_to_full(page: *mut Page) {
        let heap = (*page).heap;
        let class = (*page).size_class as usize;
        if (*heap).page_available[class] == page {
            (*heap).page_available[class] = (*page).o.next;
            if !(*page).o.next.is_null() {
                (*(*page).o.next).o.prev = (*page).o.prev;
            }
        } else {
            Self::page_available_unlink(heap, page);
        }
        (*page).o.is_full = true;
        (*page).o.is_zero = false;
        page_set_key(page, PAGE_KEY_GENERIC);
    }

    // -----------------------------------------------------------------------------------------------------------
    // Freeing blocks
    // -----------------------------------------------------------------------------------------------------------

    #[inline]
    unsafe fn page_put_local_free_block(&self, page: *mut Page, block: *mut Block) {
        (*block).next = (*page).o.local_free;
        (*page).o.local_free = block;
        (*page).o.block_used -= 1;
        if (*page).o.is_full {
            Self::page_full_to_available(page);
        }
        if (*page).o.block_used == 0 {
            self.page_available_to_free(page);
        }
    }

    /// Put a run of `count` blocks of the page freed by other threads, linked from `first` to `last`, in the page
    /// free list at once.
    unsafe fn page_put_thread_free_run(
        &self,
        page: *mut Page,
        first: *mut Block,
        last: *mut Block,
        count: u32,
    ) {
        (*last).next = (*page).o.local_free;
        (*page).o.local_free = first;
        debug_assert!(
            count <= (*page).o.block_used,
            "page block use counter out of sync"
        );
        (*page).o.block_used -= count;
        if (*page).o.is_full {
            Self::page_full_to_available(page);
        }
        if (*page).o.block_used == 0 {
            self.page_available_to_free(page);
        }
    }

    /// Adopt the thread free list of the page as its local free list, if the local list is empty.
    #[cold]
    unsafe fn page_adopt_thread_free_block_list(page: *mut Page) {
        if !(*page).o.local_free.is_null() {
            return;
        }
        let token = (*page).thread_free.swap(0, Ordering::Acquire);
        debug_assert!(token & THREAD_FREE_FULL == 0);
        let (count, head) = thread_free_decode(page, token);
        if count != 0 {
            debug_assert!(
                count <= (*page).o.block_used,
                "page thread free list count internal failure"
            );
            (*page).o.local_free = head;
            (*page).o.block_used -= count;
        }
    }

    /// Push a block freed into a full page to the heap level thread free list of the owning heap.
    #[cold]
    unsafe fn heap_put_thread_free_block(page: *mut Page, block: *mut Block) {
        let heap = (*page).heap;
        let list = &(*heap).remote.thread_free[(*page).page_type as usize];
        let mut head = list.load(Ordering::Relaxed);
        let mut spin = 0;
        loop {
            (*block).next = head;
            match list.compare_exchange_weak(head, block, Ordering::Release, Ordering::Relaxed) {
                Ok(_) => return,
                Err(current) => head = current,
            }
            wait_spin(&mut spin);
        }
    }

    /// Push a block to the thread free list of a page owned by another heap. The owner flags a full page in the
    /// token, blocks freed into it go to the heap level list instead.
    unsafe fn page_put_thread_free_block(page: *mut Page, block: *mut Block) {
        let mut prev = (*page).thread_free.load(Ordering::Relaxed);
        let block_offset = page_block_offset(page, block as *const u8);
        debug_assert!(
            block_offset % (*page).block_size == 0,
            "block pointer is not aligned to start of block"
        );
        let mut spin = 0;
        loop {
            if prev & THREAD_FREE_FULL != 0 {
                Self::heap_put_thread_free_block(page, block);
                return;
            }
            let (count, head) = thread_free_decode(page, prev);
            (*block).next = head;
            let token = thread_free_encode(block_offset, count + 1);
            match (*page).thread_free.compare_exchange_weak(
                prev,
                token,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(current) => prev = current,
            }
            wait_spin(&mut spin);
        }
    }

    #[cold]
    unsafe fn span_deallocate_huge(&self, span: *mut Span) {
        if (*span_get_huge_page(span)).o.is_tracked {
            Self::span_huge_untrack(span);
        }
        self.unmap_span(span);
    }

    /// Generic free path: huge blocks, aligned blocks, full pages and frees from other threads.
    #[cold]
    unsafe fn span_deallocate_block(&self, page: *mut Page, block: *mut u8, owned_heap: *mut Heap) {
        if (*page).page_type as u32 == PAGE_HUGE {
            self.span_deallocate_huge(page_get_span(page));
            return;
        }
        let block = if (*page).has_aligned_block.load(Ordering::Relaxed) {
            page_block_realign(page, block)
        } else {
            block
        };
        if (*page).heap == owned_heap {
            self.page_put_local_free_block(page, block as *mut Block);
        } else {
            Self::page_put_thread_free_block(page, block as *mut Block);
        }
    }

    /// Free a block, with `owned_heap` the heap of the calling thread (or null).
    #[inline]
    pub(crate) unsafe fn free(&self, block: *mut u8, owned_heap: *mut Heap) {
        let slot = block_get_slot(block);
        let page = (*slot).page;
        let key = (*slot).key.load(Ordering::Relaxed);
        if key == page_key(owned_heap) && !owned_heap.is_null() {
            let block = block as *mut Block;
            (*block).next = (*page).o.local_free;
            (*page).o.local_free = block;
            (*page).o.block_used -= 1;
            if (*page).o.block_used == 0 {
                self.page_available_to_free(page);
            }
        } else {
            self.span_deallocate_block(page, block, owned_heap);
        }
    }

    /// Usable size of a block, from the given pointer to the end of the block.
    #[inline]
    pub(crate) unsafe fn usable_size(block: *mut u8) -> usize {
        let page = block_get_page(block);
        if ((*page).page_type as u32) < PAGE_HUGE {
            let block_size = (*page).block_size;
            (block_size - page_block_offset(page, block) % block_size) as usize
        } else {
            let span = block_get_span(block);
            (*span).page_size as usize * (*span).page_request as usize
                - (block as usize - span as usize)
        }
    }

    /// Owning heap of a block.
    #[inline]
    pub(crate) unsafe fn block_heap(block: *mut u8) -> *mut Heap {
        (*block_get_page(block)).heap
    }

    // -----------------------------------------------------------------------------------------------------------
    // Allocating blocks from pages
    // -----------------------------------------------------------------------------------------------------------

    #[inline]
    unsafe fn page_get_local_free_block(page: *mut Page) -> *mut Block {
        let block = (*page).o.local_free;
        (*page).o.local_free = (*block).next;
        (*page).o.block_used += 1;
        block
    }

    /// Hand the page free list to the heap as the fast list of free blocks of the size class. Every initialized
    /// block not counted as used is in the local free list, so after this all initialized blocks are in use.
    #[inline]
    unsafe fn page_push_local_free_to_heap(page: *mut Page) {
        (*(*page).heap).local_free[(*page).size_class as usize] = (*page).o.local_free;
        (*page).o.block_used = (*page).o.block_initialized;
        (*page).o.local_free = null_mut();
    }

    /// Initialize the next block of the page; for small blocks also link up the rest of the OS page into the
    /// local free list. Returns null if the memory could not be committed.
    #[cold]
    unsafe fn page_initialize_blocks(&self, page: *mut Page) -> *mut Block {
        debug_assert!((*page).o.block_initialized < (*page).o.block_count);
        let block_size = (*page).block_size as usize;
        let block_end = ((*page).o.block_initialized as usize + 1) * block_size;
        if block_end > (*page).o.commit_size as usize && !self.page_commit_extend(page, block_end) {
            return null_mut();
        }
        let block = (*page)
            .block_start
            .add((*page).o.block_initialized as usize * block_size)
            as *mut Block;
        (*page).o.block_initialized += 1;
        (*page).o.block_used += 1;
        let os_page_size = self.page_size();
        if (*page).page_type as u32 == PAGE_SMALL && block_size < (os_page_size >> 1) {
            // Link up until next memory page in free list
            let memory_page_next = ((block as usize) & !(os_page_size - 1)) + os_page_size;
            let first_block = (block as *mut u8).add(block_size) as *mut Block;
            let mut free_block = first_block;
            let mut last_block = first_block;
            let mut list_count = 0u32;
            let max_list_count = (*page).o.block_count - (*page).o.block_initialized;
            while (free_block as usize) < memory_page_next && list_count < max_list_count {
                last_block = free_block;
                let next = (free_block as *mut u8).add(block_size) as *mut Block;
                (*free_block).next = next;
                free_block = next;
                list_count += 1;
            }
            if list_count != 0 {
                (*last_block).next = null_mut();
                (*page).o.local_free = first_block;
                (*page).o.block_initialized += list_count;
            }
        }
        block
    }

    /// Allocate a block from the page, null if the page has no free block left (or committing failed). The
    /// first `zero_size` bytes of the block are zeroed.
    #[inline]
    unsafe fn page_allocate_block(&self, page: *mut Page, zero_size: usize) -> *mut u8 {
        let mut is_zero = false;
        let mut block = null_mut();
        if !(*page).o.local_free.is_null() {
            block = Self::page_get_local_free_block(page);
        }
        if block.is_null() {
            if (*page).thread_free.load(Ordering::Acquire) != 0 {
                Self::page_adopt_thread_free_block_list(page);
                if !(*page).o.local_free.is_null() {
                    block = Self::page_get_local_free_block(page);
                }
            }
            if block.is_null() {
                if (*page).o.block_initialized == (*page).o.block_count {
                    debug_assert!(
                        (*page).o.block_used == (*page).o.block_count,
                        "page block use counter out of sync"
                    );
                    return null_mut();
                }
                block = self.page_initialize_blocks(page);
                if block.is_null() {
                    return null_mut();
                }
                is_zero = (*page).o.is_zero;
            }
        }
        let heap = (*page).heap;
        if !(*page).o.local_free.is_null()
            && (*heap).local_free[(*page).size_class as usize].is_null()
        {
            Self::page_push_local_free_to_heap(page);
        }
        if zero_size != 0 {
            if !is_zero {
                ptr::write_bytes(block as *mut u8, 0, zero_size);
            } else {
                (*block).next = null_mut();
            }
        }
        block as *mut u8
    }

    // -----------------------------------------------------------------------------------------------------------
    // Spans
    // -----------------------------------------------------------------------------------------------------------

    unsafe fn span_commit_metadata(&self, span: *mut Span, metadata_end: usize) -> bool {
        let committed = (*span).metadata_commit as usize;
        if metadata_end <= committed {
            return true;
        }
        let commit_end =
            (metadata_end + (SPAN_METADATA_COMMIT_CHUNK - 1)) & !(SPAN_METADATA_COMMIT_CHUNK - 1);
        if !self.commit((span as *mut u8).add(committed), commit_end - committed) {
            return false;
        }
        (*span).metadata_commit = commit_end as u32;
        true
    }

    /// Initialize the next page of the span.
    unsafe fn span_allocate_page(&self, span: *mut Span) -> *mut Page {
        debug_assert!((*span).page_initialized < (*span).page_count);
        let heap = (*span).heap;
        let page_index = (*span).page_initialized;
        let page = span_get_page(span, page_index);
        let page_memory = (span as *mut u8).add((*span).page_size as usize * page_index as usize);
        if (*span).commit_on_demand
            && !self.span_commit_metadata(span, (page as usize - span as usize) + PAGE_HEADER_SIZE)
        {
            return null_mut();
        }
        (*page).o.commit_size = if (*span).commit_on_demand {
            0
        } else {
            (*span).page_size
        };
        (*span).page_initialized += 1;
        (*page).page_type = (*span).page_type as u16;
        (*page).commit_on_demand = (*span).commit_on_demand;
        (*page).commit_shift = (*span).commit_shift;
        (*page).o.is_zero = true;
        (*page).o.is_decommitted = false;
        (*page).heap = heap;
        (*page).block_start = page_memory;
        // Map the slots of the page to the page structure
        let slot_count = (*span).page_size as usize >> SPAN_SLOT_SHIFT;
        let slot = block_get_slot(page_memory);
        for islot in 0..slot_count {
            (*slot.add(islot)).page = page;
        }
        if (*span).page_initialized == (*span).page_count {
            // Span fully utilized
            let page_type = (*span).page_type as usize;
            debug_assert!((*heap).span_partial[page_type] == span);
            (*heap).span_partial[page_type] = null_mut();
            (*span).next = (*heap).span_used[page_type];
            (*heap).span_used[page_type] = span;
        }
        page
    }

    #[inline]
    unsafe fn map(&self, size: usize, alignment: usize) -> Option<Mapping> {
        let mapping = self.backend.map(size, alignment)?;
        debug_assert!(
            mapping.mapped_size >= mapping.offset + size,
            "memory map did not report the mapped size"
        );
        debug_assert!(
            alignment == 0 || mapping.ptr.as_ptr() as usize & (alignment - 1) == 0,
            "misaligned map"
        );
        Some(mapping)
    }

    /// Get the partial span of the page type, mapping a new one if needed.
    unsafe fn heap_get_span(&self, heap: *mut Heap, page_type: u32) -> *mut Span {
        let partial = (*heap).span_partial[page_type as usize];
        if !partial.is_null() {
            return partial;
        }
        let Some(mapping) = self.map(SPAN_SIZE, SPAN_SIZE) else {
            return null_mut();
        };
        let span = mapping.ptr.as_ptr() as *mut Span;
        let commit_on_demand = self.backend.commit_on_demand();
        if commit_on_demand && !self.commit(span as *mut u8, SPAN_METADATA_COMMIT_INITIAL) {
            self.backend
                .unmap(mapping.ptr, mapping.offset, mapping.mapped_size);
            return null_mut();
        }
        let page_size = page_type_size(page_type);
        (*span).commit_on_demand = commit_on_demand;
        (*span).commit_shift = self.page_size().trailing_zeros() as u8;
        (*span).metadata_commit = SPAN_METADATA_COMMIT_INITIAL as u32;
        (*span).heap = heap;
        (*span).page_type = page_type;
        (*span).page_count = (SPAN_SIZE / page_size) as u32;
        (*span).page_size = page_size as u32;
        (*span).offset = mapping.offset;
        (*span).mapped_size = mapping.mapped_size;
        (*span).page_initialized = span_first_page(span);
        (*heap).span_partial[page_type as usize] = span;
        span
    }

    unsafe fn span_huge_track(span: *mut Span) {
        let heap = (*span).heap;
        let page = span_get_huge_page(span);
        let head = (*heap).span_used[PAGE_HUGE as usize];
        (*span).next = head;
        (*page).o.prev = null_mut();
        if !head.is_null() {
            (*span_get_huge_page(head)).o.prev = page;
        }
        (*heap).span_used[PAGE_HUGE as usize] = span;
        (*page).o.is_tracked = true;
    }

    unsafe fn span_huge_untrack(span: *mut Span) {
        let heap = (*span).heap;
        let page = span_get_huge_page(span);
        let prev = (*page).o.prev;
        let next = (*span).next;
        if !prev.is_null() {
            (*page_get_span(prev)).next = next;
        } else {
            (*heap).span_used[PAGE_HUGE as usize] = next;
        }
        if !next.is_null() {
            (*span_get_huge_page(next)).o.prev = prev;
        }
        (*page).o.is_tracked = false;
    }

    // -----------------------------------------------------------------------------------------------------------
    // Heap allocation paths
    // -----------------------------------------------------------------------------------------------------------

    /// Move the blocks other threads freed into full pages from the heap level lists to their pages.
    #[cold]
    unsafe fn heap_collect_thread_free(&self, heap: *mut Heap) {
        for list in (*heap).remote.thread_free.iter() {
            if list.load(Ordering::Relaxed).is_null() {
                continue;
            }
            let mut block = list.swap(null_mut(), Ordering::Acquire);
            let mut block_page = if block.is_null() {
                null_mut()
            } else {
                block_get_page(block as *const u8)
            };
            while !block.is_null() {
                let mut last = block;
                let mut next_block = (*block).next;
                let mut next_page = null_mut();
                let mut count = 1;
                while !next_block.is_null() {
                    next_page = block_get_page(next_block as *const u8);
                    if next_page != block_page {
                        break;
                    }
                    last = next_block;
                    next_block = (*next_block).next;
                    count += 1;
                }
                debug_assert!(
                    (*block_page).heap == heap,
                    "heap thread free list holds a foreign block"
                );
                self.page_put_thread_free_run(block_page, block, last, count);
                block = next_block;
                block_page = next_page;
            }
        }
    }

    #[inline]
    unsafe fn heap_has_thread_free(heap: *mut Heap) -> bool {
        (*heap)
            .remote
            .thread_free
            .iter()
            .any(|list| !list.load(Ordering::Relaxed).is_null())
    }

    /// Set up a free or fresh page for a size class and put it first in the available list. Returns false if
    /// the page could not be made usable.
    unsafe fn heap_make_free_page_available(heap: *mut Heap, size_class: u32, page: *mut Page) {
        let class = &SIZE_CLASSES[size_class as usize];
        (*page).size_class = size_class as u16;
        (*page).block_size = class.block_size;
        (*page).o.block_count = class.block_count;
        (*page).o.block_used = 0;
        (*page).o.block_initialized = 0;
        (*page).o.local_free = null_mut();
        (*page).o.is_full = false;
        (*page).o.is_free = false;
        (*page).has_aligned_block.store(false, Ordering::Relaxed);
        (*page).heap = heap;
        page_set_key(page, page_key(heap));
        let head = (*heap).page_available[size_class as usize];
        (*page).o.next = head;
        (*page).o.prev = if head.is_null() { page } else { (*head).o.prev };
        (*page).thread_free.store(0, Ordering::Release);
        if !head.is_null() {
            (*head).o.prev = page;
        }
        (*heap).page_available[size_class as usize] = page;
    }

    #[cold]
    unsafe fn heap_get_page_generic(&self, heap: *mut Heap, size_class: u32) -> *mut Page {
        let page_type = get_page_type(size_class);
        while Self::heap_has_thread_free(heap) {
            self.heap_collect_thread_free(heap);
            let page = (*heap).page_available[size_class as usize];
            if !page.is_null() {
                return page;
            }
        }
        let page = (*heap).page_free[page_type as usize];
        if !page.is_null() {
            (*heap).page_free[page_type as usize] = (*page).o.next;
            let recommit = (*page).o.is_decommitted;
            if !recommit {
                (*heap).page_free_commit_count[page_type as usize] -= 1;
            }
            Self::heap_make_free_page_available(heap, size_class, page);
            if recommit {
                // All of the page memory was decommitted, its memory is committed again in parts as blocks are
                // initialized
                (*page).o.is_decommitted = false;
                (*page).o.is_zero = self.backend.decommit_zeroes();
            }
            return page;
        }
        let span = self.heap_get_span(heap, page_type);
        if span.is_null() {
            return null_mut();
        }
        let page = self.span_allocate_page(span);
        if !page.is_null() {
            Self::heap_make_free_page_available(heap, size_class, page);
        }
        page
    }

    #[inline]
    unsafe fn heap_get_page(&self, heap: *mut Heap, size_class: u32) -> *mut Page {
        let page = (*heap).page_available[size_class as usize];
        if !page.is_null() {
            return page;
        }
        self.heap_get_page_generic(heap, size_class)
    }

    #[cold]
    unsafe fn heap_allocate_block_small_to_large(
        &self,
        heap: *mut Heap,
        size_class: u32,
        zero_size: usize,
    ) -> *mut u8 {
        loop {
            let page = self.heap_get_page(heap, size_class);
            if page.is_null() {
                return null_mut();
            }
            let block = self.page_allocate_block(page, zero_size);
            if !block.is_null() {
                return block;
            }
            if (*page).o.block_initialized != (*page).o.block_count {
                // Committing the memory of the block failed
                return null_mut();
            }
            // The page has no free block left. Flag it full unless another thread freed into it meanwhile, in
            // which case the next round adopts the thread free list
            if (*page)
                .thread_free
                .compare_exchange(0, THREAD_FREE_FULL, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                Self::page_available_to_full(page);
            }
        }
    }

    #[cold]
    unsafe fn heap_allocate_block_huge(
        &self,
        heap: *mut Heap,
        size: usize,
        zero_size: usize,
    ) -> *mut u8 {
        let Some(total) = size.checked_add(HUGE_HEADER_SIZE + self.page_size()) else {
            return null_mut();
        };
        let alloc_size = self.page_aligned(total - self.page_size());
        let Some(mapping) = self.map(alloc_size, SPAN_SIZE) else {
            return null_mut();
        };
        let span = mapping.ptr.as_ptr() as *mut Span;
        let commit_on_demand = self.backend.commit_on_demand();
        if commit_on_demand && !self.commit(span as *mut u8, alloc_size) {
            self.backend
                .unmap(mapping.ptr, mapping.offset, mapping.mapped_size);
            return null_mut();
        }
        let page_size = self.page_size();
        (*span).commit_on_demand = commit_on_demand;
        (*span).page_size = page_size as u32;
        (*span).offset = mapping.offset;
        (*span).mapped_size = mapping.mapped_size;
        (*span).heap = heap;
        (*span).page_type = PAGE_HUGE;
        (*span).page_count = (alloc_size / page_size) as u32;
        (*span).page_request = (alloc_size / page_size) as u32;
        let page = span_get_huge_page(span);
        ptr::write_bytes(page as *mut u8, 0, size_of::<Page>());
        (*page).heap = heap;
        (*page).o.is_full = true;
        (*page).page_type = PAGE_HUGE as u16;
        (*page).block_start = (span as *mut u8).add(HUGE_HEADER_SIZE);
        span_set_huge_slots(span);
        if (*heap).first_class {
            Self::span_huge_track(span);
        }
        // Freshly mapped memory reads as zero
        let _ = zero_size;
        (span as *mut u8).add(HUGE_HEADER_SIZE)
    }

    /// Allocate a block of at least `size` bytes with the first `zero_size` bytes zeroed.
    #[inline]
    pub(crate) unsafe fn heap_allocate(
        &self,
        heap: *mut Heap,
        size: usize,
        zero_size: usize,
    ) -> *mut u8 {
        let size_class = if size <= SMALL_GRANULARITY * 64 {
            get_size_class_tiny(size)
        } else {
            let class = get_size_class(size);
            if class as usize >= SIZE_CLASS_COUNT {
                return self.heap_allocate_block_huge(heap, size, zero_size);
            }
            class
        };
        let free_list = &mut (*heap).local_free[size_class as usize];
        let block = *free_list;
        if !block.is_null() {
            *free_list = (*block).next;
            if zero_size != 0 {
                ptr::write_bytes(block as *mut u8, 0, zero_size);
            }
            return block as *mut u8;
        }
        self.heap_allocate_block_small_to_large(heap, size_class, zero_size)
    }

    /// Allocate a block of at least `size` bytes aligned to `alignment`, zeroing `size` bytes if `zero`.
    pub(crate) unsafe fn heap_allocate_aligned(
        &self,
        heap: *mut Heap,
        alignment: usize,
        size: usize,
        zero: bool,
    ) -> *mut u8 {
        if alignment <= SMALL_GRANULARITY {
            return self.heap_allocate(heap, size, if zero { size } else { 0 });
        }
        if alignment >= MAX_ALIGNMENT
            || !alignment.is_power_of_two()
            || size.checked_add(alignment).is_none()
        {
            return null_mut();
        }
        let align_mask = alignment - 1;
        let aligned_size = ((size + align_mask) & !align_mask).max(alignment);
        // Blocks of power of two multiples of the alignment are naturally aligned (pages and blocks start at
        // multiples of their sizes), as are huge blocks for alignments up to the huge header size
        if aligned_size <= LARGE_BLOCK_SIZE_LIMIT || alignment <= HUGE_HEADER_SIZE {
            if aligned_size <= LARGE_BLOCK_SIZE_LIMIT {
                let class = if aligned_size <= 1024 {
                    get_size_class_tiny(aligned_size)
                } else {
                    get_size_class(aligned_size)
                };
                let block_size = SIZE_CLASSES[class as usize].block_size as usize;
                if block_size & align_mask == 0 {
                    return self.heap_allocate(heap, aligned_size, if zero { size } else { 0 });
                }
            } else {
                return self.heap_allocate(heap, aligned_size, if zero { size } else { 0 });
            }
        }
        let block = self.heap_allocate(
            heap,
            size + alignment,
            if zero { size + alignment } else { 0 },
        );
        if block.is_null() || block as usize & align_mask == 0 {
            return block;
        }
        let aligned = ((block as usize & !align_mask) + alignment) as *mut u8;
        let page = block_get_page(aligned);
        if (*page).page_type as u32 != PAGE_HUGE {
            (*page).has_aligned_block.store(true, Ordering::Relaxed);
            page_set_key(page, PAGE_KEY_GENERIC);
        }
        aligned
    }

    /// Release all memory of a heap. Every block allocated from the heap becomes invalid.
    pub(crate) unsafe fn heap_free_all(&self, heap: *mut Heap) {
        for itype in 0..4 {
            let mut span = (*heap).span_partial[itype];
            while !span.is_null() {
                let next = (*span).next;
                self.unmap_span(span);
                span = next;
            }
            (*heap).span_partial[itype] = null_mut();
            (*heap).page_free[itype] = null_mut();
            (*heap).page_free_commit_count[itype] = 0;
            (*heap).remote.thread_free[itype].store(null_mut(), Ordering::Release);
        }
        for itype in 0..5 {
            let mut span = (*heap).span_used[itype];
            while !span.is_null() {
                let next = (*span).next;
                self.unmap_span(span);
                span = next;
            }
            (*heap).span_used[itype] = null_mut();
        }
        (*heap).local_free = [null_mut(); SIZE_CLASS_COUNT];
        (*heap).page_available = [null_mut(); SIZE_CLASS_COUNT];
    }

    /// Collect blocks freed by other threads, and decommit free pages beyond the retain count.
    pub(crate) unsafe fn heap_collect(&self, heap: *mut Heap) {
        self.heap_collect_thread_free(heap);
        for (itype, &retain) in PAGE_FREE_RETAIN.iter().enumerate() {
            if (*heap).page_free_commit_count[itype] > retain {
                self.heap_page_free_decommit(heap, itype, retain);
            }
        }
    }

    // -----------------------------------------------------------------------------------------------------------
    // Heap pool
    // -----------------------------------------------------------------------------------------------------------

    unsafe fn heap_initialize(&self, heap: *mut Heap) {
        ptr::write_bytes(heap as *mut u8, 0, size_of::<Heap>());
        (*heap).id = 1 + self.heap_id.fetch_add(1, Ordering::Relaxed);
        (*heap).ctx = self as *const Self as *const c_void;
    }

    /// Take a heap from the pools, or map a block of new heaps. First class heaps only take pristine heaps, a
    /// released thread heap may still own pages with live blocks.
    pub(crate) unsafe fn heap_acquire(&self, first_class: bool) -> *mut Heap {
        let _guard = self.heap_lock.lock();
        let queue = &mut *self.heap_queue.get();
        let pristine = &mut *self.heap_pristine.get();
        let heap = if !first_class && !queue.is_null() {
            let heap = *queue;
            *queue = (*heap).next;
            heap
        } else if !pristine.is_null() {
            let heap = *pristine;
            *pristine = (*heap).next;
            heap
        } else {
            // Map a block of heaps under the lock, so concurrent thread starts wait for the carved heaps instead of
            // each mapping their own block
            let aligned_heap_size =
                (size_of::<Heap>() + HEAP_ALIGNMENT - 1) & !(HEAP_ALIGNMENT - 1);
            let block_size = self.page_aligned(aligned_heap_size);
            let Some(mapping) = self.map(block_size, 0) else {
                return null_mut();
            };
            let base = mapping.ptr.as_ptr();
            if self.backend.commit_on_demand() && !self.commit(base, block_size) {
                self.backend
                    .unmap(mapping.ptr, mapping.offset, mapping.mapped_size);
                return null_mut();
            }
            // Heap blocks are never unmapped, the extra heaps go to the pristine pool
            let heap_count = block_size / aligned_heap_size;
            for iheap in 1..heap_count {
                let extra = base.add(iheap * aligned_heap_size) as *mut Heap;
                self.heap_initialize(extra);
                (*extra).next = *pristine;
                *pristine = extra;
            }
            let heap = base as *mut Heap;
            self.heap_initialize(heap);
            heap
        };
        (*heap).next = null_mut();
        (*heap).first_class = first_class;
        heap
    }

    /// Return a heap to the pool of released heaps. Its pages and the blocks in them stay with the heap, the next
    /// thread taking it over continues to use them.
    pub(crate) unsafe fn heap_release(&self, heap: *mut Heap) {
        if (*heap).first_class {
            // Huge spans are only tracked for first class heaps
            let mut span = (*heap).span_used[PAGE_HUGE as usize];
            while !span.is_null() {
                (*span_get_huge_page(span)).o.is_tracked = false;
                span = (*span).next;
            }
            (*heap).span_used[PAGE_HUGE as usize] = null_mut();
            (*heap).first_class = false;
        }
        self.heap_collect(heap);
        let _guard = self.heap_lock.lock();
        let queue = &mut *self.heap_queue.get();
        (*heap).next = *queue;
        *queue = heap;
    }

    /// The heap shared by threads without a heap of their own, created on first use. Call with `shared_lock` held.
    pub(crate) unsafe fn shared_heap_locked(&self) -> *mut Heap {
        let mut heap = self.shared_heap.load(Ordering::Relaxed);
        if heap.is_null() {
            heap = self.heap_acquire(false);
            self.shared_heap.store(heap, Ordering::Release);
        }
        heap
    }

    /// Reallocate a block, as `heap_reallocate_block` in rpmalloc (in place if the block is large enough).
    pub(crate) unsafe fn heap_reallocate(
        &self,
        heap: *mut Heap,
        block: *mut u8,
        size: usize,
        flags: u32,
    ) -> *mut u8 {
        let mut old_size = 0;
        if !block.is_null() {
            let page = block_get_page(block);
            if ((*page).page_type as u32) < PAGE_HUGE {
                let origin = if (*page).has_aligned_block.load(Ordering::Relaxed) {
                    page_block_realign(page, block)
                } else {
                    block
                };
                old_size = (*page).block_size as usize - (block as usize - origin as usize);
                if (*page).block_size as usize >= size {
                    if origin != block && flags & crate::NO_PRESERVE == 0 {
                        ptr::copy(block, origin, old_size);
                    }
                    return origin;
                }
            } else {
                let span = block_get_span(block);
                let block_start = (span as *mut u8).add(HUGE_HEADER_SIZE);
                old_size = Self::usable_size(block);
                if size < old_size && size > LARGE_BLOCK_SIZE_LIMIT && size >= old_size / 2 {
                    if block_start != block && flags & crate::NO_PRESERVE == 0 {
                        ptr::copy(block, block_start, old_size.min(size));
                    }
                    return block_start;
                }
            }
        }
        if flags & crate::GROW_OR_FAIL != 0 {
            return null_mut();
        }
        let lower_bound = old_size + (old_size >> 2) + (old_size >> 3);
        let new_size = if size > lower_bound {
            size
        } else if size > old_size {
            lower_bound
        } else {
            size
        };
        let new_block = self.heap_allocate(heap, new_size, 0);
        if !new_block.is_null() && !block.is_null() {
            if flags & crate::NO_PRESERVE == 0 {
                ptr::copy_nonoverlapping(block, new_block, old_size.min(new_size));
            }
            self.free(block, heap);
        }
        new_block
    }

    /// Aligned reallocation, as `heap_reallocate_block_aligned` in rpmalloc.
    pub(crate) unsafe fn heap_reallocate_aligned(
        &self,
        heap: *mut Heap,
        block: *mut u8,
        alignment: usize,
        size: usize,
        flags: u32,
    ) -> *mut u8 {
        if alignment <= SMALL_GRANULARITY {
            return self.heap_reallocate(heap, block, size, flags);
        }
        let no_alloc = flags & crate::GROW_OR_FAIL != 0;
        let usable_size = if block.is_null() {
            0
        } else {
            Self::usable_size(block)
        };
        if !block.is_null()
            && usable_size >= size
            && block as usize & (alignment - 1) == 0
            && (no_alloc || size >= usable_size / 2)
        {
            return block;
        }
        if no_alloc {
            return null_mut();
        }
        let new_block = self.heap_allocate_aligned(heap, alignment, size, false);
        if !new_block.is_null() && !block.is_null() {
            if flags & crate::NO_PRESERVE == 0 {
                ptr::copy_nonoverlapping(block, new_block, usable_size.min(size));
            }
            self.free(block, heap);
        }
        new_block
    }
}
