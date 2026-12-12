//! Built in size configuration, mirroring the constants of `rpmalloc.c`.

/// Stride of the page structures packed in the span metadata.
pub(crate) const PAGE_HEADER_SIZE: usize = 128;
/// Size of the span header, which overlays the first entries of the span slot table.
pub(crate) const SPAN_HEADER_SIZE: usize = 128;
/// Offset of the block in a huge block span, past the span header and the page structure of the block.
pub(crate) const HUGE_HEADER_SIZE: usize = SPAN_HEADER_SIZE + PAGE_HEADER_SIZE;
/// Alignment of each heap control structure within a shared mapping.
pub(crate) const HEAP_ALIGNMENT: usize = 128;

pub(crate) const SMALL_GRANULARITY: usize = 16;

pub(crate) const LARGE_BLOCK_SIZE_LIMIT: usize = 2 * 1024 * 1024;

pub(crate) const SMALL_SIZE_CLASS_COUNT: usize = 73;
pub(crate) const MEDIUM_SMALL_SIZE_CLASS_COUNT: usize = 12;
pub(crate) const MEDIUM_LARGE_SIZE_CLASS_COUNT: usize = 12;
pub(crate) const LARGE_SIZE_CLASS_COUNT: usize = 12;
pub(crate) const SIZE_CLASS_COUNT: usize = SMALL_SIZE_CLASS_COUNT
    + MEDIUM_SMALL_SIZE_CLASS_COUNT
    + MEDIUM_LARGE_SIZE_CLASS_COUNT
    + LARGE_SIZE_CLASS_COUNT;

pub(crate) const SMALL_PAGE_SIZE_SHIFT: usize = 16;
pub(crate) const SMALL_PAGE_SIZE: usize = 1 << SMALL_PAGE_SIZE_SHIFT;
pub(crate) const MEDIUM_SMALL_PAGE_SIZE: usize = 1 << 20;
pub(crate) const MEDIUM_LARGE_PAGE_SIZE: usize = 1 << 22;
pub(crate) const LARGE_PAGE_SIZE: usize = 1 << 24;

/// Size and alignment of a span, the unit of address space mapped from the backend.
pub const SPAN_SIZE: usize = 256 * 1024 * 1024;
pub(crate) const SPAN_MASK: usize = !(SPAN_SIZE - 1);

/// A span is divided in slots of the small page size. The slot table at the start of the span maps each slot to
/// the page holding it, so the page of a block is found with one load from an address computed from the block
/// address alone.
pub(crate) const SPAN_SLOT_SHIFT: usize = SMALL_PAGE_SIZE_SHIFT;
pub(crate) const SPAN_SLOT_COUNT: usize = SPAN_SIZE >> SPAN_SLOT_SHIFT;
pub(crate) const SPAN_SLOT_ENTRY_SIZE: usize = 16;
pub(crate) const SPAN_SLOT_TABLE_SIZE: usize = SPAN_SLOT_COUNT * SPAN_SLOT_ENTRY_SIZE;
/// Number of slot table entries at the start of a huge block span that map to the huge block page.
pub(crate) const SPAN_HEAD_SLOT_COUNT: usize = 4;
/// The page structures of a span of pages are packed after the slot table, indexed by page.
pub(crate) const SPAN_PAGE_ARRAY_OFFSET: usize = SPAN_SLOT_TABLE_SIZE;
pub(crate) const SPAN_SMALL_METADATA_SIZE: usize =
    SPAN_PAGE_ARRAY_OFFSET + ((SPAN_SIZE / SMALL_PAGE_SIZE) * PAGE_HEADER_SIZE);
pub(crate) const SPAN_SMALL_FIRST_PAGE: u32 =
    ((SPAN_SMALL_METADATA_SIZE + (SMALL_PAGE_SIZE - 1)) / SMALL_PAGE_SIZE) as u32;
/// Spans of larger pages keep the metadata in the first page, which is not used.
pub(crate) const SPAN_FIRST_PAGE: u32 = 1;
/// Metadata of spans committing pages on demand is committed in chunks of this size.
pub(crate) const SPAN_METADATA_COMMIT_CHUNK: usize = 64 * 1024;
pub(crate) const SPAN_METADATA_COMMIT_INITIAL: usize =
    SPAN_PAGE_ARRAY_OFFSET + SPAN_METADATA_COMMIT_CHUNK;

/// Largest supported alignment (exclusive), as `RPMALLOC_MAX_ALIGNMENT`.
pub const MAX_ALIGNMENT: usize = 256 * 1024;

/// A page committing on demand commits its memory in parts of 1/2^PAGE_COMMIT_PART_SHIFT of the page.
pub(crate) const PAGE_COMMIT_PART_SHIFT: usize = 4;

/// Free committed page count of each page type at which the heap decommits free pages beyond the retain count.
pub(crate) const PAGE_FREE_OVERFLOW: [u32; 4] = [16, 8, 4, 2];
/// Number of free committed pages of each page type a heap keeps for reuse.
pub(crate) const PAGE_FREE_RETAIN: [u32; 4] = [4, 2, 1, 1];

pub(crate) const PAGE_SMALL: u32 = 0;
pub(crate) const PAGE_MEDIUM_SMALL: u32 = 1;
pub(crate) const PAGE_MEDIUM_LARGE: u32 = 2;
pub(crate) const PAGE_LARGE: u32 = 3;
pub(crate) const PAGE_HUGE: u32 = 4;

#[derive(Clone, Copy)]
pub(crate) struct SizeClass {
    pub block_size: u32,
    pub block_count: u32,
}

/// Size class multipliers of the minimum granularity, in the order of the C size class table.
const CLASS_UNITS: [u32; SIZE_CLASS_COUNT] = [
    1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 80, 96, 112, 128, 160, 192, 224,
    256, // small (64KiB pages)
    320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792,
    2048, // medium small (1MiB pages)
    2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336,
    16384, // medium large (4MiB pages)
    20480, 24576, 28672, 32768, 40960, 49152, 57344, 65536, 81920, 98304, 114688,
    131072, // large (16MiB pages)
];

const fn build_size_classes() -> [SizeClass; SIZE_CLASS_COUNT] {
    let mut table = [SizeClass {
        block_size: 0,
        block_count: 0,
    }; SIZE_CLASS_COUNT];
    let mut i = 0;
    while i < SIZE_CLASS_COUNT {
        let block_size = CLASS_UNITS[i] as usize * SMALL_GRANULARITY;
        let page_size = page_type_size(get_page_type(i as u32));
        table[i] = SizeClass {
            block_size: block_size as u32,
            block_count: (page_size / block_size) as u32,
        };
        i += 1;
    }
    table
}

pub(crate) static SIZE_CLASSES: [SizeClass; SIZE_CLASS_COUNT] = build_size_classes();

/// Size class for tiny sizes (up to 64 times the granularity), equal to the number of granules.
#[inline(always)]
pub(crate) const fn get_size_class_tiny(size: usize) -> u32 {
    ((size + (SMALL_GRANULARITY - 1)) / SMALL_GRANULARITY) as u32
}

/// Size class from a size in bytes; `>= SIZE_CLASS_COUNT` for huge sizes.
#[inline]
pub(crate) const fn get_size_class(size: usize) -> u32 {
    let mut minblock_count = (size + (SMALL_GRANULARITY - 1)) / SMALL_GRANULARITY;
    if size <= SMALL_GRANULARITY * 64 {
        return if minblock_count != 0 {
            minblock_count as u32
        } else {
            1
        };
    }
    minblock_count -= 1;
    // Class sizes are of the bit format [..]000xxx000[..]: the most significant bit and two subclass bits
    let most_significant_bit = (usize::BITS - 1 - minblock_count.leading_zeros()) as usize;
    let subclass_bits = (minblock_count >> (most_significant_bit - 2)) & 0x03;
    ((most_significant_bit << 2) + subclass_bits) as u32 + 41
}

#[inline]
pub(crate) const fn get_page_type(size_class: u32) -> u32 {
    let c = size_class as usize;
    if c < SMALL_SIZE_CLASS_COUNT {
        PAGE_SMALL
    } else if c < SMALL_SIZE_CLASS_COUNT + MEDIUM_SMALL_SIZE_CLASS_COUNT {
        PAGE_MEDIUM_SMALL
    } else if c < SMALL_SIZE_CLASS_COUNT
        + MEDIUM_SMALL_SIZE_CLASS_COUNT
        + MEDIUM_LARGE_SIZE_CLASS_COUNT
    {
        PAGE_MEDIUM_LARGE
    } else if c < SIZE_CLASS_COUNT {
        PAGE_LARGE
    } else {
        PAGE_HUGE
    }
}

/// Page size of the page types of spans of pages.
#[inline]
pub(crate) const fn page_type_size(page_type: u32) -> usize {
    match page_type {
        PAGE_SMALL => SMALL_PAGE_SIZE,
        PAGE_MEDIUM_SMALL => MEDIUM_SMALL_PAGE_SIZE,
        PAGE_MEDIUM_LARGE => MEDIUM_LARGE_PAGE_SIZE,
        _ => LARGE_PAGE_SIZE,
    }
}

const _: () = {
    assert!(SPAN_SMALL_METADATA_SIZE <= SPAN_SMALL_FIRST_PAGE as usize * SMALL_PAGE_SIZE);
    assert!(
        SPAN_PAGE_ARRAY_OFFSET + (SPAN_SIZE / MEDIUM_SMALL_PAGE_SIZE) * PAGE_HEADER_SIZE
            <= MEDIUM_SMALL_PAGE_SIZE
    );
    assert!(MAX_ALIGNMENT <= SPAN_HEAD_SLOT_COUNT << SPAN_SLOT_SHIFT);
    assert!(SPAN_HEADER_SIZE / SPAN_SLOT_ENTRY_SIZE <= SPAN_SMALL_FIRST_PAGE as usize);
    assert!(
        CLASS_UNITS[SIZE_CLASS_COUNT - 1] as usize * SMALL_GRANULARITY == LARGE_BLOCK_SIZE_LIMIT
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_class_lookup_matches_table() {
        for size in 0..=LARGE_BLOCK_SIZE_LIMIT + 4096 {
            let class = if size <= 1024 {
                get_size_class_tiny(size)
            } else {
                get_size_class(size)
            } as usize;
            if size > LARGE_BLOCK_SIZE_LIMIT {
                assert!(class >= SIZE_CLASS_COUNT, "size {size} class {class}");
                continue;
            }
            assert!(class < SIZE_CLASS_COUNT, "size {size}");
            assert!(
                SIZE_CLASSES[class].block_size as usize >= size,
                "size {size} class {class}"
            );
            if size > 16 {
                assert!(
                    (SIZE_CLASSES[class - 1].block_size as usize) < size,
                    "size {size} class {class}"
                );
            }
        }
    }

    #[test]
    fn block_counts() {
        assert_eq!(SIZE_CLASSES[1].block_count, 4096);
        assert_eq!(SIZE_CLASSES[SIZE_CLASS_COUNT - 1].block_count, 8);
    }
}
