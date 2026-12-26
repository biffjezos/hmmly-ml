//! The matrix product's tiles: one default per class, and the others a class
//! may run instead. Each is the same kernels with another tile, 256 threads,
//! within 48 KB of static shared memory. Which is fastest on a card is a
//! measurement, never a guess made here.

use hmmly_compute_cuda::{GpuClass, KernelOption, SourceFile};

/// An entry file written from its tile.
macro_rules! tile {
    ($class:ident, $id:literal, $bm:literal, $bn:literal, $tm:literal, $tn:literal, $bk:literal $(, $async:literal)?) => {
        KernelOption {
            id: $id,
            class: GpuClass::$class,
            entry: SourceFile {
                name: concat!($id, ".cu"),
                text: concat!(
                    "#define MM_BM ", $bm,
                    "\n#define MM_BN ", $bn,
                    "\n#define MM_BK ", $bk,
                    "\n#define MM_TM ", $tm,
                    "\n#define MM_TN ", $tn,
                    $("\n#define MM_ASYNC ", $async,)?
                    "\n#include \"shared.cu\"\n"
                ),
            },
        }
    };
}

/// The default of every class.
const DEFAULT_TILES: [KernelOption; 7] = [
    tile!(Pascal, "tile_64x64_4x4_bk8", 64, 64, 4, 4, 8),
    tile!(Volta, "tile_128x64_8x4_bk8", 128, 64, 8, 4, 8),
    tile!(Turing, "tile_64x64_4x4_bk8", 64, 64, 4, 4, 8),
    tile!(Ampere, "tile_128x64_8x4_bk8_async", 128, 64, 8, 4, 8, 1),
    tile!(Ada, "tile_128x128_8x8_bk8_async", 128, 128, 8, 8, 8, 1),
    tile!(Hopper, "tile_128x128_8x8_bk16_async", 128, 128, 8, 8, 16, 1),
    tile!(
        Blackwell,
        "tile_128x128_8x8_bk16_async",
        128,
        128,
        8,
        8,
        16,
        1
    ),
];

/// [`DEFAULT_TILES`] as the entries of a kernel set.
pub(crate) const ENTRIES: &[(GpuClass, SourceFile)] = &[
    (GpuClass::Pascal, DEFAULT_TILES[0].entry),
    (GpuClass::Volta, DEFAULT_TILES[1].entry),
    (GpuClass::Turing, DEFAULT_TILES[2].entry),
    (GpuClass::Ampere, DEFAULT_TILES[3].entry),
    (GpuClass::Ada, DEFAULT_TILES[4].entry),
    (GpuClass::Hopper, DEFAULT_TILES[5].entry),
    (GpuClass::Blackwell, DEFAULT_TILES[6].entry),
];

/// What a class may run besides its default.
pub(crate) const ALTERNATIVES: &[KernelOption] = &[
    tile!(Pascal, "tile_128x64_8x4_bk8", 128, 64, 8, 4, 8),
    tile!(Pascal, "tile_128x128_8x8_bk8", 128, 128, 8, 8, 8),
    tile!(Pascal, "tile_128x128_8x8_bk16", 128, 128, 8, 8, 16),
    tile!(Volta, "tile_64x64_4x4_bk8", 64, 64, 4, 4, 8),
    tile!(Volta, "tile_128x128_8x8_bk8", 128, 128, 8, 8, 8),
    tile!(Volta, "tile_128x128_8x8_bk16", 128, 128, 8, 8, 16),
    tile!(Turing, "tile_128x64_8x4_bk8", 128, 64, 8, 4, 8),
    tile!(Turing, "tile_128x128_8x8_bk8", 128, 128, 8, 8, 8),
    tile!(Ampere, "tile_64x64_4x4_bk8_async", 64, 64, 4, 4, 8, 1),
    tile!(Ampere, "tile_128x128_8x8_bk8_async", 128, 128, 8, 8, 8, 1),
    tile!(Ampere, "tile_128x128_8x8_bk16_async", 128, 128, 8, 8, 16, 1),
    tile!(Ada, "tile_128x64_8x4_bk8_async", 128, 64, 8, 4, 8, 1),
    tile!(Ada, "tile_128x128_8x8_bk16_async", 128, 128, 8, 8, 16, 1),
    tile!(Hopper, "tile_128x64_8x4_bk8_async", 128, 64, 8, 4, 8, 1),
    tile!(Hopper, "tile_128x128_8x8_bk8_async", 128, 128, 8, 8, 8, 1),
    tile!(Blackwell, "tile_128x64_8x4_bk8_async", 128, 64, 8, 4, 8, 1),
    tile!(
        Blackwell,
        "tile_128x128_8x8_bk8_async",
        128,
        128,
        8,
        8,
        8,
        1
    ),
];

/// The tiles `class` can run, by id: its default first. The ids are what
/// [`crate::Kernels::load_variant`] takes.
#[must_use]
pub fn variants_for(class: GpuClass) -> Vec<&'static str> {
    DEFAULT_TILES
        .iter()
        .chain(ALTERNATIVES)
        .filter(|tile| tile.class == class)
        .map(|tile| tile.id)
        .collect()
}

/// The `[rows, columns]` of the tile an entry file defines, read from what is
/// compiled so that the launch and the kernel cannot disagree.
pub(crate) fn tile_of(entry: SourceFile) -> Option<[u32; 2]> {
    let define = |name: &str| {
        entry.text.lines().find_map(|line| {
            let rest = line.strip_prefix("#define ")?.strip_prefix(name)?;
            rest.trim().parse().ok()
        })
    };
    Some([define("MM_BM ")?, define("MM_BN ")?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tile_is_256_threads_within_shared_memory_and_named_for_itself() {
        for tile in DEFAULT_TILES.iter().chain(ALTERNATIVES) {
            let define = |name: &str| -> u32 {
                let mut lines = tile.entry.text.lines();
                let prefix = format!("#define {name} ");
                let value = lines.find_map(|line| line.strip_prefix(&prefix));
                value.map_or(0, |value| value.trim().parse().unwrap())
            };
            let [bm, bn] = tile_of(tile.entry).unwrap();
            let (tm, tn, bk) = (define("MM_TM"), define("MM_TN"), define("MM_BK"));
            assert_eq!((bm / tm) * (bn / tn), 256, "{}", tile.id);
            let stages = 1 + define("MM_ASYNC");
            assert!(stages * bk * (bm + bn) * 4 <= 48 * 1024, "{}", tile.id);
            let suffix = if stages == 2 { "_async" } else { "" };
            let id = format!("tile_{bm}x{bn}_{tm}x{tn}_bk{bk}{suffix}");
            assert_eq!(tile.id, id);
        }
    }

    #[test]
    fn a_class_has_its_default_first_and_no_tile_twice() {
        for class in GpuClass::ALL {
            let ids = variants_for(class);
            assert!(ids.len() > 1);
            for (at, id) in ids.iter().enumerate() {
                assert!(!ids[at + 1..].contains(id), "{id}");
            }
        }
        assert_eq!(variants_for(GpuClass::Pascal)[0], "tile_64x64_4x4_bk8");
    }
}
