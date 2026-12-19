//! Multi-file CUDA sources, resolved to one translation unit for NVRTC.
//!
//! A model plugin ships one default entry file per [`GpuClass`], optionally
//! several candidate entry files per class ([`KernelOption`]), and a set of
//! shared headers. Entry files pull in headers with `#include "name.cuh"`; this
//! module expands those includes from the embedded set, each header at most
//! once, so no file-system include path is needed at run time.

use std::collections::HashSet;
use std::fmt::Write as _;

use hmmly_compute::{BenchResult, ComputeBackend, ComputeError, MAX_ID_BYTES, is_valid_id};

use crate::class::GpuClass;

/// A named piece of CUDA source text.
#[derive(Debug, Clone, Copy)]
pub struct SourceFile {
    /// File name, as used in `#include "name"` and in diagnostics.
    pub name: &'static str,
    /// File contents.
    pub text: &'static str,
}

/// A later-listed option replaces the current best only if its median time
/// is more than this fraction lower (2%); closer results keep the earlier
/// one, so the choice does not flap between runs.
pub const TIE_MARGIN: f64 = 0.02;

/// One candidate entry file for one class (for example a Pascal GEMM with a
/// 64x64 tile and 4x4 work per thread). Which candidate is fastest on a
/// device is not decided here: it is measured with a
/// [`hmmly_compute::Benchmark`] and chosen by [`KernelSources::select`].
#[derive(Debug, Clone, Copy)]
pub struct KernelOption {
    /// A stable id that satisfies [`hmmly_compute::is_valid_id`]
    /// (lower-case letters, digits and `_`, at most [`MAX_ID_BYTES`] bytes),
    /// unique within its class. Benchmark
    /// results name an option by this id.
    pub id: &'static str,
    /// The class the candidate is written for (exactly this class).
    pub class: GpuClass,
    /// The candidate's entry file.
    pub entry: SourceFile,
}

/// A plugin's kernels: one entry per class it supports and the headers they
/// include. A class with no entry of its own uses the nearest older class's.
///
/// `entries` is the **default**: what runs when no benchmark result picks
/// an option. `options` are the extra candidates per class.
#[derive(Debug, Clone, Copy)]
pub struct KernelSources {
    /// One default entry file per supported class.
    pub entries: &'static [(GpuClass, SourceFile)],
    /// Candidate entry files per class, in a fixed order (the order breaks
    /// ties). May be empty.
    pub options: &'static [KernelOption],
    /// Shared headers the entries and options include.
    pub headers: &'static [SourceFile],
}

/// What [`KernelSources::select`] chose.
#[derive(Debug, Clone, Copy)]
pub struct Selection {
    /// The chosen option's id, or `None` for the class's default entry.
    pub option: Option<&'static str>,
    /// The entry file to compile.
    pub entry: SourceFile,
}

impl KernelSources {
    /// The entry for `class`, falling back to the newest older class that has one.
    pub fn entry_for(&self, class: GpuClass) -> Result<(GpuClass, SourceFile), ComputeError> {
        self.entries
            .iter()
            .filter(|(entry_class, _)| *entry_class <= class)
            .max_by_key(|(entry_class, _)| *entry_class)
            .copied()
            .ok_or_else(|| {
                ComputeError::Unsupported(format!(
                    "no kernels for the {} class or older",
                    class.name()
                ))
            })
    }

    /// The single translation unit NVRTC compiles for `class`: its default
    /// entry.
    pub fn resolve(&self, class: GpuClass) -> Result<String, ComputeError> {
        let (_, entry) = self.entry_for(class)?;
        self.resolve_entry(entry)
    }

    /// The candidates written for exactly `class`, in their listed order.
    pub fn options_for(&self, class: GpuClass) -> impl Iterator<Item = &KernelOption> {
        self.options.iter().filter(move |o| o.class == class)
    }

    /// The candidate `id` of exactly `class`.
    #[must_use]
    pub fn option(&self, class: GpuClass, id: &str) -> Option<&KernelOption> {
        self.options_for(class).find(|o| o.id == id)
    }

    /// The translation unit for candidate `id` of `class`.
    pub fn resolve_option(&self, class: GpuClass, id: &str) -> Result<String, ComputeError> {
        let option = self.option(class, id).ok_or_else(|| {
            ComputeError::Unsupported(format!(
                "no kernel option {id:?} for the {} class",
                class.name()
            ))
        })?;
        self.resolve_entry(option.entry)
    }

    /// Checks only the option ids: each satisfies
    /// [`hmmly_compute::is_valid_id`] and is unique within its class.
    /// [`Self::select`] and `compile_ptx_for_option` call this first, so a
    /// set with a bad or duplicate id is refused before anything is chosen
    /// or compiled.
    pub fn check_option_ids(&self) -> Result<(), ComputeError> {
        let bad = |message: String| Err(ComputeError::Unsupported(message));
        for (index, option) in self.options.iter().enumerate() {
            let id = option.id;
            if !is_valid_id(id) {
                return bad(format!(
                    "bad kernel option id {id:?} (1 to {MAX_ID_BYTES} bytes of a-z, 0-9, _)"
                ));
            }
            if self.options[..index]
                .iter()
                .any(|other| other.class == option.class && other.id == id)
            {
                return bad(format!(
                    "duplicate kernel option {id:?} for the {} class",
                    option.class.name()
                ));
            }
        }
        Ok(())
    }

    /// Checks the whole set before anything is compiled: the option ids
    /// ([`Self::check_option_ids`]) and that every default and candidate
    /// entry resolves (its includes exist and do not cycle).
    pub fn validate(&self) -> Result<(), ComputeError> {
        self.check_option_ids()?;
        for option in self.options {
            self.resolve_entry(option.entry)?;
        }
        for (_, entry) in self.entries {
            self.resolve_entry(*entry)?;
        }
        Ok(())
    }

    /// Chooses the entry for `class` from stored benchmark results.
    ///
    /// A result counts only if it is for this `benchmark` and exactly this
    /// `shape`, was measured on a CUDA device of this class, names a listed
    /// option of the class, and passes [`BenchResult::within`] `tolerance`
    /// (so unchecked or invalid results never count). Among those the
    /// lowest median time wins, but a later-listed option must beat the
    /// current best by more than [`TIE_MARGIN`] (2%); otherwise the
    /// earlier-listed one stays. With no qualifying result the class's
    /// default entry is chosen. A set with a bad or duplicate option id is
    /// refused ([`Self::check_option_ids`]).
    pub fn select(
        &self,
        class: GpuClass,
        benchmark: &str,
        shape: &[u64],
        results: &[BenchResult],
        tolerance: f64,
    ) -> Result<Selection, ComputeError> {
        self.check_option_ids()?;
        if let Some((option, _)) = self.best_option(class, benchmark, shape, results, tolerance) {
            return Ok(Selection {
                option: Some(option.id),
                entry: option.entry,
            });
        }
        let (_, entry) = self.entry_for(class)?;
        Ok(Selection {
            option: None,
            entry,
        })
    }

    /// The option [`Self::select`] would choose for one shape, with its
    /// median time; `None` when no result qualifies. The ids must have been
    /// checked by the caller.
    fn best_option(
        &self,
        class: GpuClass,
        benchmark: &str,
        shape: &[u64],
        results: &[BenchResult],
        tolerance: f64,
    ) -> Option<(&KernelOption, f64)> {
        let mut best: Option<(&KernelOption, f64)> = None;
        for option in self.options_for(class) {
            let fastest = results
                .iter()
                .filter(|r| {
                    r.benchmark == benchmark
                        && r.shape == shape
                        && r.option == option.id
                        && r.device.backend == ComputeBackend::Cuda
                        && r.gpu_class.as_deref() == Some(class.name())
                        && r.within(tolerance)
                })
                .map(|r| r.median_ms)
                .min_by(f64::total_cmp);
            if let Some(ms) = fastest
                && best.is_none_or(|(_, best_ms)| ms < best_ms * (1.0 - TIE_MARGIN))
            {
                best = Some((option, ms));
            }
        }
        best
    }

    /// The one option to use for `benchmark` across every shape that was
    /// measured: the option [`Self::select`] picks on the most shapes. Ties
    /// go to the lower total median time over the shapes it won, then to the
    /// earlier-listed option. `None` when no option qualifies on any shape
    /// (the class's default entry is then used).
    ///
    /// The shapes are the distinct shapes of the `benchmark` results; each is
    /// decided by [`Self::select`]'s rule (same class, backend, tolerance and
    /// [`TIE_MARGIN`]). Data only: nothing is run.
    pub fn chosen_option(
        &self,
        class: GpuClass,
        benchmark: &str,
        results: &[BenchResult],
        tolerance: f64,
    ) -> Result<Option<&'static str>, ComputeError> {
        self.check_option_ids()?;
        let mut shapes: Vec<&[u64]> = results
            .iter()
            .filter(|r| r.benchmark == benchmark)
            .map(|r| r.shape.as_slice())
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        // (id, shapes won, total median over them), in listed order.
        let mut tally: Vec<(&'static str, usize, f64)> = self
            .options_for(class)
            .map(|option| (option.id, 0, 0.0))
            .collect();
        for shape in shapes {
            if let Some((option, ms)) =
                self.best_option(class, benchmark, shape, results, tolerance)
                && let Some(entry) = tally.iter_mut().find(|(id, _, _)| *id == option.id)
            {
                entry.1 += 1;
                entry.2 += ms;
            }
        }
        let mut winner: Option<(&'static str, usize, f64)> = None;
        for entry in tally.into_iter().filter(|&(_, won, _)| won > 0) {
            let better = winner.is_none_or(|(_, won, total)| {
                entry.1 > won || (entry.1 == won && entry.2.total_cmp(&total).is_lt())
            });
            if better {
                winner = Some(entry);
            }
        }
        Ok(winner.map(|(id, _, _)| id))
    }

    fn resolve_entry(&self, entry: SourceFile) -> Result<String, ComputeError> {
        let mut out = String::new();
        let mut included = HashSet::new();
        let mut stack = Vec::new();
        self.expand(entry, &mut out, &mut included, &mut stack)?;
        Ok(out)
    }

    fn expand(
        &self,
        file: SourceFile,
        out: &mut String,
        included: &mut HashSet<&'static str>,
        stack: &mut Vec<&'static str>,
    ) -> Result<(), ComputeError> {
        stack.push(file.name);
        let _ = writeln!(out, "// ---- {} ----", file.name);
        for line in file.text.lines() {
            let Some(name) = include_target(line) else {
                out.push_str(line);
                out.push('\n');
                continue;
            };
            let header = self
                .headers
                .iter()
                .find(|h| h.name == name)
                .copied()
                .ok_or_else(|| {
                    ComputeError::Compilation(format!(
                        "{} includes \"{name}\", which is not embedded",
                        file.name
                    ))
                })?;
            if stack.contains(&header.name) {
                return Err(ComputeError::Compilation(format!(
                    "include cycle: {} -> {}",
                    stack.join(" -> "),
                    header.name
                )));
            }
            if included.insert(header.name) {
                self.expand(header, out, included, stack)?;
            }
        }
        stack.pop();
        Ok(())
    }
}

/// `name` for a line of the form `#include "name"`; system includes
/// (`<...>`) are left to NVRTC.
fn include_target(line: &str) -> Option<&str> {
    let rest = line
        .trim_start()
        .strip_prefix('#')?
        .trim_start()
        .strip_prefix("include")?
        .trim();
    rest.strip_prefix('"')?.strip_suffix('"')
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMON: SourceFile = SourceFile {
        name: "common.cuh",
        text: "#pragma once\nint common;\n",
    };
    const MATH: SourceFile = SourceFile {
        name: "math.cuh",
        text: "#include \"common.cuh\"\nint math;\n",
    };
    const OLD: SourceFile = SourceFile {
        name: "old.cu",
        text: "#include \"common.cuh\"\nint old;\n",
    };
    const NEW: SourceFile = SourceFile {
        name: "new.cu",
        text: "#include \"common.cuh\"\n  #  include \"math.cuh\"\nint new_;\n",
    };
    const SOURCES: KernelSources = KernelSources {
        entries: &[(GpuClass::Pascal, OLD), (GpuClass::Ampere, NEW)],
        options: &[],
        headers: &[COMMON, MATH],
    };

    #[test]
    fn falls_back_to_the_nearest_older_entry() {
        assert_eq!(
            SOURCES.entry_for(GpuClass::Turing).unwrap().1.name,
            "old.cu"
        );
        assert_eq!(
            SOURCES.entry_for(GpuClass::Ampere).unwrap().1.name,
            "new.cu"
        );
        assert_eq!(
            SOURCES.entry_for(GpuClass::Blackwell).unwrap().1.name,
            "new.cu"
        );
        let only_new = KernelSources {
            entries: &[(GpuClass::Ampere, NEW)],
            options: &[],
            headers: &[COMMON, MATH],
        };
        assert!(only_new.entry_for(GpuClass::Turing).is_err());
    }

    #[test]
    fn includes_each_header_once() {
        let text = SOURCES.resolve(GpuClass::Hopper).unwrap();
        assert_eq!(text.matches("int common;").count(), 1);
        assert!(text.find("int common;") < text.find("int math;"));
        assert!(text.contains("int new_;"));
        assert!(!text.contains("#include"));
    }

    #[test]
    fn reports_missing_headers_and_cycles() {
        const A: SourceFile = SourceFile {
            name: "a.cuh",
            text: "#include \"b.cuh\"\n",
        };
        const B: SourceFile = SourceFile {
            name: "b.cuh",
            text: "#include \"a.cuh\"\n",
        };
        const ENTRY: SourceFile = SourceFile {
            name: "e.cu",
            text: "#include \"a.cuh\"\n",
        };
        const MISSING: SourceFile = SourceFile {
            name: "m.cu",
            text: "#include \"nope.cuh\"\n",
        };
        let missing = KernelSources {
            entries: &[(GpuClass::Pascal, MISSING)],
            options: &[],
            headers: &[],
        };
        assert!(
            missing
                .resolve(GpuClass::Pascal)
                .unwrap_err()
                .to_string()
                .contains("nope.cuh")
        );

        let cyclic = KernelSources {
            entries: &[(GpuClass::Pascal, ENTRY)],
            options: &[],
            headers: &[A, B],
        };
        assert!(
            cyclic
                .resolve(GpuClass::Pascal)
                .unwrap_err()
                .to_string()
                .contains("cycle")
        );
    }

    const PASCAL_A: SourceFile = SourceFile {
        name: "gemm_a.cu",
        text: "#include \"common.cuh\"\nint gemm_a;\n",
    };
    const PASCAL_B: SourceFile = SourceFile {
        name: "gemm_b.cu",
        text: "#include \"common.cuh\"\nint gemm_b;\n",
    };
    const WITH_OPTIONS: KernelSources = KernelSources {
        entries: &[(GpuClass::Pascal, OLD), (GpuClass::Ampere, NEW)],
        options: &[
            KernelOption {
                id: "tile_64x64",
                class: GpuClass::Pascal,
                entry: PASCAL_A,
            },
            KernelOption {
                id: "tile_128x64",
                class: GpuClass::Pascal,
                entry: PASCAL_B,
            },
        ],
        headers: &[COMMON, MATH],
    };

    fn bench(option: &str, class: &str, ms: f64, parity: Option<f64>) -> BenchResult {
        use hmmly_compute::{DeviceInfo, Throughput};
        BenchResult {
            benchmark: "gemm_f32".to_owned(),
            option: option.to_owned(),
            device: DeviceInfo {
                backend: ComputeBackend::Cuda,
                ordinal: 0,
                name: "GTX 1080".to_owned(),
                total_memory_bytes: None,
            },
            gpu_class: Some(class.to_owned()),
            shape: vec![1024, 1024, 1024],
            median_ms: ms,
            throughput: Throughput::Gflops(1.0),
            parity_error: parity,
        }
    }

    fn pick(results: &[BenchResult]) -> Option<&'static str> {
        WITH_OPTIONS
            .select(
                GpuClass::Pascal,
                "gemm_f32",
                &[1024, 1024, 1024],
                results,
                1e-4,
            )
            .unwrap()
            .option
    }

    #[test]
    fn the_default_entry_is_chosen_without_a_qualifying_result() {
        assert_eq!(pick(&[]), None);
        let chosen = WITH_OPTIONS
            .select(GpuClass::Pascal, "gemm_f32", &[1024, 1024, 1024], &[], 1e-4)
            .unwrap();
        assert_eq!(chosen.entry.name, "old.cu", "the class's default entry");
        // A class with options but no result, and a newer class with none.
        assert_eq!(
            WITH_OPTIONS
                .select(GpuClass::Hopper, "gemm_f32", &[1], &[], 1e-4)
                .unwrap()
                .entry
                .name,
            "new.cu"
        );
    }

    #[test]
    fn the_fastest_checked_option_wins_and_ties_go_to_the_first_listed() {
        let results = [
            bench("tile_64x64", "pascal", 3.0, Some(1e-6)),
            bench("tile_128x64", "pascal", 2.0, Some(1e-6)),
        ];
        assert_eq!(pick(&results), Some("tile_128x64"));
        let tie = [
            bench("tile_128x64", "pascal", 2.0, Some(1e-6)),
            bench("tile_64x64", "pascal", 2.0, Some(1e-6)),
        ];
        assert_eq!(pick(&tie), Some("tile_64x64"), "first listed option");
        let twice = [
            bench("tile_64x64", "pascal", 5.0, Some(1e-6)),
            bench("tile_64x64", "pascal", 1.5, Some(1e-6)),
            bench("tile_128x64", "pascal", 2.0, Some(1e-6)),
        ];
        assert_eq!(pick(&twice), Some("tile_64x64"), "best run of an option");
        let chosen = WITH_OPTIONS
            .select(
                GpuClass::Pascal,
                "gemm_f32",
                &[1024, 1024, 1024],
                &results,
                1e-4,
            )
            .unwrap();
        assert_eq!(chosen.entry.name, "gemm_b.cu");
    }

    fn bench_at(option: &str, shape: &[u64], ms: f64) -> BenchResult {
        let mut result = bench(option, "pascal", ms, Some(1e-6));
        result.shape = shape.to_vec();
        result
    }

    fn chosen(results: &[BenchResult]) -> Option<&'static str> {
        WITH_OPTIONS
            .chosen_option(GpuClass::Pascal, "gemm_f32", results, 1e-4)
            .unwrap()
    }

    #[test]
    fn the_option_that_wins_most_shapes_is_chosen_across_shapes() {
        // tile_128x64 wins two small shapes, tile_64x64 wins the big one.
        let results = [
            bench_at("tile_64x64", &[64], 2.0),
            bench_at("tile_128x64", &[64], 1.0),
            bench_at("tile_64x64", &[128], 2.0),
            bench_at("tile_128x64", &[128], 1.0),
            bench_at("tile_64x64", &[4096], 10.0),
            bench_at("tile_128x64", &[4096], 20.0),
        ];
        assert_eq!(chosen(&results), Some("tile_128x64"));
    }

    #[test]
    fn a_tie_on_shapes_won_goes_to_the_lower_total_median() {
        // One shape each; tile_128x64 wins with 3 ms, tile_64x64 with 1.5 ms.
        let results = [
            bench_at("tile_64x64", &[1], 1.5),
            bench_at("tile_128x64", &[1], 9.0),
            bench_at("tile_64x64", &[2], 9.0),
            bench_at("tile_128x64", &[2], 3.0),
        ];
        assert_eq!(chosen(&results), Some("tile_64x64"));
        // Equal totals fall back to the first listed option.
        let equal = [
            bench_at("tile_128x64", &[1], 2.0),
            bench_at("tile_64x64", &[2], 2.0),
        ];
        assert_eq!(chosen(&equal), Some("tile_64x64"));
    }

    #[test]
    fn no_qualifying_result_means_no_choice() {
        assert_eq!(chosen(&[]), None);
        let unchecked = [
            bench("tile_64x64", "pascal", 1.0, None),
            bench("tile_128x64", "pascal", 1.0, Some(1.0)),
            bench("tile_64x64", "volta", 1.0, Some(1e-6)),
        ];
        assert_eq!(chosen(&unchecked), None);
        let other = [bench_at("tile_64x64", &[1], 1.0)];
        assert_eq!(
            WITH_OPTIONS
                .chosen_option(GpuClass::Pascal, "attention", &other, 1e-4)
                .unwrap(),
            None
        );
    }

    #[test]
    fn the_per_shape_two_percent_rule_applies_in_every_shape() {
        // A later-listed option that is only 1% faster does not win the shape.
        let results = [
            bench_at("tile_64x64", &[1], 2.0),
            bench_at("tile_128x64", &[1], 1.98),
        ];
        assert_eq!(chosen(&results), Some("tile_64x64"));
    }

    #[test]
    fn a_set_with_bad_option_ids_is_refused() {
        const BAD: KernelSources = KernelSources {
            entries: WITH_OPTIONS.entries,
            options: &[KernelOption {
                id: "Bad Id",
                class: GpuClass::Pascal,
                entry: SourceFile {
                    name: "a.cu",
                    text: "int a;",
                },
            }],
            headers: &[],
        };
        assert!(
            BAD.chosen_option(GpuClass::Pascal, "gemm_f32", &[], 1e-4)
                .is_err()
        );
    }

    #[test]
    fn results_that_do_not_qualify_never_win() {
        let fast = |option: &str| bench(option, "pascal", 0.5, Some(1e-6));
        let mut wrong_shape = fast("tile_128x64");
        wrong_shape.shape = vec![512, 512, 512];
        let mut wrong_benchmark = fast("tile_128x64");
        wrong_benchmark.benchmark = "attention".to_owned();
        let mut wrong_backend = fast("tile_128x64");
        wrong_backend.device.backend = ComputeBackend::Wgpu;
        let mut no_class = fast("tile_128x64");
        no_class.gpu_class = None;
        let results = [
            bench("tile_128x64", "pascal", 0.5, None),
            bench("tile_128x64", "pascal", 0.5, Some(1.0)),
            bench("tile_128x64", "pascal", 0.0, Some(1e-6)),
            bench("tile_128x64", "volta", 0.5, Some(1e-6)),
            bench("not_listed", "pascal", 0.5, Some(1e-6)),
            wrong_shape,
            wrong_benchmark,
            wrong_backend,
            no_class,
            bench("tile_64x64", "pascal", 9.0, Some(1e-6)),
        ];
        assert_eq!(
            pick(&results),
            Some("tile_64x64"),
            "only the checked, valid, matching result counts"
        );
    }

    #[test]
    fn options_are_resolved_and_validated() {
        WITH_OPTIONS.validate().unwrap();
        assert!(
            WITH_OPTIONS
                .resolve_option(GpuClass::Pascal, "tile_64x64")
                .unwrap()
                .contains("int gemm_a;")
        );
        assert!(
            WITH_OPTIONS
                .resolve_option(GpuClass::Pascal, "nope")
                .is_err()
        );
        assert!(
            WITH_OPTIONS
                .resolve_option(GpuClass::Volta, "tile_64x64")
                .is_err(),
            "an option belongs to exactly its class"
        );
        assert_eq!(WITH_OPTIONS.options_for(GpuClass::Pascal).count(), 2);
        assert_eq!(WITH_OPTIONS.options_for(GpuClass::Ampere).count(), 0);
    }

    #[test]
    fn bad_option_sets_are_refused() {
        const TWO_CLASSES: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: PASCAL_A,
                },
                KernelOption {
                    id: "same",
                    class: GpuClass::Volta,
                    entry: PASCAL_B,
                },
            ],
            headers: &[COMMON],
        };
        const BAD_ID: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[KernelOption {
                id: "Tile-64",
                class: GpuClass::Pascal,
                entry: PASCAL_A,
            }],
            headers: &[COMMON],
        };
        const EMPTY_ID: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[KernelOption {
                id: "",
                class: GpuClass::Pascal,
                entry: PASCAL_A,
            }],
            headers: &[COMMON],
        };
        const DUPLICATE: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: PASCAL_A,
                },
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: PASCAL_B,
                },
            ],
            headers: &[COMMON],
        };
        const MISSING_HEADER: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[KernelOption {
                id: "needs_math",
                class: GpuClass::Pascal,
                entry: NEW,
            }],
            headers: &[COMMON],
        };
        for sources in [BAD_ID, EMPTY_ID, DUPLICATE, MISSING_HEADER] {
            assert!(sources.validate().is_err());
        }
        // The same id in two classes is fine.
        assert!(TWO_CLASSES.validate().is_ok());
    }

    #[test]
    fn results_within_two_percent_keep_the_earlier_listed_option() {
        // tile_64x64 is listed first.
        let close = [
            bench("tile_64x64", "pascal", 2.0, Some(1e-6)),
            bench("tile_128x64", "pascal", 1.97, Some(1e-6)),
        ];
        assert_eq!(pick(&close), Some("tile_64x64"), "1.5% faster is a tie");
        let clear = [
            bench("tile_64x64", "pascal", 2.0, Some(1e-6)),
            bench("tile_128x64", "pascal", 1.9, Some(1e-6)),
        ];
        assert_eq!(pick(&clear), Some("tile_128x64"), "5% faster wins");
        let swapped = [
            bench("tile_128x64", "pascal", 1.97, Some(1e-6)),
            bench("tile_64x64", "pascal", 2.0, Some(1e-6)),
        ];
        assert_eq!(
            pick(&swapped),
            Some("tile_64x64"),
            "listing order, not result order"
        );
    }

    #[test]
    fn selection_refuses_a_set_with_a_duplicate_or_bad_id() {
        const DUPLICATE: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: PASCAL_A,
                },
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: PASCAL_B,
                },
            ],
            headers: &[COMMON],
        };
        const BAD_ID: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, OLD)],
            options: &[KernelOption {
                id: "Tile-64",
                class: GpuClass::Pascal,
                entry: PASCAL_A,
            }],
            headers: &[COMMON],
        };
        for sources in [DUPLICATE, BAD_ID] {
            assert!(
                sources
                    .select(GpuClass::Pascal, "gemm_f32", &[1], &[], 1e-4)
                    .is_err()
            );
            assert!(sources.check_option_ids().is_err());
        }
        assert!(WITH_OPTIONS.check_option_ids().is_ok());
    }
}
