//! Multi-file CUDA sources, resolved to one translation unit for NVRTC.
//!
//! A model plugin ships one entry file per [`GpuClass`] and a set of shared
//! headers. Entry files pull in headers with `#include "name.cuh"`; this
//! module expands those includes from the embedded set, each header at most
//! once, so no file-system include path is needed at run time.

use std::collections::HashSet;
use std::fmt::Write as _;

use hmmly_compute::ComputeError;

use crate::class::GpuClass;

/// A named piece of CUDA source text.
#[derive(Debug, Clone, Copy)]
pub struct SourceFile {
    /// File name, as used in `#include "name"` and in diagnostics.
    pub name: &'static str,
    /// File contents.
    pub text: &'static str,
}

/// A plugin's kernels: one entry per class it supports and the headers they
/// include. A class with no entry of its own uses the nearest older class's.
#[derive(Debug, Clone, Copy)]
pub struct KernelSources {
    /// One entry file per supported class.
    pub entries: &'static [(GpuClass, SourceFile)],
    /// Shared headers the entries include.
    pub headers: &'static [SourceFile],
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

    /// The single translation unit NVRTC compiles for `class`.
    pub fn resolve(&self, class: GpuClass) -> Result<String, ComputeError> {
        let (_, entry) = self.entry_for(class)?;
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
}
