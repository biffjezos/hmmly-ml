//! Native CUDA device lifecycle.
//!
//! This crate owns CUDA context creation and NVRTC module loading. It holds
//! no model-specific kernels: runtimes ship their own and compile them here.
//! Kernels are chosen per GPU generation: a plugin embeds one default entry
//! file per [`GpuClass`] plus shared headers ([`KernelSources`]), and
//! [`CudaRuntime::compile_kernels`] compiles the entry for the device's class
//! against its exact compute capability. One build serves every NVIDIA card.
//!
//! A plugin may also list several candidate entry files for a class
//! ([`KernelOption`]). Each option belongs to exactly one class: a newer
//! class does not inherit an older class's options and gets its default
//! entry. [`KernelSources::select`] picks one from stored benchmark results
//! for one shape (lowest median among results that match the reference; a
//! later-listed option must be more than 2% faster to replace an earlier
//! one); [`KernelSources::chosen_option`] picks the one option to use across
//! all measured shapes (the option that wins the most shapes; providers that
//! are not kernel sources of the set, such as cuBLAS, are passed as
//! `external` ids). With no usable
//! result the default is used. [`CudaRuntime::compile_selected`] compiles
//! the choice.
//!
//! Seeded from scriptonait's `hmmly-compute-cuda` (ee412d26). Differences:
//! the device reports its data types (`dtypes`), and nothing here ever falls
//! back to another backend.

mod buffer;
mod class;
mod detect;
mod launch;
mod source;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaModule, CudaStream};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use hmmly_compute::{ComputeBackend, ComputeDevice, ComputeError, DType, DeviceInfo};

pub use class::{GpuClass, arch_option};
pub use detect::detect;
pub use launch::{Grid, launched};
pub use source::{KernelOption, KernelSources, Selection, SourceFile, TIE_MARGIN};

/// A plugin's kernels compiled for one device.
pub struct CompiledKernels {
    /// The loaded module.
    pub module: Arc<CudaModule>,
    /// The device's class.
    pub class: GpuClass,
    /// The class whose entry file was used: the device's own, or the nearest
    /// older one when the plugin has no entry for it.
    pub entry_class: GpuClass,
}

/// Runs `call`, turning a panic into [`ComputeError::Initialization`].
///
/// With dynamic loading, cudarc panics on first use when the CUDA, NVRTC or
/// cuBLAS shared library is absent. A host without NVIDIA drivers must get an
/// error, never a crash and never a silent fallback. This relies on
/// unwinding: no workspace profile sets `panic = "abort"`.
pub fn guarded<T>(what: &str, call: impl FnOnce() -> T) -> Result<T, ComputeError> {
    catch_unwind(AssertUnwindSafe(call)).map_err(|_| {
        ComputeError::Initialization(format!(
            "{what}: the CUDA shared library could not be loaded"
        ))
    })
}

/// The number of CUDA devices the driver reports.
///
/// # Errors
/// [`ComputeError::Initialization`] if there is no driver or it refuses.
pub fn device_count() -> Result<u32, ComputeError> {
    let count = guarded("CUDA driver", || {
        CudaContext::device_count().map_err(|error| error.to_string())
    })?
    .map_err(ComputeError::Initialization)?;
    u32::try_from(count).map_err(|_| ComputeError::Initialization("invalid device count".into()))
}

/// Compiles `sources` for `class` to PTX for compute capability
/// `major.minor`. Needs only NVRTC, not a device, so a build host can check
/// every class.
pub fn compile_ptx_for(
    sources: &KernelSources,
    class: GpuClass,
    (major, minor): (i32, i32),
) -> Result<(Ptx, GpuClass), ComputeError> {
    let (entry_class, entry) = sources.entry_for(class)?;
    let text = sources.resolve(class)?;
    compile_text(text, entry, entry_class, (major, minor))
}

/// Compiles each of `sources` for every class, its default entry and every
/// option. Needs only NVRTC, not a
/// device: it is how a kernel crate checks its CUDA where there is no card.
///
/// # Errors
/// The first failure, as [`compile_ptx_for`].
pub fn check_every_class(sources: &[KernelSources]) -> Result<(), ComputeError> {
    for set in sources {
        for class in GpuClass::ALL {
            compile_ptx_for(set, class, class.base_capability())?;
            for option in set.options_for(class) {
                let id = Some(option.id);
                compile_ptx_for_option(set, class, class.base_capability(), id)?;
            }
        }
    }
    Ok(())
}

/// Compiles the chosen candidate (see [`KernelSources::select`]) of `class`
/// for compute capability `major.minor`, or the class's default entry when
/// `option` is `None`.
///
/// The returned class is exactly `class` for an option: options are never
/// inherited, unlike the default path, which can fall back to an older
/// class's entry. A set with a bad or duplicate option id is refused before
/// NVRTC is called.
pub fn compile_ptx_for_option(
    sources: &KernelSources,
    class: GpuClass,
    capability: (i32, i32),
    option: Option<&str>,
) -> Result<(Ptx, GpuClass), ComputeError> {
    sources.check_option_ids()?;
    let Some(id) = option else {
        return compile_ptx_for(sources, class, capability);
    };
    let entry = sources
        .option(class, id)
        .ok_or_else(|| {
            ComputeError::Unsupported(format!(
                "no kernel option {id:?} for the {} class",
                class.name()
            ))
        })?
        .entry;
    let text = sources.resolve_option(class, id)?;
    compile_text(text, entry, class, capability)
}

fn compile_text(
    text: String,
    entry: SourceFile,
    entry_class: GpuClass,
    (major, minor): (i32, i32),
) -> Result<(Ptx, GpuClass), ComputeError> {
    let options = CompileOptions {
        options: vec![arch_option(major, minor)],
        name: Some(entry.name.to_string()),
        ..Default::default()
    };
    let ptx = guarded("NVRTC", || compile_ptx_with_opts(text, options))?.map_err(|error| {
        ComputeError::Compilation(format!("{} for sm_{major}{minor}: {error}", entry.name))
    })?;
    Ok((ptx, entry_class))
}

/// The data types a CUDA device of `capability` computes with: f32 from
/// Pascal (`sm_60`), f16 from Volta (`sm_70`), bf16 from Ampere (`sm_80`).
/// Older cards get an empty list (they are refused by [`CudaRuntime::class`]),
/// so `check_device` fails closed for them.
#[must_use]
pub fn dtypes_for(capability: (i32, i32)) -> Vec<DType> {
    if capability.0 < 6 {
        return Vec::new();
    }
    let mut dtypes = vec![DType::F32];
    if capability.0 >= 7 {
        dtypes.push(DType::F16);
    }
    if capability.0 >= 8 {
        dtypes.push(DType::Bf16);
    }
    dtypes
}

/// One initialized CUDA device. Keep this value inside the process's
/// single-owner executor; model runtimes borrow its context and stream.
pub struct CudaRuntime {
    context: Arc<CudaContext>,
    info: DeviceInfo,
    capability: (i32, i32),
    dtypes: Vec<DType>,
}

impl CudaRuntime {
    /// Opens the requested CUDA ordinal. There is deliberately no CPU or
    /// wgpu fallback: failure means the requested CUDA runtime is unusable.
    pub fn new(ordinal: u32) -> Result<Self, ComputeError> {
        let init =
            |error: cudarc::driver::DriverError| ComputeError::Initialization(error.to_string());
        let context =
            guarded("CUDA driver", || CudaContext::new(ordinal as usize))?.map_err(init)?;
        let capability = context.compute_capability().map_err(init)?;
        let name = context
            .name()
            .unwrap_or_else(|_| format!("NVIDIA CUDA device {ordinal}"));
        let total_memory_bytes = context
            .total_mem()
            .ok()
            .and_then(|bytes| u64::try_from(bytes).ok());
        Ok(Self {
            context,
            info: DeviceInfo {
                backend: ComputeBackend::Cuda,
                ordinal,
                name,
                total_memory_bytes,
            },
            capability,
            dtypes: dtypes_for(capability),
        })
    }

    /// The runtime/executor owns this context. Model adapters may retain an
    /// `Arc` clone, but must not create another context for the same executor.
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// The context's default stream.
    #[must_use]
    pub fn default_stream(&self) -> Arc<CudaStream> {
        self.context.default_stream()
    }

    /// The device's compute capability, `(major, minor)`.
    #[must_use]
    pub fn capability(&self) -> (i32, i32) {
        self.capability
    }

    /// The device's kernel class, or an error for a card older than Pascal.
    pub fn class(&self) -> Result<GpuClass, ComputeError> {
        let (major, minor) = self.capability;
        GpuClass::from_compute_capability(major, minor).ok_or_else(|| {
            ComputeError::Unsupported(format!(
                "{} is sm_{major}{minor}; Pascal (sm_60) or newer is required",
                self.info.name
            ))
        })
    }

    /// Compiles the entry for this device's class against its exact compute
    /// capability and loads it.
    pub fn compile_kernels(
        &self,
        sources: &KernelSources,
    ) -> Result<CompiledKernels, ComputeError> {
        self.compile_selected(sources, None)
    }

    /// Like [`Self::compile_kernels`], but compiles candidate `option` of
    /// this device's class (see [`KernelSources::select`]); `None` is the
    /// class's default entry.
    pub fn compile_selected(
        &self,
        sources: &KernelSources,
        option: Option<&str>,
    ) -> Result<CompiledKernels, ComputeError> {
        let class = self.class()?;
        let (ptx, entry_class) = compile_ptx_for_option(sources, class, self.capability, option)?;
        let module = self
            .context
            .load_module(ptx)
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        Ok(CompiledKernels {
            module,
            class,
            entry_class,
        })
    }
}

impl ComputeDevice for CudaRuntime {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtypes_follow_the_compute_capability() {
        assert_eq!(dtypes_for((5, 2)), []);
        assert_eq!(dtypes_for((6, 1)), [DType::F32]);
        assert_eq!(dtypes_for((7, 5)), [DType::F32, DType::F16]);
        assert_eq!(dtypes_for((8, 6)), [DType::F32, DType::F16, DType::Bf16]);
        assert_eq!(dtypes_for((12, 0)), [DType::F32, DType::F16, DType::Bf16]);
    }

    #[test]
    fn a_duplicate_option_id_is_refused_before_nvrtc() {
        const A: SourceFile = SourceFile {
            name: "a.cu",
            text: "int a;",
        };
        const B: SourceFile = SourceFile {
            name: "b.cu",
            text: "int b;",
        };
        const DUPLICATE: KernelSources = KernelSources {
            entries: &[(GpuClass::Pascal, A)],
            options: &[
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: A,
                },
                KernelOption {
                    id: "same",
                    class: GpuClass::Pascal,
                    entry: B,
                },
            ],
            headers: &[],
        };
        for option in [Some("same"), None] {
            let refused = compile_ptx_for_option(&DUPLICATE, GpuClass::Pascal, (6, 1), option);
            assert!(
                matches!(&refused, Err(ComputeError::Unsupported(m)) if m.contains("duplicate")),
                "refused as a bad set, not as a compile or a loader error"
            );
        }
    }

    #[test]
    fn a_panic_in_the_library_loader_becomes_an_initialization_error() {
        let result: Result<(), _> = guarded("CUDA driver", || panic!("no libcuda"));
        assert!(matches!(result, Err(ComputeError::Initialization(_))));
    }

    #[test]
    fn a_normal_result_passes_through_the_guard() {
        assert_eq!(guarded("CUDA driver", || 7).unwrap(), 7);
    }

    /// Requires an NVIDIA driver/device; kept opt-in for ordinary CI.
    #[test]
    #[ignore = "requires a CUDA-capable host"]
    fn opens_cuda_device_and_compiles_nvrtc_module() {
        const SMOKE: SourceFile = SourceFile {
            name: "smoke.cu",
            text: r#"extern "C" __global__ void hmmly_cuda_smoke(float *x) { x[0] = 1.0f; }"#,
        };
        let runtime = CudaRuntime::new(0).expect("CUDA device 0");
        let sources = KernelSources {
            entries: &[(GpuClass::Pascal, SMOKE)],
            options: &[],
            headers: &[],
        };
        let compiled = runtime
            .compile_kernels(&sources)
            .expect("NVRTC compilation and module load");
        assert!(compiled.module.load_function("hmmly_cuda_smoke").is_ok());
    }
}
