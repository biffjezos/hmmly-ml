//! NVIDIA GPU generations, as far as kernel selection is concerned.

/// One kernel class per NVIDIA architecture generation. A device is mapped to
/// the newest class its compute capability reaches, so a card newer than any
/// class listed here runs the newest class's kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuClass {
    /// `sm_60`, `sm_61`: GTX 10-series, P100. FP32 only.
    Pascal,
    /// `sm_70`, `sm_72`: V100. First tensor cores (FP16).
    Volta,
    /// `sm_75`: RTX 20-series, T4.
    Turing,
    /// `sm_80`, `sm_86`, `sm_87`: A100, RTX 30-series, A-series workstation cards.
    /// BF16/TF32 tensor cores, asynchronous global-to-shared copies.
    Ampere,
    /// `sm_89`: RTX 40-series, L4, L40.
    Ada,
    /// `sm_90`: H100, H200.
    Hopper,
    /// `sm_100` and newer: B200, RTX 50-series.
    Blackwell,
}

impl GpuClass {
    /// Every class, oldest first.
    pub const ALL: [GpuClass; 7] = [
        GpuClass::Pascal,
        GpuClass::Volta,
        GpuClass::Turing,
        GpuClass::Ampere,
        GpuClass::Ada,
        GpuClass::Hopper,
        GpuClass::Blackwell,
    ];

    /// The class for a compute capability, or `None` for a card older than
    /// Pascal, which the kernels do not support.
    #[must_use]
    pub fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
        Some(match (major, minor) {
            (6, _) => Self::Pascal,
            (7, 0..=4) => Self::Volta,
            (7, _) => Self::Turing,
            (8, 9..) => Self::Ada,
            (8, _) => Self::Ampere,
            (9, _) => Self::Hopper,
            (10.., _) => Self::Blackwell,
            _ => return None,
        })
    }

    /// The lowest compute capability in this class: what a kernel set built
    /// for the class as a whole is compiled against.
    #[must_use]
    pub fn base_capability(self) -> (i32, i32) {
        match self {
            Self::Pascal => (6, 0),
            Self::Volta => (7, 0),
            Self::Turing => (7, 5),
            Self::Ampere => (8, 0),
            Self::Ada => (8, 9),
            Self::Hopper => (9, 0),
            Self::Blackwell => (10, 0),
        }
    }

    /// The lower-case class name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Pascal => "pascal",
            Self::Volta => "volta",
            Self::Turing => "turing",
            Self::Ampere => "ampere",
            Self::Ada => "ada",
            Self::Hopper => "hopper",
            Self::Blackwell => "blackwell",
        }
    }
}

/// The NVRTC architecture option for a compute capability.
#[must_use]
pub fn arch_option(major: i32, minor: i32) -> String {
    format!("--gpu-architecture=compute_{major}{minor}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_capabilities_to_classes() {
        let cases = [
            ((5, 2), None),
            ((6, 1), Some(GpuClass::Pascal)),
            ((7, 0), Some(GpuClass::Volta)),
            ((7, 5), Some(GpuClass::Turing)),
            ((8, 0), Some(GpuClass::Ampere)),
            ((8, 6), Some(GpuClass::Ampere)),
            ((8, 9), Some(GpuClass::Ada)),
            ((9, 0), Some(GpuClass::Hopper)),
            ((10, 0), Some(GpuClass::Blackwell)),
            ((12, 0), Some(GpuClass::Blackwell)),
        ];
        for ((major, minor), class) in cases {
            assert_eq!(
                GpuClass::from_compute_capability(major, minor),
                class,
                "sm_{major}{minor}"
            );
        }
    }

    #[test]
    fn every_class_maps_back_from_its_base_capability() {
        for class in GpuClass::ALL {
            let (major, minor) = class.base_capability();
            assert_eq!(GpuClass::from_compute_capability(major, minor), Some(class));
        }
    }
}
