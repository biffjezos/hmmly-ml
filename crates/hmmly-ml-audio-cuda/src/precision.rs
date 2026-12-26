//! The model's format and the products the cards offer agree.

use hmmly_compute::{BackendCaps, ComputeBackend, DType, DeviceInfo, DeviceReport, Role};
use hmmly_compute_cuda::dtypes_for;
use hmmly_ml_audio::config::Precision;

use hmmly_ml_cuda::Matmul;

/// The format of a new model is the one the fastest product takes.
#[test]
fn a_new_model_has_the_format_of_the_best_product() {
    // Pascal, Volta, Turing, Ampere.
    for capability in [(6, 1), (7, 0), (7, 5), (8, 0)] {
        let dtypes = dtypes_for(capability);
        let caps = BackendCaps {
            backend: ComputeBackend::Cuda,
            train: Role::supported(dtypes.clone()),
            infer: Role::supported(dtypes.clone()),
            devices: vec![DeviceReport {
                info: DeviceInfo {
                    backend: ComputeBackend::Cuda,
                    ordinal: 0,
                    name: "card".to_owned(),
                    total_memory_bytes: None,
                },
                adapter: None,
                limits: None,
                features: Vec::new(),
                dtypes: dtypes.clone(),
                compute_class: None,
            }],
            compute_class: None,
        };
        let precision = Precision::for_new_model(&caps, &[0]).unwrap();
        let best = Matmul::offered(true, &dtypes).pop().unwrap();
        assert_eq!(
            precision.dtype(),
            best.half_format().unwrap_or(DType::F32),
            "{capability:?}"
        );
    }
}
