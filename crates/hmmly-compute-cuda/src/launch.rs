//! What launching a kernel needs, shared by the kernel crates. The launch
//! itself is `unsafe` and stays in the crate that holds the kernel, next to
//! the contract that makes it sound.

use cudarc::driver::{DriverError, LaunchConfig};
use hmmly_compute::ComputeError;

/// Grid and block of one launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// The blocks in each direction.
    pub grid: (u32, u32, u32),
    /// The threads of one block in each direction.
    pub block: (u32, u32, u32),
}

impl Grid {
    /// The launch of this grid, with no shared memory beyond what the kernel
    /// declares itself.
    #[must_use]
    pub fn config(self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: self.grid,
            block_dim: self.block,
            shared_mem_bytes: 0,
        }
    }
}

/// The result of a launch, as a compute error.
///
/// # Errors
/// [`ComputeError::Launch`] with the driver's reason.
pub fn launched<T>(result: Result<T, DriverError>) -> Result<(), ComputeError> {
    result
        .map(drop)
        .map_err(|error| ComputeError::Launch(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_keeps_its_grid_and_asks_for_no_shared_memory() {
        let config = Grid {
            grid: (2, 3, 1),
            block: (256, 1, 1),
        }
        .config();
        assert_eq!(config.grid_dim, (2, 3, 1));
        assert_eq!(config.block_dim, (256, 1, 1));
        assert_eq!(config.shared_mem_bytes, 0);
    }
}
