//! The sizes of every dispatch, computed and checked before anything runs.
//! Each function refuses buffers too short for every element the kernel of
//! the same name indexes. Lengths count `f32` values.

use hmmly_compute::ComputeError;

/// Threads of one workgroup, as the kernels declare.
const BLOCK: usize = 64;
/// Most workgroups one dispatch may have in a WebGPU default device.
const MAX_GROUPS: usize = 65_535;

fn refused(why: &str) -> ComputeError {
    ComputeError::Unsupported(format!("dispatch refused: {why}"))
}

fn int(value: usize) -> Result<u32, ComputeError> {
    u32::try_from(value).map_err(|_| refused("a size is too large"))
}

fn holds(len: usize, factors: &[usize]) -> Result<usize, ComputeError> {
    let needed = factors
        .iter()
        .try_fold(1usize, |n, &f| n.checked_mul(f))
        .ok_or_else(|| refused("a size overflows"))?;
    if len < needed {
        return Err(refused("a buffer is too short"));
    }
    Ok(needed)
}

fn groups(threads: usize) -> Result<u32, ComputeError> {
    let groups = threads.div_ceil(BLOCK);
    if threads == 0 || groups > MAX_GROUPS {
        return Err(refused("no threads, or too many for one dispatch"));
    }
    int(groups)
}

/// `sum` is `[bins]`, `frames` is `[count, bins]`.
pub(crate) fn mean_add(
    [sum, frames]: [usize; 2],
    count: usize,
    bins: usize,
) -> Result<u32, ComputeError> {
    holds(sum, &[bins])?;
    holds(frames, &[count, bins])?;
    groups(bins)
}

/// `out` is `[pairs, bins]`, `frames` is `[pairs, 2, bins]`.
pub(crate) fn transitions(
    [out, frames]: [usize; 2],
    pairs: usize,
    bins: usize,
) -> Result<u32, ComputeError> {
    holds(out, &[pairs, bins])?;
    holds(frames, &[pairs, 2, bins])?;
    groups(pairs)
}

/// `out` is `[count, bins]`, `mean` is `[bins]` and `transitions` is
/// `[rows, bins]`, read only if there are rows.
pub(crate) fn spectra(
    [out, mean, transitions]: [usize; 3],
    count: usize,
    bins: usize,
    rows: usize,
) -> Result<u32, ComputeError> {
    let threads = holds(out, &[count, bins])?;
    holds(mean, &[bins])?;
    holds(transitions, &[rows, bins])?;
    int(threads)?;
    groups(count * bins)
}

/// The frames that overlap the samples `[start, start + count)` of a song of
/// `frames` frames, as `(first, how many)`.
pub(crate) fn overlapping(
    start: usize,
    count: usize,
    [frames, nfft, hop]: [usize; 3],
) -> Result<(usize, usize), ComputeError> {
    let total = frames
        .checked_mul(hop)
        .and_then(|n| n.checked_add(nfft))
        .ok_or_else(|| refused("a size overflows"))?;
    int(total)?;
    let end = start.checked_add(count).filter(|&end| end <= total);
    let (Some(end), true) = (end, frames > 0 && hop > 0 && count > 0) else {
        return Err(refused("samples past the end"));
    };
    let first = (start + 1).saturating_sub(nfft) / hop;
    let last = ((end - 1) / hop).min(frames - 1);
    // The last samples may lie past every window: one frame is still bound.
    let first = first.min(last);
    Ok((first, last - first + 1))
}

/// `audio` is `[count]` and `spectra` is `[window, bins]`, the frames
/// [`overlapping`] names.
pub(crate) fn synthesis(
    [audio, spectra]: [usize; 2],
    count: usize,
    window: usize,
    bins: usize,
) -> Result<u32, ComputeError> {
    holds(audio, &[count])?;
    holds(spectra, &[window, bins])?;
    groups(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_buffers_and_oversized_dispatches_are_refused() {
        assert!(mean_add([129, 258], 2, 129).is_ok());
        assert!(mean_add([129, 257], 2, 129).is_err());
        assert!(mean_add([128, 258], 2, 129).is_err());
        assert!(transitions([129, 258], 1, 129).is_ok());
        assert!(transitions([129, 257], 1, 129).is_err());
        assert!(spectra([1032, 129, 1], 8, 129, 0).is_ok());
        assert!(spectra([1032, 129, 128], 8, 129, 1).is_err());
        assert!(spectra([MAX_GROUPS * BLOCK * 2, 2, 0], MAX_GROUPS * BLOCK, 2, 0).is_err());
        assert!(synthesis([100, 1032], 100, 8, 129).is_ok());
        assert!(synthesis([99, 1032], 100, 8, 129).is_err());
        assert!(synthesis([100, 1031], 100, 8, 129).is_err());
    }

    #[test]
    fn the_overlapping_frames_cover_every_window_of_the_samples() {
        let song = [8, 256, 64];
        assert_eq!(overlapping(0, 64, song).unwrap(), (0, 1));
        // As the kernel counts, one frame too many at a window's edge.
        assert_eq!(overlapping(256, 64, song).unwrap(), (0, 5));
        assert_eq!(overlapping(320, 64, song).unwrap(), (1, 5));
        assert_eq!(overlapping(0, 768, song).unwrap(), (0, 8));
        assert_eq!(overlapping(767, 1, song).unwrap(), (7, 1));
        assert!(overlapping(700, 69, song).is_err());
    }
}
