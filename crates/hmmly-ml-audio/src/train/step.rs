//! What every trainer does alike around its own gradient: how the chunks of
//! a batch are weighted, the finite check, the clipping, the fp16 loss scale
//! and running a step again when it overflows.

use hmmly_ml_ops::clip_factor;

use super::{Chunk, MAX_GRADIENT_NORM, TrainError};

/// The fp16 loss scale a trainer starts with, and the most it grows to.
const LOSS_SCALE: (f32, f32) = (1024.0, 32768.0);

/// Steps without an overflow after which the loss scale doubles.
const GROW_AFTER: u32 = 1000;

/// What a trainer multiplies the loss by, so that small gradients keep their
/// digits. Only fp16 has too narrow an exponent without it, whether the
/// numbers are stored in it or only multiplied in it; it then falls when a
/// gradient overflows and rises again after a run of steps without. Every
/// other format keeps 1.
#[derive(Debug)]
pub struct LossScale {
    scale: f32,
    most: f32,
    clean: u32,
}

impl LossScale {
    /// The scale of a new run; `fp16` if any number on the way is in it.
    #[must_use]
    pub fn new(fp16: bool) -> Self {
        let (scale, most) = if fp16 { LOSS_SCALE } else { (1.0, 1.0) };
        Self {
            scale,
            most,
            clean: 0,
        }
    }

    /// Takes a step: `attempt` computes the gradient with the given scale and
    /// updates, or returns `None` with nothing changed if the gradient is not
    /// finite. It is then run again with half the scale.
    ///
    /// # Errors
    /// [`TrainError::Diverged`] if the gradient is not finite unscaled, or
    /// what `attempt` fails with.
    pub async fn step<T>(
        &mut self,
        mut attempt: impl AsyncFnMut(f32) -> Result<Option<T>, TrainError>,
    ) -> Result<T, TrainError> {
        loop {
            if let Some(done) = attempt(self.scale).await? {
                self.clean += 1;
                if self.clean >= GROW_AFTER && self.scale < self.most {
                    self.scale *= 2.0;
                    self.clean = 0;
                }
                return Ok(done);
            }
            self.clean = 0;
            if self.scale <= 1.0 {
                return Err(TrainError::Diverged);
            }
            self.scale /= 2.0;
        }
    }
}

/// How many frames of a chunk count.
#[must_use]
pub fn counted(chunk: &Chunk<'_>) -> usize {
    chunk.example.mask.iter().filter(|&&m| m).count()
}

/// The share of a chunk's mean loss in its batch's: the batch's loss is the
/// mean over every counted frame of every chunk.
///
/// # Errors
/// [`TrainError::Data`] for an empty batch.
pub fn batch_weights(chunks: &[Chunk<'_>]) -> Result<Vec<f32>, TrainError> {
    if chunks.is_empty() {
        return Err(TrainError::Data("an empty batch"));
    }
    let total: usize = chunks.iter().map(counted).sum();
    #[expect(clippy::cast_precision_loss, reason = "a batch's few thousand frames")]
    let weight = |chunk| counted(chunk) as f32 / total.max(1) as f32;
    Ok(chunks.iter().map(weight).collect())
}

/// What the scaled gradient of a batch is multiplied by before the update, so
/// that it is unscaled and clipped to [`MAX_GRADIENT_NORM`]; `None` if the
/// gradient is not finite.
///
/// # Errors
/// [`TrainError::Diverged`] if a loss is not finite.
pub fn update_factor(
    mut losses: impl Iterator<Item = f32>,
    scaled_norm: f32,
    scale: f32,
) -> Result<Option<f32>, TrainError> {
    if !losses.all(f32::is_finite) {
        return Err(TrainError::Diverged);
    }
    let norm = scaled_norm / scale;
    Ok(norm
        .is_finite()
        .then(|| clip_factor(norm, MAX_GRADIENT_NORM) / scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs one step that overflows above `limit`, and returns the scale it
    /// went through with.
    fn run(scale: &mut LossScale, limit: f32) -> Result<f32, TrainError> {
        pollster::block_on(scale.step(async |s| Ok((s <= limit).then_some(s))))
    }

    #[test]
    fn the_fp16_loss_scale_falls_on_overflow_and_grows_back() {
        let mut scale = LossScale::new(true);
        assert!((run(&mut scale, 600.0).unwrap() - 512.0).abs() < f32::EPSILON);
        for _ in 1..GROW_AFTER {
            run(&mut scale, 1e9).unwrap();
        }
        assert!((run(&mut scale, 1e9).unwrap() - 1024.0).abs() < f32::EPSILON);
        assert!((run(&mut scale, 1.0).unwrap() - 1.0).abs() < f32::EPSILON);
        assert!(matches!(run(&mut scale, 0.5), Err(TrainError::Diverged)));
    }

    #[test]
    fn other_formats_are_not_scaled_or_run_again() {
        let mut scale = LossScale::new(false);
        for _ in 0..=GROW_AFTER {
            assert!((run(&mut scale, 1.0).unwrap() - 1.0).abs() < f32::EPSILON);
        }
        assert!(matches!(run(&mut scale, 0.5), Err(TrainError::Diverged)));
    }

    #[test]
    fn a_gradient_is_unscaled_and_clipped() {
        let factor = |norm, scale| update_factor([1.0].into_iter(), norm, scale).unwrap();
        assert!((factor(0.5 * 1024.0, 1024.0).unwrap() * 1024.0 - 1.0).abs() < 1e-6);
        assert!((factor(4.0, 1.0).unwrap() - 0.25).abs() < 1e-6);
        assert_eq!(factor(f32::INFINITY, 1.0), None);
        assert!(update_factor([f32::NAN].into_iter(), 1.0, 1.0).is_err());
    }
}
