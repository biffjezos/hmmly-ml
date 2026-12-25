//! A step over several cards, the same for every GPU: chunk `i` on card `i`,
//! the gradients summed on the host, and the same update on every card. A
//! card that fails fails the step; none is left out or replaced.

use crate::config::GeneratorConfig;

use super::{Chunk, LossScale, TrainEngine, TrainError, batch_weights, check_chunk, update_factor};

/// The cards of a trainer, each holding the whole model and optimizer state.
#[expect(
    async_fn_in_trait,
    reason = "a browser's futures are not Send, so the trait does not ask for it"
)]
pub trait Cards {
    /// How many there are.
    fn count(&self) -> usize;

    /// The model they train.
    fn model_config(&self) -> &GeneratorConfig;

    /// Fills the gradient of card `i` with that of `chunks[i]`, all cards at
    /// once, and returns each chunk's loss and next state.
    ///
    /// # Errors
    /// [`TrainError`] if a card failed.
    async fn gradients(
        &mut self,
        chunks: &[Chunk<'_>],
        weights: &[f32],
        scale: f32,
    ) -> Result<Vec<(f32, Vec<f32>)>, TrainError>;

    /// The gradient of card `card`, in an order every card shares.
    ///
    /// # Errors
    /// [`TrainError`] if it cannot be read.
    async fn read_gradient(&mut self, card: usize) -> Result<Vec<f32>, TrainError>;

    /// Gives every card the gradient `sum`.
    ///
    /// # Errors
    /// [`TrainError`] if a card failed.
    async fn write_gradient(&mut self, sum: &[f32]) -> Result<(), TrainError>;

    /// The norm of the first card's gradient.
    ///
    /// # Errors
    /// [`TrainError`] if the card failed.
    async fn norm(&mut self) -> Result<f32, TrainError>;

    /// Updates every card's weights with its gradient times `factor`.
    ///
    /// # Errors
    /// [`TrainError`] if a card failed; the cards may then differ.
    async fn update(&mut self, factor: f32, learning_rate: f32) -> Result<(), TrainError>;
}

/// A trainer that can tell whether its cards still hold the same.
#[expect(
    async_fn_in_trait,
    reason = "a browser's futures are not Send, so the trait does not ask for it"
)]
pub trait Replicated: TrainEngine {
    /// Whether every card holds bit for bit the same weights and moments.
    ///
    /// # Errors
    /// [`TrainError`] if they cannot be read.
    async fn replicas_match(&mut self) -> Result<bool, TrainError>;
}

/// One step of `cards` on a batch of at most one chunk per card. `broken` is
/// set if the update failed.
///
/// # Errors
/// [`TrainError`] if the batch does not fit, the gradient is not finite or a
/// card failed.
pub async fn step_cards(
    cards: &mut impl Cards,
    chunks: &[Chunk<'_>],
    scale: &mut LossScale,
    broken: &mut bool,
    learning_rate: f32,
) -> Result<Vec<(f32, Vec<f32>)>, TrainError> {
    let weights = batch_weights(chunks)?;
    if chunks.len() > cards.count() {
        return Err(TrainError::Data("more chunks than cards"));
    }
    for chunk in chunks {
        check_chunk(chunk, cards.model_config())?;
    }
    scale
        .step(async |scale| {
            let outcomes = cards.gradients(chunks, &weights, scale).await?;
            if cards.count() > 1 {
                let mut sum = cards.read_gradient(0).await?;
                for card in 1..chunks.len() {
                    let gradient = cards.read_gradient(card).await?;
                    for (sum, value) in sum.iter_mut().zip(gradient) {
                        *sum += value;
                    }
                }
                cards.write_gradient(&sum).await?;
            }
            let norm = cards.norm().await?;
            let losses = outcomes.iter().map(|&(loss, _)| loss);
            let Some(factor) = update_factor(losses, norm, scale)? else {
                return Ok(None);
            };
            // A step that ends early, in whatever way, leaves this set.
            *broken = true;
            cards.update(factor, learning_rate).await?;
            *broken = false;
            Ok(Some(outcomes))
        })
        .await
}
