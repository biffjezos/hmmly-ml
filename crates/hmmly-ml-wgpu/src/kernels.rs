//! The dispatches of the shared kernels: each checks its sizes, splits the
//! work where it can and binds its buffers as the kernel declares them.

use hmmly_compute::ComputeError;
use hmmly_ml_ops::rope_apply_at;

use crate::gpu::{ELEMENTS_PER_DISPATCH, Gpu, Stored, Values, padded, params, pieces, words};
use crate::shape;

/// Elements one partial sum of squares covers.
pub const STRETCH: usize = 4096;

/// Cosine and sine of every position and pair of a head, for
/// [`Gpu::rope`], rotated as the reference does.
pub fn turns(positions: usize, head_dim: usize, theta: f32) -> Result<Vec<f32>, ComputeError> {
    let mut turns = [1.0, 0.0].repeat(positions * head_dim / 2);
    rope_apply_at(&mut turns, positions, 1, head_dim, theta, 0, false)
        .map_err(|error| ComputeError::Unsupported(error.to_string()))?;
    Ok(turns)
}

/// One matrix for [`Gpu::adamw`].
pub struct Update<'a> {
    /// The weights.
    pub weights: &'a Stored,
    /// Their gradient.
    pub gradient: &'a Values,
    /// The first moment.
    pub first: &'a Stored,
    /// The second moment, its square root in a half format.
    pub second: &'a Stored,
    /// The row of the file that each row of the buffers is.
    pub rows: &'a Values,
    /// Values in one of those rows.
    pub width: usize,
    /// The place of the matrix's first value in the file.
    pub start: usize,
}

impl Gpu {
    /// A kernel of the elements `[first, first + count)` of every buffer,
    /// bound in order: [`wgsl::ADD`](hmmly_ml_ops::wgsl::ADD) and the
    /// activations.
    pub fn elementwise(
        &self,
        kernel: &wgpu::ComputePipeline,
        buffers: &[&Values],
        len: usize,
    ) -> Result<(), ComputeError> {
        let lens: Vec<usize> = buffers.iter().map(|b| b.len).collect();
        let storage: Vec<(u32, &Values)> = (1..).zip(buffers.iter().copied()).collect();
        for [first, count] in pieces(len, 1, ELEMENTS_PER_DISPATCH) {
            let groups = shape::elementwise(&lens, [first, count])?;
            let p = padded(words(&[first, count])?);
            self.dispatch(kernel, &p, &storage, groups);
        }
        Ok(())
    }

    /// `x += y` over the first `len` values with the shared kernel `add`.
    pub fn add(
        &self,
        add: &wgpu::ComputePipeline,
        x: &Values,
        y: &Values,
        len: usize,
    ) -> Result<(), ComputeError> {
        self.elementwise(add, &[x, y], len)
    }

    /// The gradient `[out, ins]` of a layer's matrix, as
    /// [`Self::product`]: from the gradient `dy[rows, out]` at its output and
    /// its input `x[rows, ins]`.
    pub fn gradient_of(
        &self,
        matmul: &wgpu::ComputePipeline,
        budget: usize,
        [dy, x, gradient]: [&Values; 3],
        [out, rows, ins]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let sizes = [out, rows, ins];
        self.product(
            matmul,
            budget,
            [dy, gradient],
            (x, x.len),
            sizes,
            [true, true],
        )
    }

    /// The gradient `dx[rows, ins]` at a layer's input: `dy[rows, out]` times
    /// its matrix `w[out, ins]`.
    pub fn input_gradient(
        &self,
        matmul: &wgpu::ComputePipeline,
        budget: usize,
        dy: &Values,
        w: &Stored,
        dx: &Values,
        [rows, out, ins]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let sizes = [rows, out, ins];
        let weights = (&w.words, w.len);
        self.product(matmul, budget, [dy, dx], weights, sizes, [false, true])
    }

    /// [`wgsl::RMS_NORM`](hmmly_ml_ops::wgsl::RMS_NORM) of `x[rows, dim]`.
    pub fn rms_norm(
        &self,
        kernel: &wgpu::ComputePipeline,
        [x, y]: [&Values; 2],
        gain: &Stored,
        [rows, dim]: [usize; 2],
        eps: f32,
    ) -> Result<(), ComputeError> {
        let groups = shape::rms_norm([x.len, gain.len, y.len], [0, rows], dim)?;
        let p = params(&[0, rows, dim], eps)?;
        let storage = [(1, x), (2, &gain.words), (3, y)];
        self.dispatch(kernel, &p, &storage, groups);
        Ok(())
    }

    /// [`wgsl::RMS_NORM_BWD`](hmmly_ml_ops::wgsl::RMS_NORM_BWD).
    pub fn rms_norm_bwd(
        &self,
        kernel: &wgpu::ComputePipeline,
        [dy, x, dx, per_row]: [&Values; 4],
        gain: &Stored,
        [rows, dim]: [usize; 2],
        eps: f32,
    ) -> Result<(), ComputeError> {
        for [first, count] in pieces(rows, dim, ELEMENTS_PER_DISPATCH) {
            let lens = [dy.len, x.len, gain.len, dx.len, per_row.len];
            let groups = shape::rms_norm_bwd(lens, [first, count], dim)?;
            let p = params(&[first, count, dim], eps)?;
            let storage = [(1, dy), (2, x), (3, &gain.words), (4, dx), (5, per_row)];
            self.dispatch(kernel, &p, &storage, groups);
        }
        Ok(())
    }

    /// `y[col]`, the sum of column `col` of `x[rows, cols]`.
    pub fn sum_rows(
        &self,
        kernel: &wgpu::ComputePipeline,
        [x, y]: [&Values; 2],
        [rows, cols]: [usize; 2],
    ) -> Result<(), ComputeError> {
        let needs: [(usize, &[usize]); 2] = [(x.len, &[rows, cols]), (y.len, &[cols])];
        let groups = shape::grid(&needs, [cols, 1])?;
        let p = padded(words(&[rows, cols])?);
        self.dispatch(kernel, &p, &[(1, x), (2, y)], groups);
        Ok(())
    }

    /// Rotates `x[rows, heads, head_dim]` in place, its first row at position
    /// `past`; `turns` as [`turns`] makes them.
    pub fn rope(
        &self,
        kernel: &wgpu::ComputePipeline,
        [x, turns]: [&Values; 2],
        [rows, heads, head_dim]: [usize; 3],
        past: usize,
        inverse: bool,
    ) -> Result<(), ComputeError> {
        let groups = shape::rope([x.len, turns.len], [0, rows], [heads, head_dim], past)?;
        let p = params(&[0, rows, heads, head_dim, past, usize::from(inverse)], 0.0)?;
        self.dispatch(kernel, &p, &[(1, x), (2, turns)], groups);
        Ok(())
    }

    /// [`wgsl::CROSS_ENTROPY`](hmmly_ml_ops::wgsl::CROSS_ENTROPY), bound as
    /// it declares.
    pub fn cross_entropy(
        &self,
        kernel: &wgpu::ComputePipeline,
        [logits, targets, weights, d_logits, losses]: [&Values; 5],
        [rows, vocab]: [usize; 2],
    ) -> Result<(), ComputeError> {
        for [first, count] in pieces(rows, 3 * vocab, ELEMENTS_PER_DISPATCH) {
            let lens = [
                logits.len,
                targets.len,
                weights.len,
                d_logits.len,
                losses.len,
            ];
            let groups = shape::cross_entropy(lens, [first, count], vocab)?;
            let p = padded(words(&[first, count, vocab])?);
            let storage = [
                (1, logits),
                (2, targets),
                (3, weights),
                (4, d_logits),
                (5, losses),
            ];
            self.dispatch(kernel, &p, &storage, groups);
        }
        Ok(())
    }

    /// Leaves in `sums`, from `offset` on, the sum of squares of each stretch
    /// of [`STRETCH`] values of `x`. Returns how many there are.
    pub fn squares(
        &self,
        kernel: &wgpu::ComputePipeline,
        [x, sums]: [&Values; 2],
        offset: usize,
    ) -> Result<usize, ComputeError> {
        let blocks = x.len.div_ceil(STRETCH);
        let needs: [(usize, &[usize]); 2] = [(x.len, &[x.len]), (sums.len, &[offset + blocks])];
        let groups = shape::grid(&needs, [blocks, 1])?;
        let p = padded(words(&[blocks, STRETCH, x.len, offset])?);
        self.dispatch(kernel, &p, &[(1, x), (2, sums)], groups);
        Ok(blocks)
    }

    /// One step of [`wgsl::ADAMW`](hmmly_ml_ops::wgsl::ADAMW) on a matrix.
    /// `floats` are the rate, the factor on the gradient, the two bias
    /// corrections, beta1, beta2, epsilon and the decay.
    pub fn adamw(
        &self,
        kernel: &wgpu::ComputePipeline,
        update: &Update<'_>,
        floats: [f32; 8],
        step: u64,
    ) -> Result<(), ComputeError> {
        // The rounding's seed holds the low half of the step.
        let low = usize::try_from(step & u64::from(u32::MAX)).unwrap_or_default();
        let (weights, gradient) = (update.weights, update.gradient);
        let (first_moment, second) = (update.first, update.second);
        let per_word = crate::gpu::per_word(weights.dtype);
        let sizes = [weights.len, per_word, update.width];
        for [first, count] in pieces(weights.words.len, 1, ELEMENTS_PER_DISPATCH) {
            let groups = shape::adamw(
                [weights.words.len, first_moment.words.len, second.words.len],
                [gradient.len, update.rows.len],
                sizes,
                [first, count],
            )?;
            let mut bytes = words(&[first, count, update.start, update.width])?;
            bytes.extend(floats.iter().flat_map(|f| f.to_le_bytes()));
            bytes.extend(words(&[low, gradient.len])?);
            let storage = [
                (1, &weights.words),
                (2, gradient),
                (3, &first_moment.words),
                (4, &second.words),
                (5, update.rows),
            ];
            self.dispatch(kernel, &padded(bytes), &storage, groups);
        }
        Ok(())
    }

    /// [`wgsl::ATTENTION`](hmmly_ml_ops::wgsl::ATTENTION) of the `rows` rows
    /// after `past` cached ones, in pieces of about `budget` multiplications.
    /// With `table`, the kernel is
    /// [`wgsl::ATTENTION_CACHED`](hmmly_ml_ops::wgsl::ATTENTION_CACHED).
    pub fn attention(
        &self,
        kernel: &wgpu::ComputePipeline,
        budget: usize,
        [q, keys, values, out]: [&Values; 4],
        table: Option<&Values>,
        [rows, past]: [usize; 2],
        heads: Heads,
    ) -> Result<(), ComputeError> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            window,
        } = heads;
        let band = shape::band(window, past + rows);
        let cost = heads.saturating_mul(head_dim).saturating_mul(2 * band);
        for [first, count] in pieces(rows, cost, budget) {
            let lens = [q.len, keys.len, values.len, out.len];
            let shape = [heads, kv_heads, head_dim];
            let groups = shape::attention(lens, [first, count], past, shape)?;
            let p = words(&[first, count, past, heads, kv_heads, head_dim, window, band])?;
            let mut storage = vec![(1, q), (2, keys), (3, values), (4, out)];
            if let Some(table) = table {
                let wide: [usize; 2] = [q.len, out.len];
                let narrow = [keys.len, values.len];
                let buffers: [&[usize]; 3] = [&wide, &narrow, &[table.len]];
                shape::attention_cached(buffers, [first, count], [rows, band], shape)?;
                storage.push((5, table));
            }
            self.dispatch(kernel, &p, &storage, groups);
        }
        Ok(())
    }

    /// [`wgsl::ATTENTION_DQ_CACHED`](hmmly_ml_ops::wgsl::ATTENTION_DQ_CACHED)
    /// over `rows` rows.
    pub fn attention_dq_cached(
        &self,
        kernel: &wgpu::ComputePipeline,
        budget: usize,
        [keys, values, table, d_out, d_scores, dq]: [&Values; 6],
        rows: usize,
        heads: Heads,
    ) -> Result<(), ComputeError> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            window,
        } = heads;
        let band = shape::band(window, rows);
        let cost = heads.saturating_mul(head_dim).saturating_mul(3 * band);
        for [first, count] in pieces(rows, cost, budget) {
            let buffers: [&[usize]; 3] = [
                &[d_out.len, dq.len],
                &[keys.len, values.len],
                &[table.len, d_scores.len],
            ];
            let shape = [heads, kv_heads, head_dim];
            let groups = shape::attention_cached(buffers, [first, count], [rows, band], shape)?;
            let p = words(&[first, count, heads, kv_heads, head_dim, window, band])?;
            let storage = [
                (1, keys),
                (2, values),
                (3, table),
                (4, d_out),
                (5, d_scores),
                (6, dq),
            ];
            self.dispatch(kernel, &padded(p), &storage, groups);
        }
        Ok(())
    }

    /// [`wgsl::ATTENTION_DKV_CACHED`](hmmly_ml_ops::wgsl::ATTENTION_DKV_CACHED),
    /// after [`Self::attention_dq_cached`].
    pub fn attention_dkv_cached(
        &self,
        kernel: &wgpu::ComputePipeline,
        budget: usize,
        [q, table, d_out, d_scores, dk, dv]: [&Values; 6],
        rows: usize,
        heads: Heads,
    ) -> Result<(), ComputeError> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            window,
        } = heads;
        let band = shape::band(window, rows);
        let cost = heads.saturating_mul(head_dim).saturating_mul(2 * band);
        for [first, count] in pieces(rows, cost, budget) {
            let buffers: [&[usize]; 3] = [
                &[q.len, d_out.len],
                &[dk.len, dv.len],
                &[table.len, d_scores.len],
            ];
            let shape = [heads, kv_heads, head_dim];
            shape::attention_cached(buffers, [first, count], [rows, band], shape)?;
            let p = words(&[first, count, rows, heads, kv_heads, head_dim, window, band])?;
            let storage = [
                (1, q),
                (2, table),
                (3, d_scores),
                (4, d_out),
                (5, dk),
                (6, dv),
            ];
            let groups = [shape::int(kv_heads)?, shape::int(count)?];
            self.dispatch(kernel, &p, &storage, groups);
        }
        Ok(())
    }
}

/// The attention heads of a model.
#[derive(Debug, Clone, Copy)]
pub struct Heads {
    /// Query heads.
    pub heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// Values of one head.
    pub head_dim: usize,
    /// Positions a row sees, itself included.
    pub window: usize,
}
