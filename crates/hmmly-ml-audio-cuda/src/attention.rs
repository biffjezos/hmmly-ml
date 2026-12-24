//! Attention as matrix products, one head at a time, for the cuBLAS choices:
//! the forward pass is `softmax(q k^T) v`, and with `p` those weights and
//! `ds = p * (d_out v^T - out . d_out)` the gradients are `dq = ds k`,
//! `dk = ds^T q` and `dv = p^T d_out`. The crate's own kernels, which hold no
//! score matrix, serve [`crate::Matmul::Kernel`] and the single frames.

use cudarc::driver::{CudaSlice, PushKernelArg};
use hmmly_compute::ComputeError;

use crate::kernels::{In, Kernels, Out, Stored, launch, refused};
use crate::precision::Cublas;
use crate::shape;

impl Kernels {
    /// The gradients at the queries, keys and values of rows that saw only
    /// each other. `inputs` are `q`, `k`, `v`, the output and its gradient.
    pub(crate) fn attention_backward(
        &self,
        inputs: [&In<'_>; 5],
        stats: &mut CudaSlice<f32>,
        mut gradients: [&mut Out<'_>; 3],
        shape: [usize; 3],
    ) -> Result<(), ComputeError> {
        let [q, k, v, out, d_out] = inputs;
        let Some(cublas) = &self.cublas else {
            let [dq, dk, dv] = gradients;
            self.attention_dq(inputs, &mut stats.as_view_mut(), dq, shape)?;
            let stats = stats.as_view();
            return self.attention_dkv([q, k, v, d_out, &stats], dk, dv, shape);
        };
        let [rows, heads, head_dim] = shape;
        let (narrow, square) = (rows * head_dim, rows * rows);
        let mut buffers = cublas.heads.borrow_mut();
        let buffers = &mut *buffers;
        for buffer in &mut buffers.split {
            cublas.grow(buffer, narrow)?;
        }
        for buffer in &mut buffers.narrow {
            cublas.grow(buffer, narrow)?;
        }
        for buffer in &mut buffers.scores {
            cublas.grow(buffer, square)?;
        }
        let [q_head, k_head, v_head] = &mut buffers.split;
        let [out_head, d_head] = &mut buffers.narrow;
        let [weights, ds] = &mut buffers.scores;
        for head in 0..heads {
            let of = [rows, heads, head_dim];
            self.head_columns(q, &mut q_head.as_view_mut(), of, head, false)?;
            self.head_columns(k, &mut k_head.as_view_mut(), of, head, false)?;
            self.head_columns(v, &mut v_head.as_view_mut(), of, head, false)?;
            self.head_columns(out, &mut out_head.as_view_mut(), of, head, false)?;
            self.head_columns(d_out, &mut d_head.as_view_mut(), of, head, false)?;
            let (q_head, k_head) = (q_head.slice(0..narrow), k_head.slice(0..narrow));
            let (v_head, d_head) = (v_head.slice(0..narrow), d_head.slice(0..narrow));
            let scores = [rows, head_dim, rows];
            let mut p = weights.slice_mut(0..square);
            self.matmul(&q_head, &k_head, &mut p, scores, Stored::Layer)?;
            self.softmax_causal(&mut p, [rows, rows], 0, head_dim)?;
            // `ds` holds `d_out v^T` first.
            let mut pull = ds.slice_mut(0..square);
            self.matmul(&d_head, &v_head, &mut pull, scores, Stored::Layer)?;
            self.score_gradient(
                &weights.slice(0..square),
                &out_head.slice(0..narrow),
                &d_head,
                &mut ds.slice_mut(0..square),
                [rows, head_dim],
            )?;
            // `out_head` is free again: each gradient passes through it.
            let back = [rows, rows, head_dim];
            let [dq, dk, dv] = &mut gradients;
            let (ds, p) = (ds.slice(0..square), weights.slice(0..square));
            let scale = scale_of(head_dim);
            let mut to = out_head.slice_mut(0..narrow);
            self.matmul(&ds, &k_head, &mut to, back, Stored::Plain)?;
            self.scale(&mut to, narrow, scale)?;
            self.head_columns(&out_head.slice(0..narrow), dq, of, head, true)?;
            let mut to = out_head.slice_mut(0..narrow);
            self.matmul(&ds, &q_head, &mut to, back, Stored::Gradient)?;
            self.scale(&mut to, narrow, scale)?;
            self.head_columns(&out_head.slice(0..narrow), dk, of, head, true)?;
            let mut to = out_head.slice_mut(0..narrow);
            self.matmul(&p, &d_head, &mut to, back, Stored::Gradient)?;
            self.head_columns(&out_head.slice(0..narrow), dv, of, head, true)?;
        }
        Ok(())
    }

    /// Causal attention of `rows` queries after `past` positions, against the
    /// keys and values of all `past + rows`.
    pub(crate) fn matrix_attention(
        &self,
        [q, k, v]: [&In<'_>; 3],
        out: &mut Out<'_>,
        [past, rows, heads, head_dim]: [usize; 4],
    ) -> Result<(), ComputeError> {
        let cublas: &Cublas = self
            .cublas
            .as_ref()
            .ok_or_else(|| ComputeError::Unsupported("no cuBLAS".into()))?;
        let seen = past + rows;
        let (narrow, keys, scores) = (rows * head_dim, seen * head_dim, rows * seen);
        let mut buffers = cublas.heads.borrow_mut();
        let buffers = &mut *buffers;
        let [q_head, k_head, v_head] = &mut buffers.split;
        cublas.grow(q_head, narrow)?;
        cublas.grow(k_head, keys)?;
        cublas.grow(v_head, keys)?;
        let out_head = &mut buffers.narrow[0];
        cublas.grow(out_head, narrow)?;
        let weights = &mut buffers.scores[0];
        cublas.grow(weights, scores)?;
        for head in 0..heads {
            let (of, all) = ([rows, heads, head_dim], [seen, heads, head_dim]);
            self.head_columns(q, &mut q_head.as_view_mut(), of, head, false)?;
            self.head_columns(k, &mut k_head.as_view_mut(), all, head, false)?;
            self.head_columns(v, &mut v_head.as_view_mut(), all, head, false)?;
            let mut p = weights.slice_mut(0..scores);
            let shape = [rows, head_dim, seen];
            self.matmul(
                &q_head.slice(0..narrow),
                &k_head.slice(0..keys),
                &mut p,
                shape,
                Stored::Layer,
            )?;
            self.softmax_causal(&mut p, [rows, seen], past, head_dim)?;
            self.matmul(
                &weights.slice(0..scores),
                &v_head.slice(0..keys),
                &mut out_head.slice_mut(0..narrow),
                [rows, seen, head_dim],
                Stored::Plain,
            )?;
            self.head_columns(&out_head.slice(0..narrow), out, of, head, true)?;
        }
        Ok(())
    }

    /// Takes head `head` of `from` into `to`, or with `merge` puts it back.
    fn head_columns(
        &self,
        from: &In<'_>,
        to: &mut Out<'_>,
        of: [usize; 3],
        head: usize,
        merge: bool,
    ) -> Result<(), ComputeError> {
        let lens = if merge {
            [from.len(), to.len()]
        } else {
            [to.len(), from.len()]
        };
        let (grid, [rows, heads, head_dim, head]) =
            shape::head_columns(lens, of, head).map_err(refused)?;
        let merge = i32::from(merge);
        let mut call = self.stream.launch_builder(&self.head_columns);
        call.arg(from);
        call.arg(to);
        call.arg(&rows).arg(&heads).arg(&head_dim).arg(&head);
        call.arg(&merge);
        launch(&mut call, grid)
    }

    fn softmax_causal(
        &self,
        scores: &mut Out<'_>,
        [rows, seen]: [usize; 2],
        past: usize,
        head_dim: usize,
    ) -> Result<(), ComputeError> {
        let (grid, [seen, past]) =
            shape::softmax_causal(scores.len(), rows, seen, past).map_err(refused)?;
        let scale = scale_of(head_dim);
        let mut call = self.stream.launch_builder(&self.softmax_causal);
        call.arg(scores);
        call.arg(&seen).arg(&past).arg(&scale);
        launch(&mut call, grid)
    }

    /// `ds = weights * (ds - out . d_out)`, where `ds` comes in as
    /// `d_out v^T`.
    fn score_gradient(
        &self,
        weights: &In<'_>,
        out: &In<'_>,
        d_out: &In<'_>,
        ds: &mut Out<'_>,
        [rows, head_dim]: [usize; 2],
    ) -> Result<(), ComputeError> {
        let lens = [weights.len(), out.len(), d_out.len(), ds.len()];
        let (grid, [seen, head_dim]) =
            shape::score_gradient(lens, rows, rows, head_dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.score_gradient);
        call.arg(ds);
        call.arg(weights);
        call.arg(out);
        call.arg(d_out);
        call.arg(&seen).arg(&head_dim);
        launch(&mut call, grid)
    }
}

/// `1 / sqrt(head_dim)`, the scale of the scores.
fn scale_of(head_dim: usize) -> f32 {
    u16::try_from(head_dim).map_or(0.0, |d| f32::from(d).sqrt().recip())
}
