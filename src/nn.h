/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* nn.h — scalar compute kernels (correctness-first; SIMD is a later pass). */
#pragma once
#include "loader.h"

/* y[d] = x[d] / rms(x) * w[d], rms over d_model with eps. */
void rmsnorm(float *y, const float *x, const float *w, int n, float eps);

/* in-place softmax over n elements. */
void softmax(float *x, int n);

/* expert routing, one function for trainer and engine so a route never differs:
 * sel[k] = the k largest of z[E] by rank, ties to the lower index; gate[k] =
 * softmax over just those k (sums to 1). needs 1 <= k <= E. */
void topk_gates(const float *z, int E, int k, int *sel, float *gate);

/* SiLU(x) = x * sigmoid(x). */
float silu_f(float x);

/* inference's softmax: softmax with a vector exp (within about an ulp of
 * expf) where the cpu has one. topk_gates and the trainer keep softmax */
void softmax_fast(float *x, int n);
/* g[i] = silu(g[i]) * u[i] over n, by softmax_fast's exp */
void silu_mul(float *g, const float *u, int n);

/* cos and sin of every pair's angle at position pos (head_dim / 2 of each),
 * shared by every head at that position. theta = rope_theta. */
void rope_angles(float *cs, float *sn, int head_dim, int pos, float theta);
/* GPT-NeoX rope (rotate halves) applied in place to one head's vector of
 * length head_dim, by rope_angles' table for its position. */
void rope_neox(float *vec, int head_dim, const float *cs, const float *sn);
/* llama-style: adjacent pairs (2i, 2i+1). GGUF llama weights are permuted for
   this pairing, so a neox rotation on them is silently wrong, not a crash. */
void rope_norm(float *vec, int head_dim, const float *cs, const float *sn);
#define HAKM_MAX_HEAD_DIM 512   /* rope tables live on the stack */

/*
 * out[n_out] = W @ x[n_in], where W is the MLF2 tensor `w` (row-major,
 * dims[0]=n_in cols, dims[1]=n_out rows), dequantized on the fly.
 * Parallelized across output rows (pthreads). Optional bias if non-NULL.
 */
void matmul(float *out, const float *x,
            const hakm_model *m, const mlf2_tensor *w,
            const float *bias, int n_out, int n_in);

/* Batched matmul: x is B activation rows (stride n_in), out is B result rows
 * (stride n_out). Each weight row is read/dequantized once and dotted against
 * all B activations while cache-hot — the prefill speedup over B GEMVs. */
void matmul_batch(float *out, const float *x,
                  const hakm_model *m, const mlf2_tensor *w,
                  const float *bias, int n_out, int n_in, int B);

/* Up to HAKM_MM_MULTI matmuls of the same x in one pass over the pool (q, k, v
 * and the attention gate; gate and up), the activations quantized once: out[k] = x · ws[k] (+ biases[k],
 * which may be NULL, as may any entry). silu: n is 2 with equal n_outs, and
 * outs[0] becomes silu(outs[0]) * outs[1] (SwiGLU). Each result is what
 * matmul_batch gives it alone, to the bit. */
#define HAKM_MM_MULTI 4
void matmul_multi(int n, float *const *outs, const mlf2_tensor *const *ws, const float *const *biases,
                  const int *n_outs, const float *x, const hakm_model *m, int n_in, int B, int silu);

/* Dequantize a single row r (length n_in) of tensor `w` into out[n_in].
 * Used for embedding lookup. */
void deq_row(const hakm_model *m, const mlf2_tensor *w, int r, int n_in, float *out);

/* Generic parallel-for over the persistent worker pool: runs fn on each
 * element of jobs[njobs] (jsize bytes apart); caller's thread takes jobs[0].
 * Same pool the matmuls use — do not nest. */
void hakm_parallel(void (*fn)(void *), void *jobs, size_t jsize, int njobs);
int  hakm_nthreads(void);
