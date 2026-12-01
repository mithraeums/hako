/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* model.h — forward pass with KV cache, over MLF2 weights. */
#pragma once
#include "loader.h"
#include <stdint.h>

/* KV cache element: f16 where the hardware converts cheaply (halves attention
 * memory traffic + cache RAM — ~300MB back at ctx 4096 on the 7B), f32
 * elsewhere (scalar per-element converts would tax weak boxes like iSh).
 * HAKM_NEON_MODEL builds the arm64 path on another host against tests/neon's
 * model of the intrinsics (make arm-check). */
#if (defined(__F16C__) && defined(__FMA__)) || defined(__aarch64__) || defined(HAKM_NEON_MODEL)
#define HAKM_KV_F16 1
typedef uint16_t hakm_kv_t;
#else
typedef float hakm_kv_t;
#endif

typedef struct {
	const mlf2_tensor *attn_norm, *ffn_norm;
	const mlf2_tensor *wq, *wk, *wv, *wo;
	const mlf2_tensor *bq, *bk, *bv;          /* biases (F32) or NULL */
	const mlf2_tensor *q_norm, *k_norm;       /* per-head RMSNorm weights [head_dim] or NULL */
	const mlf2_tensor *gate, *up, *down;      /* dense ffn; in a moe file the shared expert, or NULL */
	const mlf2_tensor *router;                /* moe: ffn_gate_inp [E x d_model], else NULL */
	const mlf2_tensor **ex;                   /* moe: 3E tensors, gate/up/down of expert e at 3e */
} layer_t;

typedef struct hakm_ctx {
	hakm_model model;
	layer_t   *layers;
	const mlf2_tensor *tok_embd, *out_norm;
	const mlf2_tensor *out_weight;            /* lm_head: == tok_embd if TIED_EMBED, else output.weight (7B+) */

	int d_model, n_heads, n_kv_heads, head_dim, q_dim, kv_dim, ffn_dim, n_layers, vocab;
	float rope_theta, rms_eps;
	int rope_norm;              /* rope pairs (2i, 2i+1), else neox */
	int n_experts, n_used;      /* routed experts per layer and top-k; 0 = dense */

	int max_seq, pos;            /* KV cache capacity + next write position */
	/* [n_layers][n_kv_heads][max_seq][head_dim] each: a head's positions are one
	   contiguous run (hakm_kv_off), so a pass over it streams instead of
	   striding past the other heads */
	hakm_kv_t *k_cache, *v_cache;

	/* scratch (single allocation) */
	float *xb, *xn, *q, *k, *v, *att_out, *gate_buf, *up_buf, *deq, *logits;

	/* batch-prefill scratch: B-row versions of the above, lazily sized by
	 * hakm_forward_batch (batch_cap rows). NULL until first batched call. */
	float *bxb, *bxn, *bq, *bk, *bv, *batt, *bgate, *bup;
	/* batch attention scratch, a slice per thread (hakm_att_scratch floats):
	   score rows indexed by POSITION (0..pos), so sized by max_seq, never by
	   ffn_dim (sharing bgate overflowed the heap on any model whose ffn_dim <
	   ctx), and a block of keys or values widened to f32 */
	float *bscores;
	/* moe rows (sized with the batch scratch, cap >= 1 so decode has them too):
	   router scores [cap*E], one expert's gathered input and output [cap*D],
	   each row's experts and gates [cap*k], and for the gathered rows their
	   source row and gate [cap]. gate/up reuse bgate/bup */
	float *brl, *bxg, *bo, *bgw, *bgg;
	int   *bsel, *bidx;
	int    batch_cap;

	/* per-thread attention score rows for threaded decode attention
	 * (nthreads × max_seq floats) */
	float *att_scores;
} hakm_ctx;

/* where kv head h of layer l starts in k_cache and v_cache */
static inline size_t hakm_kv_off(const hakm_ctx *c, int l, int h) {
	return ((size_t)l * c->n_kv_heads + h) * c->max_seq * c->head_dim;
}

/* Build a context. max_seq caps the KV cache (context window). */
hakm_ctx *hakm_ctx_new(const char *mlf2_path, int max_seq);
void      hakm_ctx_free(hakm_ctx *c);

/* Run one token at the current position; returns pointer to logits[vocab].
 * Advances the KV cache position by one. */
const float *hakm_forward(hakm_ctx *c, int token);

/* Prefill n tokens at once (causal within the batch). Same math per token as
 * hakm_forward, but each weight row is streamed from memory once per batch
 * instead of once per token, and the lm_head runs only for the LAST token.
 * Advances pos by n; returns the last token's logits (NULL on alloc failure
 * or if nothing fits). Use for prompt prefill; decode stays token-at-a-time. */
const float *hakm_forward_batch(hakm_ctx *c, const int *toks, int n);

/* Reset position to 0 (new sequence). */
/* Run n tokens as one batch and return the summed negative log-likelihood of
 * toks[i+1] given toks[0..i], for i from `from` to n-2 (natural log). The
 * scoring half of perplexity; -1 on failure. Advances the position like a
 * forward pass. */
double hakm_score_batch(hakm_ctx *c, const int *toks, int n, int from);
void hakm_reset(hakm_ctx *c);
