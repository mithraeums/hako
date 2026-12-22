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
	const mlf2_tensor *wgate;                 /* ATTN_GATE: attn_gate [q_dim x d_model], else NULL */
	/* a Gated DeltaNet layer (MLF2_FLAG_GDN) has these and no attention tensors */
	const mlf2_tensor *ssm_qkv, *ssm_z, *ssm_beta, *ssm_alpha, *ssm_out;
	const mlf2_tensor *ssm_conv, *ssm_dt, *ssm_a, *ssm_norm;   /* f32 */
	int kv;                                   /* the layer's slot in the KV cache, -1 in a GDN layer */
	int gdn;                                  /* its GDN state, -1 in an attention layer */
} layer_t;

/* GDN states kept to go back to (hakm_rewind): a recurrent state cannot step
   back a token the way a KV cache does */
#define HAKM_CKPTS 4
typedef struct { int pos; float *conv, *s; } hakm_ckpt;
#define HAKM_MAX_SSM_DIM 256   /* a GDN head's width: the recurrence keeps rows of it on the stack */
#define HAKM_MAX_TAPS    8     /* a GDN conv's taps */

typedef struct hakm_ctx {
	hakm_model model;
	layer_t   *layers;
	const mlf2_tensor *tok_embd, *out_norm;
	const mlf2_tensor *out_weight;            /* lm_head: == tok_embd if TIED_EMBED, else output.weight (7B+) */

	int d_model, n_heads, n_kv_heads, head_dim, q_dim, kv_dim, ffn_dim, n_layers, vocab;
	float rope_theta, rms_eps;
	int rope_norm;              /* rope pairs (2i, 2i+1), else neox */
	int rope_dim;               /* dims of a head rope turns: head_dim, less with ROPE_PART */
	int n_experts, n_used;      /* routed experts per layer and top-k; 0 = dense */
	int n_kv_layers;            /* layers with a KV cache: all but the GDN ones */

	/* Gated DeltaNet: layers, query/key and value heads, their widths, conv
	   taps, and the conv's width (both query and key heads, then the values) */
	int n_gdn, g_kh, g_vh, g_kd, g_vd, g_taps, g_qkv;
	/* each GDN layer's state after pos tokens: a conv channel's last taps-1
	   inputs, oldest first [n_gdn][g_qkv][g_taps-1], and each value head's
	   S [n_gdn][g_vh][g_kd][g_vd] */
	float *g_conv, *g_s;
	hakm_ckpt ckpt[HAKM_CKPTS];

	int max_seq, pos;            /* KV cache capacity + next write position */
	long n_head;                 /* vocab matmuls run (one a decoded token, one a prefill) */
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
	/* gdn rows (cap >= 1, decode runs them too): the conv's input and output
	   [cap*g_qkv], z and the heads' output [cap*g_vh*g_vd], beta and alpha
	   [cap*g_vh], then the decay and the update strength each value head takes */
	float *gqkv, *gz, *go, *gb, *ga;
	/* the attention gate's rows (ATTN_GATE) [cap*q_dim], decode's in qgate */
	float *bqg, *qgate;
	int    batch_cap;

	/* per-thread attention score rows for threaded decode attention
	 * (nthreads × max_seq floats) */
	float *att_scores;
} hakm_ctx;

/* where kv head h of cache slot l starts in k_cache and v_cache: the slot is
   the layer in a model without GDN layers, layer_t.kv in one with them */
static inline size_t hakm_kv_off(const hakm_ctx *c, int l, int h) {
	return ((size_t)l * c->n_kv_heads + h) * c->max_seq * c->head_dim;
}

/* floats in the GDN state, all layers: the conv's (g_conv) and S (g_s); a
   checkpoint keeps the same two. 0 in a model without GDN layers */
static inline size_t hakm_gdn_conv_floats(const hakm_ctx *c) {
	return c->n_gdn ? (size_t)c->n_gdn * c->g_qkv * (c->g_taps - 1) : 0;
}
static inline size_t hakm_gdn_s_floats(const hakm_ctx *c) {
	return c->n_gdn ? (size_t)c->n_gdn * c->g_vh * c->g_kd * c->g_vd : 0;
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

/* hakm_forward_batch without the lm_head, for a prefill chunk whose logits
 * nobody reads (all but the last): run on every chunk, the vocab matmul cost
 * a Qwen3.5-0.8B prefill an eighth of its time. c->logits stay as they were
 * (a lone token runs as hakm_forward). Returns the tokens that went in, 0
 * when none did. */
int hakm_prefill_batch(hakm_ctx *c, const int *toks, int n);

/* Run n tokens as one batch and return the summed negative log-likelihood of
 * toks[i+1] given toks[0..i], for i from `from` to n-2 (natural log). The
 * scoring half of perplexity; -1 on failure. Advances the position like a
 * forward pass. */
double hakm_score_batch(hakm_ctx *c, const int *toks, int n, int from);
/* Reset position to 0 (new sequence). */
void hakm_reset(hakm_ctx *c);

/* Go back to position p (p <= pos), as a caller that keeps the first p tokens
 * does. A KV cache just forgets the rest; a GDN state cannot, so a model with
 * GDN layers goes back to the latest checkpoint at or before p, or to 0, and
 * drops the checkpoints past p. Returns the position it landed on: the caller
 * feeds its tokens from there to p again. */
int  hakm_rewind(hakm_ctx *c, int p);
/* Keep the GDN state at pos in checkpoint slot k (0 .. HAKM_CKPTS-1), to come
 * back to with hakm_rewind. 0 done or nothing to keep (no GDN layers), -1 out
 * of memory. */
int  hakm_ckpt_save(hakm_ctx *c, int k);
