/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* model.c — incremental forward pass with KV cache. */
#include "model.h"
#include "nn.h"
#include "quant.h"
#include "../include/mlf2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One forward pass, two RoPE pairings; the file says which. */
#define ROPE(v, hd, cs, sn) \
	(c->rope_norm ? rope_norm((v), (hd), (cs), (sn)) : rope_neox((v), (hd), (cs), (sn)))

static const mlf2_tensor *need(const hakm_model *m, const char *name) {
	const mlf2_tensor *t = mlf2_find(m, name);
	if (!t) { fprintf(stderr, "hakm: missing tensor %s\n", name); }
	return t;
}

/* a weight the scratch is sized from must have exactly the shape it claims:
   a wider expert than ffn_dim would run past bgate */
static int shaped(const mlf2_tensor *t, uint64_t cols, uint64_t rows) {
	if (t->n_dims == 2 && t->dims[0] == cols && t->dims[1] == rows) return 1;
	fprintf(stderr, "hakm: tensor %.48s is not %llu x %llu\n", t->name,
	        (unsigned long long)cols, (unsigned long long)rows);
	return 0;
}

/* a weight the engine reads as the floats that lie in the file: f32, n of them */
static int f32s(const mlf2_tensor *t, uint64_t n) {
	uint64_t have = 1;
	for (uint32_t d = 0; d < t->n_dims && d < 4; d++) have *= t->dims[d];
	if (t->type == MLF2_TYPE_F32 && have == n) return 1;
	fprintf(stderr, "hakm: tensor %.48s is not %llu f32\n", t->name, (unsigned long long)n);
	return 0;
}

static int batch_scratch(hakm_ctx *c, int cap);
static size_t att_dscratch(const hakm_ctx *c);
static void gdn_zero(hakm_ctx *c);

hakm_ctx *hakm_ctx_new(const char *path, int max_seq) {
	hakm_ctx *c = calloc(1, sizeof(*c));
	if (!c) return NULL;
	if (mlf2_open(path, &c->model) != 0) { free(c); return NULL; }

	const mlf2_header *h = &c->model.h;
	if (h->arch >= MLF2_ARCH_COUNT || (h->flags & ~MLF2_FLAGS_KNOWN) || !h->n_heads ||
	    !h->n_kv_heads || !h->head_dim || h->head_dim > HAKM_MAX_HEAD_DIM || h->n_heads % h->n_kv_heads) {
		fprintf(stderr, "hakm: unsupported model (arch %u, flags %#x, heads %u/%u, head_dim %u) — "
		        "newer than this engine?\n", h->arch, h->flags, h->n_heads, h->n_kv_heads, h->head_dim);
		mlf2_close(&c->model); free(c); return NULL;
	}
	for (uint32_t i = 0; i < h->n_tensors; i++) {
		const mlf2_tensor *t = &c->model.tensors[i];
		if (!quant_row_bytes((int)t->type, (int)t->dims[0])) {
			fprintf(stderr, "hakm: tensor %.48s has type %u, which this engine cannot run\n", t->name, t->type);
			mlf2_close(&c->model); free(c); return NULL;
		}
	}
	c->d_model = h->d_model; c->n_heads = h->n_heads;
	c->n_kv_heads = h->n_kv_heads; c->head_dim = h->head_dim;
	c->q_dim = h->n_heads * h->head_dim;
	c->kv_dim = h->n_kv_heads * h->head_dim;
	c->ffn_dim = h->ffn_dim; c->n_layers = h->n_layers; c->vocab = h->vocab;
	c->rope_theta = h->rope_theta; c->rms_eps = h->rms_eps;
	c->rope_norm = (h->flags & MLF2_FLAG_ROPE_NORM) || h->arch == MLF2_ARCH_LLAMA;
	c->rope_dim = (h->flags & MLF2_FLAG_ROPE_PART) ? (int)h->rope_dim : c->head_dim;
	c->max_seq = max_seq; c->pos = 0;
	for (int k = 0; k < HAKM_CKPTS; k++) c->ckpt[k].pos = -1;
	/* a partial rope turns pairs inside the head; a GDN head fits the rows the
	   recurrence keeps on the stack, and its conv the taps */
	if (c->rope_dim < 2 || c->rope_dim % 2 || c->rope_dim > c->head_dim) {
		fprintf(stderr, "hakm: rope over %d of a %d-wide head\n", c->rope_dim, c->head_dim);
		mlf2_close(&c->model); free(c); return NULL;
	}
	if (h->flags & MLF2_FLAG_GDN) {
		if (!h->ssm_k_heads || !h->ssm_v_heads || h->ssm_v_heads % h->ssm_k_heads ||
		    !h->ssm_k_dim || h->ssm_k_dim > HAKM_MAX_SSM_DIM || !h->ssm_v_dim || h->ssm_v_dim > HAKM_MAX_SSM_DIM ||
		    !h->ssm_conv || h->ssm_conv > HAKM_MAX_TAPS) {
			fprintf(stderr, "hakm: bad GDN header (heads %u/%u, widths %u/%u, conv %u)\n",
			        h->ssm_k_heads, h->ssm_v_heads, h->ssm_k_dim, h->ssm_v_dim, h->ssm_conv);
			mlf2_close(&c->model); free(c); return NULL;
		}
		c->g_kh = (int)h->ssm_k_heads; c->g_vh = (int)h->ssm_v_heads;
		c->g_kd = (int)h->ssm_k_dim; c->g_vd = (int)h->ssm_v_dim; c->g_taps = (int)h->ssm_conv;
		c->g_qkv = 2 * c->g_kh * c->g_kd + c->g_vh * c->g_vd;
	}
	/* the flag and the count must agree: a count without the flag is a file
	   from something that does not know the format, run it and logits are wrong.
	   an expert is three tensors, so a count past that is a corrupt header */
	int moe = (h->flags & MLF2_FLAG_MOE) != 0;
	if (moe != (h->n_experts != 0) || (!moe && h->n_experts_used) ||
	    (moe && (h->n_experts_used < 1 || h->n_experts_used > h->n_experts ||
	             (uint64_t)3 * h->n_experts > h->n_tensors))) {
		fprintf(stderr, "hakm: bad expert header (moe flag %d, %u experts, %u used)\n",
		        moe, h->n_experts, h->n_experts_used);
		mlf2_close(&c->model); free(c); return NULL;
	}
	c->n_experts = (int)h->n_experts; c->n_used = (int)h->n_experts_used;

	c->tok_embd = need(&c->model, "token_embd.weight");
	c->out_norm = need(&c->model, "output_norm.weight");
	/* lm_head: small Qwen tiers tie it to token_embd (TIED_EMBED flag); 7B+ ship a
	   separate output.weight. Using tok_embd for an untied model = garbage logits. */
	if (h->flags & MLF2_FLAG_TIED_EMBED)
		c->out_weight = c->tok_embd;
	else
		c->out_weight = need(&c->model, "output.weight");

	c->layers = calloc(c->n_layers, sizeof(layer_t));
	if (!c->layers) { hakm_ctx_free(c); return NULL; }
	int ok = (c->tok_embd && c->out_norm && c->out_weight);
	char nm[64];
	for (int l = 0; l < c->n_layers; l++) {
		layer_t *L = &c->layers[l];
		#define T(field, suffix) \
			snprintf(nm, sizeof nm, "blk.%d." suffix, l); \
			L->field = need(&c->model, nm); ok &= (L->field != NULL);
		T(attn_norm, "attn_norm.weight");
		snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", l);
		if ((h->flags & MLF2_FLAG_GDN) && mlf2_find(&c->model, nm)) {
			/* a GDN layer: the state is sized from the header, so each weight
			   must have the shape the header gives it */
			int D = c->d_model, C = c->g_qkv, VH = c->g_vh, VD = c->g_vh * c->g_vd;
			T(ssm_qkv, "ssm_qkv.weight"); T(ssm_z, "ssm_z.weight");
			T(ssm_beta, "ssm_beta.weight"); T(ssm_alpha, "ssm_alpha.weight");
			T(ssm_out, "ssm_out.weight"); T(ssm_conv, "ssm_conv.weight");
			T(ssm_dt, "ssm_dt.bias"); T(ssm_a, "ssm_a"); T(ssm_norm, "ssm_norm.weight");
			ok = ok && shaped(L->ssm_qkv, D, C) && shaped(L->ssm_z, D, VD) && shaped(L->ssm_beta, D, VH) &&
			     shaped(L->ssm_alpha, D, VH) && shaped(L->ssm_out, VD, D) &&
			     f32s(L->ssm_conv, (uint64_t)c->g_taps * C) && shaped(L->ssm_conv, c->g_taps, C) &&
			     f32s(L->ssm_dt, VH) && f32s(L->ssm_a, VH) && f32s(L->ssm_norm, c->g_vd);
			L->kv = -1; L->gdn = c->n_gdn++;
		} else {
			T(wq, "attn_q.weight"); T(wk, "attn_k.weight");
			T(wv, "attn_v.weight"); T(wo, "attn_output.weight");
			if (h->flags & MLF2_FLAG_ATTN_GATE) {
				T(wgate, "attn_gate.weight");
				ok = ok && shaped(L->wgate, c->d_model, c->q_dim);
			}
			L->kv = c->n_kv_layers++; L->gdn = -1;
		}
		T(ffn_norm, "ffn_norm.weight");
		if (!c->n_experts) { T(gate, "ffn_gate.weight"); T(up, "ffn_up.weight"); T(down, "ffn_down.weight"); }
		else {
			/* the dense ffn is the optional shared expert here: all three or none */
			snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", l); L->gate = mlf2_find(&c->model, nm);
			snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", l);   L->up   = mlf2_find(&c->model, nm);
			snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", l); L->down = mlf2_find(&c->model, nm);
			if (!L->gate != !L->up || !L->gate != !L->down) {
				fprintf(stderr, "hakm: layer %d has part of a shared ffn\n", l); ok = 0;
			}
			int D = c->d_model, F = c->ffn_dim, E = c->n_experts;
			snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", l);
			L->router = need(&c->model, nm);
			ok &= L->router && shaped(L->router, D, E);
			L->ex = calloc((size_t)3 * E, sizeof *L->ex);
			if (!L->ex) ok = 0;
			static const char *const part[3] = { "gate", "up", "down" };
			for (int e = 0; ok && e < E; e++)
				for (int j = 0; ok && j < 3; j++) {
					snprintf(nm, sizeof nm, "blk.%d.ffn_%s.%d.weight", l, part[j], e);
					const mlf2_tensor *t = need(&c->model, nm);
					ok &= t && (j < 2 ? shaped(t, D, F) : shaped(t, F, D));
					L->ex[3 * e + j] = t;
				}
		}
		#undef T
		/* biases are optional (present for Qwen2) and not error-checked */
		snprintf(nm, sizeof nm, "blk.%d.attn_q.bias", l); L->bq = mlf2_find(&c->model, nm);
		snprintf(nm, sizeof nm, "blk.%d.attn_k.bias", l); L->bk = mlf2_find(&c->model, nm);
		snprintf(nm, sizeof nm, "blk.%d.attn_v.bias", l); L->bv = mlf2_find(&c->model, nm);
		snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", l); L->q_norm = mlf2_find(&c->model, nm);
		snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", l); L->k_norm = mlf2_find(&c->model, nm);
		if (!L->q_norm != !L->k_norm) { fprintf(stderr, "hakm: layer %d has only one of q/k norm\n", l); ok = 0; }
	}
	if (!ok) { hakm_ctx_free(c); return NULL; }

	int D = c->d_model, Q = c->q_dim, F = c->ffn_dim, KV = c->kv_dim, V = c->vocab;
	int scratch_max = F > D ? F : D;
	if (Q > scratch_max) scratch_max = Q;
	c->xb = calloc(D, sizeof(float));
	c->xn = calloc(D, sizeof(float));
	c->q  = calloc(Q, sizeof(float));
	c->k  = calloc(KV, sizeof(float));
	c->v  = calloc(KV, sizeof(float));
	c->att_out = calloc(Q, sizeof(float));
	c->gate_buf = calloc(F, sizeof(float));
	c->up_buf   = calloc(F, sizeof(float));
	c->deq      = calloc(scratch_max, sizeof(float));
	c->logits   = calloc(V, sizeof(float));
	/* a cache only for the layers that attend (one slot when none does) */
	size_t kvl = (size_t)(c->n_kv_layers ? c->n_kv_layers : 1);
	c->k_cache  = calloc(kvl * max_seq * KV, sizeof(hakm_kv_t));
	c->v_cache  = calloc(kvl * max_seq * KV, sizeof(hakm_kv_t));
	c->att_scores = calloc((size_t)hakm_nthreads() * att_dscratch(c), sizeof(float));
	if (h->flags & MLF2_FLAG_ATTN_GATE) c->qgate = calloc(Q, sizeof(float));
	if (c->n_gdn) {
		c->g_conv = calloc(hakm_gdn_conv_floats(c) + 1, sizeof(float));
		c->g_s    = calloc(hakm_gdn_s_floats(c), sizeof(float));
	}
	if (!c->xb || !c->xn || !c->q || !c->k || !c->v || !c->att_out ||
	    !c->gate_buf || !c->up_buf || !c->deq ||
	    !c->k_cache || !c->v_cache || !c->logits || !c->att_scores ||
	    ((h->flags & MLF2_FLAG_ATTN_GATE) && !c->qgate) || (c->n_gdn && (!c->g_conv || !c->g_s))) {
		hakm_ctx_free(c); return NULL;
	}
	/* experts and GDN layers run on the batch rows even for one token, so
	   decode needs them now */
	if ((c->n_experts || c->n_gdn) && batch_scratch(c, 1) != 0) { hakm_ctx_free(c); return NULL; }
	return c;
}

void hakm_ctx_free(hakm_ctx *c) {
	if (!c) return;
	for (int l = 0; c->layers && l < c->n_layers; l++) free(c->layers[l].ex);
	free(c->layers); free(c->xb); free(c->xn); free(c->q); free(c->k); free(c->v);
	free(c->att_out); free(c->gate_buf); free(c->up_buf); free(c->deq);
	free(c->logits); free(c->k_cache); free(c->v_cache);
	free(c->bxb); free(c->bxn); free(c->bq); free(c->bk); free(c->bv);
	free(c->batt); free(c->bgate); free(c->bup); free(c->bscores);
	free(c->brl); free(c->bxg); free(c->bo); free(c->bgw); free(c->bgg); free(c->bsel); free(c->bidx);
	free(c->att_scores);
	free(c->gqkv); free(c->gz); free(c->go); free(c->gb); free(c->ga); free(c->bqg); free(c->qgate);
	free(c->g_conv); free(c->g_s);
	for (int k = 0; k < HAKM_CKPTS; k++) { free(c->ckpt[k].conv); free(c->ckpt[k].s); }
	mlf2_close(&c->model);
	free(c);
}

void hakm_reset(hakm_ctx *c) {
	c->pos = 0;
	gdn_zero(c);
	for (int k = 0; k < HAKM_CKPTS; k++) c->ckpt[k].pos = -1;
}

static void gdn_zero(hakm_ctx *c) {
	if (!c->n_gdn) return;
	memset(c->g_conv, 0, hakm_gdn_conv_floats(c) * sizeof(float));
	memset(c->g_s, 0, hakm_gdn_s_floats(c) * sizeof(float));
}

int hakm_ckpt_save(hakm_ctx *c, int k) {
	if (!c->n_gdn) return 0;
	if (k < 0 || k >= HAKM_CKPTS) return -1;
	hakm_ckpt *ck = &c->ckpt[k];
	if (!ck->s) {
		ck->conv = malloc((hakm_gdn_conv_floats(c) + 1) * sizeof(float));
		ck->s = malloc(hakm_gdn_s_floats(c) * sizeof(float));
		if (!ck->conv || !ck->s) { free(ck->conv); free(ck->s); ck->conv = ck->s = NULL; ck->pos = -1; return -1; }
	}
	memcpy(ck->conv, c->g_conv, hakm_gdn_conv_floats(c) * sizeof(float));
	memcpy(ck->s, c->g_s, hakm_gdn_s_floats(c) * sizeof(float));
	ck->pos = c->pos;
	return 0;
}

int hakm_rewind(hakm_ctx *c, int p) {
	if (p < 0) p = 0;
	if (p > c->pos) p = c->pos;
	if (!c->n_gdn) { c->pos = p; return p; }
	if (p == c->pos) return p;
	/* the tokens past p are leaving, and with them every state kept past p */
	int best = -1;
	for (int k = 0; k < HAKM_CKPTS; k++) {
		if (c->ckpt[k].pos > p) c->ckpt[k].pos = -1;
		else if (c->ckpt[k].pos > 0 && (best < 0 || c->ckpt[k].pos > c->ckpt[best].pos)) best = k;
	}
	if (best < 0) { gdn_zero(c); c->pos = 0; return 0; }
	memcpy(c->g_conv, c->ckpt[best].conv, hakm_gdn_conv_floats(c) * sizeof(float));
	memcpy(c->g_s, c->ckpt[best].s, hakm_gdn_s_floats(c) * sizeof(float));
	c->pos = c->ckpt[best].pos;
	return c->pos;
}

static const float *fdata(const hakm_ctx *c, const mlf2_tensor *t) {
	return (const float *)mlf2_data(&c->model, t);
}

/* Per-head q/k norm (when the file has it), then RoPE, for one token's q and k. */
/* q, k and v of n rows of xn in one pass over the pool, and the attention
   gate's rows into g when the layer has one */
static void qkv(hakm_ctx *c, const layer_t *L, const float *xn, float *q, float *k, float *v, float *g, int n) {
	float *outs[4] = { q, k, v, g };
	const mlf2_tensor *ws[4] = { L->wq, L->wk, L->wv, L->wgate };
	const float *bs[4] = { L->bq ? fdata(c, L->bq) : NULL, L->bk ? fdata(c, L->bk) : NULL, L->bv ? fdata(c, L->bv) : NULL, NULL };
	int no[4] = { c->q_dim, c->kv_dim, c->kv_dim, c->q_dim };
	matmul_multi(L->wgate ? 4 : 3, outs, ws, bs, no, xn, &c->model, c->d_model, n, 0);
}

/* the attention output times sigmoid(gate), n values */
static void gate_mul(float *att, const float *g, size_t n) {
	for (size_t i = 0; i < n; i++) att[i] *= 1.0f / (1.0f + expf(-g[i]));
}

/* gate becomes silu(xn · gate) * (xn · up), n rows, one pass */
static void swiglu(hakm_ctx *c, const layer_t *L, const float *xn, float *gate, float *up, int n) {
	float *outs[2] = { gate, up };
	const mlf2_tensor *ws[2] = { L->gate, L->up };
	int no[2] = { c->ffn_dim, c->ffn_dim };
	matmul_multi(2, outs, ws, NULL, no, xn, &c->model, c->d_model, n, 1);
}

static void qk_rope(const hakm_ctx *c, const layer_t *L, float *q, float *k, int pos) {
	int hd = c->head_dim;
	const float *qn = L->q_norm ? fdata(c, L->q_norm) : NULL;
	const float *kn = L->k_norm ? fdata(c, L->k_norm) : NULL;
	/* rd < hd: the first rd of each head turn, by rd's angles (ROPE_PART) */
	int rd = c->rope_dim;
	float cs[HAKM_MAX_HEAD_DIM / 2], sn[HAKM_MAX_HEAD_DIM / 2];
	rope_angles(cs, sn, rd, pos, c->rope_theta);
	for (int h = 0; h < c->n_heads; h++) {
		if (qn) rmsnorm(q + h * hd, q + h * hd, qn, hd, c->rms_eps);
		ROPE(q + h * hd, rd, cs, sn);
	}
	for (int h = 0; h < c->n_kv_heads; h++) {
		if (kn) rmsnorm(k + h * hd, k + h * hd, kn, hd, c->rms_eps);
		ROPE(k + h * hd, rd, cs, sn);
	}
}



/* ── KV cache element access (f16 or f32 per HAKM_KV_F16) ──
 * Halves go eight floats at a time through v8: one AVX2 register on x86, two
 * NEON registers on arm64 (or tests/neon's model of them on another host,
 * HAKM_NEON_MODEL, for arm-check). Every lane does the same fused arithmetic
 * on both and sums reduce in the same order, so a dot is the same on either */
#ifdef HAKM_KV_F16
#if defined(__F16C__) && defined(__FMA__)
#include <immintrin.h>
typedef __m256 v8;
static inline v8 v8_zero(void) { return _mm256_setzero_ps(); }
static inline v8 v8_load(const float *p) { return _mm256_loadu_ps(p); }
static inline void v8_store(float *p, v8 a) { _mm256_storeu_ps(p, a); }
static inline void v8_store_lo(float *p, v8 a) { _mm_storeu_ps(p, _mm256_castps256_ps128(a)); }
static inline void v8_store_hi(float *p, v8 a) { _mm_storeu_ps(p, _mm256_extractf128_ps(a, 1)); }
static inline v8 v8_set1(float x) { return _mm256_set1_ps(x); }
static inline v8 v8_mul(v8 a, v8 b) { return _mm256_mul_ps(a, b); }
static inline v8 v8_fma(v8 a, v8 b, v8 c) { return _mm256_fmadd_ps(a, b, c); }   /* a·b + c, fused */
static inline v8 v8_half(const hakm_kv_t *p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p)); }
static inline void v8_tohalf(hakm_kv_t *p, v8 a) {
	_mm_storeu_si128((__m128i *)p, _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT));
}
/* the lanes' total, ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7)) */
static inline float v8_hsum(v8 a) {
	__m128 lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
	lo = _mm_hadd_ps(lo, lo);
	lo = _mm_hadd_ps(lo, lo);
	return _mm_cvtss_f32(lo);
}
/* eight totals at once, each in v8_hsum's order: lane j is a[j]'s */
static inline v8 v8_hsum8(const v8 a[8]) {
	__m256 c04 = _mm256_add_ps(_mm256_permute2f128_ps(a[0], a[4], 0x20), _mm256_permute2f128_ps(a[0], a[4], 0x31));
	__m256 c15 = _mm256_add_ps(_mm256_permute2f128_ps(a[1], a[5], 0x20), _mm256_permute2f128_ps(a[1], a[5], 0x31));
	__m256 c26 = _mm256_add_ps(_mm256_permute2f128_ps(a[2], a[6], 0x20), _mm256_permute2f128_ps(a[2], a[6], 0x31));
	__m256 c37 = _mm256_add_ps(_mm256_permute2f128_ps(a[3], a[7], 0x20), _mm256_permute2f128_ps(a[3], a[7], 0x31));
	return _mm256_hadd_ps(_mm256_hadd_ps(c04, c15), _mm256_hadd_ps(c26, c37));
}
#else	/* arm64: halves convert in hardware */
#include <arm_neon.h>
typedef struct { float32x4_t lo, hi; } v8;
static inline v8 v8_zero(void) { v8 r = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) }; return r; }
static inline v8 v8_load(const float *p) { v8 r = { vld1q_f32(p), vld1q_f32(p + 4) }; return r; }
static inline void v8_store(float *p, v8 a) { vst1q_f32(p, a.lo); vst1q_f32(p + 4, a.hi); }
static inline void v8_store_lo(float *p, v8 a) { vst1q_f32(p, a.lo); }
static inline void v8_store_hi(float *p, v8 a) { vst1q_f32(p, a.hi); }
static inline v8 v8_set1(float x) { v8 r = { vdupq_n_f32(x), vdupq_n_f32(x) }; return r; }
static inline v8 v8_mul(v8 a, v8 b) { v8 r = { vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi) }; return r; }
static inline v8 v8_fma(v8 a, v8 b, v8 c) { v8 r = { vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi) }; return r; }
static inline v8 v8_half(const hakm_kv_t *p) {
	v8 r = { vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p + 4))) };
	return r;
}
static inline void v8_tohalf(hakm_kv_t *p, v8 a) {
	vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(a.lo)));
	vst1_u16(p + 4, vreinterpret_u16_f16(vcvt_f16_f32(a.hi)));
}
/* lo + hi is x86's first step; two pairwise adds are its two hadds */
static inline float v8_hsum(v8 a) {
	float32x4_t s = vaddq_f32(a.lo, a.hi);
	s = vpaddq_f32(s, s);
	return vgetq_lane_f32(vpaddq_f32(s, s), 0);
}
static inline v8 v8_hsum8(const v8 a[8]) {
	float32x4_t s[8];
	for (int k = 0; k < 8; k++) s[k] = vaddq_f32(a[k].lo, a[k].hi);
	v8 r = { vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3])),
	         vpaddq_f32(vpaddq_f32(s[4], s[5]), vpaddq_f32(s[6], s[7])) };
	return r;
}
#endif
static inline void kv_store(hakm_kv_t *dst, const float *src, int n) {
	for (int d = 0; d < n; d += 8) v8_tohalf(dst + d, v8_load(src + d));
}
static inline float kv_dot(const float *q, const hakm_kv_t *k, int n) {
	v8 acc = v8_zero();
	for (int d = 0; d < n; d += 8) acc = v8_fma(v8_half(k + d), v8_load(q + d), acc);
	return v8_hsum(acc);
}
static inline void kv_axpy(float w, const hakm_kv_t *v, float *out, int n) {
	const v8 wv = v8_set1(w);
	for (int d = 0; d < n; d += 8) v8_store(out + d, v8_fma(wv, v8_half(v + d), v8_load(out + d)));
}
#else	/* f32 cache */
static inline void kv_store(hakm_kv_t *dst, const float *src, int n) {
	memcpy(dst, src, (size_t)n * sizeof(float));
}
static inline float kv_dot(const float *q, const hakm_kv_t *k, int n) {
	float acc = 0.0f;
	for (int d = 0; d < n; d++) acc += q[d] * k[d];
	return acc;
}
static inline void kv_axpy(float w, const hakm_kv_t *v, float *out, int n) {
	for (int d = 0; d < n; d++) out[d] += w * v[d];
}
#endif

/* k and v of every kv head at one position into the cache */
static void kv_put(hakm_ctx *c, int l, int pos, const float *k, const float *v) {
	int hd = c->head_dim;
	for (int h = 0; h < c->n_kv_heads; h++) {
		kv_store(c->k_cache + hakm_kv_off(c, l, h) + (size_t)pos * hd, k + h * hd, hd);
		kv_store(c->v_cache + hakm_kv_off(c, l, h) + (size_t)pos * hd, v + h * hd, hd);
	}
}

/* ── threaded attention ──
 * One GQA attention pass for token-row range [b0,b1) of a batch (each row has
 * its own scores slice in bscores, so rows are independent), or for units of
 * heads of a single decode token (each job gets its own att_scores slice).
 * Both run on the same worker pool the matmuls use. */
typedef struct {
	hakm_ctx *c;
	int l;            /* layer */
	int b0, b1;       /* batch rows (batch mode) */
	int pos0;         /* batch: position of row 0; decode: token position */
	const float *q;   /* decode: q vector */
	float *att, *scores; /* decode: output + this job's scores slice */
	int step;         /* batch: rows b0, b0 + step, ... below b1; decode: heads a unit */
	int *next;        /* batch: if set, row groups come off this counter instead
	                     (b0 then only picks the job's scratch slice); decode:
	                     the units of heads come off it */
} att_job;

static void att_heads(hakm_ctx *c, int l, int pos, const float *q,
                      int h0, int h1, float *att, float *scores) {
	int hd = c->head_dim;
	int gsize = c->n_heads / c->n_kv_heads;
	float scale = 1.0f / sqrtf((float)hd);
	for (int h = h0; h < h1; h++) {
		const hakm_kv_t *kh = c->k_cache + hakm_kv_off(c, l, h / gsize);
		const hakm_kv_t *vh = c->v_cache + hakm_kv_off(c, l, h / gsize);
		const float *q_h = q + h * hd;
		for (int s = 0; s <= pos; s++)
			scores[s] = kv_dot(q_h, kh + (size_t)s * hd, hd) * scale;
		softmax_fast(scores, pos + 1);
		float *out_h = att + h * hd;
		for (int s = 0; s <= pos; s++)
			kv_axpy(scores[s], vh + (size_t)s * hd, out_h, hd);
	}
}

/* rows of a batch an attention group takes, keys a block */
#define ATT_R  8
#define ATT_BS 32

/* floats of batch attention scratch a thread gets: a score row per query of a
   group, then a block of keys or values in f32 */
static size_t att_scratch(const hakm_ctx *c) {
	return (size_t)ATT_R * (c->n_heads / c->n_kv_heads) * c->max_seq + (size_t)ATT_BS * c->head_dim;
}

/* the same for a decode job: one row, so a score row per head of a group */
static size_t att_dscratch(const hakm_ctx *c) {
	return (size_t)(c->n_heads / c->n_kv_heads) * c->max_seq + (size_t)ATT_BS * c->head_dim;
}

#ifdef HAKM_KV_F16
#define HAKM_ATTG 1

/* keys or values s0 .. s0 + nb - 1 of a head, widened to f32 (exactly), and
   zero rows up to the next four */
static inline void att_widen(float *blk, const hakm_kv_t *src, int s0, int nb, int hd) {
	const hakm_kv_t *p = src + (size_t)s0 * hd;
	for (int i = 0; i < nb * hd; i += 8) v8_store(blk + i, v8_half(p + i));
	for (int i = nb * hd; i < ((nb + 3) & ~3) * hd; i++) blk[i] = 0.0f;
}

/* the values of keys [0, ea) and [0, eb) of a block added into two output
   rows, nv vectors of them from d: one value load feeds both, each element in
   kv_axpy's order */
static inline __attribute__((always_inline))
void att_av2(int nv, const float *blk, int hd, int d, const float *wa, const float *wb,
             int ea, int eb, float *oa, float *ob) {
	v8 x[4], y[4];
	for (int j = 0; j < nv; j++) { x[j] = v8_load(oa + d + 8 * j); y[j] = v8_load(ob + d + 8 * j); }
	int e = ea < eb ? ea : eb, s = 0;
	for (; s < e; s++) {
		const float *v = blk + (size_t)s * hd + d;
		v8 p = v8_set1(wa[s]), r = v8_set1(wb[s]);
		for (int j = 0; j < nv; j++) {
			v8 vv = v8_load(v + 8 * j);
			x[j] = v8_fma(p, vv, x[j]);
			y[j] = v8_fma(r, vv, y[j]);
		}
	}
	for (int t = s; t < ea; t++) {
		v8 p = v8_set1(wa[t]);
		for (int j = 0; j < nv; j++) x[j] = v8_fma(p, v8_load(blk + (size_t)t * hd + d + 8 * j), x[j]);
	}
	for (int t = s; t < eb; t++) {
		v8 r = v8_set1(wb[t]);
		for (int j = 0; j < nv; j++) y[j] = v8_fma(r, v8_load(blk + (size_t)t * hd + d + 8 * j), y[j]);
	}
	for (int j = 0; j < nv; j++) { v8_store(oa + d + 8 * j, x[j]); v8_store(ob + d + 8 * j, y[j]); }
}

/* rows pos .. pos + R - 1 of a batch against kv head kvh: queries [i0, i1) of
   the group's heads on those rows (query i is row i / gs, head kvh * gs + i % gs;
   an even count) read each key and value once, from a block widened to f32
   that stays in L1. A batch takes ATT_R rows and every query, a decoded token
   one row and some of the heads. Scores go to sc (a row of max_seq floats a
   query, from i0), outputs are added into att (rows Q apart). Every score and
   output element comes out in att_heads' order, so the result is the same to
   the bit */
static void att_group(hakm_ctx *c, int l, int kvh, int pos, int R, int i0, int i1,
                      const float *q, float *att, float *sc, float *blk) {
	int hd = c->head_dim, Q = c->q_dim, S = c->max_seq, gs = c->n_heads / c->n_kv_heads;
	int n = pos + R;   /* keys 0 .. the last row's own */
	const v8 vscale = v8_set1(1.0f / sqrtf((float)hd));
	const hakm_kv_t *kh = c->k_cache + hakm_kv_off(c, l, kvh), *vh = c->v_cache + hakm_kv_off(c, l, kvh);
#define QROW(i) (q + (size_t)((i) / gs) * Q + (size_t)(kvh * gs + (i) % gs) * hd)
#define OROW(i) (att + (size_t)((i) / gs) * Q + (size_t)(kvh * gs + (i) % gs) * hd)
	for (int s0 = 0; s0 < n; s0 += ATT_BS) {
		int nb = n - s0 < ATT_BS ? n - s0 : ATT_BS;
		att_widen(blk, kh, s0, nb, hd);
		for (int i = i0; i < i1; i += 2) {
			const float *qa = QROW(i), *qb = QROW(i + 1);
			float *sa = sc + (size_t)(i - i0) * S + s0, *sb = sa + S;
			for (int s = 0; s < nb; s += 4) {
				const float *k0 = blk + (size_t)s * hd;
				v8 a[8];
				for (int j = 0; j < 8; j++) a[j] = v8_zero();
				for (int d = 0; d < hd; d += 8) {
					v8 x = v8_load(qa + d), y = v8_load(qb + d);
					for (int j = 0; j < 4; j++) {
						v8 kv = v8_load(k0 + (size_t)j * hd + d);
						a[j]     = v8_fma(kv, x, a[j]);
						a[j + 4] = v8_fma(kv, y, a[j + 4]);
					}
				}
				v8 r = v8_mul(v8_hsum8(a), vscale);
				if (s + 4 <= nb) {
					v8_store_lo(sa + s, r);
					v8_store_hi(sb + s, r);
				} else {
					float t[8];
					v8_store(t, r);
					for (int j = 0; s + j < nb; j++) { sa[s + j] = t[j]; sb[s + j] = t[4 + j]; }
				}
			}
		}
	}
	for (int i = i0; i < i1; i++) softmax_fast(sc + (size_t)(i - i0) * S, pos + i / gs + 1);
	for (int s0 = 0; s0 < n; s0 += ATT_BS) {
		int nb = n - s0 < ATT_BS ? n - s0 : ATT_BS;
		att_widen(blk, vh, s0, nb, hd);
		for (int i = i0; i < i1; i += 2) {
			/* query i sees keys up to pos + its row: how many of this block */
			int ea = pos + i / gs + 1 - s0, eb = pos + (i + 1) / gs + 1 - s0;
			ea = ea < 0 ? 0 : ea > nb ? nb : ea;
			eb = eb < 0 ? 0 : eb > nb ? nb : eb;
			const float *wa = sc + (size_t)(i - i0) * S + s0, *wb = wa + S;
			float *oa = OROW(i), *ob = OROW(i + 1);
			int d = 0;
			for (; d + 32 <= hd; d += 32) att_av2(4, blk, hd, d, wa, wb, ea, eb, oa, ob);
			switch ((hd - d) / 8) {
			case 3: att_av2(3, blk, hd, d, wa, wb, ea, eb, oa, ob); break;
			case 2: att_av2(2, blk, hd, d, wa, wb, ea, eb, oa, ob); break;
			case 1: att_av2(1, blk, hd, d, wa, wb, ea, eb, oa, ob); break;
			}
		}
	}
#undef QROW
#undef OROW
}
#endif

/* batch attention: groups of ATT_R rows (rows one by one without HAKM_ATTG,
   and for the tail of a batch), every step-th group from b0 or each next one
   off the counter, rows below b1, in job b0's slice of the scratch */
static void att_batch_run(void *arg) {
	att_job *j = (att_job *)arg;
	hakm_ctx *c = j->c;
	int Q = c->q_dim;
	float *sc = c->bscores + (size_t)j->b0 * att_scratch(c);
	for (int g = j->next ? __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED) : j->b0; g * ATT_R < j->b1;
	     g = j->next ? __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED) : g + j->step) {
		int b = g * ATT_R;
#ifdef HAKM_ATTG
		if (b + ATT_R <= j->b1) {
			int gs = c->n_heads / c->n_kv_heads;
			float *blk = sc + (size_t)ATT_R * gs * c->max_seq;
			memset(c->batt + (size_t)b * Q, 0, ATT_R * (size_t)Q * sizeof(float));
			for (int kvh = 0; kvh < c->n_kv_heads; kvh++)
				att_group(c, j->l, kvh, j->pos0 + b, ATT_R, 0, ATT_R * gs,
				          c->bq + (size_t)b * Q, c->batt + (size_t)b * Q, sc, blk);
			continue;
		}
#endif
		for (int e = b + ATT_R < j->b1 ? b + ATT_R : j->b1; b < e; b++) {
			float *att = c->batt + (size_t)b * Q;
			memset(att, 0, Q * sizeof(float));
			att_heads(c, j->l, j->pos0 + b, c->bq + (size_t)b * Q, 0, c->n_heads, att, sc);
		}
	}
}

/* units of a decoded token's heads off the counter, step heads each, inside
   one kv head's group: with an even group, each unit is one att_group (one
   row), so its keys are read once for all of its heads */
static void att_decode_run(void *arg) {
	att_job *j = (att_job *)arg;
	hakm_ctx *c = j->c;
	int H = c->n_heads, uh = j->step;
	for (int u = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED); u * uh < H;
	     u = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED)) {
		int h0 = u * uh;
#ifdef HAKM_ATTG
		int gs = H / c->n_kv_heads;
		if (!(gs & 1)) {
			att_group(c, j->l, h0 / gs, j->pos0, 1, h0 % gs, h0 % gs + uh, j->q, j->att,
			          j->scores, j->scores + (size_t)gs * c->max_seq);
			continue;
		}
#endif
		att_heads(c, j->l, j->pos0, j->q, h0, h0 + uh, j->att, j->scores);
	}
}

/* attention of the token at pos over positions 0..pos into att. Once the
   context is deep enough to beat the pool dispatch (~tens of µs) the threads
   take the heads off a counter a unit at a time: a kv head's group, halved
   while it stays even until there is a unit for each thread. A thread the
   system slows (an efficiency core) takes fewer, where a fixed share each had
   the others wait for it. Each job has its own att_scores slice, and a head
   comes out the same whichever thread takes it */
static void att_decode(hakm_ctx *c, int l, int pos, const float *q, float *att) {
	int H = c->n_heads, T = hakm_nthreads(), uh = H / c->n_kv_heads, next = 0;
	memset(att, 0, (size_t)c->q_dim * sizeof(float));
	if (pos < 64 || T < 2) T = 1;
	while (uh % 4 == 0 && H / uh < T) uh /= 2;
	if (T > H / uh) T = H / uh;
	if (T > 16) T = 16;
	att_job aj[16];
	for (int t = 0; t < T; t++)
		aj[t] = (att_job){ c, l, 0, 0, pos, q, att, c->att_scores + (size_t)t * att_dscratch(c), uh, &next };
	hakm_parallel(att_decode_run, aj, sizeof(att_job), T);
}

/* the routed experts for n rows of xn (already ffn-normed), added into the
   residual rows xb. decode and batch both come here (decode is n = 1): router
   scores, top-k per row, then per expert gather the rows that picked it and
   run its SwiGLU on just those, scaled by each row's gate. a row picks an
   expert at most once, so an expert has at most n rows */
static void moe_ffn(hakm_ctx *c, const layer_t *L, int n, const float *xn, float *xb) {
	int D = c->d_model, F = c->ffn_dim, E = c->n_experts, K = c->n_used;
	matmul_batch(c->brl, xn, &c->model, L->router, NULL, E, D, n);
	for (int r = 0; r < n; r++)
		topk_gates(c->brl + (size_t)r * E, E, K, c->bsel + (size_t)r * K, c->bgw + (size_t)r * K);
	for (int e = 0; e < E; e++) {
		int m = 0;
		for (int r = 0; r < n; r++)
			for (int s = 0; s < K; s++) {
				if (c->bsel[(size_t)r * K + s] != e) continue;
				c->bidx[m] = r; c->bgg[m] = c->bgw[(size_t)r * K + s];
				memcpy(c->bxg + (size_t)m * D, xn + (size_t)r * D, D * sizeof(float));
				m++;
			}
		if (!m) continue;
		const mlf2_tensor *const *X = L->ex + 3 * e;
		matmul_batch(c->bgate, c->bxg, &c->model, X[0], NULL, F, D, m);
		matmul_batch(c->bup,   c->bxg, &c->model, X[1], NULL, F, D, m);
		for (int i = 0; i < m; i++) silu_mul(c->bgate + (size_t)i * F, c->bup + (size_t)i * F, F);
		matmul_batch(c->bo, c->bgate, &c->model, X[2], NULL, D, F, m);
		for (int j = 0; j < m; j++) {
			float *y = xb + (size_t)c->bidx[j] * D, g = c->bgg[j];
			const float *o = c->bo + (size_t)j * D;
			for (int i = 0; i < D; i++) y[i] += g * o[i];
		}
	}
}

/* ── Gated DeltaNet layers (MLF2_FLAG_GDN, Qwen3.5) ──
   Linear attention with a state where attention keeps a cache: each value
   head holds a k_dim x v_dim matrix S that every token decays, corrects toward
   its value (the delta rule) and reads with its query. The recurrent form of
   transformers' Qwen3.5 (torch_recurrent_gated_delta_rule), token by token:
   prefill runs the same recurrence over its rows, so a batch gives decode's
   numbers. One function does both, decode as a batch of one row */
static float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
/* torch's softplus: x itself past 20, where log1p(exp(x)) is x in floats */
static float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

typedef struct { hakm_ctx *c; const layer_t *L; int n, a0, a1; } gdn_job;

/* channels [a0, a1): the causal depthwise conv down the n rows, then silu, in
   place. The state holds a channel's last taps-1 inputs, oldest first, and
   the oldest tap weighs the oldest input */
static void gdn_conv_run(void *arg) {
	gdn_job *j = (gdn_job *)arg;
	hakm_ctx *c = j->c;
	int C = c->g_qkv, K = c->g_taps;
	const float *w = fdata(c, j->L->ssm_conv);
	float *st = c->g_conv + (size_t)j->L->gdn * C * (K - 1);
	for (int ch = j->a0; ch < j->a1; ch++) {
		float hist[HAKM_MAX_TAPS];
		float *sc = st + (size_t)ch * (K - 1);
		const float *wc = w + (size_t)ch * K;
		memcpy(hist, sc, (size_t)(K - 1) * sizeof(float));
		for (int t = 0; t < j->n; t++) {
			float *x = c->gqkv + (size_t)t * C + ch, in = *x, y = 0.0f;
			for (int k = 0; k < K - 1; k++) y += wc[k] * hist[k];
			y += wc[K - 1] * in;
			for (int k = 0; k + 2 < K; k++) hist[k] = hist[k + 1];
			if (K > 1) hist[K - 2] = in;
			*x = silu_f(y);
		}
		memcpy(sc, hist, (size_t)(K - 1) * sizeof(float));
	}
}

/* rows [a0, a1): query and key heads to unit length (the query over sqrt(k_dim)
   too); each value head's decay exp(a * softplus(alpha + dt)) into ga and its
   step sigmoid(beta) into gb */
static void gdn_prep_run(void *arg) {
	gdn_job *j = (gdn_job *)arg;
	hakm_ctx *c = j->c;
	int C = c->g_qkv, KH = c->g_kh, KD = c->g_kd, VH = c->g_vh;
	const float *dt = fdata(c, j->L->ssm_dt), *A = fdata(c, j->L->ssm_a);
	float qs = 1.0f / sqrtf((float)KD);
	for (int t = j->a0; t < j->a1; t++) {
		float *row = c->gqkv + (size_t)t * C;
		for (int h = 0; h < 2 * KH; h++) {
			float *v = row + (size_t)h * KD, ss = 0.0f;
			for (int i = 0; i < KD; i++) ss += v[i] * v[i];
			float sc = 1.0f / sqrtf(ss + 1e-6f);
			for (int i = 0; i < KD; i++) v[i] *= sc;
			if (h < KH) for (int i = 0; i < KD; i++) v[i] *= qs;
		}
		float *b = c->gb + (size_t)t * VH, *a = c->ga + (size_t)t * VH;
		for (int h = 0; h < VH; h++) {
			b[h] = sigmoid_f(b[h]);
			a[h] = expf(A[h] * softplus_f(a[h] + dt[h]));
		}
	}
}

/* value heads [a0, a1), down the rows in order: S *= decay; the delta is
   (v - Sᵀk) * step; S += k ⊗ delta; the head's output is Sᵀq. A value head
   reads the query and key head its group shares (v_heads / k_heads each) */
static void gdn_rec_run(void *arg) {
	gdn_job *j = (gdn_job *)arg;
	hakm_ctx *c = j->c;
	int C = c->g_qkv, KH = c->g_kh, KD = c->g_kd, VH = c->g_vh, VD = c->g_vd, grp = VH / KH;
	float kv[HAKM_MAX_SSM_DIM], o[HAKM_MAX_SSM_DIM];
	for (int h = j->a0; h < j->a1; h++) {
		float *S = c->g_s + ((size_t)j->L->gdn * VH + h) * KD * VD;
		int kh = h / grp;
		for (int t = 0; t < j->n; t++) {
			const float *row = c->gqkv + (size_t)t * C;
			const float *q = row + (size_t)kh * KD, *k = row + (size_t)(KH + kh) * KD;
			const float *v = row + (size_t)2 * KH * KD + (size_t)h * VD;
			float dec = c->ga[(size_t)t * VH + h], step = c->gb[(size_t)t * VH + h];
			memset(kv, 0, (size_t)VD * sizeof(float));
			for (int i = 0; i < KD; i++) {
				float *Si = S + (size_t)i * VD, ki = k[i];
				for (int e = 0; e < VD; e++) { Si[e] *= dec; kv[e] += Si[e] * ki; }
			}
			for (int e = 0; e < VD; e++) kv[e] = (v[e] - kv[e]) * step;
			memset(o, 0, (size_t)VD * sizeof(float));
			for (int i = 0; i < KD; i++) {
				float *Si = S + (size_t)i * VD, ki = k[i], qi = q[i];
				for (int e = 0; e < VD; e++) { Si[e] += ki * kv[e]; o[e] += Si[e] * qi; }
			}
			memcpy(c->go + ((size_t)t * VH + h) * VD, o, (size_t)VD * sizeof(float));
		}
	}
}

/* rows [a0, a1): each value head's output rms-normed (by ssm_norm, the same
   for every head), times silu(z) */
static void gdn_norm_run(void *arg) {
	gdn_job *j = (gdn_job *)arg;
	hakm_ctx *c = j->c;
	int VH = c->g_vh, VD = c->g_vd;
	const float *w = fdata(c, j->L->ssm_norm);
	for (int t = j->a0; t < j->a1; t++)
		for (int h = 0; h < VH; h++) {
			float *o = c->go + ((size_t)t * VH + h) * VD;
			const float *z = c->gz + ((size_t)t * VH + h) * VD;
			rmsnorm(o, o, w, VD, c->rms_eps);
			for (int e = 0; e < VD; e++) o[e] *= silu_f(z[e]);
		}
}

/* fn over [0, total) in a share per thread */
static void gdn_par(hakm_ctx *c, const layer_t *L, void (*fn)(void *), int n, int total) {
	int T = hakm_nthreads();
	if (T > total) T = total;
	if (T > 16) T = 16;
	gdn_job jb[16];
	int per = (total + T - 1) / T, nj = 0;
	for (int t = 0; t < T; t++) {
		int a0 = t * per, a1 = a0 + per < total ? a0 + per : total;
		if (a0 >= a1) break;
		jb[nj++] = (gdn_job){ c, L, n, a0, a1 };
	}
	hakm_parallel(fn, jb, sizeof *jb, nj);
}

/* A GDN layer over n rows of xn (normed), its output into out (which may be
   xn: xn is read only by the first step). The state moves on by n tokens */
static void gdn_layer(hakm_ctx *c, const layer_t *L, const float *xn, float *out, int n) {
	int C = c->g_qkv, VH = c->g_vh, VD = c->g_vh * c->g_vd;
	float *outs[4] = { c->gqkv, c->gz, c->gb, c->ga };
	const mlf2_tensor *ws[4] = { L->ssm_qkv, L->ssm_z, L->ssm_beta, L->ssm_alpha };
	int no[4] = { C, VD, VH, VH };
	matmul_multi(4, outs, ws, NULL, no, xn, &c->model, c->d_model, n, 0);
	gdn_par(c, L, gdn_conv_run, n, C);
	gdn_par(c, L, gdn_prep_run, n, n);
	gdn_par(c, L, gdn_rec_run, n, VH);
	gdn_par(c, L, gdn_norm_run, n, n);
	matmul_batch(out, c->go, &c->model, L->ssm_out, NULL, c->d_model, VD, n);
}

const float *hakm_forward(hakm_ctx *c, int token) {
	int D = c->d_model, Q = c->q_dim;
	int F = c->ffn_dim, pos = c->pos;

	/* 1. embedding lookup */
	deq_row(&c->model, c->tok_embd, token, D, c->xb);

	for (int l = 0; l < c->n_layers; l++) {
		layer_t *L = &c->layers[l];

		/* 2a. attention rmsnorm */
		rmsnorm(c->xn, c->xb, fdata(c, L->attn_norm), D, c->rms_eps);

		if (L->gdn >= 0) {
			/* a GDN layer in place of 2b-2f: its state, not the cache */
			gdn_layer(c, L, c->xn, c->xn, 1);
		} else {
			/* 2b. QKV projections (+bias), one pass, and the gate's */
			qkv(c, L, c->xn, c->q, c->k, c->v, c->qgate, 1);

			/* 2c. q/k norm + rope on each head of q and k */
			qk_rope(c, L, c->q, c->k, pos);

			/* 2d. write k,v into cache at this position */
			kv_put(c, L->kv, pos, c->k, c->v);

			/* 2e. GQA attention over positions 0..pos. att_scores slices are
			   max_seq rows, never ffn_dim: gate_buf once stood in and was too small
			   whenever a model had ffn_dim < ctx, every model smaller than sho */
			att_decode(c, L->kv, pos, c->q, c->att_out);
			if (L->wgate) gate_mul(c->att_out, c->qgate, (size_t)Q);

			/* 2f. output proj */
			matmul(c->xn, c->att_out, &c->model, L->wo, NULL, D, Q);
		}
		/* residual */
		for (int i = 0; i < D; i++) c->xb[i] += c->xn[i];

		/* 2g. ffn rmsnorm */
		rmsnorm(c->xn, c->xb, fdata(c, L->ffn_norm), D, c->rms_eps);

		/* 2h. routed experts, before the dense ffn: its down projection overwrites xn */
		if (c->n_experts) moe_ffn(c, L, 1, c->xn, c->xb);

		/* 2i. SwiGLU (the shared expert in a moe file, when it has one) */
		if (L->gate) {
			swiglu(c, L, c->xn, c->gate_buf, c->up_buf, 1);
			matmul(c->xn, c->gate_buf, &c->model, L->down, NULL, D, F);
			for (int i = 0; i < D; i++) c->xb[i] += c->xn[i];
		}
	}

	/* 3. final norm + lm_head (out_weight == tok_embd when tied, else output.weight) */
	rmsnorm(c->xn, c->xb, fdata(c, c->out_norm), D, c->rms_eps);
	matmul(c->logits, c->xn, &c->model, c->out_weight, NULL, c->vocab, D);
	c->n_head++;

	c->pos++;
	return c->logits;
}

/* Grow the batch scratch to hold `cap` token rows. Returns 0 ok, -1 oom. */
static int batch_scratch(hakm_ctx *c, int cap) {
	if (cap <= c->batch_cap) return 0;
	int D = c->d_model, Q = c->q_dim, F = c->ffn_dim, KV = c->kv_dim;
	free(c->bxb); free(c->bxn); free(c->bq); free(c->bk); free(c->bv);
	free(c->batt); free(c->bgate); free(c->bup); free(c->bscores);
	free(c->brl); free(c->bxg); free(c->bo); free(c->bgw); free(c->bgg); free(c->bsel); free(c->bidx);
	c->brl = c->bxg = c->bo = c->bgw = c->bgg = NULL; c->bsel = c->bidx = NULL;
	free(c->gqkv); free(c->gz); free(c->go); free(c->gb); free(c->ga); free(c->bqg);
	c->gqkv = c->gz = c->go = c->gb = c->ga = c->bqg = NULL;
	c->bxb  = malloc((size_t)cap * D  * sizeof(float));
	c->bxn  = malloc((size_t)cap * D  * sizeof(float));
	c->bq   = malloc((size_t)cap * Q  * sizeof(float));
	c->bk   = malloc((size_t)cap * KV * sizeof(float));
	c->bv   = malloc((size_t)cap * KV * sizeof(float));
	c->batt = malloc((size_t)cap * Q  * sizeof(float));
	c->bgate = malloc((size_t)cap * F * sizeof(float));
	c->bup   = malloc((size_t)cap * F * sizeof(float));
	c->bscores = malloc((size_t)hakm_nthreads() * att_scratch(c) * sizeof(float));
	if (!c->bxb || !c->bxn || !c->bq || !c->bk || !c->bv ||
	    !c->batt || !c->bgate || !c->bup || !c->bscores) { c->batch_cap = 0; return -1; }
	if (c->n_experts) {
		int E = c->n_experts, K = c->n_used;
		c->brl  = malloc((size_t)cap * E * sizeof(float));
		c->bxg  = malloc((size_t)cap * D * sizeof(float));
		c->bo   = malloc((size_t)cap * D * sizeof(float));
		c->bgw  = malloc((size_t)cap * K * sizeof(float));
		c->bsel = malloc((size_t)cap * K * sizeof(int));
		c->bgg  = malloc((size_t)cap * sizeof(float));
		c->bidx = malloc((size_t)cap * sizeof(int));
		if (!c->brl || !c->bxg || !c->bo || !c->bgw || !c->bsel || !c->bgg || !c->bidx) { c->batch_cap = 0; return -1; }
	}
	if (c->n_gdn) {
		size_t VD = (size_t)c->g_vh * c->g_vd;
		c->gqkv = malloc((size_t)cap * c->g_qkv * sizeof(float));
		c->gz   = malloc((size_t)cap * VD * sizeof(float));
		c->go   = malloc((size_t)cap * VD * sizeof(float));
		c->gb   = malloc((size_t)cap * c->g_vh * sizeof(float));
		c->ga   = malloc((size_t)cap * c->g_vh * sizeof(float));
		if (!c->gqkv || !c->gz || !c->go || !c->gb || !c->ga) { c->batch_cap = 0; return -1; }
	}
	if (c->qgate && !(c->bqg = malloc((size_t)cap * Q * sizeof(float)))) { c->batch_cap = 0; return -1; }
	c->batch_cap = cap;
	return 0;
}

/* The layers of a batched pass: leaves the final hidden state of each of the n
   tokens in bxb and their k/v in the cache. Does not move c->pos. */
/* the per-row steps of a batched layer, dealt across the worker pool like the
   matmuls: each row is the same arithmetic as before, only on another thread */
enum { ROW_ATT_NORM, ROW_ROPE, ROW_RESID_NORM, ROW_RESID };
typedef struct { hakm_ctx *c; const layer_t *L; int op, l, pos0, n, b0, b1; } row_job;

static void row_run(void *arg) {
	row_job *j = (row_job *)arg;
	hakm_ctx *c = j->c;
	const layer_t *L = j->L;
	int D = c->d_model, Q = c->q_dim, KV = c->kv_dim;
	for (int b = j->b0; b < j->b1; b++) {
		float *xb = c->bxb + (size_t)b * D, *xn = c->bxn + (size_t)b * D;
		switch (j->op) {
		case ROW_ATT_NORM:
			rmsnorm(xn, xb, fdata(c, L->attn_norm), D, c->rms_eps);
			break;
		case ROW_ROPE: {
			float *qb = c->bq + (size_t)b * Q, *kb = c->bk + (size_t)b * KV;
			qk_rope(c, L, qb, kb, j->pos0 + b);
			kv_put(c, j->l, j->pos0 + b, kb, c->bv + (size_t)b * KV);
			break;
		}
		case ROW_RESID_NORM:
			for (int i = 0; i < D; i++) xb[i] += xn[i];
			rmsnorm(xn, xb, fdata(c, L->ffn_norm), D, c->rms_eps);
			break;
		case ROW_RESID:
			for (int i = 0; i < D; i++) xb[i] += xn[i];
			break;
		}
	}
}

static void rows_par(hakm_ctx *c, const layer_t *L, int op, int l, int pos0, int n) {
	int T = hakm_nthreads();
	if (T > n) T = n;
	row_job jb[16];
	int per = (n + T - 1) / T, nj = 0;
	for (int t = 0; t < T; t++) {
		int b0 = t * per, b1 = b0 + per < n ? b0 + per : n;
		if (b0 >= b1) break;
		jb[nj++] = (row_job){ c, L, op, l, pos0, n, b0, b1 };
	}
	hakm_parallel(row_run, jb, sizeof *jb, nj);
}

static void batch_layers(hakm_ctx *c, const int *toks, int n) {
	int D = c->d_model, Q = c->q_dim;
	int F = c->ffn_dim, pos0 = c->pos;

	/* 1. embedding lookup, all n tokens */
	for (int b = 0; b < n; b++)
		deq_row(&c->model, c->tok_embd, toks[b], D, c->bxb + (size_t)b * D);

	for (int l = 0; l < c->n_layers; l++) {
		layer_t *L = &c->layers[l];

		/* 2a. attention rmsnorm */
		rows_par(c, L, ROW_ATT_NORM, l, pos0, n);

		if (L->gdn >= 0) {
			/* a GDN layer in place of 2b-2f, its rows in order through the state */
			gdn_layer(c, L, c->bxn, c->bxn, n);
			rows_par(c, L, ROW_RESID_NORM, l, pos0, n);
			goto ffn;
		}

		/* 2b. QKV projections (+bias), batched, one pass, and the gate's */
		qkv(c, L, c->bxn, c->bq, c->bk, c->bv, c->bqg, n);

		/* 2c. q/k norm + rope, 2d. cache write, per token */
		rows_par(c, L, ROW_ROPE, L->kv, pos0, n);

		/* 2e. GQA attention — token b attends 0..pos0+b (causal; all batch k/v
		   already in cache, the loop bound is the mask). Rows are independent
		   (scores live per-row in bgate) → dealt across the worker pool, a
		   group of rows at a time off a counter: a later row costs more, and a
		   thread may run slower, so a fixed share left one job most of the work */
		{
			int T = hakm_nthreads(), next = 0;
			if (T > n) T = n;
			att_job aj[16];
			for (int t = 0; t < T; t++)
				aj[t] = (att_job){ c, L->kv, t, n, pos0, NULL, NULL, NULL, T, &next };
			hakm_parallel(att_batch_run, aj, sizeof(att_job), T);
		}
		if (L->wgate) gate_mul(c->batt, c->bqg, (size_t)n * Q);

		/* 2f. output proj, residual, 2g. ffn rmsnorm */
		matmul_batch(c->bxn, c->batt, &c->model, L->wo, NULL, D, Q, n);
		rows_par(c, L, ROW_RESID_NORM, l, pos0, n);
	ffn:

		/* 2h. routed experts, before the dense ffn (it overwrites bxn and bgate) */
		if (c->n_experts) moe_ffn(c, L, n, c->bxn, c->bxb);

		/* 2i. SwiGLU, batched (the shared expert in a moe file, when it has one) */
		if (!L->gate) continue;
		swiglu(c, L, c->bxn, c->bgate, c->bup, n);
		matmul_batch(c->bxn, c->bgate, &c->model, L->down, NULL, D, F, n);
		rows_par(c, L, ROW_RESID, l, pos0, n);
	}

}

int hakm_prefill_batch(hakm_ctx *c, const int *toks, int n) {
	if (n > c->max_seq - c->pos) n = c->max_seq - c->pos;
	if (n <= 0) return 0;
	if (n == 1) { hakm_forward(c, toks[0]); return 1; }
	if (batch_scratch(c, n) != 0) return 0;
	batch_layers(c, toks, n);
	c->pos += n;
	return n;
}

const float *hakm_forward_batch(hakm_ctx *c, const int *toks, int n) {
	if (n > c->max_seq - c->pos) n = c->max_seq - c->pos;
	if (n == 1) return hakm_forward(c, toks[0]);
	if (!hakm_prefill_batch(c, toks, n)) return NULL;
	/* final norm + lm_head — LAST token only (the rest of the batch only
	   needed to populate the KV cache; skipping their vocab matmul saves ~10%
	   of prefill compute on the 3B). */
	int D = c->d_model;
	rmsnorm(c->xn, c->bxb + (size_t)(n - 1) * D, fdata(c, c->out_norm), D, c->rms_eps);
	matmul(c->logits, c->xn, &c->model, c->out_weight, NULL, c->vocab, D);
	c->n_head++;
	return c->logits;
}

double hakm_score_batch(hakm_ctx *c, const int *toks, int n, int from) {
	if (n > c->max_seq - c->pos) n = c->max_seq - c->pos;
	if (n < 2 || batch_scratch(c, n) != 0) return -1;
	batch_layers(c, toks, n);
	enum { R = 16 };
	int D = c->d_model, V = c->vocab;
	float *xn = malloc((size_t)R * D * sizeof(float)), *lg = malloc((size_t)R * V * sizeof(float));
	double nll = 0;
	if (!xn || !lg) { free(xn); free(lg); return -1; }
	if (from < 0) from = 0;
	for (int b0 = from; b0 < n - 1; b0 += R) {
		int r = n - 1 - b0 < R ? n - 1 - b0 : R;
		for (int i = 0; i < r; i++)
			rmsnorm(xn + (size_t)i * D, c->bxb + (size_t)(b0 + i) * D, fdata(c, c->out_norm), D, c->rms_eps);
		matmul_batch(lg, xn, &c->model, c->out_weight, NULL, V, D, r);
		for (int i = 0; i < r; i++) {
			const float *z = lg + (size_t)i * V;
			float mx = z[0];
			for (int v = 1; v < V; v++) if (z[v] > mx) mx = z[v];
			double se = 0;
			for (int v = 0; v < V; v++) se += exp((double)z[v] - mx);
			nll += log(se) + mx - z[toks[b0 + i + 1]];
		}
	}
	free(xn); free(lg);
	c->pos += n;
	return nll;
}
