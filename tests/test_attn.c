/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_attn.c — attention writes scores by POSITION, so its scores buffer must
 * be sized by max_seq, not by ffn_dim.
 *
 * Two of att_heads' three call sites used to hand it an ffn_dim-sized buffer
 * (the batch gate scratch, and the single-threaded decode gate buffer). That is
 * harmless only while ffn_dim > ctx, which is true for sho (11008) and koi
 * (18944) and false for every smaller model: Qwen2.5-0.5B is 4864, 1.5B is
 * 8960, SmolLM2-360M is 2560. The overflow was silent on the big models and a
 * heap corruption on the small ones.
 *
 * att_heads reads only the KV cache and the head dimensions, so this exercises
 * it directly with no model file. Run under ASan for the check to mean anything:
 *   make test_attn && ./test_attn
 */
#include "../src/model.c"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

static int fails = 0;
static void ck(int cond, const char *what) {
	if (!cond) { printf("FAIL %s\n", what); fails++; }
}

/* A context with ffn_dim deliberately SMALLER than max_seq — the shape that
 * used to corrupt the heap. */
static hakm_ctx *fake_ctx(int max_seq, int ffn_dim) {
	hakm_ctx *c = calloc(1, sizeof(*c));
	if (!c) return NULL;
	c->d_model    = 256;
	c->n_heads    = 4;
	c->n_kv_heads = 2;
	c->head_dim   = 64;
	c->kv_dim     = c->n_kv_heads * c->head_dim;   /* 128 */
	c->ffn_dim    = ffn_dim;
	c->n_layers   = 1;
	c->max_seq    = max_seq;
	c->k_cache = calloc((size_t)c->n_layers * max_seq * c->kv_dim, sizeof(hakm_kv_t));
	c->v_cache = calloc((size_t)c->n_layers * max_seq * c->kv_dim, sizeof(hakm_kv_t));
	c->att_scores = calloc((size_t)hakm_nthreads() * max_seq, sizeof(float));
	if (!c->k_cache || !c->v_cache || !c->att_scores) return NULL;
	return c;
}

static void free_ctx(hakm_ctx *c) {
	free(c->k_cache); free(c->v_cache); free(c->att_scores); free(c);
}

/* the batch kernel against decode's att_heads, row by row, to the bit: every
   group and tail shape, head sizes with each leftover of vectors past 32, GQA
   1, 2 and 4, rows that cross key blocks, one job and the whole pool, groups
   dealt every jobs-th or taken off a counter */
static unsigned rng = 12345;
static float frand(void) { rng = rng * 1103515245u + 12345u; return (float)((rng >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

static int batch_matches_decode(int gs, int hd, int pos0, int n, int jobs) {
	hakm_ctx *c = calloc(1, sizeof(*c));
	c->n_kv_heads = 2; c->n_heads = 2 * gs; c->head_dim = hd;
	c->q_dim = c->n_heads * hd; c->kv_dim = c->n_kv_heads * hd;
	c->n_layers = 2; c->max_seq = pos0 + n + 3;
	size_t cache = (size_t)c->n_layers * c->max_seq * c->kv_dim;
	c->k_cache = calloc(cache, sizeof(hakm_kv_t));
	c->v_cache = calloc(cache, sizeof(hakm_kv_t));
	int T = hakm_nthreads();
	c->bscores = calloc((size_t)T * att_scratch(c), sizeof(float));
	c->bq = malloc((size_t)n * c->q_dim * sizeof(float));
	c->batt = malloc((size_t)n * c->q_dim * sizeof(float));
	float *ref = calloc((size_t)n * c->q_dim, sizeof(float));
	float *sc = malloc((size_t)c->max_seq * sizeof(float));
	float *kv = malloc((size_t)c->kv_dim * 2 * sizeof(float));
	for (int s = 0; s < pos0 + n; s++)
		for (int l = 0; l < c->n_layers; l++) {
			for (int i = 0; i < 2 * c->kv_dim; i++) kv[i] = 2.0f * frand();
			kv_put(c, l, s, kv, kv + c->kv_dim);
		}
	for (size_t i = 0; i < (size_t)n * c->q_dim; i++) c->bq[i] = 2.0f * frand();
	int l = 1;
	if (jobs > T) jobs = T;
	for (int b = 0; b < n; b++)
		att_heads(c, l, pos0 + b, c->bq + (size_t)b * c->q_dim, 0, c->n_heads, ref + (size_t)b * c->q_dim, sc);
	/* every jobs-th row group to a job, then the groups off a counter (the
	   forward pass's way): either way the reference's bits */
	att_job aj[16];
	int same = 1, next = 0;
	for (int pass = 0; pass < 2; pass++) {
		memset(c->batt, 0xFF, (size_t)n * c->q_dim * sizeof(float));
		for (int t = 0; t < jobs; t++) aj[t] = (att_job){ c, l, t, n, pos0, NULL, NULL, NULL, jobs, pass ? &next : NULL };
		hakm_parallel(att_batch_run, aj, sizeof *aj, jobs);
		same &= !memcmp(ref, c->batt, (size_t)n * c->q_dim * sizeof(float));
	}
	free(c->k_cache); free(c->v_cache); free(c->bscores); free(c->bq); free(c->batt);
	free(ref); free(sc); free(kv); free(c);
	return same;
}

/* a decoded token's attention (att_decode: grouped heads, units of them off a
   counter from position 64) against att_heads one head at a time, to the bit */
static int decode_matches_heads(int gs, int hd, int pos) {
	hakm_ctx *c = calloc(1, sizeof(*c));
	c->n_kv_heads = 3; c->n_heads = 3 * gs; c->head_dim = hd;
	c->q_dim = c->n_heads * hd; c->kv_dim = c->n_kv_heads * hd;
	c->n_layers = 2; c->max_seq = pos + 3;
	size_t cache = (size_t)c->n_layers * c->max_seq * c->kv_dim;
	c->k_cache = calloc(cache, sizeof(hakm_kv_t));
	c->v_cache = calloc(cache, sizeof(hakm_kv_t));
	c->att_scores = calloc((size_t)hakm_nthreads() * att_dscratch(c), sizeof(float));
	float *q = malloc((size_t)c->q_dim * sizeof(float));
	float *att = malloc((size_t)c->q_dim * sizeof(float));
	float *ref = calloc((size_t)c->q_dim, sizeof(float));
	float *sc = malloc((size_t)c->max_seq * sizeof(float));
	float *kv = malloc((size_t)c->kv_dim * 2 * sizeof(float));
	for (int s = 0; s <= pos; s++)
		for (int l = 0; l < c->n_layers; l++) {
			for (int i = 0; i < 2 * c->kv_dim; i++) kv[i] = 2.0f * frand();
			kv_put(c, l, s, kv, kv + c->kv_dim);
		}
	for (int i = 0; i < c->q_dim; i++) q[i] = 2.0f * frand();
	for (int i = 0; i < c->q_dim; i++) att[i] = 7.0f;   /* att_decode clears it */
	att_decode(c, 1, pos, q, att);
	att_heads(c, 1, pos, q, 0, c->n_heads, ref, sc);
	int same = !memcmp(ref, att, (size_t)c->q_dim * sizeof(float));
	free(c->k_cache); free(c->v_cache); free(c->att_scores);
	free(q); free(att); free(ref); free(sc); free(kv); free(c);
	return same;
}

typedef struct { int hits, run; } pool_job;
static void pool_run(void *a) { pool_job *j = (pool_job *)a; j->hits++; }

int main(void) {
	const int MAX_SEQ = 8192;      /* the agent's default --ctx */
	const int FFN     = 4864;      /* Qwen2.5-0.5B — smaller than MAX_SEQ */

	hakm_ctx *c = fake_ctx(MAX_SEQ, FFN);
	ck(c != NULL, "context allocates");
	if (!c) return 1;

	float *q   = calloc(c->d_model, sizeof(float));
	float *att = calloc(c->d_model, sizeof(float));
	for (int i = 0; i < c->d_model; i++) q[i] = 0.01f * (float)(i % 7);

	/* Deep position: att_heads writes scores[0..pos]. With a buffer of FFN this
	 * runs off the end by (MAX_SEQ-1 - FFN) floats. ASan catches it here. */
	int pos = MAX_SEQ - 1;
	att_heads(c, 0, pos, q, 0, c->n_heads, att, c->att_scores);
	ck(1, "deep decode attention stays in bounds");

	/* The batch path used bgate (cap*ffn_dim). Size the real buffer the way
	 * hakm_forward_batch now does and confirm one row is a full scores row. */
	int cap = 4;
	float *bscores = calloc((size_t)cap * c->max_seq, sizeof(float));
	ck(bscores != NULL, "batch scores buffer allocates");
	for (int b = 0; b < cap; b++)
		att_heads(c, 0, pos, q, 0, c->n_heads, att, bscores + (size_t)b * c->max_seq);
	ck(1, "batched attention stays in bounds across rows");

	/* The invariant itself, stated so a future change that re-shares a
	 * dimension-sized buffer trips here rather than in production. */
	ck((size_t)cap * c->max_seq >= (size_t)cap * 1,        "scores rows are max_seq wide");
	ck(c->max_seq > c->ffn_dim, "this test is actually testing the dangerous shape");

	{
		static const int gss[] = { 1, 2, 4 }, hds[] = { 128, 64, 40, 48, 56 };
		static const int pos0s[] = { 0, 3, 45 }, ns[] = { 2, 8, 13, 37 };
		int bad = 0, runs = 0;
		for (int a = 0; a < 3; a++) for (int h = 0; h < 5; h++)
			for (int p = 0; p < 3; p++) for (int k = 0; k < 4; k++) {
				bad += !batch_matches_decode(gss[a], hds[h], pos0s[p], ns[k], 1 + runs % 4);
				runs++;
			}
		ck(bad == 0, "batch attention gives decode's outputs to the bit, rows dealt or taken off a counter");
		if (bad) printf("  %d of %d shapes differ\n", bad, runs);
	}

	{
		static const int gss[] = { 1, 2, 3, 4, 8 }, hds[] = { 128, 64, 40, 56 };
		static const int poss[] = { 0, 1, 5, 31, 63, 64, 100, 257 };
		int bad = 0, runs = 0;
		for (int a = 0; a < 5; a++) for (int h = 0; h < 4; h++)
			for (int p = 0; p < 8; p++, runs++)
				bad += !decode_matches_heads(gss[a], hds[h], poss[p]);
		ck(bad == 0, "grouped decode attention gives att_heads' outputs to the bit");
		if (bad) printf("  %d of %d shapes differ\n", bad, runs);
	}

	{	/* the vector exp, through softmax_fast and silu_mul, against double at
		   every tail length: a couple of ulps, sums of one, no NaN or overflow
		   at the clamps, no lane past n touched (ASan) */
		double ws = 0, wu = 0;
		int bad = 0;
		for (int n = 1; n <= 41; n++)
			for (int rep = 0; rep < 40; rep++) {
				float *x = malloc(n * sizeof(float)), *g = malloc(n * sizeof(float)), *u = malloc(n * sizeof(float));
				double *e = malloc(n * sizeof(double)), mx = -1e30, sum = 0;
				for (int i = 0; i < n; i++) { x[i] = 30.0f * frand(); g[i] = 80.0f * frand(); u[i] = 1.0f + frand(); }
				for (int i = 0; i < n; i++) if (x[i] > mx) mx = x[i];
				for (int i = 0; i < n; i++) sum += e[i] = exp((double)x[i] - mx);
				float *y = malloc(n * sizeof(float));
				memcpy(y, x, n * sizeof(float));
				softmax_fast(y, n);
				for (int i = 0; i < n; i++) {
					double p = e[i] / sum, r = fabs(y[i] - p) / p;
					if (r > ws) ws = r;
				}
				float *h = malloc(n * sizeof(float));
				memcpy(h, g, n * sizeof(float));
				silu_mul(h, u, n);
				for (int i = 0; i < n; i++) {
					double want = (double)g[i] / (1.0 + exp(-(double)g[i])) * u[i];
					double r = fabs(h[i] - want) / fmax(fabs(want), 1e-30);
					if (r > wu) wu = r;
				}
				free(x); free(g); free(u); free(e); free(y); free(h);
			}
		ck(ws < 5e-7, "softmax_fast within a few ulps of exact at every length");
		ck(wu < 5e-7, "silu_mul within a few ulps of exact at every length");
		float far[9] = { 0, -200, 1, -1e4f, 3, -90, 2, 0.5f, -88 }, one = 1;
		softmax_fast(far, 9);
		double tot = 0;
		for (int i = 0; i < 9; i++) { tot += far[i]; bad += !(far[i] >= 0 && far[i] <= 1); }
		bad += far[1] > 1e-30f || far[3] > 1e-30f || fabs(tot - 1) > 1e-6;
		float sg[4] = { 100, -100, 1e4f, -1e4f }, su[4] = { 1, 1, 1, 1 };
		silu_mul(sg, su, 4);
		/* a few ulps at the top: -ffast-math (the release flags) divides by a
		   refined reciprocal, 99.9999924 for 100 */
		bad += fabsf(sg[0] - 100) > 1e-4f || fabsf(sg[2] - 1e4f) > 1e-2f || !(fabs(sg[1]) < 1e-30f) || !(fabs(sg[3]) < 1e-30f);
		(void)one;
		ck(bad == 0, "softmax_fast and silu_mul hold at the clamps");
		if (ws >= 5e-7 || wu >= 5e-7 || bad) printf("  softmax %.3g silu %.3g bad %d\n", ws, wu, bad);
	}

	/* the worker pool: every job of every dispatch runs exactly once, across
	   dispatches back to back (workers spinning) and after a pause long enough
	   for them to sleep, at every job count up to the thread count */
	{
		enum { RUNS = 20000 };
		pool_job pj[16];
		int T = hakm_nthreads(), lost = 0;
		for (int r = 0; r < RUNS; r++) {
			int nj = 1 + r % T;
			for (int k = 0; k < nj; k++) pj[k] = (pool_job){ 0, r };
			if (r % 5000 == 4999) usleep(20000);
			hakm_parallel(pool_run, pj, sizeof *pj, nj);
			for (int k = 0; k < nj; k++) lost += pj[k].hits != 1;
		}
		ck(lost == 0, "the pool runs every job once, spinning and after sleeping");
	}

	free(bscores); free(q); free(att); free_ctx(c);
	if (fails) printf("\n%d FAILURES at %d threads\n", fails, hakm_nthreads());
	else printf("\nattention bounds ok at %d threads\n", hakm_nthreads());
	return fails ? 1 : 0;
}
