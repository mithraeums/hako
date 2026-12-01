/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_xarch.c — attention on x86 and on arm64 is the same arithmetic: the KV
 * cache, the dots, the grouped kernels and the vector exp of softmax and
 * SwiGLU, lane for lane, fused where the other fuses. `make arm-check` builds
 * this for the host's AVX2 and for the arm64 path through tests/neon's model
 * of the intrinsics, and the two must print the same digest of every output
 * bit: decoded tokens at many depths, a batch, then softmax_fast and silu_mul
 * at every tail length. */
#include "../src/model.c"
#include <stdio.h>

static uint32_t rs = 5;
static float fr(void) { rs = rs * 1664525u + 1013904223u; return (int)(rs >> 9) / 4194304.0f - 1.0f; }
static uint64_t h = 1469598103934665603ull;
static void mix(const float *x, int n) {
	for (int i = 0; i < n; i++) { uint32_t b; memcpy(&b, &x[i], 4); h = (h ^ b) * 1099511628211ull; }
}

int main(void) {
	hakm_ctx *c = calloc(1, sizeof(*c));
	c->n_kv_heads = 2; c->n_heads = 8; c->head_dim = 64; c->q_dim = 512; c->kv_dim = 128; c->n_layers = 1;
	c->max_seq = 300;
	size_t cache = (size_t)c->max_seq * c->kv_dim;
	c->k_cache = calloc(cache, sizeof(hakm_kv_t));
	c->v_cache = calloc(cache, sizeof(hakm_kv_t));
	c->att_scores = calloc((size_t)hakm_nthreads() * att_dscratch(c), sizeof(float));
	c->bscores = calloc((size_t)hakm_nthreads() * att_scratch(c), sizeof(float));
	float kv[256], q[512], att[512];
	for (int s = 0; s < 290; s++) {
		for (int i = 0; i < 256; i++) kv[i] = 2 * fr();
		kv_put(c, 0, s, kv, kv + 128);
	}
	for (int pos = 0; pos < 290; pos += 17) {
		for (int i = 0; i < 512; i++) q[i] = 2 * fr();
		att_decode(c, 0, pos, q, att);
		mix(att, 512);
	}
	int n = 24;
	c->bq = malloc((size_t)n * 512 * sizeof(float));
	c->batt = malloc((size_t)n * 512 * sizeof(float));
	for (int i = 0; i < n * 512; i++) c->bq[i] = 2 * fr();
	att_job aj = { c, 0, 0, n, 0, 0, 200, NULL, NULL, NULL, 1 };
	att_batch_run(&aj);
	mix(c->batt, n * 512);
	float x[64], u[64];
	for (int len = 1; len <= 64; len++) {
		for (int i = 0; i < len; i++) { x[i] = 40 * fr(); u[i] = 1 + fr(); }
		softmax_fast(x, len);
		mix(x, len);
		for (int i = 0; i < len; i++) x[i] = 100 * fr();
		silu_mul(x, u, len);
		mix(x, len);
	}
	printf("%016llx\n", (unsigned long long)h);
	free(c->k_cache); free(c->v_cache); free(c->att_scores); free(c->bscores);
	free(c->bq); free(c->batt); free(c);
	return 0;
}
