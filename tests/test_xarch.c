/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_xarch.c — attention on x86 and on arm64 is the same arithmetic: the KV
 * cache, the dots, the grouped kernels and the vector exp of softmax and
 * SwiGLU, lane for lane, fused where the other fuses. `make arm-check` builds
 * this for the host's AVX2 and for the arm64 path through tests/neon's model
 * of the intrinsics, and the two must print the same digest of every output
 * bit: decoded tokens at many depths, a batch, then softmax_fast and silu_mul
 * at every tail length, then the batched matmuls' eight-row Q4_K and Q6_K
 * packs (AVX2 and FMA against sdot). */
#include "../src/model.c"
#include <stdio.h>

static uint32_t rs = 5;
static float fr(void) { rs = rs * 1664525u + 1013904223u; return (int)(rs >> 9) / 4194304.0f - 1.0f; }
static uint64_t h = 1469598103934665603ull;
static void mix(const float *x, int n) {
	for (int i = 0; i < n; i++) { uint32_t b; memcpy(&b, &x[i], 4); h = (h ^ b) * 1099511628211ull; }
}
static void mixb(const unsigned char *p, size_t n) {
	for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
}
static uint16_t h16(float f) {   /* positive normal halves only */
	uint32_t b; memcpy(&b, &f, 4);
	return (uint16_t)(((b >> 23) - 127 + 15) << 10 | ((b >> 13) & 0x3FF));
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
	att_job aj = { c, 0, 0, n, 200, NULL, NULL, NULL, 1, NULL };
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
	/* the eight-row packs of the batched matmuls: AVX2's maddubs and arm64's
	   sdot by element, the same pack bytes (Q4_K whole, Q6_K's values; its
	   scales are kept differently) and the same results for one to four
	   activations, random fields and their extremes */
	static const int ns[] = { 256, 1024, 2048, 2816 };
	for (int k = 0; k < 4; k++) {
		int n = ns[k], nsb = n / 32;
		size_t rb4 = (size_t)(n / QK_K) * sizeof(block_q4_K), rb6 = (size_t)(n / QK_K) * sizeof(block_q6_K);
		size_t p4 = q4k_pack8_size(n), p6 = q6k_pack8_size(n);
		if (!p4 || !p6) { printf("no eight-row pack on this path\n"); return 1; }
		unsigned char *w4 = malloc(8 * rb4), *w6 = malloc(8 * rb6), *pk = malloc(p4 > p6 ? p4 : p6);
		int8_t *aq = malloc((size_t)4 * n);
		float *as = malloc((size_t)4 * nsb * sizeof(float)), *aa = malloc((size_t)4 * nsb * sizeof(float));
		float *xa = malloc((size_t)n * sizeof(float)), o[32];
		for (int rep = 0; rep < 3; rep++) {
			for (size_t i = 0; i < 8 * rb4; i++) { rs = rs * 1664525u + 1013904223u; w4[i] = (unsigned char)(rs >> 24); }
			for (size_t i = 0; i < 8 * rb6; i++) { rs = rs * 1664525u + 1013904223u; w6[i] = (unsigned char)(rs >> 24); }
			if (rep == 2) { memset(w4, 0xFF, 8 * rb4); memset(w6, 0xFF, 8 * rb6); }
			for (int i = 0; i < 8 * n / QK_K; i++) {
				((block_q4_K *)w4)[i].d = h16(0.0005f + (fr() + 1) / 2000);
				((block_q4_K *)w4)[i].dmin = h16(0.0002f + (fr() + 1) / 5000);
				((block_q6_K *)w6)[i].d = h16(0.0005f + (fr() + 1) / 2000);
			}
			for (int a = 0; a < 4; a++) {
				for (int i = 0; i < n; i++) xa[i] = rep == 2 ? ((i + a) & 1 ? 100.0f : -100.0f) : 3 * fr();
				quantize_row_q8_32(xa, n, aq + (size_t)a * n, as + (size_t)a * nsb, aa + (size_t)a * nsb);
			}
			q4k_pack8(w4, rb4, n, pk);
			mixb(pk, p4);
			for (int na = 1; na <= 4; na++) { q4k_dot_pack8(pk, n, na, aq, as, aa, o); mix(o, 8 * na); }
			q6k_pack8(w6, rb6, n, pk);
			mixb(pk, (size_t)n * 8);
			for (int na = 1; na <= 4; na++) { q6k_dot_pack8(pk, n, na, aq, as, o); mix(o, 8 * na); }
		}
		free(w4); free(w6); free(pk); free(aq); free(as); free(aa); free(xa);
	}
	printf("%016llx\n", (unsigned long long)h);
	free(c->k_cache); free(c->v_cache); free(c->att_scores); free(c->bscores);
	free(c->bq); free(c->batt); free(c);
	return 0;
}
