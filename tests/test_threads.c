/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_threads.c — a matmul gives the same bits whatever the thread count.
 * The threads take 64-row chunks off a counter, whole eight-row packs, so
 * which rows go by the packs no longer depends on how many threads there are.
 * With a fixed share each, a share that was not a multiple of eight (2048
 * rows over 3 or 6 threads) sent its last rows by the one-row dots, and the
 * bits changed with HAKM_THREADS. Prints one digest of every output bit:
 * q4_k and q6_k, a batch and a single token, three tensors in one pass (q, k,
 * v) and gate and up with SwiGLU, rows not a multiple of 64 or of 8. `make
 * test` runs it at 1, 2, 3, 4 and 6 threads and the digests must agree. */
#include "../src/nn.h"
#include "../src/quant.h"
#include "../src/loader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rs = 7;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static uint64_t h = 1469598103934665603ull;
static void mix(const float *x, size_t n) {
	for (size_t i = 0; i < n; i++) { uint32_t b; memcpy(&b, &x[i], 4); h = (h ^ b) * 1099511628211ull; }
}
static uint16_t h16(float f) {   /* positive normal halves only */
	uint32_t b; memcpy(&b, &f, 4);
	return (uint16_t)(((b >> 23) - 127 + 15) << 10 | ((b >> 13) & 0x3FF));
}

/* one quantized tensor of `rows` rows of n_in, random fields, sane scales */
static unsigned char *mk(mlf2_tensor *t, int type, int rows, int n_in, size_t off) {
	size_t rb = quant_row_bytes(type, n_in), nb = rb * (size_t)rows;
	unsigned char *d = malloc(nb);
	for (size_t i = 0; i < nb; i++) d[i] = (unsigned char)rnd();
	for (int r = 0; r < rows; r++)
		for (int i = 0; i < n_in / QK_K; i++) {
			unsigned char *row = d + (size_t)r * rb;
			if (type == MLF2_TYPE_Q4_K) {
				((block_q4_K *)row)[i].d = h16(0.0005f + (rnd() % 100) / 20000.0f);
				((block_q4_K *)row)[i].dmin = h16(0.0002f + (rnd() % 100) / 50000.0f);
			} else ((block_q6_K *)row)[i].d = h16(0.0005f + (rnd() % 100) / 20000.0f);
		}
	memset(t, 0, sizeof *t);
	t->type = (uint32_t)type; t->n_dims = 2; t->dims[0] = (uint64_t)n_in; t->dims[1] = (uint64_t)rows;
	t->data_off = off; t->nbytes = nb;
	return d;
}

int main(void) {
	enum { N_IN = 512, B = 16, NT = 5 };
	/* q, k, v (2048, 256, 196 rows: 196 is no multiple of 64 or of 8), and
	   gate and up (1004 rows, nor that), alternating q4_k and q6_k */
	static const int rows[NT] = { 2048, 256, 196, 1004, 1004 };
	static const int types[NT] = { MLF2_TYPE_Q4_K, MLF2_TYPE_Q6_K, MLF2_TYPE_Q4_K, MLF2_TYPE_Q6_K, MLF2_TYPE_Q4_K };
	mlf2_tensor t[NT];
	unsigned char *part[NT];
	size_t off = 0, total = 0;
	for (int k = 0; k < NT; k++) { part[k] = mk(&t[k], types[k], rows[k], N_IN, off); off += t[k].nbytes; }
	total = off;
	unsigned char *data = malloc(total);
	for (int k = 0; k < NT; k++) { memcpy(data + t[k].data_off, part[k], t[k].nbytes); free(part[k]); }
	hakm_model m;
	memset(&m, 0, sizeof m);
	m.data = data;
	float *x = malloc((size_t)B * N_IN * sizeof(float));
	for (int i = 0; i < B * N_IN; i++) x[i] = (int)(rnd() % 20001 - 10000) / 4000.0f;
	float bias[2048];
	for (int i = 0; i < 2048; i++) bias[i] = (int)(rnd() % 2001 - 1000) / 1000.0f;
	float *o[NT];
	for (int k = 0; k < NT; k++) o[k] = calloc((size_t)B * (size_t)rows[k], sizeof(float));
	for (int b = 1; b <= B; b += B - 1) {   /* a single token, then the batch */
		const mlf2_tensor *qkv[3] = { &t[0], &t[1], &t[2] };
		const float *bs[3] = { bias, bias, bias };
		matmul_multi(3, o, qkv, bs, rows, x, &m, N_IN, b, 0);
		for (int k = 0; k < 3; k++) mix(o[k], (size_t)b * (size_t)rows[k]);
		const mlf2_tensor *gu[2] = { &t[3], &t[4] };
		matmul_multi(2, o + 3, gu, NULL, rows + 3, x, &m, N_IN, b, 1);
		mix(o[3], (size_t)b * (size_t)rows[3]);
		matmul_batch(o[0], x, &m, &t[0], NULL, rows[0], N_IN, b);
		mix(o[0], (size_t)b * (size_t)rows[0]);
	}
	printf("%016llx\n", (unsigned long long)h);
	for (int k = 0; k < NT; k++) free(o[k]);
	free(x); free(data);
	return 0;
}
