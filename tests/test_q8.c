/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_q8.c — the fused Q8_0 dot (SIMD) must agree with dequant·dot in float,
 * and the Q8_0 dequant must match the block formula exactly. Synthetic blocks
 * with a fixed seed: no weights needed, runs under ASan from `make test_q8`. */
#include "../src/quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t t_f16(float f) {   /* round-to-nearest, normal range only */
	uint32_t x; memcpy(&x, &f, 4);
	uint32_t sign = (x >> 16) & 0x8000;
	int32_t  exp  = (int32_t)((x >> 23) & 0xff) - 127 + 15;
	uint32_t man  = x & 0x7fffff;
	if (exp <= 0) return (uint16_t)sign;
	if (exp >= 31) return (uint16_t)(sign | 0x7c00);
	uint32_t h = sign | ((uint32_t)exp << 10) | (man >> 13);
	if (man & 0x1000) h++;
	return (uint16_t)h;
}

int main(void) {
	const int N = 4096;                 /* one row: 128 blocks */
	srand(7);
	block_q8_0 *row = malloc((size_t)(N / 32) * sizeof(block_q8_0));
	float *x = malloc((size_t)N * sizeof(float)), *w = malloc((size_t)N * sizeof(float));
	for (int i = 0; i < N / 32; i++) {
		row[i].d = t_f16(0.001f + (float)(rand() % 1000) / 10000.0f);
		for (int l = 0; l < 32; l++) row[i].qs[l] = (int8_t)(rand() % 255 - 127);
	}
	for (int i = 0; i < N; i++) x[i] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;

	int fails = 0;
	/* 1. dequant matches the formula bit-for-bit */
	dequant_q8_0(row, w, N);
	for (int i = 0; i < N; i++) {
		float want = f16_to_f32(row[i / 32].d) * (float)row[i / 32].qs[i % 32];
		if (w[i] != want) { fails++; if (fails < 4) printf("  FAIL dequant[%d] %g != %g\n", i, w[i], want); }
	}
	printf("  %s dequant_q8_0 matches block formula (%d/%d)\n", fails ? "FAIL" : "ok  ", N - fails, N);

	/* 2. fused dot vs float dot of dequant(w) · quant(x): the only error
	      allowed is the int8 activation rounding, identical on both sides */
	int8_t *xq = malloc(N); float *xs = malloc((size_t)(N / 32) * sizeof(float)), *axs = malloc((size_t)(N / 32) * sizeof(float));
	quantize_row_q8_32(x, N, xq, xs, axs);
	double ref = 0.0;
	for (int i = 0; i < N; i++) ref += (double)w[i] * ((double)xq[i] * xs[i / 32]);
	float got = q8_0_vec_dot(row, N, xq, xs);
	double rel = fabs(got - ref) / (fabs(ref) + 1e-6);
	int ok = rel < 1e-4;
	printf("  %s q8_0_vec_dot vs reference: got %.6f ref %.6f rel %.2e\n", ok ? "ok  " : "FAIL", got, ref, rel);
	fails += !ok;

	/* 3. every 32-block on its own (catches a lane/permute slip that cancels in the sum) */
	int bad = 0;
	for (int i = 0; i < N / 32; i++) {
		double r = 0.0;
		for (int l = 0; l < 32; l++) r += (double)w[i * 32 + l] * ((double)xq[i * 32 + l] * xs[i]);
		float g = q8_0_vec_dot(row + i, 32, xq + i * 32, xs + i);
		if (fabs(g - r) / (fabs(r) + 1e-6) > 1e-4) bad++;
	}
	printf("  %s per-block agreement (%d/%d)\n", bad ? "FAIL" : "ok  ", N / 32 - bad, N / 32);
	fails += bad;

	/* 4. every half converts exactly (the hardware path where there is one):
	      the value is the formula, NaNs aside */
	int hbad = 0;
	for (uint32_t h = 0; h < 65536; h++) {
		int e = (h >> 10) & 0x1f, m = h & 0x3ff;
		if (e == 31 && m) continue;
		float want = e == 31 ? INFINITY : e ? ldexpf((float)(1024 + m), e - 25) : ldexpf((float)m, -24);
		if (h & 0x8000) want = -want;
		float got = f16_to_f32((uint16_t)h);
		if (memcmp(&got, &want, 4)) { hbad++; if (hbad < 4) printf("  FAIL f16 %04x: %g != %g\n", (unsigned)h, got, want); }
	}
	printf("  %s f16_to_f32 exact for every half\n", hbad ? "FAIL" : "ok  ");
	fails += hbad;

	/* 5. four rows by two activations: each of the 8 results is q8_0_vec_dot's,
	      to the bit (prefill and decode stay the same numbers), at the full
	      int8 range and at lengths of one block up */
	int nbad = 0, ran = 0;
	int lens[] = { 32, 96, 1024, N };
	for (int li = 0; li < 4; li++) {
		int n = lens[li];
		size_t rb = (size_t)(n / 32) * sizeof(block_q8_0);
		block_q8_0 *rows = malloc(4 * rb);
		int8_t *xq2 = malloc((size_t)2 * n);
		float *xs2 = malloc((size_t)2 * (n / 32) * sizeof(float));
		for (int i = 0; i < 4 * n / 32; i++) {
			rows[i].d = t_f16(0.0005f + (float)(rand() % 1000) / 5000.0f);
			for (int l = 0; l < 32; l++) rows[i].qs[l] = (int8_t)(li == 1 ? (l & 1 ? 127 : -127) : rand() % 255 - 127);
		}
		for (int i = 0; i < 2 * n; i++) xq2[i] = (int8_t)(li == 1 ? -127 : rand() % 255 - 127);
		for (int i = 0; i < 2 * (n / 32); i++) xs2[i] = (float)(rand() % 1000 + 1) / 3000.0f;
		float t[8];
		if (q8_0_dot_4x2(rows, rb, n, xq2, xs2, t)) {
			ran = 1;
			for (int k = 0; k < 8; k++) {
				float want = q8_0_vec_dot((const char *)rows + (size_t)(k / 2) * rb, n,
				                          xq2 + (size_t)(k % 2) * n, xs2 + (size_t)(k % 2) * (n / 32));
				if (memcmp(&t[k], &want, 4)) { nbad++; if (nbad < 4) printf("  FAIL 4x2 n=%d [%d]: %.9g != %.9g\n", n, k, t[k], want); }
			}
		}
		free(rows); free(xq2); free(xs2);
	}
	if (ran) printf("  %s q8_0_dot_4x2 is q8_0_vec_dot to the bit\n", nbad ? "FAIL" : "ok  ");
	else printf("  skip q8_0_dot_4x2 (no AVX2+FMA here)\n");
	fails += nbad;

	/* 6. Q4_K and Q6_K eight rows at a time: every row and activation within
	      float rounding of the dot of the dequantized rows in double, and an
	      activation's results the same to the bit however many share the call */
	{
		const int n = 1024, nsb = n / 32;
		size_t rb4 = (size_t)(n / QK_K) * sizeof(block_q4_K), rb6 = (size_t)(n / QK_K) * sizeof(block_q6_K);
		unsigned char *w4 = malloc(8 * rb4), *w6 = malloc(8 * rb6);
		for (size_t i = 0; i < 8 * rb4; i++) w4[i] = (unsigned char)rand();
		for (size_t i = 0; i < 8 * rb6; i++) w6[i] = (unsigned char)rand();
		for (int i = 0; i < 8 * n / QK_K; i++) {
			block_q4_K *b4 = (block_q4_K *)w4 + i;
			b4->d = t_f16(0.0005f + (float)(rand() % 100) / 20000.0f);
			b4->dmin = t_f16(0.0002f + (float)(rand() % 100) / 50000.0f);
			((block_q6_K *)w6 + i)->d = t_f16(0.0005f + (float)(rand() % 100) / 20000.0f);
		}
		int8_t *aq = malloc((size_t)4 * n);
		float *as = malloc((size_t)4 * nsb * sizeof(float)), *aa = malloc((size_t)4 * nsb * sizeof(float));
		float *xa = malloc((size_t)n * sizeof(float)), *wd = malloc((size_t)n * sizeof(float));
		for (int a = 0; a < 4; a++) {
			for (int i = 0; i < n; i++) xa[i] = ((float)rand() / RAND_MAX - 0.5f) * (i % 61 ? 2.0f : 30.0f);
			quantize_row_q8_32(xa, n, aq + (size_t)a * n, as + (size_t)a * nsb, aa + (size_t)a * nsb);
		}
		for (int kind = 0; kind < 2; kind++) {
			size_t psz = kind ? q6k_pack8_size(n) : q4k_pack8_size(n);
			if (!psz) { printf("  skip q%dk_pack8 (no AVX2+FMA or sdot here)\n", kind ? 6 : 4); continue; }
			void *pk = malloc(psz);
			const unsigned char *rows = kind ? w6 : w4;
			size_t rb = kind ? rb6 : rb4;
			if (kind) q6k_pack8(rows, rb, n, pk); else q4k_pack8(rows, rb, n, pk);
			float o4[32], o1[8];
			if (kind) q6k_dot_pack8(pk, n, 4, aq, as, o4); else q4k_dot_pack8(pk, n, 4, aq, as, aa, o4);
			int bad = 0, same = 0;
			double worst = 0;
			for (int r = 0; r < 8; r++) {
				if (kind) dequant_q6_K(rows + (size_t)r * rb, wd, n); else dequant_q4_K(rows + (size_t)r * rb, wd, n);
				for (int a = 0; a < 4; a++) {
					double ref = 0, mag = 0;
					for (int J = 0; J < nsb; J++) {
						double sj = 0;
						for (int l = 0; l < 32; l++) sj += (double)wd[J * 32 + l] * aq[(size_t)a * n + J * 32 + l];
						ref += sj * as[(size_t)a * nsb + J];
						mag += fabs(sj * as[(size_t)a * nsb + J]);
					}
					double e = fabs(o4[a * 8 + r] - ref) / (mag + 1e-9);
					if (e > worst) worst = e;
					bad += e > 1e-5;
				}
			}
			for (int a = 0; a < 4; a++) {
				if (kind) q6k_dot_pack8(pk, n, 1, aq + (size_t)a * n, as + (size_t)a * nsb, o1);
				else q4k_dot_pack8(pk, n, 1, aq + (size_t)a * n, as + (size_t)a * nsb, aa + (size_t)a * nsb, o1);
				same += !memcmp(o1, o4 + 8 * a, sizeof o1);
			}
			printf("  %s q%dk_pack8 matches the dequantized rows (worst %.1e of the terms' size)\n", bad ? "FAIL" : "ok  ", kind ? 6 : 4, worst);
			printf("  %s q%dk_pack8 gives an activation the same bits alone or four at a time\n", same == 4 ? "ok  " : "FAIL", kind ? 6 : 4);
			fails += bad + (4 - same);
			free(pk);
		}
		/* 7. the one-row decode dots, q4k_vec_dot and q6k_vec_dot, against the
		      same reference: every scale and min pattern (random scale bytes),
		      every row and activation */
		for (int kind = 0; kind < 2; kind++) {
			const unsigned char *rows = kind ? w6 : w4;
			size_t rb = kind ? rb6 : rb4;
			int bad = 0;
			double worst = 0;
			for (int r = 0; r < 8; r++) {
				if (kind) dequant_q6_K(rows + (size_t)r * rb, wd, n); else dequant_q4_K(rows + (size_t)r * rb, wd, n);
				for (int a = 0; a < 4; a++) {
					const int8_t *x = aq + (size_t)a * n;
					const float *xs = as + (size_t)a * nsb;
					float got = kind ? q6k_vec_dot(rows + (size_t)r * rb, n, x, xs)
					                 : q4k_vec_dot(rows + (size_t)r * rb, n, x, xs, aa + (size_t)a * nsb);
					double ref = 0, mag = 0;
					for (int J = 0; J < nsb; J++) {
						double sj = 0;
						for (int l = 0; l < 32; l++) sj += (double)wd[J * 32 + l] * x[J * 32 + l];
						ref += sj * xs[J];
						mag += fabs(sj * xs[J]);
					}
					double e = fabs(got - ref) / (mag + 1e-9);
					if (e > worst) worst = e;
					bad += e > 1e-5;
				}
			}
			printf("  %s q%dk_vec_dot matches the dequantized rows (worst %.1e of the terms' size)\n", bad ? "FAIL" : "ok  ", kind ? 6 : 4, worst);
			fails += bad;
		}
		free(w4); free(w6); free(aq); free(as); free(aa); free(xa); free(wd);
	}

	free(row); free(x); free(w); free(xq); free(xs); free(axs);
	printf(fails ? "test_q8: FAILED\n" : "test_q8: all passed\n");
	return fails ? 1 : 0;
}
