/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_neon.c — the NEON dots run on any host. `make arm-check` builds this
 * three times against src/quant.c: plain C, NEON and NEON with sdot, the last
 * two through tests/neon/arm_neon.h (a scalar model of each intrinsic), and
 * the three must print the same bits. The one-row q4_k, q6_k and q8_0 dots over
 * fixed random rows and activations, the extremes of every field included,
 * printed exactly (%a). This Mac cannot run arm64 code; this runs the NEON
 * arithmetic anyway. */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t rs = 1;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static uint16_t h16(float f) {   /* positive normal halves only */
	uint32_t b; memcpy(&b, &f, 4);
	return (uint16_t)(((b >> 23) - 127 + 15) << 10 | ((b >> 13) & 0x3FF));
}
int main(void) {
	static const int ns[] = { 256, 512, 2048, 2816 };
	for (int k = 0; k < 4; k++) {
		int n = ns[k], nsb = n / 32;
		int8_t *xq = malloc(n); float *x = malloc(n * 4), *xs = malloc(nsb * 4), *axs = malloc(nsb * 4);
		size_t r4 = (size_t)(n / QK_K) * sizeof(block_q4_K), r6 = (size_t)(n / QK_K) * sizeof(block_q6_K), r8 = (size_t)nsb * sizeof(block_q8_0);
		unsigned char *w4 = malloc(r4), *w6 = malloc(r6), *w8 = malloc(r8);
		for (int rep = 0; rep < 40; rep++) {
			for (int i = 0; i < n; i++) x[i] = ((int)(rnd() % 20001) - 10000) / 5000.0f * (i % 53 ? 1 : 20);
			if (rep % 7 == 3) for (int i = 0; i < n; i++) x[i] = (i & 1) ? 100.0f : -100.0f;   /* extremes: |xq| = 127 */
			quantize_row_q8_32(x, n, xq, xs, axs);
			for (size_t i = 0; i < r4; i++) w4[i] = (unsigned char)rnd();
			for (size_t i = 0; i < r6; i++) w6[i] = (unsigned char)rnd();
			for (size_t i = 0; i < r8; i++) w8[i] = (unsigned char)rnd();
			if (rep % 7 == 4) { memset(w4, 0xFF, r4); memset(w6, 0xFF, r6); memset(w8, 0x80, r8); }   /* extremes of every field */
			for (int i = 0; i < n / QK_K; i++) {
				((block_q4_K *)w4)[i].d = h16(0.001f + (rnd() % 100) / 10000.0f);
				((block_q4_K *)w4)[i].dmin = h16(0.0005f + (rnd() % 100) / 20000.0f);
				((block_q6_K *)w6)[i].d = h16(0.001f + (rnd() % 100) / 10000.0f);
			}
			for (int i = 0; i < nsb; i++) ((block_q8_0 *)w8)[i].d = h16(0.001f + (rnd() % 100) / 10000.0f);
			printf("%d %d %a %a %a\n", n, rep, q4k_vec_dot(w4, n, xq, xs, axs), q6k_vec_dot(w6, n, xq, xs), q8_0_vec_dot(w8, n, xq, xs));
		}
		free(xq); free(x); free(xs); free(axs); free(w4); free(w6); free(w8);
	}
	return 0;
}
