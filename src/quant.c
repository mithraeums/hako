/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/*
 * quant.c — k-quant dequant (Q4_K, Q6_K) + fp16 widen.
 *
 * Bit layouts follow ggml's reference dequantize_row_q4_K / _q6_K so blocks
 * copied verbatim from a GGUF decode identically. Scalar and correctness-first;
 * SIMD matmul paths live in kernels, not here.
 */
#include "quant.h"
#include "../include/mlf2.h"

#include <string.h>
#include <math.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>       /* every NEON path needs it, not only the dot-product one */
#endif
#if defined(__ARM_FEATURE_DOTPROD)
#define HAKM_NEON_DOTPROD 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define HAKM_AVX2 1
#endif
#if defined(__F16C__) && !defined(HAKM_AVX2)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON)
/* acc + the dot of 16 int8 pairs, four products a lane: sdot where the core
   has it, else one product per 16-bit lane widened to 32 bits right away
   (stacking four, up to 4 x 16384, in one int16 lane overflowed on large
   weights). Lane sums differ between the two, their total does not */
static inline int32x4_t neon_dot16(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(HAKM_NEON_DOTPROD)
	return vdotq_s32(acc, a, b);
#else
	acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
	return vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
#endif
}
#endif

#if defined(HAKM_AVX2) && !defined(__FMA__)
/* horizontal sum of 8 int32 lanes (pre-FMA fallback path only — the FMA
 * q4k path keeps lane sums vectorized and hsums floats once per row). */
static inline int hsum256_epi32(__m256i v) {
	__m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
	                          _mm256_extracti128_si256(v, 1));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
	return _mm_cvtsi128_si32(s);
}
#endif

/* IEEE half -> float, exact. The hardware converts in one instruction where it
   can (every kernel calls this once per 32 weights, per activation); the bit
   arithmetic below is the same value, and test_q8 checks every half. */
float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
	return _cvtsh_ss(h);
#elif defined(__aarch64__)
	__fp16 v;
	memcpy(&v, &h, sizeof v);
	return (float)v;
#else
	uint32_t sign = (uint32_t)(h & 0x8000) << 16;
	uint32_t exp  = (h >> 10) & 0x1F;
	uint32_t mant = h & 0x3FF;
	uint32_t bits;
	if (exp == 0) {
		if (mant == 0) {
			bits = sign;                       /* +/- zero */
		} else {
			/* subnormal: normalize */
			exp = 127 - 15 + 1;
			while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
			mant &= 0x3FF;
			bits = sign | (exp << 23) | (mant << 13);
		}
	} else if (exp == 0x1F) {
		bits = sign | 0x7F800000u | (mant << 13);  /* inf/nan */
	} else {
		bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
	}
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
#endif
}

/* Unpack 6-bit scale and min for sub-block j (ggml get_scale_min_k4). */
static inline void get_scale_min_k4(int j, const uint8_t *q,
                                    uint8_t *d, uint8_t *m) {
	if (j < 4) {
		*d = q[j] & 63;
		*m = q[j + 4] & 63;
	} else {
		*d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
		*m = (q[j + 4] >>  4) | ((q[j]     >> 6) << 4);
	}
}

void dequant_q4_K(const void *blocks, float *out, int nelem) {
	const block_q4_K *x = (const block_q4_K *)blocks;
	int nb = nelem / QK_K;
	float *y = out;

	for (int i = 0; i < nb; i++) {
		const float d    = f16_to_f32(x[i].d);
		const float dmin = f16_to_f32(x[i].dmin);
		const uint8_t *q = x[i].qs;
		const uint8_t *sc = x[i].scales;

		int is = 0;
		for (int j = 0; j < QK_K; j += 64) {
			uint8_t s, m;
			get_scale_min_k4(is + 0, sc, &s, &m);
			const float d1 = d * s, m1 = dmin * m;
			get_scale_min_k4(is + 1, sc, &s, &m);
			const float d2 = d * s, m2 = dmin * m;
			for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
			for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4)  - m2;
			q  += 32;
			is += 2;
		}
	}
}

void dequant_q6_K(const void *blocks, float *out, int nelem) {
	const block_q6_K *x = (const block_q6_K *)blocks;
	int nb = nelem / QK_K;
	float *y = out;

	for (int i = 0; i < nb; i++) {
		const float d = f16_to_f32(x[i].d);
		const uint8_t *ql = x[i].ql;
		const uint8_t *qh = x[i].qh;
		const int8_t  *sc = x[i].scales;

		for (int n = 0; n < QK_K; n += 128) {
			for (int l = 0; l < 32; l++) {
				const int is = l / 16;
				const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
				const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
				const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
				const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
				y[l +  0] = d * sc[is + 0] * q1;
				y[l + 32] = d * sc[is + 2] * q2;
				y[l + 64] = d * sc[is + 4] * q3;
				y[l + 96] = d * sc[is + 6] * q4;
			}
			y  += 128;
			ql += 64;
			qh += 32;
			sc += 8;
		}
	}
}

/* ── int8-activation × int4-weight fast path ── */

/* Quantize + also emit axs[k] = scale · Σ(quants) for 32-block k. The Q4_K min
 * term is dmin·m·Σx, and Σx (hence scale·Σx) depends only on the activation — so
 * folding it here once lets q4k_vec_dot skip the per-row Σx reduction AND the
 * int→float convert in its hot loop, reusing axs across every weight row/thread. */
void quantize_row_q8_32(const float *x, int n, int8_t *xq, float *xs, float *axs) {
	for (int b = 0; b < n; b += 32) {
		float amax = 0.0f;
		for (int l = 0; l < 32; l++) {
			float a = fabsf(x[b + l]);
			if (a > amax) amax = a;
		}
		float scale = amax / 127.0f;
		float inv   = scale > 0.0f ? 1.0f / scale : 0.0f;
		xs[b >> 5] = scale;
		int s = 0;
		for (int l = 0; l < 32; l++) {
			int v = (int)lrintf(x[b + l] * inv);
			if (v >  127) v =  127;
			if (v < -127) v = -127;
			xq[b + l] = (int8_t)v;
			s += v;
		}
		axs[b >> 5] = scale * (float)s;
	}
}

/* One Q4_K row · int8 activation. For each 32-wide sub-block:
 *   dot += xs · ( d·s · Σ(q·xq)  −  dmin·m · Σ(xq) )
 * q is the 4-bit weight (0..15), s/m the 6-bit sub-block scale/min, d/dmin the
 * fp16 super-block scales. Σ(q·xq) is the per-row integer MAC; the min term is
 * activation-only, so scale·Σ(xq) arrives precomputed as `axs` (per 32-block,
 * reused across every weight row/thread) — the kernel just accumulates m·axs,
 * skipping the second per-row Σx reduction. */
#if defined(HAKM_AVX2) && defined(__FMA__)
/* the 12 scale bytes of a Q4_K block as its 8 scales (bytes 0..7) and 8 mins
   (bytes 8..15), get_scale_min_k4 for all eight at once */
static inline __m128i q4k_scales16(const uint8_t *s12) {
	uint32_t u[3];
	memcpy(u, s12, 12);
	const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
	return _mm_set_epi32((int)(((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4)),
	                     (int)(u[1] & k1),
	                     (int)((u[2] & k2) | (((u[0] >> 6) & k3) << 4)),
	                     (int)(u[0] & k1));
}
#endif

float q4k_vec_dot(const void *w_row, int n_in, const int8_t *xq,
                  const float *xs, const float *axs) {
	const block_q4_K *b = (const block_q4_K *)w_row;
	int nb = n_in / QK_K;
#if defined(HAKM_AVX2) && defined(__FMA__)
	/* a block's eight xs·d·s come from one vector multiply (the scales
	   unpacked together, not one get_scale_min_k4 and scalar product each),
	   its eight dmin·m·axs from one FMA, and the sub-blocks feed four
	   accumulators, so no FMA waits on the one before it. int32 -> float is
	   exact (lane sums <= 4·15·127 = 7620) */
	const __m256i lom = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
	__m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, fmin = a0;
	for (int i = 0; i < nb; i++) {
		__m128i sm = q4k_scales16(b[i].scales);
		__m256 sv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sm));
		__m256 mv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(sm, 8)));
		__m256 d  = _mm256_set1_ps(f16_to_f32(b[i].d)), dm = _mm256_set1_ps(f16_to_f32(b[i].dmin));
		__m256 w  = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 8 * i), d), sv);
		fmin = _mm256_fmadd_ps(_mm256_mul_ps(dm, mv), _mm256_loadu_ps(axs + 8 * i), fmin);
		const uint8_t *q = b[i].qs;
		const int8_t *x = xq + (size_t)i * QK_K;
		for (int k = 0; k < 4; k += 2) {
			__m256i q0 = _mm256_loadu_si256((const __m256i *)(q + 32 * k));
			__m256i q1 = _mm256_loadu_si256((const __m256i *)(q + 32 * k + 32));
			__m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(q0, lom),
			                 _mm256_loadu_si256((const __m256i *)(x + 64 * k))), ones);
			__m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q0, 4), lom),
			                 _mm256_loadu_si256((const __m256i *)(x + 64 * k + 32))), ones);
			__m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(q1, lom),
			                 _mm256_loadu_si256((const __m256i *)(x + 64 * k + 64))), ones);
			__m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q1, 4), lom),
			                 _mm256_loadu_si256((const __m256i *)(x + 64 * k + 96))), ones);
			a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_permutevar8x32_ps(w, _mm256_set1_epi32(2 * k)), a0);
			a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_permutevar8x32_ps(w, _mm256_set1_epi32(2 * k + 1)), a1);
			a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_permutevar8x32_ps(w, _mm256_set1_epi32(2 * k + 2)), a2);
			a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_permutevar8x32_ps(w, _mm256_set1_epi32(2 * k + 3)), a3);
		}
	}
	__m256 v = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), fmin);
	__m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
	lo = _mm_hadd_ps(lo, lo);
	lo = _mm_hadd_ps(lo, lo);
	return _mm_cvtss_f32(lo);
#else
	float acc = 0.0f;
	int sb = 0;                       /* global 32-block index → xs[]/axs[] */
	for (int i = 0; i < nb; i++) {
		const float d    = f16_to_f32(b[i].d);
		const float dmin = f16_to_f32(b[i].dmin);
		const uint8_t *q  = b[i].qs;
		const uint8_t *sc = b[i].scales;
		const int8_t  *xb = xq + (size_t)i * QK_K;
		int is = 0;
		for (int g = 0; g < QK_K; g += 64) {
			uint8_t s, m;
			int iqxA, iqxB;
#if defined(__ARM_NEON)
			/* 64 weights (32 bytes) × 64 int8 activations, 16 pairs a step.
			   Low nibbles → sub-block A (xb[g..g+31]); high → B (xb[g+32..g+63]).
			   Min term rides the precomputed axs in the scalar fold — no ones-dot.
			   The integer sums are the scalar loop's, so the result is too. */
			const uint8x16_t q0 = vld1q_u8(q);
			const uint8x16_t q1 = vld1q_u8(q + 16);
			const uint8x16_t lo = vdupq_n_u8(0x0F);
			const int8x16_t loA0 = vreinterpretq_s8_u8(vandq_u8(q0, lo));
			const int8x16_t loA1 = vreinterpretq_s8_u8(vandq_u8(q1, lo));
			const int8x16_t hiB0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
			const int8x16_t hiB1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
			const int8x16_t xA0 = vld1q_s8(xb + g);
			const int8x16_t xA1 = vld1q_s8(xb + g + 16);
			const int8x16_t xB0 = vld1q_s8(xb + g + 32);
			const int8x16_t xB1 = vld1q_s8(xb + g + 48);

			iqxA = vaddvq_s32(neon_dot16(neon_dot16(vdupq_n_s32(0), loA0, xA0), loA1, xA1));
			iqxB = vaddvq_s32(neon_dot16(neon_dot16(vdupq_n_s32(0), hiB0, xB0), hiB1, xB1));
#elif defined(HAKM_AVX2)
			/* 32 weight bytes → low nibbles = sub-block A (xb[g..g+31]),
			   high nibbles = sub-block B (xb[g+32..g+63]). maddubs does the
			   uint4×int8 MAC into int16 pairs (no saturation: max 15·127·2 =
			   3810 < 32767); madd_epi16 folds pairs to int32; then hsum. The min
			   term uses precomputed axs (= scale·Σx), see the scalar fold. */
			{
				const __m256i qv     = _mm256_loadu_si256((const __m256i *)q);
				const __m256i lomask = _mm256_set1_epi8(0x0F);
				const __m256i lowA = _mm256_and_si256(qv, lomask);
				const __m256i hiB  = _mm256_and_si256(_mm256_srli_epi16(qv, 4), lomask);
				const __m256i xA   = _mm256_loadu_si256((const __m256i *)(xb + g));
				const __m256i xB   = _mm256_loadu_si256((const __m256i *)(xb + g + 32));
				const __m256i ones16 = _mm256_set1_epi16(1);

				iqxA = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lowA, xA), ones16));
				iqxB = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(hiB,  xB), ones16));
			}
#else
			iqxA = iqxB = 0;
			for (int l = 0; l < 32; l++) {
				int xa = xb[g + l], xbv = xb[g + 32 + l];
				iqxA += (q[l] & 0xF) * xa;
				iqxB += (q[l] >> 4)  * xbv;
			}
#endif
			/* +term needs the per-row integer MAC; -term folds precomputed
			   axs = scale·Σx (so xs·(… − dmin·m·Σx) = … − dmin·m·axs). */
			get_scale_min_k4(is + 0, sc, &s, &m);
			acc += xs[sb] * d * s * (float)iqxA - dmin * m * axs[sb]; sb++;
			get_scale_min_k4(is + 1, sc, &s, &m);
			acc += xs[sb] * d * s * (float)iqxB - dmin * m * axs[sb]; sb++;

			q  += 32;
			is += 2;
		}
	}
	return acc;
#endif
}

/* One Q6_K row · int8 activation. Element layout mirrors dequant_q6_K: each
 * 256-block is two 128-halves; within a half, the four 32-element groups at
 * offsets {0,32,64,96} draw their 4-bit nibbles from {ql[0..31] low,
 * ql[32..63] low, ql[0..31] high, ql[32..63] high} and 2 extra bits per value
 * from qh[0..31] (bit pairs 0/2/4/6), biased -32. Weight scales are int8 per
 * 16 elements; activation scales (xs) per 32. All MACs stay integer; ONE
 * float fold per 32-group (and one hsum per row on the AVX2 path). */
float q6k_vec_dot(const void *w_row, int n_in, const int8_t *xq, const float *xs) {
	const block_q6_K *b = (const block_q6_K *)w_row;
	int nb = n_in / QK_K;
#if defined(HAKM_AVX2) && defined(__FMA__)
	/* q built UNSIGNED (0..63) so maddubs applies; the -32 bias comes off in
	   int16 (maddubs of 32 against x: |2·63·127| + |2·32·127| < 32767). The
	   per-16 scales ride the madd that folds pairs to int32 (the low 128 bits
	   are the group's first 16 weights), so no int32 multiply and no scales
	   built from scalars; the eight groups feed two accumulators, and d comes
	   in once a block */
	const __m256i lo4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30), b32 = _mm256_set1_epi8(32);
	__m256 acc = _mm256_setzero_ps();
	for (int i = 0; i < nb; i++) {
		/* the block's 16 scales as int32 lanes holding the int16 twice, so a
		   permute puts scale j in the low half and j + 1 in the high */
		__m256i s0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)b[i].scales));
		__m256i s1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(b[i].scales + 8)));
		const __m256i m16 = _mm256_set1_epi32(0xFFFF);
		s0 = _mm256_or_si256(_mm256_and_si256(s0, m16), _mm256_slli_epi32(s0, 16));
		s1 = _mm256_or_si256(_mm256_and_si256(s1, m16), _mm256_slli_epi32(s1, 16));
		__m256 ta = _mm256_setzero_ps(), tb = ta;
		for (int h = 0; h < 2; h++) {
			const uint8_t *ql = b[i].ql + 64 * h, *qh = b[i].qh + 32 * h;
			const int8_t *x = xq + (size_t)i * QK_K + 128 * h;
			const float *xsh = xs + 8 * i + 4 * h;
			const __m256i sc = h ? s1 : s0;
			const __m256i qlA = _mm256_loadu_si256((const __m256i *)ql);
			const __m256i qlB = _mm256_loadu_si256((const __m256i *)(ql + 32));
			const __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
			const __m256i q[4] = {
				_mm256_or_si256(_mm256_and_si256(qlA, lo4), _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30)),
				_mm256_or_si256(_mm256_and_si256(qlB, lo4), _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30)),
				_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlA, 4), lo4), _mm256_and_si256(qhv, m30)),
				_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlB, 4), lo4), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30)),
			};
			for (int g = 0; g < 4; g++) {
				const __m256i xv = _mm256_loadu_si256((const __m256i *)(x + 32 * g));
				const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(q[g], xv), _mm256_maddubs_epi16(b32, xv));
				const __m256i sg = _mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(2 * g, 2 * g, 2 * g, 2 * g,
				                                                   2 * g + 1, 2 * g + 1, 2 * g + 1, 2 * g + 1));
				const __m256 v = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, sg));
				if (g & 1) tb = _mm256_fmadd_ps(v, _mm256_broadcast_ss(xsh + g), tb);
				else       ta = _mm256_fmadd_ps(v, _mm256_broadcast_ss(xsh + g), ta);
			}
		}
		acc = _mm256_fmadd_ps(_mm256_add_ps(ta, tb), _mm256_set1_ps(f16_to_f32(b[i].d)), acc);
	}
	__m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
	lo = _mm_hadd_ps(lo, lo);
	lo = _mm_hadd_ps(lo, lo);
	return _mm_cvtss_f32(lo);
#elif defined(__ARM_NEON)
	/* the scalar loop's integer sums, 16 weights a step, and its float fold in
	   its order, so the same result to the bit. Values built unsigned (0..63)
	   from the nibble and the two high bits, then less 32 */
	const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
	const int8x16_t b32 = vdupq_n_s8(32);
	float acc = 0.0f;
	int sb = 0;                       /* global 32-block index -> xs[] */
	for (int i = 0; i < nb; i++) {
		const float d = f16_to_f32(b[i].d);
		const uint8_t *ql = b[i].ql;
		const uint8_t *qh = b[i].qh;
		const int8_t  *sc = b[i].scales;
		const int8_t  *xb = xq + (size_t)i * QK_K;
		for (int half = 0; half < 2; half++) {
			int32_t s[8];             /* group g's first 16 in s[2g], second in s[2g+1] */
			for (int c = 0; c < 2; c++) {
				const uint8x16_t la = vld1q_u8(ql + 16 * c), lb = vld1q_u8(ql + 32 + 16 * c);
				const uint8x16_t h  = vld1q_u8(qh + 16 * c);
				const int8x16_t q[4] = {
					vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(la, m4), vandq_u8(vshlq_n_u8(h, 4), m30))), b32),
					vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(lb, m4), vandq_u8(vshlq_n_u8(h, 2), m30))), b32),
					vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(la, 4), vandq_u8(h, m30))), b32),
					vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(lb, 4), vandq_u8(vshrq_n_u8(h, 2), m30))), b32),
				};
				for (int g = 0; g < 4; g++)
					s[2 * g + c] = vaddvq_s32(neon_dot16(vdupq_n_s32(0), q[g], vld1q_s8(xb + 32 * g + 16 * c)));
			}
			for (int g = 0; g < 4; g++)
				acc += xs[sb + g] * d * (float)(sc[2 * g] * s[2 * g] + sc[2 * g + 1] * s[2 * g + 1]);
			sb += 4;
			xb += 128; ql += 64; qh += 32; sc += 8;
		}
	}
	return acc;
#else
	float acc = 0.0f;
	int sb = 0;                       /* global 32-block index -> xs[] */
	for (int i = 0; i < nb; i++) {
		const float d = f16_to_f32(b[i].d);
		const uint8_t *ql = b[i].ql;
		const uint8_t *qh = b[i].qh;
		const int8_t  *sc = b[i].scales;
		const int8_t  *xb = xq + (size_t)i * QK_K;
		for (int half = 0; half < 2; half++) {
			/* 4 interleaved groups, per-16 int sums */
			int32_t s0a=0,s0b=0,s1a=0,s1b=0,s2a=0,s2b=0,s3a=0,s3b=0;
			for (int l = 0; l < 32; l++) {
				const int q1 = ((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
				const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
				const int q3 = ((ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
				const int q4 = ((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
				if (l < 16) {
					s0a += q1 * xb[l];      s1a += q2 * xb[l + 32];
					s2a += q3 * xb[l + 64]; s3a += q4 * xb[l + 96];
				} else {
					s0b += q1 * xb[l];      s1b += q2 * xb[l + 32];
					s2b += q3 * xb[l + 64]; s3b += q4 * xb[l + 96];
				}
			}
			acc += xs[sb + 0] * d * (float)(sc[0] * s0a + sc[1] * s0b);
			acc += xs[sb + 1] * d * (float)(sc[2] * s1a + sc[3] * s1b);
			acc += xs[sb + 2] * d * (float)(sc[4] * s2a + sc[5] * s2b);
			acc += xs[sb + 3] * d * (float)(sc[6] * s3a + sc[7] * s3b);
			sb += 4;
			xb += 128; ql += 64; qh += 32; sc += 8;
		}
	}
	return acc;
#endif
}

size_t quant_row_bytes(int type, int nelem) {
	switch (type) {
	case MLF2_TYPE_F32:  return (size_t)nelem * 4;
	case MLF2_TYPE_F16:
	case MLF2_TYPE_BF16: return (size_t)nelem * 2;
	case MLF2_TYPE_Q8_0: return nelem % 32 ? 0 : (size_t)(nelem / 32) * sizeof(block_q8_0);
	case MLF2_TYPE_Q4_K: return nelem % QK_K ? 0 : (size_t)(nelem / QK_K) * sizeof(block_q4_K);
	case MLF2_TYPE_Q6_K: return nelem % QK_K ? 0 : (size_t)(nelem / QK_K) * sizeof(block_q6_K);
	default:             return 0;
	}
}

int dequant_tensor(int type, const void *src, float *out, int nelem) {
	switch (type) {
	case MLF2_TYPE_F32:
		memcpy(out, src, (size_t)nelem * sizeof(float));
		return 0;
	case MLF2_TYPE_F16: {
		const uint16_t *h = (const uint16_t *)src;
		for (int i = 0; i < nelem; i++) out[i] = f16_to_f32(h[i]);
		return 0;
	}
	case MLF2_TYPE_BF16: {
		const uint16_t *h = (const uint16_t *)src;
		for (int i = 0; i < nelem; i++) { uint32_t u = (uint32_t)h[i] << 16; memcpy(&out[i], &u, 4); }
		return 0;
	}
	case MLF2_TYPE_Q4_K: dequant_q4_K(src, out, nelem); return 0;
	case MLF2_TYPE_Q6_K: dequant_q6_K(src, out, nelem); return 0;
	case MLF2_TYPE_Q8_0: dequant_q8_0(src, out, nelem); return 0;
	default: return -1;
	}
}

/* ── Q8_0 ──
 * 32 int8 + one f16 scale per block: what ggml gives any tensor whose row is
 * not a multiple of 256 (so every sub-1B model's attention), and what a
 * "Q8_0" GGUF is made of throughout. */
void dequant_q8_0(const void *blocks, float *out, int nelem) {
	const block_q8_0 *b = (const block_q8_0 *)blocks;
	for (int i = 0; i < nelem / 32; i++) {
		float d = f16_to_f32(b[i].d);
		for (int l = 0; l < 32; l++) out[i * 32 + l] = d * (float)b[i].qs[l];
	}
}

/* Row · activation with both sides int8: acc += d_w · s_x · Σ q·x per block. */
float q8_0_vec_dot(const void *w_row, int n_in, const int8_t *xq, const float *xs) {
	const block_q8_0 *b = (const block_q8_0 *)w_row;
	int nb = n_in / 32;
#if defined(HAKM_AVX2) && defined(__FMA__)
	/* maddubs is u8·s8: feed |x| as the unsigned side and w with x's sign
	   moved onto it — the products are unchanged and stay in range. */
	__m256 facc = _mm256_setzero_ps();
	const __m256i ones16 = _mm256_set1_epi16(1);
	for (int i = 0; i < nb; i++) {
		__m256i w = _mm256_loadu_si256((const __m256i *)b[i].qs);
		__m256i x = _mm256_loadu_si256((const __m256i *)(xq + (size_t)i * 32));
		__m256i ax = _mm256_sign_epi8(x, x);
		__m256i sw = _mm256_sign_epi8(w, x);
		__m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones16);
		float s = f16_to_f32(b[i].d) * xs[i];
		facc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s), facc);
	}
	__m128 lo = _mm256_castps256_ps128(facc), hi = _mm256_extractf128_ps(facc, 1);
	lo = _mm_add_ps(lo, hi);
	lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
	lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
	return _mm_cvtss_f32(lo);
#elif defined(__ARM_NEON)
	float acc = 0.0f;
	for (int i = 0; i < nb; i++) {
		int8x16_t w0 = vld1q_s8(b[i].qs), w1 = vld1q_s8(b[i].qs + 16);
		int8x16_t x0 = vld1q_s8(xq + (size_t)i * 32), x1 = vld1q_s8(xq + (size_t)i * 32 + 16);
		int32x4_t s = neon_dot16(neon_dot16(vdupq_n_s32(0), w0, x0), w1, x1);
		acc += f16_to_f32(b[i].d) * xs[i] * (float)vaddvq_s32(s);
	}
	return acc;
#else
	float acc = 0.0f;
	for (int i = 0; i < nb; i++) {
		const int8_t *xb = xq + (size_t)i * 32;
		int s = 0;
		for (int l = 0; l < 32; l++) s += (int)b[i].qs[l] * (int)xb[l];
		acc += f16_to_f32(b[i].d) * xs[i] * (float)s;
	}
	return acc;
#endif
}

int q8_0_dot_4x2(const void *w, size_t rb, int n_in, const int8_t *xq,
                 const float *xs, float out[8]) {
#if defined(HAKM_AVX2) && defined(__FMA__)
	const unsigned char *wb = (const unsigned char *)w;
	const block_q8_0 *r0 = (const block_q8_0 *)wb, *r1 = (const block_q8_0 *)(wb + rb);
	const block_q8_0 *r2 = (const block_q8_0 *)(wb + 2 * rb), *r3 = (const block_q8_0 *)(wb + 3 * rb);
	const int8_t *x0p = xq, *x1p = xq + n_in;
	const float *s0p = xs, *s1p = xs + n_in / 32;
	const __m256i ones16 = _mm256_set1_epi16(1);
	__m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00;
	__m256 a20 = a00, a21 = a00, a30 = a00, a31 = a00;
	int nb = n_in / 32;
	for (int i = 0; i < nb; i++) {
		__m256i x0 = _mm256_loadu_si256((const __m256i *)(x0p + (size_t)i * 32));
		__m256i x1 = _mm256_loadu_si256((const __m256i *)(x1p + (size_t)i * 32));
		__m256i ax0 = _mm256_sign_epi8(x0, x0), ax1 = _mm256_sign_epi8(x1, x1);
		/* the four rows' scales in one conversion, times each activation's in
		   one multiply (the same products as d * s one at a time), then each
		   product broadcast from its lane */
		uint64_t d4 = (uint64_t)r0[i].d | (uint64_t)r1[i].d << 16 | (uint64_t)r2[i].d << 32 | (uint64_t)r3[i].d << 48;
		__m128 da = _mm_cvtph_ps(_mm_set_epi64x(0, (long long)d4));
		__m256 ds0 = _mm256_castps128_ps256(_mm_mul_ps(da, _mm_set1_ps(s0p[i])));
		__m256 ds1 = _mm256_castps128_ps256(_mm_mul_ps(da, _mm_set1_ps(s1p[i])));
		ds0 = _mm256_permute2f128_ps(ds0, ds0, 0);
		ds1 = _mm256_permute2f128_ps(ds1, ds1, 0);
#define Q8_PAIR(R, K, A0, A1) do { \
			__m256i w_ = _mm256_loadu_si256((const __m256i *)R[i].qs); \
			__m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(w_, x0)), ones16); \
			__m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(w_, x1)), ones16); \
			A0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_shuffle_ps(ds0, ds0, K), A0); \
			A1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_shuffle_ps(ds1, ds1, K), A1); \
		} while (0)
		Q8_PAIR(r0, 0x00, a00, a01);
		Q8_PAIR(r1, 0x55, a10, a11);
		Q8_PAIR(r2, 0xAA, a20, a21);
		Q8_PAIR(r3, 0xFF, a30, a31);
#undef Q8_PAIR
	}
	__m256 acc[8] = { a00, a01, a10, a11, a20, a21, a30, a31 };
	for (int k = 0; k < 8; k++) {
		__m128 lo = _mm256_castps256_ps128(acc[k]), hi = _mm256_extractf128_ps(acc[k], 1);
		lo = _mm_add_ps(lo, hi);
		lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
		lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
		out[k] = _mm_cvtss_f32(lo);
	}
	return 1;
#else
	(void)w; (void)rb; (void)n_in; (void)xq; (void)xs; (void)out;
	return 0;
#endif
}

/* ── Q4_K eight rows at a time (batched matmuls) ──
 * Eight rows are packed so each 32-bit lane of a register is one row: for each
 * 32-weight sub-block J and each group g of four weights, 32 bytes hold the
 * four 4-bit values (as bytes) of rows 0..7. One activation's four int8 values
 * broadcast to every lane, one maddubs then gives all eight rows' partial dots
 * at once, eight groups add up in int16 (at most 8·2·15·127 = 30480), and the
 * sub-block's d·s and dmin·m come in per lane as floats. The pack is a few KB
 * per eight rows, made once and used for every activation of the batch, so the
 * weights stay mapped from the file (no repacked copy of the model).
 * arm64 with sdot packs the same bytes (rows 0..3 are the first 16 of a
 * group, rows 4..7 the next) and dots a group with sdot by element, straight
 * into int32; its float fold is AVX2's op for op, so the two give the same
 * bits. Without sdot (or AVX2 and FMA) there is no pack: the one-row dots. */
#if (defined(HAKM_AVX2) && defined(__FMA__)) || defined(HAKM_NEON_DOTPROD)
#define HAKM_PACK8 1
#endif

size_t q4k_pack8_size(int n_in) {
#if defined(HAKM_PACK8)
	if (n_in <= 0 || n_in % QK_K) return 0;
	return (size_t)n_in * 8 + (size_t)(n_in / 32) * 8 * 2 * sizeof(float);
#else
	(void)n_in;
	return 0;
#endif
}

#if defined(HAKM_AVX2) && defined(__FMA__)
/* v[r] holds element g of row r; afterwards v[g] holds element r of row g's... i.e. an 8x8 int32 transpose */
static inline void t8x8_epi32(__m256i v[8]) {
	__m256i t0 = _mm256_unpacklo_epi32(v[0], v[1]), t1 = _mm256_unpackhi_epi32(v[0], v[1]);
	__m256i t2 = _mm256_unpacklo_epi32(v[2], v[3]), t3 = _mm256_unpackhi_epi32(v[2], v[3]);
	__m256i t4 = _mm256_unpacklo_epi32(v[4], v[5]), t5 = _mm256_unpackhi_epi32(v[4], v[5]);
	__m256i t6 = _mm256_unpacklo_epi32(v[6], v[7]), t7 = _mm256_unpackhi_epi32(v[6], v[7]);
	__m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
	__m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
	__m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
	__m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
	v[0] = _mm256_permute2x128_si256(u0, u4, 0x20); v[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
	v[1] = _mm256_permute2x128_si256(u1, u5, 0x20); v[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
	v[2] = _mm256_permute2x128_si256(u2, u6, 0x20); v[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
	v[3] = _mm256_permute2x128_si256(u3, u7, 0x20); v[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}
#elif defined(HAKM_NEON_DOTPROD)
/* v[0..3] are four rows of four 32-bit lanes; afterwards v[k] holds lane k of
   each row (a 4x4 transpose) */
static inline void t4x4_u32(uint32x4_t v[4]) {
	uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(v[0], v[1])), t1 = vreinterpretq_u64_u32(vtrn2q_u32(v[0], v[1]));
	uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(v[2], v[3])), t3 = vreinterpretq_u64_u32(vtrn2q_u32(v[2], v[3]));
	v[0] = vreinterpretq_u32_u64(vtrn1q_u64(t0, t2));
	v[1] = vreinterpretq_u32_u64(vtrn1q_u64(t1, t3));
	v[2] = vreinterpretq_u32_u64(vtrn2q_u64(t0, t2));
	v[3] = vreinterpretq_u32_u64(vtrn2q_u64(t1, t3));
}

/* eight rows of 32 bytes (lo[r] the first 16, hi[r] the next) out as 256
   pack bytes: for each group of four bytes, rows 0..3 then rows 4..7 */
static inline void p8_store(uint8_t *o, uint32x4_t lo[8], uint32x4_t hi[8]) {
	t4x4_u32(lo); t4x4_u32(lo + 4); t4x4_u32(hi); t4x4_u32(hi + 4);
	for (int g = 0; g < 4; g++) {
		vst1q_u8(o + 32 * g,            vreinterpretq_u8_u32(lo[g]));
		vst1q_u8(o + 32 * g + 16,       vreinterpretq_u8_u32(lo[4 + g]));
		vst1q_u8(o + 32 * (4 + g),      vreinterpretq_u8_u32(hi[g]));
		vst1q_u8(o + 32 * (4 + g) + 16, vreinterpretq_u8_u32(hi[4 + g]));
	}
}
#endif

int q4k_pack8(const void *rows, size_t rb, int n_in, void *pack) {
#if defined(HAKM_PACK8)
	if (!q4k_pack8_size(n_in)) return 0;
	int nb = n_in / QK_K, nsb = n_in / 32;
	uint8_t *wq = (uint8_t *)pack;
	float *ds = (float *)(wq + (size_t)n_in * 8), *dm = ds + (size_t)nsb * 8;
#if defined(HAKM_AVX2)
	const __m256i lo = _mm256_set1_epi8(0x0F);
#else
	const uint8x16_t lo = vdupq_n_u8(0x0F);
#endif
	for (int i = 0; i < nb; i++) {
		const block_q4_K *b[8];
		for (int r = 0; r < 8; r++) b[r] = (const block_q4_K *)((const uint8_t *)rows + (size_t)r * rb) + i;
		for (int r = 0; r < 8; r++) {
			float d = f16_to_f32(b[r]->d), dmin = f16_to_f32(b[r]->dmin);
			for (int j = 0; j < 8; j++) {
				uint8_t sc, mn;
				get_scale_min_k4(j, b[r]->scales, &sc, &mn);
				ds[(size_t)(i * 8 + j) * 8 + r] = d * (float)sc;
				dm[(size_t)(i * 8 + j) * 8 + r] = dmin * (float)mn;
			}
		}
		for (int k = 0; k < 4; k++) {        /* 64 weights: sub-blocks 2k (low nibbles) and 2k+1 */
			uint8_t *oL = wq + (size_t)(i * 8 + 2 * k) * 256, *oH = oL + 256;
#if defined(HAKM_AVX2)
			__m256i L[8], H[8];
			for (int r = 0; r < 8; r++) {
				__m256i q = _mm256_loadu_si256((const __m256i *)(b[r]->qs + 32 * k));
				L[r] = _mm256_and_si256(q, lo);
				H[r] = _mm256_and_si256(_mm256_srli_epi16(q, 4), lo);
			}
			t8x8_epi32(L);
			t8x8_epi32(H);
			for (int g = 0; g < 8; g++) {
				_mm256_storeu_si256((__m256i *)(oL + 32 * g), L[g]);
				_mm256_storeu_si256((__m256i *)(oH + 32 * g), H[g]);
			}
#else
			uint32x4_t Ll[8], Lh[8], Hl[8], Hh[8];
			for (int r = 0; r < 8; r++) {
				uint8x16_t q0 = vld1q_u8(b[r]->qs + 32 * k), q1 = vld1q_u8(b[r]->qs + 32 * k + 16);
				Ll[r] = vreinterpretq_u32_u8(vandq_u8(q0, lo));
				Lh[r] = vreinterpretq_u32_u8(vandq_u8(q1, lo));
				Hl[r] = vreinterpretq_u32_u8(vshrq_n_u8(q0, 4));
				Hh[r] = vreinterpretq_u32_u8(vshrq_n_u8(q1, 4));
			}
			p8_store(oL, Ll, Lh);
			p8_store(oH, Hl, Hh);
#endif
		}
	}
	return 1;
#else
	(void)rows; (void)rb; (void)n_in; (void)pack;
	return 0;
#endif
}

#if defined(HAKM_AVX2) && defined(__FMA__)
static inline __attribute__((always_inline))
void q4k_p8_tile(const void *pack, int n_in, const int8_t *xq, const float *xs,
                 const float *axs, float *out, const int NA) {
	int nsb = n_in / 32;
	const uint8_t *wq = (const uint8_t *)pack;
	const float *ds = (const float *)(wq + (size_t)n_in * 8), *dm = ds + (size_t)nsb * 8;
	const __m256i ones = _mm256_set1_epi16(1);
	__m256 fa[4];
	for (int a = 0; a < NA; a++) fa[a] = _mm256_setzero_ps();
	for (int J = 0; J < nsb; J++) {
		const uint8_t *w = wq + (size_t)J * 256;
		__m256i s16[4];
		for (int a = 0; a < NA; a++) s16[a] = _mm256_setzero_si256();
		for (int g = 0; g < 8; g++) {
			__m256i wv = _mm256_loadu_si256((const __m256i *)(w + 32 * g));
			for (int a = 0; a < NA; a++) {
				int32_t xv;
				memcpy(&xv, xq + (size_t)a * n_in + (size_t)J * 32 + 4 * g, 4);
				s16[a] = _mm256_add_epi16(s16[a], _mm256_maddubs_epi16(wv, _mm256_set1_epi32(xv)));
			}
		}
		/* the sub-block's d·s·Σq·x less its dmin·m·Σx, so the running sum stays
		   the size of the result (two big sums cancelling at the end lost digits) */
		__m256 dsv = _mm256_loadu_ps(ds + (size_t)J * 8), dmv = _mm256_loadu_ps(dm + (size_t)J * 8);
		for (int a = 0; a < NA; a++) {
			__m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(s16[a], ones)),
			                         _mm256_mul_ps(dsv, _mm256_set1_ps(xs[(size_t)a * nsb + J])));
			v = _mm256_fnmadd_ps(dmv, _mm256_set1_ps(axs[(size_t)a * nsb + J]), v);
			fa[a] = _mm256_add_ps(fa[a], v);
		}
	}
	for (int a = 0; a < NA; a++) _mm256_storeu_ps(out + 8 * a, fa[a]);
}
#elif defined(HAKM_NEON_DOTPROD)
/* group g of sub-block J against activation a: rows 0..3 into s[a][0], rows
   4..7 into s[a][1], the four activation bytes being lane L of x[a][X] (the
   sub-block's 32 bytes as two registers). L must be a constant, so one call
   per group */
#define P8_GROUP(s, g, X, L) do { \
		const int8x16_t w0_ = vld1q_s8(w + 32 * (g)), w1_ = vld1q_s8(w + 32 * (g) + 16); \
		for (int a = 0; a < NA; a++) { \
			s[a][0] = vdotq_laneq_s32(s[a][0], w0_, x[a][X], L); \
			s[a][1] = vdotq_laneq_s32(s[a][1], w1_, x[a][X], L); \
		} \
	} while (0)

static inline __attribute__((always_inline))
void q4k_p8_tile(const void *pack, int n_in, const int8_t *xq, const float *xs,
                 const float *axs, float *out, const int NA) {
	int nsb = n_in / 32;
	const int8_t *wq = (const int8_t *)pack;
	const float *ds = (const float *)(wq + (size_t)n_in * 8), *dm = ds + (size_t)nsb * 8;
	float32x4_t fa[4][2];
	for (int a = 0; a < NA; a++) fa[a][0] = fa[a][1] = vdupq_n_f32(0.0f);
	for (int J = 0; J < nsb; J++) {
		const int8_t *w = wq + (size_t)J * 256;
		int32x4_t s[4][2];
		int8x16_t x[4][2];
		for (int a = 0; a < NA; a++) {
			const int8_t *xa = xq + (size_t)a * n_in + (size_t)J * 32;
			x[a][0] = vld1q_s8(xa); x[a][1] = vld1q_s8(xa + 16);
			s[a][0] = s[a][1] = vdupq_n_s32(0);
		}
		P8_GROUP(s, 0, 0, 0); P8_GROUP(s, 1, 0, 1); P8_GROUP(s, 2, 0, 2); P8_GROUP(s, 3, 0, 3);
		P8_GROUP(s, 4, 1, 0); P8_GROUP(s, 5, 1, 1); P8_GROUP(s, 6, 1, 2); P8_GROUP(s, 7, 1, 3);
		const float32x4_t ds0 = vld1q_f32(ds + (size_t)J * 8), ds1 = vld1q_f32(ds + (size_t)J * 8 + 4);
		const float32x4_t dm0 = vld1q_f32(dm + (size_t)J * 8), dm1 = vld1q_f32(dm + (size_t)J * 8 + 4);
		for (int a = 0; a < NA; a++) {
			const float32x4_t xv = vdupq_n_f32(xs[(size_t)a * nsb + J]), av = vdupq_n_f32(axs[(size_t)a * nsb + J]);
			float32x4_t v0 = vmulq_f32(vcvtq_f32_s32(s[a][0]), vmulq_f32(ds0, xv));
			float32x4_t v1 = vmulq_f32(vcvtq_f32_s32(s[a][1]), vmulq_f32(ds1, xv));
			fa[a][0] = vaddq_f32(fa[a][0], vfmsq_f32(v0, dm0, av));
			fa[a][1] = vaddq_f32(fa[a][1], vfmsq_f32(v1, dm1, av));
		}
	}
	for (int a = 0; a < NA; a++) { vst1q_f32(out + 8 * a, fa[a][0]); vst1q_f32(out + 8 * a + 4, fa[a][1]); }
}
#endif

void q4k_dot_pack8(const void *pack, int n_in, int na, const int8_t *xq,
                   const float *xs, const float *axs, float *out) {
#if defined(HAKM_PACK8)
	switch (na) {
	case 4: q4k_p8_tile(pack, n_in, xq, xs, axs, out, 4); break;
	case 3: q4k_p8_tile(pack, n_in, xq, xs, axs, out, 3); break;
	case 2: q4k_p8_tile(pack, n_in, xq, xs, axs, out, 2); break;
	default: q4k_p8_tile(pack, n_in, xq, xs, axs, out, 1); break;
	}
#else
	(void)pack; (void)n_in; (void)na; (void)xq; (void)xs; (void)axs; (void)out;
#endif
}

/* ── Q6_K eight rows at a time, the same way ──
 * Values are signed (-32..31), so the pack keeps them signed: one abs per group
 * (shared by every activation) gives maddubs its unsigned side, and the
 * weight's sign moves onto the activation (sign_epi8), one op where abs and
 * sign of the activation would be two. Scales are per 16 weights, so each
 * 16 sums in int16 (at most 4·2·32·127 = 32512), takes its int8 scale by a
 * madd into int32, and a 32-block becomes one float FMA by d·xs.
 * sdot multiplies signed bytes as they are: each 16 sums exactly in int32,
 * times its scale (kept plain, not twice over), the same integer. */
size_t q6k_pack8_size(int n_in) {
#if defined(HAKM_PACK8)
	if (n_in <= 0 || n_in % QK_K) return 0;
	/* values, scales as int32 per row and 16 weights, d per row and block */
	return (size_t)n_in * 8 + (size_t)(n_in / 16) * 32 + (size_t)(n_in / QK_K) * 8 * sizeof(float);
#else
	(void)n_in;
	return 0;
#endif
}

int q6k_pack8(const void *rows, size_t rb, int n_in, void *pack) {
#if defined(HAKM_PACK8)
	if (!q6k_pack8_size(n_in)) return 0;
	int nb = n_in / QK_K;
	int8_t *wq = (int8_t *)pack;
	int32_t *sc = (int32_t *)(wq + (size_t)n_in * 8);
	float *dd = (float *)(sc + (size_t)(n_in / 16) * 8);
#if defined(HAKM_AVX2)
	const __m256i lo4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3), m30 = _mm256_set1_epi8(0x30);
	const __m256i b32 = _mm256_set1_epi8(32);
#else
	const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
	const int8x16_t b32 = vdupq_n_s8(32);
#endif
	for (int i = 0; i < nb; i++) {
		const block_q6_K *b[8];
		for (int r = 0; r < 8; r++) b[r] = (const block_q6_K *)((const uint8_t *)rows + (size_t)r * rb) + i;
		for (int r = 0; r < 8; r++) {
			dd[(size_t)i * 8 + r] = f16_to_f32(b[r]->d);
			for (int k = 0; k < 16; k++) {
				int32_t v = b[r]->scales[k];
#if defined(HAKM_AVX2)
				/* the int16 twice, for the madd that takes both halves of a lane */
				sc[((size_t)i * 16 + k) * 8 + r] = (int32_t)(((uint32_t)v & 0xFFFF) | ((uint32_t)v << 16));
#else
				sc[((size_t)i * 16 + k) * 8 + r] = v;
#endif
			}
		}
		for (int h = 0; h < 2; h++) {
#if defined(HAKM_AVX2)
			__m256i V[4][8];               /* [32-group g of the half][row] */
			for (int r = 0; r < 8; r++) {
				const uint8_t *ql = b[r]->ql + 64 * h, *qh = b[r]->qh + 32 * h;
				__m256i qlA = _mm256_loadu_si256((const __m256i *)ql);
				__m256i qlB = _mm256_loadu_si256((const __m256i *)(ql + 32));
				__m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
				for (int g = 0; g < 4; g++) {
					__m256i nib = g == 0 ? _mm256_and_si256(qlA, lo4)
					            : g == 1 ? _mm256_and_si256(qlB, lo4)
					            : g == 2 ? _mm256_and_si256(_mm256_srli_epi16(qlA, 4), lo4)
					                     : _mm256_and_si256(_mm256_srli_epi16(qlB, 4), lo4);
					__m256i hb = _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2 * g), m3), 4), m30);
					V[g][r] = _mm256_sub_epi8(_mm256_or_si256(nib, hb), b32);
				}
			}
			for (int g = 0; g < 4; g++) {
				t8x8_epi32(V[g]);
				int8_t *o = wq + (size_t)(i * 8 + h * 4 + g) * 256;
				for (int e = 0; e < 8; e++) _mm256_storeu_si256((__m256i *)(o + 32 * e), V[g][e]);
			}
#else
			/* group g of the half: the low nibbles of ql[0..31] (g 0) or
			   ql[32..63] (g 1), the high ones (g 2, 3), with qh's bit pair g on
			   top, less 32 */
			for (int g = 0; g < 4; g++) {
				uint32x4_t vlo[8], vhi[8];
				for (int r = 0; r < 8; r++) {
					const uint8_t *ql = b[r]->ql + 64 * h + 32 * (g & 1), *qh = b[r]->qh + 32 * h;
					for (int c = 0; c < 2; c++) {
						uint8x16_t l = vld1q_u8(ql + 16 * c), t = vld1q_u8(qh + 16 * c);
						uint8x16_t nib = g < 2 ? vandq_u8(l, m4) : vshrq_n_u8(l, 4);
						uint8x16_t top = g == 0 ? vandq_u8(vshlq_n_u8(t, 4), m30)
						               : g == 1 ? vandq_u8(vshlq_n_u8(t, 2), m30)
						               : g == 2 ? vandq_u8(t, m30)
						                        : vandq_u8(vshrq_n_u8(t, 2), m30);
						uint32x4_t v = vreinterpretq_u32_s8(vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(nib, top)), b32));
						if (c) vhi[r] = v; else vlo[r] = v;
					}
				}
				p8_store((uint8_t *)wq + (size_t)(i * 8 + h * 4 + g) * 256, vlo, vhi);
			}
#endif
		}
	}
	return 1;
#else
	(void)rows; (void)rb; (void)n_in; (void)pack;
	return 0;
#endif
}

#if defined(HAKM_AVX2) && defined(__FMA__)
static inline __attribute__((always_inline))
void q6k_p8_tile(const void *pack, int n_in, const int8_t *xq, const float *xs, float *out, const int NA) {
	int nsb = n_in / 32;
	const int8_t *wq = (const int8_t *)pack;
	const int32_t *sc = (const int32_t *)(wq + (size_t)n_in * 8);
	const float *dd = (const float *)(sc + (size_t)(n_in / 16) * 8);
	__m256 fa[4];
	for (int a = 0; a < NA; a++) fa[a] = _mm256_setzero_ps();
	for (int J = 0; J < nsb; J++) {
		const int8_t *w = wq + (size_t)J * 256;
		__m256i i32[4];
		for (int a = 0; a < NA; a++) i32[a] = _mm256_setzero_si256();
		for (int hf = 0; hf < 2; hf++) {
			__m256i s16[4];
			for (int a = 0; a < NA; a++) s16[a] = _mm256_setzero_si256();
			for (int g = 4 * hf; g < 4 * hf + 4; g++) {
				__m256i wv = _mm256_loadu_si256((const __m256i *)(w + 32 * g));
				__m256i aw = _mm256_abs_epi8(wv);
				for (int a = 0; a < NA; a++) {
					int32_t xv;
					memcpy(&xv, xq + (size_t)a * n_in + (size_t)J * 32 + 4 * g, 4);
					s16[a] = _mm256_add_epi16(s16[a], _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_set1_epi32(xv), wv)));
				}
			}
			__m256i scv = _mm256_loadu_si256((const __m256i *)(sc + (size_t)(2 * J + hf) * 8));
			for (int a = 0; a < NA; a++) {
				__m256i p = _mm256_madd_epi16(s16[a], scv);
				i32[a] = _mm256_add_epi32(i32[a], p);
			}
		}
		__m256 dv = _mm256_loadu_ps(dd + (size_t)(J / 8) * 8);
		for (int a = 0; a < NA; a++)
			fa[a] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32[a]), _mm256_mul_ps(dv, _mm256_set1_ps(xs[(size_t)a * nsb + J])), fa[a]);
	}
	for (int a = 0; a < NA; a++) _mm256_storeu_ps(out + 8 * a, fa[a]);
}
#elif defined(HAKM_NEON_DOTPROD)
static inline __attribute__((always_inline))
void q6k_p8_tile(const void *pack, int n_in, const int8_t *xq, const float *xs, float *out, const int NA) {
	int nsb = n_in / 32;
	const int8_t *wq = (const int8_t *)pack;
	const int32_t *sc = (const int32_t *)(wq + (size_t)n_in * 8);
	const float *dd = (const float *)(sc + (size_t)(n_in / 16) * 8);
	float32x4_t fa[4][2];
	for (int a = 0; a < NA; a++) fa[a][0] = fa[a][1] = vdupq_n_f32(0.0f);
	for (int J = 0; J < nsb; J++) {
		const int8_t *w = wq + (size_t)J * 256;
		int32x4_t s[4][2], u[4][2];    /* the first 16 weights' sums, the second 16's */
		int8x16_t x[4][2];
		for (int a = 0; a < NA; a++) {
			const int8_t *xa = xq + (size_t)a * n_in + (size_t)J * 32;
			x[a][0] = vld1q_s8(xa); x[a][1] = vld1q_s8(xa + 16);
			s[a][0] = s[a][1] = u[a][0] = u[a][1] = vdupq_n_s32(0);
		}
		P8_GROUP(s, 0, 0, 0); P8_GROUP(s, 1, 0, 1); P8_GROUP(s, 2, 0, 2); P8_GROUP(s, 3, 0, 3);
		P8_GROUP(u, 4, 1, 0); P8_GROUP(u, 5, 1, 1); P8_GROUP(u, 6, 1, 2); P8_GROUP(u, 7, 1, 3);
		const int32_t *c0 = sc + (size_t)(2 * J) * 8, *c1 = c0 + 8;
		const int32x4_t c00 = vld1q_s32(c0), c01 = vld1q_s32(c0 + 4), c10 = vld1q_s32(c1), c11 = vld1q_s32(c1 + 4);
		const float32x4_t d0 = vld1q_f32(dd + (size_t)(J / 8) * 8), d1 = vld1q_f32(dd + (size_t)(J / 8) * 8 + 4);
		for (int a = 0; a < NA; a++) {
			const float32x4_t xv = vdupq_n_f32(xs[(size_t)a * nsb + J]);
			int32x4_t i0 = vmlaq_s32(vmulq_s32(s[a][0], c00), u[a][0], c10);
			int32x4_t i1 = vmlaq_s32(vmulq_s32(s[a][1], c01), u[a][1], c11);
			fa[a][0] = vfmaq_f32(fa[a][0], vcvtq_f32_s32(i0), vmulq_f32(d0, xv));
			fa[a][1] = vfmaq_f32(fa[a][1], vcvtq_f32_s32(i1), vmulq_f32(d1, xv));
		}
	}
	for (int a = 0; a < NA; a++) { vst1q_f32(out + 8 * a, fa[a][0]); vst1q_f32(out + 8 * a + 4, fa[a][1]); }
}
#undef P8_GROUP
#endif

void q6k_dot_pack8(const void *pack, int n_in, int na, const int8_t *xq, const float *xs, float *out) {
#if defined(HAKM_PACK8)
	switch (na) {
	case 4: q6k_p8_tile(pack, n_in, xq, xs, out, 4); break;
	case 3: q6k_p8_tile(pack, n_in, xq, xs, out, 3); break;
	case 2: q6k_p8_tile(pack, n_in, xq, xs, out, 2); break;
	default: q6k_p8_tile(pack, n_in, xq, xs, out, 1); break;
	}
#else
	(void)pack; (void)n_in; (void)na; (void)xq; (void)xs; (void)out;
#endif
}
