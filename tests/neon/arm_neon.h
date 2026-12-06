/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* arm_neon.h — a scalar model of the NEON intrinsics the engine uses, so its
   NEON paths build and run on a host without NEON. Each one is the ARM ARM's
   lane-by-lane definition (integer wrap, no saturation unless the name says) */
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct { int8_t   v[8];  } int8x8_t;
typedef struct { int8_t   v[16]; } int8x16_t;
typedef struct { uint8_t  v[16]; } uint8x16_t;
typedef struct { int16_t  v[8];  } int16x8_t;
typedef struct { int32_t  v[4];  } int32x4_t;
typedef struct { float    v[4];  } float32x4_t;

#define NE_MAP(T, N, expr) T r; for (int i = 0; i < N; i++) r.v[i] = (expr); return r

static inline int8x16_t  vld1q_s8(const int8_t *p)  { int8x16_t r; memcpy(r.v, p, 16); return r; }
static inline uint8x16_t vld1q_u8(const uint8_t *p) { uint8x16_t r; memcpy(r.v, p, 16); return r; }
static inline int32x4_t  vdupq_n_s32(int32_t x)   { NE_MAP(int32x4_t, 4, x); }
static inline uint8x16_t vdupq_n_u8(uint8_t x)    { NE_MAP(uint8x16_t, 16, x); }
static inline int8x16_t  vdupq_n_s8(int8_t x)     { NE_MAP(int8x16_t, 16, x); }
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { NE_MAP(uint8x16_t, 16, (uint8_t)(a.v[i] & b.v[i])); }
static inline uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) { NE_MAP(uint8x16_t, 16, (uint8_t)(a.v[i] | b.v[i])); }
#define vshrq_n_u8(a, n) ne_shr_u8((a), (n))
#define vshlq_n_u8(a, n) ne_shl_u8((a), (n))
static inline uint8x16_t ne_shr_u8(uint8x16_t a, int n) { NE_MAP(uint8x16_t, 16, (uint8_t)(a.v[i] >> n)); }
static inline uint8x16_t ne_shl_u8(uint8x16_t a, int n) { NE_MAP(uint8x16_t, 16, (uint8_t)(a.v[i] << n)); }
static inline int8x16_t  vreinterpretq_s8_u8(uint8x16_t a) { int8x16_t r; memcpy(r.v, a.v, 16); return r; }
static inline uint8x16_t vreinterpretq_u8_s8(int8x16_t a)  { uint8x16_t r; memcpy(r.v, a.v, 16); return r; }
static inline int8x16_t  vsubq_s8(int8x16_t a, int8x16_t b) { NE_MAP(int8x16_t, 16, (int8_t)(uint8_t)((uint8_t)a.v[i] - (uint8_t)b.v[i])); }
static inline int8x8_t   vget_low_s8(int8x16_t a)  { int8x8_t r; memcpy(r.v, a.v, 8); return r; }
static inline int8x8_t   vget_high_s8(int8x16_t a) { int8x8_t r; memcpy(r.v, a.v + 8, 8); return r; }
static inline int16x8_t  vmull_s8(int8x8_t a, int8x8_t b) { NE_MAP(int16x8_t, 8, (int16_t)(a.v[i] * b.v[i])); }
static inline int32x4_t  vpadalq_s16(int32x4_t a, int16x8_t b) { NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] + (uint32_t)(b.v[2 * i] + b.v[2 * i + 1]))); }
static inline int32x4_t  vaddq_s32(int32x4_t a, int32x4_t b) { NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] + (uint32_t)b.v[i])); }
static inline int32_t    vaddvq_s32(int32x4_t a) { return (int32_t)((uint32_t)a.v[0] + (uint32_t)a.v[1] + (uint32_t)a.v[2] + (uint32_t)a.v[3]); }
#if defined(__ARM_FEATURE_DOTPROD)
static inline int32x4_t vdotq_s32(int32x4_t a, int8x16_t b, int8x16_t c) {
	NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] + (uint32_t)(b.v[4 * i] * c.v[4 * i] + b.v[4 * i + 1] * c.v[4 * i + 1]
	                                                   + b.v[4 * i + 2] * c.v[4 * i + 2] + b.v[4 * i + 3] * c.v[4 * i + 3])));
}
/* by element: every lane of b against the four bytes of c's lane l */
#define vdotq_laneq_s32(a, b, c, l) ne_dot_lane((a), (b), (c), (l))
static inline int32x4_t ne_dot_lane(int32x4_t a, int8x16_t b, int8x16_t c, int l) {
	NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] + (uint32_t)(b.v[4 * i] * c.v[4 * l] + b.v[4 * i + 1] * c.v[4 * l + 1]
	                                                   + b.v[4 * i + 2] * c.v[4 * l + 2] + b.v[4 * i + 3] * c.v[4 * l + 3])));
}
#endif

/* what the eight-row packs need: 32- and 64-bit lanes, their transposing
   pairs (trn1 takes the even lanes of a and b in turn, trn2 the odd), stores
   and the int32 multiplies */
typedef struct { uint32_t v[4]; } uint32x4_t;
typedef struct { uint64_t v[2]; } uint64x2_t;
static inline uint32x4_t vreinterpretq_u32_u8(uint8x16_t a)  { uint32x4_t r; memcpy(r.v, a.v, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_s8(int8x16_t a)   { uint32x4_t r; memcpy(r.v, a.v, 16); return r; }
static inline uint8x16_t vreinterpretq_u8_u32(uint32x4_t a)  { uint8x16_t r; memcpy(r.v, a.v, 16); return r; }
static inline uint64x2_t vreinterpretq_u64_u32(uint32x4_t a) { uint64x2_t r; memcpy(r.v, a.v, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_u64(uint64x2_t a) { uint32x4_t r; memcpy(r.v, a.v, 16); return r; }
static inline uint32x4_t vtrn1q_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r = { { a.v[0], b.v[0], a.v[2], b.v[2] } }; return r; }
static inline uint32x4_t vtrn2q_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r = { { a.v[1], b.v[1], a.v[3], b.v[3] } }; return r; }
static inline uint64x2_t vtrn1q_u64(uint64x2_t a, uint64x2_t b) { uint64x2_t r = { { a.v[0], b.v[0] } }; return r; }
static inline uint64x2_t vtrn2q_u64(uint64x2_t a, uint64x2_t b) { uint64x2_t r = { { a.v[1], b.v[1] } }; return r; }
static inline void       vst1q_u8(uint8_t *p, uint8x16_t a) { memcpy(p, a.v, 16); }
static inline int32x4_t  vld1q_s32(const int32_t *p) { int32x4_t r; memcpy(r.v, p, 16); return r; }
static inline int32x4_t  vmulq_s32(int32x4_t a, int32x4_t b) { NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] * (uint32_t)b.v[i])); }
static inline int32x4_t  vmlaq_s32(int32x4_t a, int32x4_t b, int32x4_t c) { NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] + (uint32_t)b.v[i] * (uint32_t)c.v[i])); }

/* floats: fused multiply-add is one rounding (fmaf), pairwise add takes
   neighbours of a then of b */
#include <math.h>
typedef struct { uint16_t v[4]; } uint16x4_t;
typedef struct { uint16_t v[4]; } float16x4_t;   /* the halves' bits */
static inline float32x4_t vld1q_f32(const float *p) { float32x4_t r; memcpy(r.v, p, 16); return r; }
static inline void        vst1q_f32(float *p, float32x4_t a) { memcpy(p, a.v, 16); }
static inline float32x4_t vdupq_n_f32(float x) { NE_MAP(float32x4_t, 4, x); }
static inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { NE_MAP(float32x4_t, 4, a.v[i] + b.v[i]); }
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { NE_MAP(float32x4_t, 4, a.v[i] * b.v[i]); }
static inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { NE_MAP(float32x4_t, 4, fmaf(b.v[i], c.v[i], a.v[i])); }
static inline float32x4_t vpaddq_f32(float32x4_t a, float32x4_t b) {
	float32x4_t r = { { a.v[0] + a.v[1], a.v[2] + a.v[3], b.v[0] + b.v[1], b.v[2] + b.v[3] } };
	return r;
}
#define vgetq_lane_f32(a, n) ((a).v[(n)])
static inline uint16x4_t  vld1_u16(const uint16_t *p) { uint16x4_t r; memcpy(r.v, p, 8); return r; }
static inline void        vst1_u16(uint16_t *p, uint16x4_t a) { memcpy(p, a.v, 8); }
static inline float16x4_t vreinterpret_f16_u16(uint16x4_t a) { float16x4_t r; memcpy(r.v, a.v, 8); return r; }
static inline uint16x4_t  vreinterpret_u16_f16(float16x4_t a) { uint16x4_t r; memcpy(r.v, a.v, 8); return r; }

/* IEEE half <-> float, exact one way and round-to-nearest-even the other (the
   FPCR default), subnormals, infinities and NaNs included */
static inline float ne_h2f(uint16_t h) {
	uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF, b;
	if (e == 0) {
		if (!m) b = s;
		else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } b = s | (e << 23) | ((m & 0x3FF) << 13); }
	} else if (e == 31) b = s | 0x7F800000u | (m << 13) | (m ? 0x400000u : 0);
	else b = s | ((e + 112) << 23) | (m << 13);
	float f; memcpy(&f, &b, 4); return f;
}
static inline uint16_t ne_f2h(float f) {
	uint32_t b; memcpy(&b, &f, 4);
	uint32_t s = (b >> 16) & 0x8000, e = (b >> 23) & 0xFF, m = b & 0x7FFFFF;
	if (e == 0xFF) return (uint16_t)(s | 0x7C00 | (m ? 0x200 | (m >> 13) : 0));
	int ue = (int)e - 127 + 15;
	if (ue >= 31) return (uint16_t)(s | 0x7C00);
	if (ue <= 0) {                        /* a half subnormal, or zero */
		if (ue < -10) return (uint16_t)s;
		m |= 0x800000;
		int sh = 14 - ue;                 /* 14..24 */
		uint32_t q = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
		if (rem > half || (rem == half && (q & 1))) q++;
		return (uint16_t)(s | q);        /* a carry into 0x400 is the smallest normal */
	}
	uint32_t q = ((uint32_t)ue << 10) | (m >> 13), rem = m & 0x1FFF;
	if (rem > 0x1000 || (rem == 0x1000 && (q & 1))) q++;   /* a carry may round up to infinity */
	return (uint16_t)(s | q);
}
static inline float32x4_t vcvt_f32_f16(float16x4_t a) { NE_MAP(float32x4_t, 4, ne_h2f(a.v[i])); }
static inline float16x4_t vcvt_f16_f32(float32x4_t a) { NE_MAP(float16x4_t, 4, ne_f2h(a.v[i])); }

/* what the vector exp needs: rounding ties to even (the FPCR default), a
   truncating convert, and the float bits as int32 */
static inline float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { NE_MAP(float32x4_t, 4, a.v[i] - b.v[i]); }
static inline float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { NE_MAP(float32x4_t, 4, a.v[i] / b.v[i]); }
static inline float32x4_t vnegq_f32(float32x4_t a) { NE_MAP(float32x4_t, 4, -a.v[i]); }
static inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { NE_MAP(float32x4_t, 4, a.v[i] > b.v[i] ? a.v[i] : b.v[i]); }
static inline float32x4_t vminq_f32(float32x4_t a, float32x4_t b) { NE_MAP(float32x4_t, 4, a.v[i] < b.v[i] ? a.v[i] : b.v[i]); }
static inline float       vmaxvq_f32(float32x4_t a) { float m = a.v[0]; for (int i = 1; i < 4; i++) if (a.v[i] > m) m = a.v[i]; return m; }
static inline float32x4_t vfmsq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { NE_MAP(float32x4_t, 4, fmaf(-b.v[i], c.v[i], a.v[i])); }
static inline float32x4_t vrndnq_f32(float32x4_t a) { NE_MAP(float32x4_t, 4, nearbyintf(a.v[i])); }
static inline int32x4_t   vcvtq_s32_f32(float32x4_t a) { NE_MAP(int32x4_t, 4, (int32_t)a.v[i]); }
static inline float32x4_t vcvtq_f32_s32(int32x4_t a) { NE_MAP(float32x4_t, 4, (float)a.v[i]); }
#define vshlq_n_s32(a, n) ne_shl_s32((a), (n))
static inline int32x4_t   ne_shl_s32(int32x4_t a, int n) { NE_MAP(int32x4_t, 4, (int32_t)((uint32_t)a.v[i] << n)); }
static inline int32x4_t   vreinterpretq_s32_f32(float32x4_t a) { int32x4_t r; memcpy(r.v, a.v, 16); return r; }
static inline float32x4_t vreinterpretq_f32_s32(int32x4_t a) { float32x4_t r; memcpy(r.v, a.v, 16); return r; }
#define vextq_f32(a, b, n) ne_ext_f32((a), (b), (n))
static inline float32x4_t ne_ext_f32(float32x4_t a, float32x4_t b, int n) {
	float t[8]; memcpy(t, a.v, 16); memcpy(t + 4, b.v, 16);
	float32x4_t r; memcpy(r.v, t + n, 16); return r;
}
