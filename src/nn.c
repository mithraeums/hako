/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* nn.c — kernels: rmsnorm, softmax, silu, neox-rope, threaded quant matmul. */
#include "nn.h"
#include "quant.h"
#include "../include/mlf2.h"
#ifdef HAKM_GPU
#include "gpu.h"
#endif

#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>
#include "plat.h"

void rmsnorm(float *y, const float *x, const float *w, int n, float eps) {
	float ss = 0.0f;
	for (int i = 0; i < n; i++) ss += x[i] * x[i];
	float scale = 1.0f / sqrtf(ss / (float)n + eps);
	for (int i = 0; i < n; i++) y[i] = x[i] * scale * w[i];
}

void softmax(float *x, int n) {
	float mx = x[0];
	for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
	float sum = 0.0f;
	for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
	float inv = 1.0f / sum;
	for (int i = 0; i < n; i++) x[i] *= inv;
}

float silu_f(float x) { return x / (1.0f + expf(-x)); }

/* e^x on eight lanes within an ulp or so of expf: Cephes' minimax on
   r = x - n ln2 (|r| <= ln2 / 2, ln2 in two parts so n ln2 is exact), then
   2^n added into the exponent. x is clamped to [-87, 88] so 2^n stays in
   range: e^-87 is 1.6e-38, nothing beside a softmax's 1, and silu past 88 is
   x to the last bit either way */
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NN_VEXP 1
static inline __m256 exp8(__m256 x) {
	x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
	__m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
	                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
	__m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
	r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
	__m256 p = _mm256_set1_ps(1.9875691500e-4f);
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
	p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
	return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p),
	                                            _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
/* lanes below k on, for a tail of k < 8 */
static inline __m256i lanes_below(int k) {
	return _mm256_cmpgt_epi32(_mm256_set1_epi32(k), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
#elif defined(__aarch64__) || defined(HAKM_NEON_MODEL)
/* the same e^x on four lanes, op for op (fused where x86 fuses, ties to even
   where it rounds), so a lane comes out with x86's bits */
#include <arm_neon.h>
#define NN_VEXP_NEON 1
static inline float32x4_t exp4(float32x4_t x) {
	x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
	float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
	float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
	r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
	float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
	p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
	p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
	p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
	p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
	p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
	p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));
	return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
#endif

void softmax_fast(float *x, int n) {
#ifdef NN_VEXP
	int n8 = n & ~7, i;
	float mx = x[0];
	if (n8) {
		__m256 m = _mm256_loadu_ps(x);
		for (i = 8; i < n8; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(x + i));
		float t[8];
		_mm256_storeu_ps(t, m);
		for (int k = 0; k < 8; k++) if (t[k] > mx) mx = t[k];
	}
	for (i = n8; i < n; i++) if (x[i] > mx) mx = x[i];
	const __m256 vm = _mm256_set1_ps(mx);
	__m256 acc = _mm256_setzero_ps();
	for (i = 0; i < n8; i += 8) {
		__m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm));
		_mm256_storeu_ps(x + i, e);
		acc = _mm256_add_ps(acc, e);
	}
	__m256i mk = lanes_below(n - n8);
	if (n8 < n) {   /* the tail through the same exp, the lanes past it zero */
		__m256 e = exp8(_mm256_sub_ps(_mm256_maskload_ps(x + n8, mk), vm));
		e = _mm256_and_ps(e, _mm256_castsi256_ps(mk));
		_mm256_maskstore_ps(x + n8, mk, e);
		acc = _mm256_add_ps(acc, e);
	}
	__m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
	h = _mm_add_ps(h, _mm_movehl_ps(h, h));
	h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
	const __m256 inv = _mm256_set1_ps(1.0f / _mm_cvtss_f32(h));
	for (i = 0; i < n8; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
	if (n8 < n) _mm256_maskstore_ps(x + n8, mk, _mm256_mul_ps(_mm256_maskload_ps(x + n8, mk), inv));
#elif defined(NN_VEXP_NEON)
	/* x86's eight lanes as two registers: the same sums in the same order */
	int n8 = n & ~7, i, k = n - n8;
	float mx = x[0];
	if (n8) {
		float32x4_t m0 = vld1q_f32(x), m1 = vld1q_f32(x + 4);
		for (i = 8; i < n8; i += 8) { m0 = vmaxq_f32(m0, vld1q_f32(x + i)); m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4)); }
		mx = vmaxvq_f32(vmaxq_f32(m0, m1));
	}
	for (i = n8; i < n; i++) if (x[i] > mx) mx = x[i];
	const float32x4_t vm = vdupq_n_f32(mx);
	float32x4_t lo = vdupq_n_f32(0.0f), hi = lo;
	for (i = 0; i < n8; i += 8) {
		float32x4_t e0 = exp4(vsubq_f32(vld1q_f32(x + i), vm)), e1 = exp4(vsubq_f32(vld1q_f32(x + i + 4), vm));
		vst1q_f32(x + i, e0); vst1q_f32(x + i + 4, e1);
		lo = vaddq_f32(lo, e0); hi = vaddq_f32(hi, e1);
	}
	float t[8] = { 0 };
	if (k) {   /* the tail through the same exp, the lanes past it zero */
		memcpy(t, x + n8, (size_t)k * sizeof(float));
		vst1q_f32(t, exp4(vsubq_f32(vld1q_f32(t), vm)));
		vst1q_f32(t + 4, exp4(vsubq_f32(vld1q_f32(t + 4), vm)));
		for (int j = k; j < 8; j++) t[j] = 0.0f;
		lo = vaddq_f32(lo, vld1q_f32(t)); hi = vaddq_f32(hi, vld1q_f32(t + 4));
	}
	/* (h0 + h2) + (h1 + h3) of h = lo + hi, x86's movehl and shuffle */
	float32x4_t h = vaddq_f32(lo, hi);
	h = vaddq_f32(h, vextq_f32(h, h, 2));
	const float32x4_t inv = vdupq_n_f32(1.0f / vgetq_lane_f32(vpaddq_f32(h, h), 0));
	for (i = 0; i < n8; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv));
	if (k) {
		vst1q_f32(t, vmulq_f32(vld1q_f32(t), inv));
		vst1q_f32(t + 4, vmulq_f32(vld1q_f32(t + 4), inv));
		memcpy(x + n8, t, (size_t)k * sizeof(float));
	}
#else
	softmax(x, n);
#endif
}

void silu_mul(float *g, const float *u, int n) {
#ifdef NN_VEXP
	const __m256 one = _mm256_set1_ps(1.0f), neg = _mm256_set1_ps(-0.0f);
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256 x = _mm256_loadu_ps(g + i);
		__m256 s = _mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_xor_ps(x, neg))));
		_mm256_storeu_ps(g + i, _mm256_mul_ps(s, _mm256_loadu_ps(u + i)));
	}
	if (i < n) {
		__m256i mk = lanes_below(n - i);
		__m256 x = _mm256_maskload_ps(g + i, mk);
		__m256 s = _mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_xor_ps(x, neg))));
		_mm256_maskstore_ps(g + i, mk, _mm256_mul_ps(s, _mm256_maskload_ps(u + i, mk)));
	}
#elif defined(NN_VEXP_NEON)
	const float32x4_t one = vdupq_n_f32(1.0f);
	int i = 0;
	for (; i + 4 <= n; i += 4) {
		float32x4_t x = vld1q_f32(g + i);
		vst1q_f32(g + i, vmulq_f32(vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x)))), vld1q_f32(u + i)));
	}
	if (i < n) {   /* the tail through the same exp */
		float t[4] = { 0 }, w[4] = { 0 };
		memcpy(t, g + i, (size_t)(n - i) * sizeof(float));
		memcpy(w, u + i, (size_t)(n - i) * sizeof(float));
		float32x4_t x = vld1q_f32(t);
		vst1q_f32(t, vmulq_f32(vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x)))), vld1q_f32(w)));
		memcpy(g + i, t, (size_t)(n - i) * sizeof(float));
	}
#else
	for (int i = 0; i < n; i++) g[i] = silu_f(g[i]) * u[i];
#endif
}

/* k passes of argmax over the unpicked: k is at most 8, so this beats a sort.
   strict > keeps the lower index on a tie */
void topk_gates(const float *z, int E, int k, int *sel, float *gate) {
	for (int s = 0; s < k; s++) {
		int b = -1;
		for (int e = 0; e < E; e++) {
			int used = 0;
			for (int t = 0; t < s; t++) used |= sel[t] == e;
			if (!used && (b < 0 || z[e] > z[b])) b = e;
		}
		sel[s] = b;
		gate[s] = z[b];
	}
	softmax(gate, k);
}

/* the angles of one position, for every head at it: pair k turns by
   pos * theta^(-2k/hd) in both pairings, so one table serves q and k of every
   head (each head worked them out again, ~4,600 libm calls a layer) */
void rope_angles(float *cs, float *sn, int head_dim, int pos, float theta) {
	for (int i = 0; i < head_dim / 2; i++) {
		float freq = powf(theta, -((float)(2 * i) / (float)head_dim));
		float ang  = (float)pos * freq;
		cs[i] = cosf(ang);
		sn[i] = sinf(ang);
	}
}

/* NeoX rope: rotate (vec[i], vec[i + hd/2]) pairs. Matches llama.cpp qwen2. */
void rope_neox(float *vec, int head_dim, const float *cs, const float *sn) {
	int half = head_dim / 2;
	for (int i = 0; i < half; i++) {
		float c = cs[i], s = sn[i];
		float a = vec[i], b = vec[i + half];
		vec[i]        = a * c - b * s;
		vec[i + half] = a * s + b * c;
	}
}

void rope_norm(float *vec, int head_dim, const float *cs, const float *sn) {
	for (int i = 0; i < head_dim; i += 2) {
		float c = cs[i / 2], s = sn[i / 2];
		float a = vec[i], b = vec[i + 1];
		vec[i]     = a * c - b * s;
		vec[i + 1] = a * s + b * c;
	}
}

void deq_row(const hakm_model *m, const mlf2_tensor *w, int r, int n_in, float *out) {
	const unsigned char *base = (const unsigned char *)mlf2_data(m, w);
	size_t rb = quant_row_bytes((int)w->type, n_in);
	dequant_tensor((int)w->type, base + (size_t)r * rb, out, n_in);
}

#define MM_MAXT 16

typedef struct {
	const hakm_model *m; const mlf2_tensor *w;
	const float *x, *bias; float *out;
	const int8_t *xq; const float *xs;   /* int8-quantized x for the k-quant path */
	const float *axs;                    /* per-32-block scale·Σx, Q4_K min term */
	int r0, r1, n_in, type; size_t rb;
	int B, n_out;                        /* batch rows in x/out; out row stride */
	void *pk; size_t pkcap;              /* the thread's eight-row pack scratch */
} mm_job;

/* Activations a pass over the weight rows: their int8 rows (n_in bytes each)
   stay in a core's L2 while every weight row of the thread's range is dotted
   with them. All B at once re-read the whole batch from L3 for each row. */
static int mm_chunk(int n_in) {
	int nb = (128 << 10) / n_in;
	return nb < 4 ? 4 : nb > 64 ? 64 : nb;
}

static void mm_worker(void *arg) {
	mm_job *j = (mm_job *)arg;
	const unsigned char *base = (const unsigned char *)mlf2_data(j->m, j->w);

	/* Q4_K fast path: integer dot against pre-quantized activation, no per-row
	   float dequant of the weight matrix. The b-loop sits INSIDE the row loop on
	   purpose: one weight row (~1.1 KB at d_model 2048) is read once a chunk and
	   dotted against the chunk's activations while hot in L1, and the chunk's
	   activations stay in L2 across the rows (mm_chunk). */
	if (j->type == MLF2_TYPE_Q4_K || j->type == MLF2_TYPE_Q6_K || j->type == MLF2_TYPE_Q8_0) {
		int xsn = j->n_in / 32;
		int q6 = (j->type == MLF2_TYPE_Q6_K), q8 = (j->type == MLF2_TYPE_Q8_0);
		int nb = mm_chunk(j->n_in), rstart = j->r0;
		/* Q4_K and Q6_K batches: eight rows packed once, then every activation
		   four at a time (q4k_pack8, q6k_pack8); rows past the last eight go by
		   the loops below */
		int q4 = j->type == MLF2_TYPE_Q4_K;
		size_t psz = j->B < 4 ? 0 : q4 ? q4k_pack8_size(j->n_in) : q6 ? q6k_pack8_size(j->n_in) : 0;
		void *pk = !psz ? NULL : psz <= j->pkcap ? j->pk : malloc(psz);
		if (pk) {
			float t[32];
			for (; rstart + 8 <= j->r1; rstart += 8) {
				if (q4) q4k_pack8(base + (size_t)rstart * j->rb, j->rb, j->n_in, pk);
				else    q6k_pack8(base + (size_t)rstart * j->rb, j->rb, j->n_in, pk);
				for (int b = 0; b < j->B; b += 4) {
					int na = j->B - b < 4 ? j->B - b : 4;
					if (q4) q4k_dot_pack8(pk, j->n_in, na, j->xq + (size_t)b * j->n_in,
					                      j->xs + (size_t)b * xsn, j->axs + (size_t)b * xsn, t);
					else    q6k_dot_pack8(pk, j->n_in, na, j->xq + (size_t)b * j->n_in, j->xs + (size_t)b * xsn, t);
					for (int a = 0; a < na; a++) {
						float *o = j->out + (size_t)(b + a) * j->n_out + rstart;
						for (int k = 0; k < 8; k++) o[k] = j->bias ? t[a * 8 + k] + j->bias[rstart + k] : t[a * 8 + k];
					}
				}
			}
			if (pk != j->pk) free(pk);
		}
		for (int b0 = 0; b0 < j->B; b0 += nb) {
			int b1 = b0 + nb < j->B ? b0 + nb : j->B;
			int r = rstart;
			/* Q8_0 four rows by two activations at a time, the rest one by one */
			float t[8];
			for (; q8 && b1 - b0 >= 2 && r + 4 <= j->r1; r += 4) {
				const unsigned char *row = base + (size_t)r * j->rb;
				int b = b0;
				for (; b + 2 <= b1 && q8_0_dot_4x2(row, j->rb, j->n_in, j->xq + (size_t)b * j->n_in, j->xs + (size_t)b * xsn, t); b += 2)
					for (int k = 0; k < 8; k++) {
						int rr = r + k / 2;
						float *o = j->out + (size_t)(b + k % 2) * j->n_out;
						o[rr] = j->bias ? t[k] + j->bias[rr] : t[k];
					}
				for (; b < b1; b++)
					for (int k = 0; k < 4; k++) {
						float acc = q8_0_vec_dot(row + (size_t)k * j->rb, j->n_in, j->xq + (size_t)b * j->n_in, j->xs + (size_t)b * xsn);
						float *o = j->out + (size_t)b * j->n_out;
						o[r + k] = j->bias ? acc + j->bias[r + k] : acc;
					}
			}
			for (; r < j->r1; r++) {
				const unsigned char *row = base + (size_t)r * j->rb;
				for (int b = b0; b < b1; b++) {
					const int8_t *xqb = j->xq + (size_t)b * j->n_in;
					const float  *xsb = j->xs + (size_t)b * xsn;
					const float  *axb = j->axs + (size_t)b * xsn;
					float acc = q8 ? q8_0_vec_dot(row, j->n_in, xqb, xsb)
					          : q6 ? q6k_vec_dot(row, j->n_in, xqb, xsb)
					               : q4k_vec_dot(row, j->n_in, xqb, xsb, axb);
					float *o = j->out + (size_t)b * j->n_out;
					o[r] = j->bias ? acc + j->bias[r] : acc;
				}
			}
		}
		return;
	}

	/* Generic path: dequant the row to float ONCE, then dot all B activations.
	   Heap scratch sized to n_in — must hold a full row (ffn_dim), which scales
	   with the model (3B 11008, 7B 18944, larger tiers more); a fixed stack
	   array overflowed. */
	float *scratch = malloc((size_t)j->n_in * sizeof(float));
	if (!scratch) return;
	for (int r = j->r0; r < j->r1; r++) {
		dequant_tensor(j->type, base + (size_t)r * j->rb, scratch, j->n_in);
		for (int b = 0; b < j->B; b++) {
			const float *xb = j->x + (size_t)b * j->n_in;
			float acc = 0.0f;
			for (int i = 0; i < j->n_in; i++) acc += scratch[i] * xb[i];
			float *o = j->out + (size_t)b * j->n_out;
			o[r] = j->bias ? acc + j->bias[r] : acc;
		}
	}
	free(scratch);
}

int hakm_nthreads(void) {
	static int n = 0;
	if (!n) {
		const char *env = getenv("HAKM_THREADS");   /* perf knob; 0/unset = auto */
		long c = (env && atoi(env) > 0) ? atoi(env) : plat_ncpu();
		n = c < 1 ? 1 : (c > MM_MAXT ? MM_MAXT : (int)c);
	}
	return n;
}

/* ── persistent thread pool ──
 * Per-token inference issues ~250 matmuls; spawning+joining threads each time
 * costs ~1000 pthread_create/join cycles per token. Instead spawn the workers
 * once and dispatch matmul chunks to them. Worker w (1..T-1) runs jb[w]; the
 * calling thread runs jb[0] itself, then waits for the workers' completion
 * counter. Both sides spin a short while before sleeping on a condvar: a
 * decoded token is ~200 dispatches a few hundred microseconds apart, and a
 * condvar wake for each left the workers waiting 40% of the time. A pool with
 * nothing to do sleeps after POOL_SPIN_US; on the i3, 170 µs (4096 pauses
 * there) decoded 34 tok/s against 32 for none and 34 for 680 µs. The spin is
 * timed, not counted: a pause is 140 cycles on the i3 and about 10 on x86
 * before Skylake, and arm64's yield is a no-op on most cores, so 4096 of them
 * was another wait on every cpu. */
#define POOL_SPIN_US 170

typedef struct {
	pthread_mutex_t lock;
	pthread_cond_t  go;      /* a new batch is ready, for workers asleep */
	pthread_cond_t  done;    /* the last worker finished, for a caller asleep */
	void  (*fn)(void *);     /* job runner for this batch */
	void   *jobs;            /* job array base; jb[1..njobs] go to workers */
	size_t  jsize;           /* size of one job element */
	int     njobs;           /* number of worker jobs this batch (excludes jb[0]) */
	_Alignas(8) uint64_t gen; /* batch generation, atomic; workers start when it changes (8-aligned: i386 lays a uint64_t on 4) */
	int     remaining;       /* workers yet to finish this batch, atomic */
	int     nw;              /* workers spawned */
	int     sleepers;        /* workers asleep on go (under lock) */
	int     waiting;         /* the caller asleep on done (under lock) */
	int     started;         /* pool spawned? */
	int     shutdown;
	pthread_t th[MM_MAXT];
} mm_pool;

static mm_pool POOL = { PTHREAD_MUTEX_INITIALIZER,
                        PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER,
                        NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, {0} };

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__)
	__asm__ __volatile__("yield");
#endif
}

/* one step of a wait that spins POOL_SPIN_US at most: a pause, and every 64th
   step a look at the clock instead (the first sets the deadline). 0 once the
   time is up. A wasm build has no pause, and its clock is a call out to the
   host, which in WebKit leaves garbage the thread keeps until it ends:
   Spelaeum's tab on four threads grew from 0.6 GB to 3.3 over a job. There a
   wait looks every 32768th step, some 80 us apart on the i3 in V8, some two
   hundred times fewer reads, and so spins about 330 us before it sleeps. A
   wait that never looked (a count of 2^16 or 2^20 steps, with or without a
   sched_yield) left Spelaeum's page in V8 1.5x slower, for no reason found */
#ifdef __wasm__
#define SPIN_LOOK 32767
#else
#define SPIN_LOOK 63
#endif
static inline int spin_step(int *spins, double *until) {
	if (++*spins & SPIN_LOOK) { cpu_relax(); return 1; }
	double now = plat_mono();
	if (*until == 0) *until = now + POOL_SPIN_US * 1e-6;
	return now < *until;
}

static void *mm_pool_worker(void *arg) {
	intptr_t id = (intptr_t)arg;  /* 1..T-1 */
	uint64_t seen = 0;
	for (;;) {
		uint64_t g;
		int spins = 0;
		double until = 0;
		while ((g = __atomic_load_n(&POOL.gen, __ATOMIC_ACQUIRE)) == seen) {
			if (spin_step(&spins, &until)) continue;
			pthread_mutex_lock(&POOL.lock);
			POOL.sleepers++;
			while (__atomic_load_n(&POOL.gen, __ATOMIC_ACQUIRE) == seen && !POOL.shutdown)
				pthread_cond_wait(&POOL.go, &POOL.lock);
			POOL.sleepers--;
			int stop = POOL.shutdown;
			pthread_mutex_unlock(&POOL.lock);
			if (stop) return NULL;
			spins = 0, until = 0;
		}
		seen = g;
		/* the batch was published before gen moved (release), and stays put
		   until every worker counts off below, those with no job too: a worker
		   a batch behind must never read the next one's jobs for this one */
		if (id <= POOL.njobs) POOL.fn((char *)POOL.jobs + (size_t)id * POOL.jsize);

		if (__atomic_sub_fetch(&POOL.remaining, 1, __ATOMIC_ACQ_REL) == 0) {
			pthread_mutex_lock(&POOL.lock);
			if (POOL.waiting) pthread_cond_signal(&POOL.done);
			pthread_mutex_unlock(&POOL.lock);
		}
	}
}

static void mm_pool_start(int T) {
	if (POOL.started) return;
	POOL.started = 1;
	POOL.nw = T - 1;
	for (intptr_t t = 1; t < T; t++)
		pthread_create(&POOL.th[t], NULL, mm_pool_worker, (void *)t);
}

/* Generic parallel-for over a job array: jobs[1..n-1] go to pool workers, the
 * caller runs jobs[0], then waits. Reused for matmul chunks AND attention. */
void hakm_parallel(void (*fn)(void *), void *jobs, size_t jsize, int njobs_total) {
	if (njobs_total <= 1) { if (njobs_total == 1) fn(jobs); return; }
	mm_pool_start(hakm_nthreads());
	int nw = njobs_total - 1;     /* worker jobs (jobs[1..nw]) */

	POOL.fn = fn;
	POOL.jobs = jobs;
	POOL.jsize = jsize;
	POOL.njobs = nw;
	__atomic_store_n(&POOL.remaining, POOL.nw, __ATOMIC_RELAXED);
	__atomic_add_fetch(&POOL.gen, 1, __ATOMIC_RELEASE);
	/* a worker past its spin checks gen again under the lock before it sleeps,
	   so one that missed the store above is asleep by the time this runs */
	pthread_mutex_lock(&POOL.lock);
	if (POOL.sleepers) pthread_cond_broadcast(&POOL.go);
	pthread_mutex_unlock(&POOL.lock);

	fn(jobs);                     /* caller does chunk 0 */

	int spins = 0;
	double until = 0;
	while (__atomic_load_n(&POOL.remaining, __ATOMIC_ACQUIRE) > 0) {
		if (spin_step(&spins, &until)) continue;
		pthread_mutex_lock(&POOL.lock);
		POOL.waiting = 1;
		while (__atomic_load_n(&POOL.remaining, __ATOMIC_ACQUIRE) > 0)
			pthread_cond_wait(&POOL.done, &POOL.lock);
		POOL.waiting = 0;
		pthread_mutex_unlock(&POOL.lock);
	}
}

typedef struct { const float *x; int8_t *xq; float *xs, *axs; int n_in, b0, b1; } q_job;

static void q_worker(void *arg) {
	q_job *j = (q_job *)arg;
	int n = j->n_in;
	for (int b = j->b0; b < j->b1; b++)
		quantize_row_q8_32(j->x + (size_t)b * n, n, j->xq + (size_t)b * n,
		                   j->xs + (size_t)b * (n / 32), j->axs + (size_t)b * (n / 32));
}

/* Rows a chunk of a matmul. The threads take chunks off a shared counter
   until none are left, so a thread the system slows (an efficiency core,
   another program on its core) takes fewer, where a fixed share each had the
   others wait for it at the end of every matmul, some 250 a token. Whole
   eight-row packs: which rows go by the packs, and so every bit of the
   result, no longer depends on the thread count. */
#define MM_CHUNK 64

/* one tensor of a matmul_multi, cut into `chunks` chunks (SwiGLU's up has
   none of its own: each gate chunk does the same rows of up) */
typedef struct { const mlf2_tensor *w; const float *bias; float *out; int n_out, chunks; } mm_seg;
typedef struct { mm_job base; int nseg, silu, total; int *next; mm_seg seg[HAKM_MM_MULTI]; } mm_multi_job;

static void mm_seg_rows(const mm_multi_job *mj, const mm_seg *sg, int r0, int r1) {
	mm_job j = mj->base;
	j.w = sg->w; j.bias = sg->bias; j.out = sg->out;
	j.r0 = r0; j.r1 = r1; j.n_out = sg->n_out;
	j.type = (int)sg->w->type; j.rb = quant_row_bytes(j.type, j.n_in);
	mm_worker(&j);
}

static void mm_multi_worker(void *arg) {
	mm_multi_job *mj = (mm_multi_job *)arg;
	for (;;) {
		int c = __atomic_fetch_add(mj->next, 1, __ATOMIC_RELAXED), k = 0;
		if (c >= mj->total) break;
		while (c >= mj->seg[k].chunks) c -= mj->seg[k++].chunks;
		const mm_seg *sg = &mj->seg[k];
		int r0 = c * MM_CHUNK, r1 = r0 + MM_CHUNK < sg->n_out ? r0 + MM_CHUNK : sg->n_out;
		mm_seg_rows(mj, sg, r0, r1);
		if (!mj->silu) continue;
		/* the same rows of up, then SwiGLU on them */
		const mm_seg *u = &mj->seg[1];
		mm_seg_rows(mj, u, r0, r1);
		for (int b = 0; b < mj->base.B; b++)
			silu_mul(sg->out + (size_t)b * sg->n_out + r0, u->out + (size_t)b * u->n_out + r0, r1 - r0);
	}
}

static int mm_quantized(int type) {
	return type == MLF2_TYPE_Q4_K || type == MLF2_TYPE_Q6_K || type == MLF2_TYPE_Q8_0;
}

/* the int8 activations, kept between calls: the pool is one per process and
   never nested, so one caller at a time uses them */
static int8_t *MM_XQ; static float *MM_XS, *MM_AXS; static size_t MM_XCAP;
static void *MM_PK[MM_MAXT]; static size_t MM_PKCAP;

static void mm_cpu(int n, float *const *outs, const mlf2_tensor *const *ws, const float *const *biases,
                   const int *n_outs, const float *x, const hakm_model *m, int n_in, int B, int silu) {
	int T = hakm_nthreads(), most = 0, quant = 0;
	for (int k = 0; k < n; k++) {
		if (n_outs[k] > most) most = n_outs[k];
		quant |= mm_quantized((int)ws[k]->type);
	}
	if (most < T) T = 1;

	/* For the k-quant fast paths, quantize all B activation rows once and
	   share them across all output rows, tensors and threads (read-only). n_in
	   is always a multiple of 32. */
	const int8_t *xqp = NULL; const float *xsp = NULL, *axsp = NULL;
	if (quant) {
		size_t need = (size_t)B * n_in;
		if (need > MM_XCAP) {
			free(MM_XQ); free(MM_XS); free(MM_AXS);
			MM_XQ = malloc(need);
			MM_XS = malloc(need / 32 * sizeof(float));
			MM_AXS = malloc(need / 32 * sizeof(float));
			MM_XCAP = MM_XQ && MM_XS && MM_AXS ? need : 0;
			if (!MM_XCAP) return;
		}
		/* each row on its own, so the rows go across the pool when there are many */
		int TQ = B >= 8 ? hakm_nthreads() : 1;
		q_job qj[MM_MAXT];
		int qper = (B + TQ - 1) / TQ, nq = 0;
		for (int t = 0; t < TQ; t++) {
			int b0 = t * qper, b1 = b0 + qper < B ? b0 + qper : B;
			if (b0 >= b1) break;
			qj[nq++] = (q_job){ x, MM_XQ, MM_XS, MM_AXS, n_in, b0, b1 };
		}
		hakm_parallel(q_worker, qj, sizeof(q_job), nq);
		xqp = MM_XQ; xsp = MM_XS; axsp = MM_AXS;
	}

	mm_seg seg[HAKM_MM_MULTI];
	int total = 0, next = 0;
	for (int k = 0; k < n; k++) {
		int ch = silu && k == 1 ? 0 : (n_outs[k] + MM_CHUNK - 1) / MM_CHUNK;
		seg[k] = (mm_seg){ ws[k], biases ? biases[k] : NULL, outs[k], n_outs[k], ch };
		total += ch;
	}
	if (T > total) T = total;

	/* each thread's pack scratch, kept between calls like the activations
	   (without it, a pack is malloc'd a chunk) */
	size_t psz = 0;
	for (int k = 0; B >= 4 && k < n; k++) {
		int ty = (int)ws[k]->type;
		size_t p = ty == MLF2_TYPE_Q4_K ? q4k_pack8_size(n_in) : ty == MLF2_TYPE_Q6_K ? q6k_pack8_size(n_in) : 0;
		if (p > psz) psz = p;
	}
	if (psz > MM_PKCAP) {
		int ok = 1;
		for (int t = 0; t < MM_MAXT; t++) { free(MM_PK[t]); MM_PK[t] = malloc(psz); ok &= MM_PK[t] != NULL; }
		MM_PKCAP = ok ? psz : 0;
	}

	mm_multi_job jb[MM_MAXT];
	for (int t = 0; t < T; t++) {
		jb[t].base = (mm_job){ m, NULL, x, NULL, NULL, xqp, xsp, axsp, 0, 0, n_in, 0, 0, B, 0, MM_PK[t], MM_PKCAP };
		jb[t].nseg = n; jb[t].silu = silu; jb[t].total = total; jb[t].next = &next;
		memcpy(jb[t].seg, seg, sizeof seg);
	}
	hakm_parallel(mm_multi_worker, jb, sizeof(mm_multi_job), T);
}

void matmul_multi(int n, float *const *outs, const mlf2_tensor *const *ws, const float *const *biases,
                  const int *n_outs, const float *x, const hakm_model *m, int n_in, int B, int silu) {
#ifdef HAKM_GPU
	int cpu[HAKM_MM_MULTI], nc = 0;
	for (int k = 0; k < n; k++)
		if (gpu_matmul(outs[k], x, m, ws[k], biases ? biases[k] : NULL, n_outs[k], n_in, B) != 0) cpu[nc++] = k;
	if (nc < n) {   /* some went to the GPU: the rest one by one, SwiGLU after */
		for (int i = 0; i < nc; i++) {
			int k = cpu[i];
			mm_cpu(1, &outs[k], &ws[k], biases ? &biases[k] : NULL, &n_outs[k], x, m, n_in, B, 0);
		}
		if (silu)
			for (int b = 0; b < B; b++)
				silu_mul(outs[0] + (size_t)b * n_outs[0], outs[1] + (size_t)b * n_outs[0], n_outs[0]);
		return;
	}
#endif
	mm_cpu(n, outs, ws, biases, n_outs, x, m, n_in, B, silu);
}

void matmul_batch(float *out, const float *x,
                  const hakm_model *m, const mlf2_tensor *w,
                  const float *bias, int n_out, int n_in, int B) {
	matmul_multi(1, &out, &w, &bias, &n_out, x, m, n_in, B, 0);
}

void matmul(float *out, const float *x,
            const hakm_model *m, const mlf2_tensor *w,
            const float *bias, int n_out, int n_in) {
	matmul_batch(out, x, m, w, bias, n_out, n_in, 1);
}
