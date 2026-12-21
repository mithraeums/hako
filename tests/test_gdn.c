/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_gdn.c — Gated DeltaNet layers (Qwen3.5's hybrid) against a plain
   reference, on a tiny random model: GDN and attention layers mixed, two value
   heads to a key head, the attention output gated and rope on part of each
   head. Decode, batch, a batch then decode, scoring and going back to a
   checkpoint; that the partial rope and the gate change the logits; then the
   files the engine must refuse. The reference follows transformers'
   torch_recurrent_gated_delta_rule, in doubles, the whole sequence at once */
#include "../src/model.h"
#include <math.h>
#if defined(HAKM_KV_F16) && defined(__F16C__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tmpdir.h"

static int fails = 0;
static void ck(int c, const char *w) { printf("  %s %s\n", c ? "ok  " : "FAIL", w); if (!c) fails++; }

enum { D = 32, H = 4, KVH = 2, HD = 16, QD = H * HD, KVD = KVH * HD, RD = 8, F = 48, V = 24, NL = 5,
       KH = 2, VH = 4, KD = 8, VD = 8, TAPS = 4, C = 2 * KH * KD + VH * VD, VDA = VH * VD, MAXT = 16 };
static const float EPS = 1e-6f, THETA = 10000.0f;
static const int KIND[NL] = { 1, 0, 1, 1, 0 };   /* 1: a GDN layer, 0: attention */

typedef struct { char name[48]; int n_in, n_out; float *w; } wt;
static wt W[128];
static int nw = 0;
static unsigned rng = 777;
static float frand(void) { rng = rng * 1103515245u + 12345u; return ((rng >> 8) & 0xFFFF) / 65536.0f - 0.5f; }
static const char *m_drop = NULL;

/* how: 0 random, 1 near one (norms), 2 negative (ssm_a, a decay rate) */
static void add(const char *name, int n_in, int n_out, int how) {
	if (m_drop && !strcmp(name, m_drop)) return;
	wt *t = &W[nw++];
	snprintf(t->name, sizeof t->name, "%s", name);
	t->n_in = n_in; t->n_out = n_out;
	t->w = malloc(sizeof(float) * n_in * n_out);
	for (int i = 0; i < n_in * n_out; i++)
		t->w[i] = how == 1 ? 1.0f + 0.2f * frand() : how == 2 ? -(0.7f + frand()) : frand();
}
static float *get(const char *name) {
	for (int i = 0; i < nw; i++) if (!strcmp(W[i].name, name)) return W[i].w;
	return NULL;
}

static void build(void) {
	for (int i = 0; i < nw; i++) free(W[i].w);
	nw = 0; rng = 777;
	char nm[48];
	add("token_embd.weight", D, V, 0);
	add("output_norm.weight", D, 1, 1);
	for (int l = 0; l < NL; l++) {
		#define A(s, i, o, how) snprintf(nm, sizeof nm, "blk.%d." s, l); add(nm, i, o, how);
		A("attn_norm.weight", D, 1, 1);
		if (KIND[l]) {
			A("ssm_qkv.weight", D, C, 0); A("ssm_z.weight", D, VDA, 0);
			A("ssm_beta.weight", D, VH, 0); A("ssm_alpha.weight", D, VH, 0);
			A("ssm_conv.weight", TAPS, C, 0); A("ssm_dt.bias", VH, 1, 0); A("ssm_a", VH, 1, 2);
			A("ssm_norm.weight", VD, 1, 1); A("ssm_out.weight", VDA, D, 0);
		} else {
			A("attn_q.weight", D, QD, 0); A("attn_k.weight", D, KVD, 0); A("attn_v.weight", D, KVD, 0);
			A("attn_gate.weight", D, QD, 0); A("attn_output.weight", QD, D, 0);
			A("attn_q_norm.weight", HD, 1, 1); A("attn_k_norm.weight", HD, 1, 1);
		}
		A("ffn_norm.weight", D, 1, 1);
		A("ffn_gate.weight", D, F, 0); A("ffn_up.weight", D, F, 0); A("ffn_down.weight", F, D, 0);
		#undef A
	}
}

typedef struct { uint32_t flags, rope_dim, kh, vh, kd, vd, taps; } shape_t;
static const shape_t SHAPE = { MLF2_FLAG_GDN | MLF2_FLAG_ATTN_GATE | MLF2_FLAG_ROPE_PART, RD, KH, VH, KD, VD, TAPS };

static void write_model(const char *path, shape_t s) {
	mlf2_header h; memset(&h, 0, sizeof h);
	memcpy(h.magic, MLF2_MAGIC, 4);
	h.version = MLF2_VERSION; h.arch = MLF2_ARCH_QWEN35;
	h.n_layers = NL; h.d_model = D; h.n_heads = H; h.n_kv_heads = KVH; h.head_dim = HD;
	h.ffn_dim = F; h.ctx = 128; h.vocab = V; h.rope_theta = THETA; h.rms_eps = EPS;
	h.flags = MLF2_FLAG_TIED_EMBED | s.flags; h.n_tensors = nw;
	h.rope_dim = s.rope_dim; h.ssm_k_heads = s.kh; h.ssm_v_heads = s.vh;
	h.ssm_k_dim = s.kd; h.ssm_v_dim = s.vd; h.ssm_conv = s.taps;
	h.tensors_off = sizeof h;
	h.tokenizer_off = h.tensors_off + (uint64_t)nw * sizeof(mlf2_tensor);
	h.data_off = (h.tokenizer_off + 8 + 31) / 32 * 32;
	FILE *f = fopen(path, "wb");
	fwrite(&h, sizeof h, 1, f);
	uint64_t off = 0;
	for (int i = 0; i < nw; i++) {
		mlf2_tensor t; memset(&t, 0, sizeof t);
		snprintf(t.name, sizeof t.name, "%s", W[i].name);
		t.type = MLF2_TYPE_F32;
		t.n_dims = W[i].n_out > 1 ? 2 : 1;
		t.dims[0] = W[i].n_in; t.dims[1] = W[i].n_out;
		t.data_off = off; t.nbytes = (uint64_t)W[i].n_in * W[i].n_out * 4;
		off += (t.nbytes + 31) / 32 * 32;
		fwrite(&t, sizeof t, 1, f);
	}
	uint32_t z[2] = { 0, 0 };
	fwrite(z, sizeof z, 1, f);
	for (long p = ftell(f); p < (long)h.data_off; p++) fputc(0, f);
	for (int i = 0; i < nw; i++) {
		size_t n = (size_t)W[i].n_in * W[i].n_out;
		fwrite(W[i].w, 4, n, f);
		for (size_t p = n * 4; p % 32; p++) fputc(0, f);
	}
	fclose(f);
}

/* ── reference ── */
static void r_norm(float *y, const float *x, const float *w, int n) {
	double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
	double s = 1.0 / sqrt(ss / n + EPS);
	for (int i = 0; i < n; i++) y[i] = (float)(x[i] * s * w[i]);
}
static void r_mat(float *y, const float *x, const float *w, int n_in, int n_out) {
	for (int o = 0; o < n_out; o++) { double a = 0; for (int i = 0; i < n_in; i++) a += (double)w[o * n_in + i] * x[i]; y[o] = (float)a; }
}
static double sigm(double x) { return 1.0 / (1.0 + exp(-x)); }
static double softplus(double x) { return x > 20 ? x : log1p(exp(x)); }
static int r_rd = RD, r_gate = 1;   /* the rope width the reference turns, and whether it gates */
static void r_rope(float *v, int pos) {
	for (int i = 0; i < r_rd / 2; i++) {
		double ang = pos * pow(THETA, -(2.0 * i) / r_rd);
		float a = v[i], b = v[i + r_rd / 2];
		v[i] = (float)(a * cos(ang) - b * sin(ang));
		v[i + r_rd / 2] = (float)(a * sin(ang) + b * cos(ang));
	}
}
/* K and V rounded as the engine's cache holds them (model.h) */
static void r_kv(float *v, int n) {
#ifdef HAKM_KV_F16
#if defined(__F16C__) && defined(__FMA__)
	for (int i = 0; i < n; i++) v[i] = _cvtsh_ss(_cvtss_sh(v[i], 0));
#else
	for (int i = 0; i < n; i++) v[i] = (float)(__fp16)v[i];
#endif
#else
	(void)v; (void)n;
#endif
}

static void r_gdn(int l, float x[][D], float xn[][D], int n) {
	static float mix[MAXT][C], z[MAXT][VDA], bb[MAXT][VH], aa[MAXT][VH];
	static double cv[MAXT][C], S[VH][KD][VD];
	char nm[48];
	#define G(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), get(nm))
	for (int t = 0; t < n; t++) {
		r_mat(mix[t], xn[t], G("ssm_qkv.weight"), D, C);
		r_mat(z[t], xn[t], G("ssm_z.weight"), D, VDA);
		r_mat(bb[t], xn[t], G("ssm_beta.weight"), D, VH);
		r_mat(aa[t], xn[t], G("ssm_alpha.weight"), D, VH);
	}
	/* the causal conv, zeros before the first token, then silu */
	const float *w = G("ssm_conv.weight");
	for (int t = 0; t < n; t++)
		for (int ch = 0; ch < C; ch++) {
			double y = 0;
			for (int k = 0; k < TAPS; k++) { int s = t - (TAPS - 1) + k; if (s >= 0) y += (double)w[ch * TAPS + k] * mix[s][ch]; }
			cv[t][ch] = y * sigm(y);
		}
	/* query and key heads to unit length, the query over sqrt(KD) */
	for (int t = 0; t < n; t++)
		for (int h = 0; h < 2 * KH; h++) {
			double ss = 0; for (int i = 0; i < KD; i++) ss += cv[t][h * KD + i] * cv[t][h * KD + i];
			double sc = 1.0 / sqrt(ss + 1e-6) / (h < KH ? sqrt((double)KD) : 1.0);
			for (int i = 0; i < KD; i++) cv[t][h * KD + i] *= sc;
		}
	const float *A = G("ssm_a"), *dt = G("ssm_dt.bias"), *nwt = G("ssm_norm.weight");
	memset(S, 0, sizeof S);
	for (int t = 0; t < n; t++) {
		float out[VDA], o[D];
		for (int h = 0; h < VH; h++) {
			int kh = h / (VH / KH);
			const double *q = cv[t] + kh * KD, *k = cv[t] + (KH + kh) * KD, *v = cv[t] + 2 * KH * KD + h * VD;
			double dec = exp(A[h] * softplus(aa[t][h] + dt[h])), beta = sigm(bb[t][h]);
			double kv[VD], oo[VD], ss = 0;
			for (int i = 0; i < KD; i++) for (int e = 0; e < VD; e++) S[h][i][e] *= dec;
			for (int e = 0; e < VD; e++) { kv[e] = 0; for (int i = 0; i < KD; i++) kv[e] += S[h][i][e] * k[i]; }
			for (int e = 0; e < VD; e++) kv[e] = (v[e] - kv[e]) * beta;
			for (int i = 0; i < KD; i++) for (int e = 0; e < VD; e++) S[h][i][e] += k[i] * kv[e];
			for (int e = 0; e < VD; e++) { oo[e] = 0; for (int i = 0; i < KD; i++) oo[e] += S[h][i][e] * q[i]; ss += oo[e] * oo[e]; }
			double sc = 1.0 / sqrt(ss / VD + EPS);
			for (int e = 0; e < VD; e++) {
				double zz = z[t][h * VD + e];
				out[h * VD + e] = (float)(oo[e] * sc * nwt[e] * zz * sigm(zz));
			}
		}
		r_mat(o, out, G("ssm_out.weight"), VDA, D);
		for (int i = 0; i < D; i++) x[t][i] += o[i];
	}
	#undef G
}

static void r_att(int l, float x[][D], float xn[][D], int n) {
	static float q[MAXT][QD], k[MAXT][KVD], v[MAXT][KVD], g[MAXT][QD];
	float att[QD], o[D];
	char nm[48];
	#define G(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), get(nm))
	const float *qn = G("attn_q_norm.weight"), *kn = G("attn_k_norm.weight");
	for (int t = 0; t < n; t++) {
		r_mat(q[t], xn[t], G("attn_q.weight"), D, QD);
		r_mat(k[t], xn[t], G("attn_k.weight"), D, KVD);
		r_mat(v[t], xn[t], G("attn_v.weight"), D, KVD);
		r_mat(g[t], xn[t], G("attn_gate.weight"), D, QD);
		for (int h = 0; h < H; h++) { r_norm(q[t] + h * HD, q[t] + h * HD, qn, HD); r_rope(q[t] + h * HD, t); }
		for (int h = 0; h < KVH; h++) { r_norm(k[t] + h * HD, k[t] + h * HD, kn, HD); r_rope(k[t] + h * HD, t); }
		r_kv(k[t], KVD); r_kv(v[t], KVD);
	}
	for (int t = 0; t < n; t++) {
		for (int h = 0; h < H; h++) {
			int kh = h / (H / KVH);
			double s[MAXT], mx = -1e30, sum = 0;
			for (int p = 0; p <= t; p++) {
				double d = 0; for (int i = 0; i < HD; i++) d += (double)q[t][h * HD + i] * k[p][kh * HD + i];
				s[p] = d / sqrt((double)HD); if (s[p] > mx) mx = s[p];
			}
			for (int p = 0; p <= t; p++) { s[p] = exp(s[p] - mx); sum += s[p]; }
			for (int i = 0; i < HD; i++) {
				double a = 0; for (int p = 0; p <= t; p++) a += s[p] / sum * v[p][kh * HD + i];
				att[h * HD + i] = (float)(r_gate ? a * sigm(g[t][h * HD + i]) : a);
			}
		}
		r_mat(o, att, G("attn_output.weight"), QD, D);
		for (int i = 0; i < D; i++) x[t][i] += o[i];
	}
	#undef G
}

static void reference(const int *toks, int n, float *logits) {
	static float x[MAXT][D], xn[MAXT][D];
	float o[D], g[F], u[F];
	char nm[48];
	for (int t = 0; t < n; t++) memcpy(x[t], get("token_embd.weight") + toks[t] * D, sizeof x[t]);
	for (int l = 0; l < NL; l++) {
		#define G(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), get(nm))
		for (int t = 0; t < n; t++) r_norm(xn[t], x[t], G("attn_norm.weight"), D);
		if (KIND[l]) r_gdn(l, x, xn, n); else r_att(l, x, xn, n);
		for (int t = 0; t < n; t++) {
			r_norm(xn[t], x[t], G("ffn_norm.weight"), D);
			r_mat(g, xn[t], G("ffn_gate.weight"), D, F);
			r_mat(u, xn[t], G("ffn_up.weight"), D, F);
			for (int i = 0; i < F; i++) g[i] = (float)(g[i] * sigm(g[i]) * u[i]);
			r_mat(o, g, G("ffn_down.weight"), F, D);
			for (int i = 0; i < D; i++) x[t][i] += o[i];
		}
		#undef G
	}
	r_norm(o, x[n - 1], get("output_norm.weight"), D);
	r_mat(logits, o, get("token_embd.weight"), D, V);
}

static float maxdiff(const float *a, const float *b, int n) {
	float m = 0; for (int i = 0; i < n; i++) { float d = fabsf(a[i] - b[i]); if (d > m) m = d; }
	return m;
}

static double ref_nll(const int *toks, int n, int from) {
	double want = 0;
	for (int i = from; i < n - 1; i++) {
		float r[V]; reference(toks, i + 1, r);
		double mx = r[0], se = 0;
		for (int v = 1; v < V; v++) if (r[v] > mx) mx = r[v];
		for (int v = 0; v < V; v++) se += exp(r[v] - mx);
		want += log(se) + mx - r[toks[i + 1]];
	}
	return want;
}

/* the file written with shape s loads, or is refused */
static int loads(const char *p, shape_t s) {
	write_model(p, s);
	hakm_ctx *c = hakm_ctx_new(p, 64);
	hakm_ctx_free(c);
	return c != NULL;
}

int main(void) {
	const char *p = tmp_path("hakm-test-gdn.mlf2");
	const int toks[] = { 3, 17, 5, 22, 9, 1, 14, 7, 20 }, n = 9;
	const int toks2[] = { 3, 17, 5, 22, 9, 11, 2, 19 }, n2 = 8;   /* shares the first five */
	float ref[V], ref2[V], r[V];

	build();
	write_model(p, SHAPE);
	reference(toks, n, ref);
	reference(toks2, n2, ref2);

	hakm_ctx *c = hakm_ctx_new(p, 64);
	ck(c && c->n_gdn == 3 && c->n_kv_layers == 2 && c->layers[0].gdn == 0 && c->layers[1].kv == 0 &&
	   c->layers[1].gdn == -1 && c->layers[3].gdn == 2 && c->layers[4].kv == 1 && c->layers[2].kv == -1,
	   "a hybrid loads: three GDN layers, and a cache slot for each of the two attention layers");
	if (!c) { printf("test_gdn: %d failed\n", fails + 1); return 1; }
	ck(c->rope_dim == RD && c->g_qkv == C && c->layers[1].wgate, "the rope width, the conv width and the gate are the file's");

	float worst = 0;
	const float *lg = NULL;
	for (int i = 0; i < n; i++) {
		lg = hakm_forward(c, toks[i]);
		reference(toks, i + 1, r);
		float d = maxdiff(lg, r, V);
		if (d > worst) worst = d;
	}
	ck(worst < 1e-3f, "token-at-a-time decode matches the reference at every step");

	hakm_reset(c);
	lg = hakm_forward_batch(c, toks, n);
	ck(lg && maxdiff(lg, ref, V) < 1e-3f, "a batched prefill matches the reference (the state starts over on reset)");

	hakm_reset(c);
	hakm_forward_batch(c, toks, 4);
	for (int i = 4; i < n; i++) lg = hakm_forward(c, toks[i]);
	ck(maxdiff(lg, ref, V) < 1e-3f, "a batch, then decode from where it left the state, matches");

	hakm_reset(c);
	double s = hakm_score_batch(c, toks, n, 2), want = ref_nll(toks, n, 2);
	ck(fabs(s - want) < 1e-3 * (n - 3), "hakm_score_batch matches the reference log-likelihood");

	/* going back: a checkpoint at 4, the rest fed after it */
	hakm_reset(c);
	hakm_forward_batch(c, toks, 4);
	ck(hakm_ckpt_save(c, 0) == 0 && c->ckpt[0].pos == 4, "a checkpoint keeps the state at 4");
	hakm_forward_batch(c, toks + 4, n - 4);
	ck(hakm_rewind(c, n) == n && c->pos == n, "rewinding to where it stands changes nothing");
	int got = hakm_rewind(c, 6);
	ck(got == 4 && c->pos == 4, "rewinding to 6 lands on the checkpoint at 4, the latest at or before it");
	lg = hakm_forward_batch(c, toks + 4, n - 4);
	ck(lg && maxdiff(lg, ref, V) < 1e-3f, "fed again from there, the logits match the reference");
	got = hakm_rewind(c, 5);
	lg = got == 4 ? hakm_forward_batch(c, toks2 + 4, n2 - 4) : NULL;
	ck(lg && maxdiff(lg, ref2, V) < 1e-3f, "another turn after the shared five tokens matches its own reference");
	got = hakm_rewind(c, 3);
	ck(got == 0 && c->pos == 0 && c->ckpt[0].pos == -1, "rewinding before the checkpoint starts over and drops it");
	lg = hakm_forward_batch(c, toks, n);
	ck(lg && maxdiff(lg, ref, V) < 1e-3f, "from 0 the logits match again");
	ck(hakm_ckpt_save(c, 1) == 0 && c->ckpt[1].pos == n, "a second slot keeps the state at the end");
	hakm_reset(c);
	ck(c->ckpt[1].pos == -1 && c->pos == 0, "a reset drops every checkpoint");
	ck(hakm_ckpt_save(c, HAKM_CKPTS) == -1, "a slot past the last is refused");
	hakm_ctx_free(c);

	/* the partial rope and the gate are load-bearing: without the flag the
	   same weights give other logits, the ones a reference without it gives */
	shape_t full = SHAPE; full.flags &= ~MLF2_FLAG_ROPE_PART; full.rope_dim = 0;
	write_model(p, full);
	c = hakm_ctx_new(p, 64);
	lg = c ? hakm_forward_batch(c, toks, n) : NULL;
	r_rd = HD; reference(toks, n, r); r_rd = RD;
	ck(lg && maxdiff(lg, ref, V) > 1e-2f && maxdiff(lg, r, V) < 1e-3f,
	   "rope on the whole head gives other logits, a whole-head reference's");
	hakm_ctx_free(c);
	shape_t nogate = SHAPE; nogate.flags &= ~MLF2_FLAG_ATTN_GATE;
	write_model(p, nogate);
	c = hakm_ctx_new(p, 64);
	lg = c ? hakm_forward_batch(c, toks, n) : NULL;
	r_gate = 0; reference(toks, n, r); r_gate = 1;
	ck(lg && maxdiff(lg, ref, V) > 1e-2f && maxdiff(lg, r, V) < 1e-3f,
	   "without the gate flag attn_gate is not run: other logits, an ungated reference's");
	hakm_ctx_free(c);

	/* refused, never run wrong */
	shape_t b = SHAPE;
	b.vh = 3;                                   ck(!loads(p, b), "value heads not a multiple of key heads are refused");
	b = SHAPE; b.kd = HAKM_MAX_SSM_DIM + 8;     ck(!loads(p, b), "a key head wider than the recurrence keeps is refused");
	b = SHAPE; b.taps = 3;                      ck(!loads(p, b), "a conv the header calls 3 taps, with 4 in the file, is refused");
	b = SHAPE; b.taps = HAKM_MAX_TAPS + 1;      ck(!loads(p, b), "more conv taps than the engine keeps are refused");
	b = SHAPE; b.rope_dim = RD - 1;             ck(!loads(p, b), "an odd rope width is refused");
	b = SHAPE; b.rope_dim = HD + 2;             ck(!loads(p, b), "a rope wider than the head is refused");
	b = SHAPE; b.flags |= 1u << 7;              ck(!loads(p, b), "an unknown flag is refused");
	b = SHAPE;                                  ck(loads(p, b), "and the file itself still loads");
	m_drop = "blk.2.ssm_a"; build();            ck(!loads(p, SHAPE), "a GDN layer without ssm_a is refused");
	m_drop = "blk.3.ssm_out.weight"; build();   ck(!loads(p, SHAPE), "a layer with GDN weights but no ssm_out (so no attention) is refused");
	m_drop = NULL;

	remove(p);
	if (fails) printf("test_gdn: %d failed\n", fails); else printf("test_gdn: all passed\n");
	return fails != 0;
}
