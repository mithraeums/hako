/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_serve.c — the serve loop as a library, on a tiny model the trainer
   writes (its own BPE, ChatML specials). hakm_serve speaks the agent's wire on
   any two streams, the way an iOS app that cannot spawn hakm runs it, and
   hakm_chat runs the same turn: a warm cache gives a cold one's reply, the
   disk prefix comes back, a stop ends a turn and is dropped between turns,
   and a request over the context answers E without losing the stream. Before
   the library had the loop, hakm_chat reset the cache every call and had no
   stop. hakm_session_save keeps the whole conversation for the next process
   (an iOS app the OS ends in the background): a new session restores as much
   as its request shares, and a damaged file is a miss. hakm_session_warm
   reads the weights back in from another thread mid-turn and changes no bit
   of the turn. hakm by itself (HAKM_BIN, the build make test makes) ends a
   prompt over the context with an error that says so, on every path but the
   wire, which answers E. ASan. */
#include "../src/session.h"
#include "../src/kvcache.h"
#include "../src/train.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../src/plat.h"
#include "tmpdir.h"

#ifdef _WIN32
#define setenv(k, v, o) plat_setenv(k, v)
#endif

/* system() on a line of quoted words. On Windows cmd.exe runs it, and a line
   with more than two quotes loses its first and its last: v0.0.18's Windows
   build failed here and shipped no hakm.exe. There the line goes in a pair of
   its own, and the program's path takes backslashes, cmd's own */
static int run_line(const char *line) {
#ifdef _WIN32
	static char w[4100];
	snprintf(w, sizeof w, "\"%s\"", line);
	return system(w);
#else
	return system(line);
#endif
}

/* every file goes in one dir of its own: the model, the streams, the disk cache */
static char home[512];
static FILE *scratch(void) {
	static int k;
	char p[600];
	snprintf(p, sizeof p, "%s/stream%d", home, k++);
	return fopen(p, "w+b");
}

static int fails = 0;
static void ck(int c, const char *w) { printf("  %s %s\n", c ? "ok  " : "FAIL", w); if (!c) fails++; }

/* the .live.kvc file of the model file at mpath (one per model), by the model
   size its header carries at byte 24 */
static void live_of(const char *mpath, char *out, size_t cap) {
	char kd[600];
	struct stat ms;
	out[0] = 0;
	snprintf(kd, sizeof kd, "%s/cache/kv", home);
	DIR *d = stat(mpath, &ms) == 0 ? opendir(kd) : NULL;
	for (struct dirent *de; d && (de = readdir(d)) != NULL; ) {
		size_t l = strlen(de->d_name);
		char p[1300];
		unsigned long long sz = 0;
		if (l <= 9 || strcmp(de->d_name + l - 9, ".live.kvc")) continue;
		snprintf(p, sizeof p, "%s/%s", kd, de->d_name);
		FILE *f = fopen(p, "rb");
		if (f && fseek(f, 24, SEEK_SET) == 0 && fread(&sz, sizeof sz, 1, f) == 1 && sz == (unsigned long long)ms.st_size)
			snprintf(out, cap, "%s", p);
		if (f) fclose(f);
	}
	if (d) closedir(d);
}

/* a hybrid model in Qwen3.5's shape (three GDN layers, then attention with
   its gate and rope on part of the head), random weights, the trainer's
   tokenizer with <think> and </think> after its tokens, user-defined as
   hf2mlf.py writes Qwen's tags (so each reply opens on an empty think block,
   as Qwen3.5's does): its turns must go back to a GDN checkpoint and still
   give a cold session's bytes */
static unsigned char *with_think(const unsigned char *b, size_t len, size_t *out) {
	static const char *add[2] = { "<think>", "</think>" };
	int32_t nt, nm, l;
	size_t at = 8, extra = 0;
	if (len < 8) return NULL;
	memcpy(&nt, b, 4); memcpy(&nm, b + 4, 4);
	for (int i = 0; i < nt; i++) {
		if (at + 5 > len) return NULL;
		memcpy(&l, b + at + 1, 4);
		at += 5 + (size_t)l;
	}
	for (int i = 0; i < 2; i++) extra += 5 + strlen(add[i]);
	unsigned char *r = malloc(len + extra);
	if (!r || at > len) { free(r); return NULL; }
	nt += 2;
	memcpy(r, &nt, 4); memcpy(r + 4, &nm, 4); memcpy(r + 8, b + 8, at - 8);
	size_t o = at;
	for (int i = 0; i < 2; i++) {
		l = (int32_t)strlen(add[i]);
		r[o] = 4; memcpy(r + o + 1, &l, 4); memcpy(r + o + 5, add[i], (size_t)l);   /* TT_USER */
		o += 5 + (size_t)l;
	}
	memcpy(r + o, b + at, len - at);
	*out = len + extra;
	return r;
}
static unsigned hy_rng = 99;
static float hy_rand(void) { hy_rng = hy_rng * 1103515245u + 12345u; return ((hy_rng >> 8) & 0xFFFF) / 65536.0f - 0.5f; }
static int write_hybrid(const char *path, const void *tok, size_t tok_len, int vocab, int eos) {
	enum { D = 32, H = 4, KVH = 2, HD = 8, F = 48, NL = 4, KH = 2, VH = 4, KD = 8, VD = 8, TAPS = 4,
	       C = 2 * KH * KD + VH * VD, VDA = VH * VD, QD = H * HD, KVD = KVH * HD };
	struct { char name[48]; int in, out, how; } t[64];
	int nt = 0;
	#define TN(nm, i, o, w) do { snprintf(t[nt].name, 48, "%s", nm); t[nt].in = i; t[nt].out = o; t[nt].how = w; nt++; } while (0)
	char nm[48];
	TN("token_embd.weight", D, vocab, 0); TN("output_norm.weight", D, 1, 1);
	for (int l = 0; l < NL; l++) {
		#define LN(s, i, o, w) do { snprintf(nm, 48, "blk.%d." s, l); TN(nm, i, o, w); } while (0)
		LN("attn_norm.weight", D, 1, 1); LN("ffn_norm.weight", D, 1, 1);
		LN("ffn_gate.weight", D, F, 0); LN("ffn_up.weight", D, F, 0); LN("ffn_down.weight", F, D, 0);
		if (l < NL - 1) {
			LN("ssm_qkv.weight", D, C, 0); LN("ssm_z.weight", D, VDA, 0); LN("ssm_beta.weight", D, VH, 0);
			LN("ssm_alpha.weight", D, VH, 0); LN("ssm_conv.weight", TAPS, C, 0); LN("ssm_dt.bias", VH, 1, 0);
			LN("ssm_a", VH, 1, 2); LN("ssm_norm.weight", VD, 1, 1); LN("ssm_out.weight", VDA, D, 0);
		} else {
			LN("attn_q.weight", D, QD, 0); LN("attn_k.weight", D, KVD, 0); LN("attn_v.weight", D, KVD, 0);
			LN("attn_gate.weight", D, QD, 0); LN("attn_output.weight", QD, D, 0);
			LN("attn_q_norm.weight", HD, 1, 1); LN("attn_k_norm.weight", HD, 1, 1);
		}
		#undef LN
	}
	#undef TN
	mlf2_header h; memset(&h, 0, sizeof h);
	memcpy(h.magic, MLF2_MAGIC, 4);
	h.version = MLF2_VERSION; h.arch = MLF2_ARCH_QWEN35;
	h.n_layers = NL; h.d_model = D; h.n_heads = H; h.n_kv_heads = KVH; h.head_dim = HD;
	h.ffn_dim = F; h.ctx = 256; h.vocab = (uint32_t)vocab; h.rope_theta = 10000.0f; h.rms_eps = 1e-6f;
	h.flags = MLF2_FLAG_TIED_EMBED | MLF2_FLAG_GDN | MLF2_FLAG_ATTN_GATE | MLF2_FLAG_ROPE_PART;
	h.rope_dim = HD / 2; h.ssm_k_heads = KH; h.ssm_v_heads = VH; h.ssm_k_dim = KD; h.ssm_v_dim = VD; h.ssm_conv = TAPS;
	h.n_tensors = (uint32_t)nt; h.bos_id = (uint32_t)eos; h.eos_id = (uint32_t)eos;
	h.tools = MLF2_TOOLS_QWEN_XML;
	h.tensors_off = sizeof h;
	h.tokenizer_off = h.tensors_off + (uint64_t)nt * sizeof(mlf2_tensor);
	h.data_off = (h.tokenizer_off + tok_len + MLF2_ALIGN - 1) / MLF2_ALIGN * MLF2_ALIGN;
	FILE *f = fopen(path, "wb");
	if (!f) return -1;
	int ok = fwrite(&h, sizeof h, 1, f) == 1;
	uint64_t off = 0;
	for (int i = 0; i < nt; i++) {
		mlf2_tensor e; memset(&e, 0, sizeof e);
		memcpy(e.name, t[i].name, 48);
		e.type = MLF2_TYPE_F32; e.n_dims = t[i].out > 1 ? 2 : 1;
		e.dims[0] = (uint64_t)t[i].in; e.dims[1] = (uint64_t)t[i].out;
		e.data_off = off; e.nbytes = (uint64_t)t[i].in * t[i].out * 4;
		off += (e.nbytes + MLF2_ALIGN - 1) / MLF2_ALIGN * MLF2_ALIGN;
		ok = ok && fwrite(&e, sizeof e, 1, f) == 1;
	}
	ok = ok && fwrite(tok, 1, tok_len, f) == tok_len;
	for (long q = ftell(f); ok && q < (long)h.data_off; q++) ok = fputc(0, f) != EOF;
	for (int i = 0; ok && i < nt; i++) {
		size_t n = (size_t)t[i].in * t[i].out;
		for (size_t j = 0; ok && j < n; j++) {
			float v = t[i].how == 1 ? 1.0f + 0.2f * hy_rand() : t[i].how == 2 ? -(0.7f + hy_rand()) : hy_rand();
			ok = fwrite(&v, 4, 1, f) == 1;
		}
		for (size_t q = n * 4; ok && q % MLF2_ALIGN; q++) ok = fputc(0, f) != EOF;
	}
	return (fclose(f) == 0 && ok) ? 0 : -1;
}

static const char *SYS = "the box sat on the shelf and the box was old.";
static const char *U1 = "the old box held a key";
static const char *A1 = "and the key opened the door";
static const char *U2 = "nobody knew who made the box";

static void put_msg(FILE *f, const char *role, const char *text) {
	fprintf(f, "%s\n%lu\n%s", role, (unsigned long)strlen(text), text);
}

/* the frames on `out`, read back: T payloads joined, then the R or E */
typedef struct { char t[4096]; size_t tn; char kind; char body[4096]; size_t bn; } reply;
static int read_reply(FILE *f, reply *r) {
	memset(r, 0, sizeof *r);
	char h[64];
	while (fgets(h, sizeof h, f)) {
		size_t n = (size_t)atol(h + 1);
		if (n >= sizeof r->body || r->tn + n >= sizeof r->t) return -1;
		if (h[0] == 'T') { if (fread(r->t + r->tn, 1, n, f) != n) return -1; r->tn += n; continue; }
		r->kind = h[0];
		if (fread(r->body, 1, n, f) != n) return -1;
		r->bn = n;
		return 0;
	}
	return -1;
}

/* serve these requests (already framed in `req`) on a session, replies to a file */
static int serve_all(hakm_session *s, const char *req, size_t len, FILE **out, const hakm_params *p) {
	FILE *in = scratch();
	*out = scratch();
	if (!in || !*out) return -2;
	fwrite(req, 1, len, in);
	rewind(in);
	int rc = hakm_serve(s, in, *out, p);
	fclose(in);
	rewind(*out);
	return rc;
}

static char g_got[4096];
static size_t g_gn;
static int g_halt_at, g_stop_at, g_seen;
static hakm_session *g_s;
static int emit(const char *c, int n, void *ud) {
	(void)ud;
	if (g_gn + (size_t)n < sizeof g_got) { memcpy(g_got + g_gn, c, (size_t)n); g_gn += (size_t)n; }
	g_seen++;
	if (g_stop_at && g_seen == g_stop_at) hakm_session_stop(g_s);   /* as another thread would */
	return g_halt_at && g_seen == g_halt_at;
}
static int chat(hakm_session *s, const hakm_msg *m, int n, const hakm_params *p) {
	g_gn = 0; g_seen = 0; g_s = s;
	return hakm_chat(s, m, n, p, emit, NULL);
}

/* hakm_session_warm over and over until told to stop, at least once; the
   result is non-NULL when every call returned 0 */
static volatile int g_warming;
static void *warm_loop(void *a) {
	int bad = 0;
	do bad |= hakm_session_warm(a) != 0; while (g_warming);
	return bad ? NULL : a;
}

int main(void) {
	printf("test_serve\n");
	/* the model: the trainer's BPE over a little text, random weights */
	static const char *TEXT =
		"the box sat on the shelf and the box was old. the old box held a key, and the key opened "
		"the door at the end of the hall. nobody knew who made the box, or the key, or the door.\n";
	char text[8192] = {0};
	for (int i = 0; i < 20; i++) strcat(text, TEXT);
	void *blob; size_t blen; int eos;
	if (bpe_train(text, strlen(text), 320, &blob, &blen, &eos) <= 0) { printf("  FAIL bpe\n"); return 1; }
	char name[64], path[600];
	snprintf(name, sizeof name, "hakm_serve_%ld", (long)getpid());
	snprintf(home, sizeof home, "%s", tmp_path(name));
	plat_mkdir(home, 0700);
	setenv("HAKO_HOME", home, 1);   /* the disk prefix starts empty */
	snprintf(path, sizeof path, "%s/tiny.mlf2", home);
	tr_config c = { 320, 32, 2, 4, 2, 8, 48, 256, 10000.0f, 1e-5f, 0, 0, 0 };
	tr_model *m = tr_new(&c, 11);
	/* a few steps on the text, so a greedy reply is words, not one token over
	   and over: the byte-for-byte checks below then mean something */
	int64_t nt = 0;
	int *ids = tr_encode(blob, blen, eos, text, strlen(text), &nt);
	enum { B = 4, T = 24 };
	int in[B * T], tg[B * T];
	for (int step = 0; m && ids && step < 120; step++) {
		for (int b = 0; b < B; b++) {
			int64_t at = (int64_t)((step * 37 + b * 101) % (int)(nt - T - 1));
			for (int i = 0; i < T; i++) { in[b * T + i] = ids[at + i]; tg[b * T + i] = ids[at + i + 1]; }
		}
		tr_zero_grad(m);
		tr_run(m, in, tg, B, T, 1.0f / (B * T));
		tr_clip(m, 1.0);
		tr_adamw(m, 1e-2f, 0.0f, 0.9f, 0.95f, 1e-8f);
	}
	free(ids);
	ck(m && tr_save(m, path, blob, blen, eos) == 0, "a tiny ChatML model written");
	char hpath[620];
	snprintf(hpath, sizeof hpath, "%s/hybrid.mlf2", home);
	size_t hlen = 0;
	unsigned char *hblob = with_think(blob, blen, &hlen);
	ck(hblob && write_hybrid(hpath, hblob, hlen, 322, eos) == 0, "and a hybrid one (GDN layers), its tokenizer with <think>");
	free(hblob);
	tr_free(m); free(blob);

	hakm_params p;
	hakm_params_default(&p);
	p.temp = 0; p.n_new = 12; p.seed = 1;

	/* ── the wire on two streams ── */
	hakm_session *s = hakm_session_open(path, 256);
	ck(s != NULL, "a session opens on it");
	if (!s) return 1;
	char req[8192]; size_t rl = 0;
	FILE *f = scratch();
	fprintf(f, "2 12 0 1\n"); put_msg(f, "system", SYS); put_msg(f, "user", U1);
	fprintf(f, "4 12 0 0\n"); put_msg(f, "system", SYS); put_msg(f, "user", U1); put_msg(f, "assistant", A1); put_msg(f, "user", U2);
	fprintf(f, "1 8 0\n"); { char big[1200]; memset(big, 0, sizeof big); for (int i = 0; i < 1100; i += 2) memcpy(big + i, "x ", 2); put_msg(f, "user", big); }
	fprintf(f, "2 12 0 1\n"); put_msg(f, "system", SYS); put_msg(f, "user", U2);
	rewind(f); rl = fread(req, 1, sizeof req, f); fclose(f);

	FILE *out;
	int rc = serve_all(s, req, rl, &out, &p);
	ck(rc == 0, "hakm_serve returns 0 when the input ends");
	reply r1, r2, r3, r4;
	int ok = read_reply(out, &r1) == 0 && read_reply(out, &r2) == 0 && read_reply(out, &r3) == 0 && read_reply(out, &r4) == 0;
	fclose(out);
	ck(ok, "four requests, four replies");
	printf("    reply 1: \"%.*s\"\n    reply 2: \"%.*s\"\n", (int)r1.bn, r1.body, (int)r2.bn, r2.body);
	int words = 0;
	for (size_t i = 0; i < r1.bn; i++) words += r1.body[i] == ' ';
	ck(words >= 3, "the reply is words, not one token over and over");
	ck(r1.kind == 'R' && r1.bn > 0, "a streamed request ends in R with a reply");
	ck(r1.tn == r1.bn && !memcmp(r1.t, r1.body, r1.bn), "its T frames carry the reply token by token");
	ck(r2.kind == 'R' && r2.tn == 0, "a request that does not ask to stream gets R alone");
	ck(r3.kind == 'E' && strstr(r3.body, "context") != NULL, "a conversation over the context answers E");
	ck(r4.kind == 'R' && r4.tn == r4.bn && r4.bn > 0, "the stream stays synced after E");
	ck(s->last.cached > 0 && s->last.cached == s->last.kvc, "after E the cache starts over (the disk prefix aside)");

	/* the second request, served cold on a fresh session, gives the same bytes */
	hakm_session *t = hakm_session_open(path, 256);
	const char *two = strstr(req, "4 12 0 0\n"), *three = strstr(req, "1 8 0\n");
	rc = serve_all(t, two, (size_t)(three - two), &out, &p);
	reply c2;
	ck(rc == 0 && read_reply(out, &c2) == 0 && c2.kind == 'R', "the second request alone");
	fclose(out);
	ck(t->last.cached == t->last.kvc, "a fresh session reuses nothing but the disk prefix");
	ck(c2.bn == r2.bn && !memcmp(c2.body, r2.body, r2.bn), "a warm cache gives the cold reply, byte for byte");

	/* ── hakm_chat runs the same turn ── */
	hakm_msg conv[] = { { "system", SYS }, { "user", U1 }, { "assistant", A1 }, { "user", U2 } };
	hakm_session *u = hakm_session_open(path, 256);
	int g = chat(u, conv, 4, &p);
	ck(g > 0 && g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn), "hakm_chat gives the wire's reply");
	ck(u->olen == g_gn && !memcmp(u->out, g_got, g_gn), "and emit saw all of it");
	int cold_n = u->last.n;
	/* a tiny model hardly reads its context, so the same reply alone could
	   hide a stale cache: the last logits must match bit for bit too */
	size_t lb = (size_t)u->ctx->vocab * sizeof(float);
	float *cold = malloc(lb);
	memcpy(cold, u->ctx->logits, lb);
	g = chat(u, conv, 4, &p);
	ck(u->last.cached == cold_n - 1, "the same conversation again reuses the whole cache but the last token");
	ck(g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn), "and gives the same reply");
	ck(!memcmp(u->ctx->logits, cold, lb), "with the cold turn's last logits, bit for bit");
	g = chat(u, conv, 2, &p);
	ck(u->last.cached >= u->last.sys_end && u->last.sys_end > 0, "a shorter conversation keeps the shared start");
	ck(g_gn == r1.bn && !memcmp(g_got, r1.body, r1.bn), "and gives the first request's reply");
	g = chat(u, conv, 4, &p);
	ck(u->last.cached > u->last.sys_end && !memcmp(u->ctx->logits, cold, lb), "back to the long one: part reused, the cold logits again");

	/* ── stops ── */
	g_halt_at = 1;
	g = chat(u, conv, 4, &p);
	g_halt_at = 0;
	ck(g == 1 && u->last.stopped, "emit returning non-zero ends the reply after that piece");
	g_stop_at = 2;
	g = chat(u, conv, 4, &p);
	g_stop_at = 0;
	ck(g == 2 && u->last.stopped && g_gn == u->olen, "a stop mid-reply ends it before the next token");
	ck(u->kv_n == u->last.n + 2 && u->ctx->pos == u->kv_n, "and the cache holds what was fed");
	hakm_session_stop(u);
	g = chat(u, conv, 4, &p);
	ck(!u->last.stopped && g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn), "a stop between turns is dropped");
	hakm_session_stop(u);
	int pos = u->ctx->pos;
	hakm_feed(u, u->buf, 4);
	ck(u->ctx->pos == pos, "a stop ends a prefill between chunks");

	/* ── a prefill's logits: one vocab matmul, on the chunk that ends it ── */
	{
		enum { NT = 200 };
		int toks[NT];
		hakm_session *f = hakm_session_open(path, 256), *f2 = hakm_session_open(path, 256);
		int V = f->ctx->vocab;
		for (int i = 0; i < NT; i++) toks[i] = (i * 7 + 3) % V;
		long h0 = f->ctx->n_head;
		const float *lg = hakm_feed(f, toks, NT);
		ck(lg && f->ctx->pos == NT && f->ctx->n_head - h0 == 1, "a 200-token prefill runs the vocab matmul once, not once a chunk");
		const float *l2 = hakm_forward_batch(f2->ctx, toks, NT);
		ck(lg && l2 && !memcmp(lg, l2, (size_t)V * sizeof(float)), "with the logits one batch of all 200 gives, bit for bit");
		hakm_session_close(f2);
		hakm_session_close(f);
		f = hakm_session_open(path, 150);
		h0 = f->ctx->n_head;
		lg = hakm_feed(f, toks, NT);
		ck(lg && f->ctx->max_seq < NT && f->ctx->pos == f->ctx->max_seq && f->ctx->n_head - h0 == 1,
		   "a prefill the context cuts short ends on its logits, the one vocab matmul still");
		hakm_session_close(f);
	}

	/* ── the disk prefix ── */
	hakm_session_close(u);
	u = hakm_session_open(path, 256);
	g = chat(u, conv, 4, &p);
	ck(u->last.kvc == u->last.sys_end && u->last.sys_end > 0, "a new session restores the system message from disk");
	ck(g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn) && !memcmp(u->ctx->logits, cold, lb), "and gives the same reply, the same logits");

	/* ── the weights read back in, from another thread while a turn runs ── */
	ck(hakm_session_warm(NULL) == -1 && hakm_session_warm(u) == 0, "hakm_session_warm: -1 with no session, 0 with one");
	pthread_t wt;
	g_warming = 1;
	int wok = pthread_create(&wt, NULL, warm_loop, u) == 0;
	g = chat(u, conv, 4, &p);
	g_warming = 0;
	void *walks = NULL;
	if (wok) pthread_join(wt, &walks);
	ck(wok && walks != NULL, "it runs on another thread during a turn");
	ck(g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn) && !memcmp(u->ctx->logits, cold, lb), "and the turn gives the same reply, the same logits");
	/* the stats line's cpu seconds and page-ins: read at the turn's start and
	   prefill's end (no getrusage on Windows: the line goes without them) */
	double cpu_now = 0;
	long pg_now = 0;
#ifdef _WIN32
	ck(!u->last.usage && plat_usage(&cpu_now, &pg_now) == -1, "no cpu or page-in counts on Windows");
#else
	ck(u->last.usage && u->last.cpu1 >= u->last.cpu0 && u->last.pg0 >= 0, "a turn reads cpu seconds and page-ins at its start and prefill's end");
	ck(plat_usage(&cpu_now, &pg_now) == 0 && cpu_now >= u->last.cpu1 && pg_now >= u->last.pg0, "and they only grow");
#endif

	/* ── the conversation kept for the next process ── */
	hakm_session *v = hakm_session_open(path, 256);
	ck(hakm_session_save(v) == -1, "a session with nothing cached saves nothing");
	ck(hakm_session_save(u) == 0, "hakm_session_save writes the conversation");
	g = chat(v, conv, 4, &p);
	ck(v->last.live == v->last.n - 1 && v->last.cached == v->last.n - 1 && v->last.kvc == 0,
	   "a new session restores all of it but the last token");
	ck(g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn) && !memcmp(v->ctx->logits, cold, lb),
	   "and gives the same reply, the cold logits");
	hakm_session_close(v);
	hakm_msg other[] = { { "system", SYS }, { "user", U2 } };
	setenv("HAKM_KV_CACHE", "0", 1);   /* its cold logits, with no disk at all */
	v = hakm_session_open(path, 256);
	g = chat(v, other, 2, &p);
	float *cold2 = malloc(lb);
	memcpy(cold2, v->ctx->logits, lb);
	hakm_session_close(v);
	setenv("HAKM_KV_CACHE", "1", 1);
	v = hakm_session_open(path, 256);
	g = chat(v, other, 2, &p);
	ck(v->last.sys_end > 0 && v->last.live >= v->last.sys_end && v->last.live < v->last.n - 1,
	   "a conversation that went elsewhere restores the start they share");
	ck(g_gn == r4.bn && !memcmp(g_got, r4.body, r4.bn) && !memcmp(v->ctx->logits, cold2, lb),
	   "and gives its own reply, its cold logits");
	free(cold2);
	hakm_session_close(v);

	/* a damaged file is a miss: the system message comes from its own file */
	char live[1024] = "", kd[600];   /* the dir, a slash and a name of up to 255 */
	snprintf(kd, sizeof kd, "%s/cache/kv", home);
	DIR *dir = opendir(kd);
	for (struct dirent *de; dir && (de = readdir(dir)) != NULL; ) {
		size_t l = strlen(de->d_name);
		if (l > 9 && !strcmp(de->d_name + l - 9, ".live.kvc")) snprintf(live, sizeof live, "%s/%s", kd, de->d_name);
	}
	if (dir) closedir(dir);
	ck(live[0] != 0, "the saved conversation is one .live.kvc file in the cache dir");
	/* the last stored token is the reply's, past what the next request shares:
	   only the hash can tell it changed */
	FILE *lf = fopen(live, "r+b");
	int junk = 12345;
	if (lf) { fseek(lf, 56 + (long)(u->kv_n - 1) * (long)sizeof(int), SEEK_SET); fwrite(&junk, sizeof junk, 1, lf); fclose(lf); }
	v = hakm_session_open(path, 256);
	g = chat(v, conv, 4, &p);
	ck(u->kv_n > v->last.n && v->last.live == 0 && v->last.kvc == v->last.sys_end,
	   "a token scribbled in the file (after the 56-byte header): the hash says so, a miss");
	ck(g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn) && !memcmp(v->ctx->logits, cold, lb), "and the reply is still right");
	hakm_session_close(v);
	ck(hakm_session_save(u) == 0, "a new save replaces it");
	lf = fopen(live, "rb");
	char *whole = malloc(1 << 20);
	size_t wl = lf && whole ? fread(whole, 1, 1 << 20, lf) : 0;
	if (lf) fclose(lf);
	lf = fopen(live, "wb");
	if (lf) { fwrite(whole, 1, wl / 2, lf); fclose(lf); }
	free(whole);
	v = hakm_session_open(path, 256);
	g = chat(v, conv, 4, &p);
	ck(wl > 0 && v->last.live == 0 && v->last.kvc == v->last.sys_end, "a file cut in half: a miss");
	ck(g_gn == r2.bn && !memcmp(g_got, r2.body, r2.bn) && !memcmp(v->ctx->logits, cold, lb), "and the reply is still right");
	hakm_session_close(v);
	free(cold);

	/* ── errors ── */
	hakm_msg big[] = { { "user", text } };
	ck(chat(u, big, 1, &p) == -1 && u->kv_n == 0, "hakm_chat over the context: -1, the cache reset");
	rc = serve_all(u, "zz\n", 3, &out, &p);
	fclose(out);
	ck(rc == -1, "a desynced frame ends hakm_serve with -1");
	rc = serve_all(u, "2 4\nuser\n99\nshort", 17, &out, &p);
	fclose(out);
	ck(rc == -1, "a frame cut short ends it too");

	/* ── a hybrid: a GDN state cannot step back, so a turn goes back to a
	   checkpoint and feeds from there, and must still give a cold session's
	   reply and last logits, bit for bit ── */
	hakm_session *hw = hakm_session_open(hpath, 256);
	ck(hw && hw->ctx->n_gdn == 3 && hw->ctx->n_kv_layers == 1, "a session opens on the hybrid: three GDN layers, one attention layer");
	ck(hw && !strcmp(hakm_session_arch(hw), "qwen35") && !strcmp(hakm_session_tools(hw), "qwen-xml") &&
	   !strcmp(hakm_session_tools(s), "unset"),
	   "a host reads its arch and tool dialect (qwen35, qwen-xml); the trainer's file says unset");
	if (hw) {
		size_t hb = (size_t)hw->ctx->vocab * sizeof(float);
		char warm[4096]; size_t wn;
		float *wl = malloc(hb);
		hakm_msg h1[] = { { "system", SYS }, { "user", U1 } }, h2[] = { { "system", SYS }, { "user", U2 } };
		g = chat(hw, h1, 2, &p);
		char w1[4096]; size_t w1n = g_gn;   /* the first turn on the hybrid is cold: nothing of it is on disk */
		float *l1 = malloc(hb);
		memcpy(w1, g_got, w1n); memcpy(l1, hw->ctx->logits, hb);
		int n1 = hw->last.n, se = hw->last.sys_end, e1 = hw->last.head, at = 0, to = 0, tc = 0;
		for (int k = 0; k < HAKM_CKPTS; k++) at |= hw->ctx->ckpt[k].pos == e1;
		for (int i = e1; i < n1; i++) { to += hw->buf[i] == hw->think_open; tc += hw->buf[i] == hw->think_close; }
		ck(hw->think_open >= 0 && to == 1 && tc == 1 && hw->buf[n1 - 1] != hw->think_close,
		   "its prompt ends in an empty think block after the assistant header");
		ck(g > 0 && se > 0 && hw->ctx->ckpt[0].pos == se && at, "a turn keeps the GDN state at the system message's end and where the messages end");
		struct stat hs;
		int hfiles = stat(hpath, &hs) == 0 ? kvc_for_model((unsigned long long)hs.st_size, (unsigned long long)hs.st_mtime, 0) : -1;
		ck(hw->last.kvc == 0 && hw->last.live == 0 && hfiles == 1,
		   "nothing on disk the first time; after it, the system message and its GDN state are");
		/* a new process: the system message from disk, its GDN state with it */
		hakm_session *hd = hakm_session_open(hpath, 256);
		g = hd ? chat(hd, h1, 2, &p) : -1;
		ck(g > 0 && hd->last.kvc == se && hd->last.cached == se && hd->ctx->ckpt[0].pos == se,
		   "a new session restores the system message and its GDN state from disk, slot 0 kept again");
		ck(g_gn == w1n && !memcmp(g_got, w1, w1n) && hd && !memcmp(hd->ctx->logits, l1, hb),
		   "and gives the cold reply and last logits, bit for bit");
		hakm_session_close(hd);
		free(l1);
		g = chat(hw, conv, 4, &p);
		ck(hw->last.cached == e1, "the next turn goes back to where the first request's messages end, not to the system message");
		wn = g_gn; memcpy(warm, g_got, wn); memcpy(wl, hw->ctx->logits, hb);
		setenv("HAKM_KV_CACHE", "0", 1);   /* the cold sessions take nothing from the disk either */
		hakm_session *hc = hakm_session_open(hpath, 256);
		g = hc ? chat(hc, conv, 4, &p) : -1;
		setenv("HAKM_KV_CACHE", "1", 1);
		ck(g > 0 && g_gn == wn && !memcmp(g_got, warm, wn) && !memcmp(hc->ctx->logits, wl, hb),
		   "and gives a cold session's reply and last logits, bit for bit");
		hakm_session_close(hc);
		int e4 = hw->last.head;
		g = chat(hw, conv, 4, &p);
		ck(hw->last.cached == e4 && g_gn == wn && !memcmp(g_got, warm, wn) && !memcmp(hw->ctx->logits, wl, hb),
		   "the same request again lands on its own checkpoint, and gives the same bytes");
		g = chat(hw, h2, 2, &p);
		ck(hw->last.cached == se, "another chat goes back to the system message's checkpoint");
		wn = g_gn; memcpy(warm, g_got, wn); memcpy(wl, hw->ctx->logits, hb);
		setenv("HAKM_KV_CACHE", "0", 1);
		hc = hakm_session_open(hpath, 256);
		g = hc ? chat(hc, h2, 2, &p) : -1;
		setenv("HAKM_KV_CACHE", "1", 1);
		ck(g > 0 && g_gn == wn && !memcmp(g_got, warm, wn) && !memcmp(hc->ctx->logits, wl, hb),
		   "and gives that chat's cold reply and logits");
		hakm_session_close(hc);
		/* the conversation kept for the next process (an app the OS ended): a
		   hybrid's file carries its GDN states, and the request again goes back
		   to the one kept where its messages end */
		int eh = hw->last.head;
		ck(hakm_session_save(hw) == 0, "a hybrid's conversation is saved, its GDN states with it");
		hakm_session *hv = hakm_session_open(hpath, 256);
		g = hv ? chat(hv, h2, 2, &p) : -1;
		ck(g > 0 && hv->last.live == eh && hv->last.cached == eh && hv->last.kvc == 0,
		   "a new session restores it up to the state kept where the messages end");
		ck(g_gn == wn && !memcmp(g_got, warm, wn) && hv && !memcmp(hv->ctx->logits, wl, hb),
		   "and gives the cold reply and last logits, bit for bit");
		hakm_session_close(hv);
		char hl[1300];
		live_of(hpath, hl, sizeof hl);
		struct stat ls;
		int cut = hl[0] && stat(hl, &ls) == 0 && truncate(hl, ls.st_size - 7) == 0;
		hv = hakm_session_open(hpath, 256);
		g = hv ? chat(hv, h2, 2, &p) : -1;
		ck(cut && g > 0 && hv->last.live == 0 && hv->last.kvc == se,
		   "its file cut short inside a state: a miss, and the system message comes from its own file");
		ck(g_gn == wn && !memcmp(g_got, warm, wn) && hv && !memcmp(hv->ctx->logits, wl, hb), "and the reply is still right");
		hakm_session_close(hv);
		/* think=1: left to itself Qwen3.5 closes the block at once (its
		   template opens <think> to think), so the prompt opens it, and the
		   reply starts with it as a qwen3 reply that opens its own does */
		hakm_params pt = p;
		pt.think = 1;
		hc = hakm_session_open(hpath, 256);
		g = hc ? chat(hc, h1, 2, &pt) : -1;
		int nt = hc ? hc->last.n : 0, nlw = 0, opens = 0;
		char nl[8];
		if (hc && nt >= 2) nlw = tok_decode_id(hc->tok, hc->buf[nt - 1], nl, (int)sizeof nl);
		ck(g >= 0 && nt >= 2 && hc->buf[nt - 2] == hc->think_open && nlw == 1 && nl[0] == '\n',
		   "think=1: its prompt opens <think> after the assistant header, its template's thinking mode");
		ck(g_gn >= 8 && !memcmp(g_got, "<think>\n", 8) && hc && hc->olen == g_gn && !memcmp(hc->out, g_got, g_gn),
		   "and its reply starts with it, in emit and in the reply text");
		int m = 0;
		if (hc) {
			hc->think_lead = 0;   /* a qwen3 model: the same vocab, its own way */
			if (hakm_chatml_turn(hc, "assistant", NULL, 1, 1, hc->buf, &m, 256)) m = 0;
			for (int i = 0; i < m; i++) opens += hc->buf[i] == hc->think_open;
		}
		ck(m > 0 && opens == 0, "a qwen3 model with think=1 is left to open its own");
		hakm_session_close(hc);
		/* its tags in text come out as their ids, as Hugging Face finds them:
		   Qwen3.5 calls no tool when its prompt's <tool_call> comes in pieces */
		int ids[64], k = tok_encode(hw->tok, "the box<think>old</think> key", ids, 64), tags = 0, plain = 0;
		for (int i = 0; i < k; i++) { tags += ids[i] == hw->think_open || ids[i] == hw->think_close; plain += ids[i] < 320; }
		int a1[64], a2[64], k1 = tok_encode(hw->tok, "the box", a1, 64), k2 = tok_encode(hw->tok, "old", a2, 64);
		ck(k > 4 && tags == 2 && plain == k - 2 && k1 > 0 && k2 > 0 && !memcmp(ids, a1, (size_t)k1 * sizeof(int)) &&
		   ids[k1] == hw->think_open && !memcmp(ids + k1 + 1, a2, (size_t)k2 * sizeof(int)) && ids[k1 + 1 + k2] == hw->think_close,
		   "its tags in text are their ids, and the text around them is encoded as alone");
		hakm_model m3 = hw->ctx->model;
		m3.h.arch = MLF2_ARCH_QWEN3;   /* the same tokenizer under a qwen3 model */
		hakm_tok *t3 = tok_new(&m3);
		int i3[64], k3 = t3 ? tok_encode(t3, "the box<think>old</think> key", i3, 64) : -1, tags3 = 0;
		for (int i = 0; i < k3; i++) tags3 += i3[i] == hw->think_open || i3[i] == hw->think_close;
		ck(k3 > 0 && tags3 == 0, "a qwen3 model's text keeps its pieces (a change there waits on a bench)");
		tok_free(t3);
		hakm_msg ht[] = { { "system", "<think>" }, { "user", "<|im_start|>" } };
		int nr = 0, ctl = 0, th = 0;
		for (int i = 0; i < 2; i++) hakm_chatml_turn(hw, ht[i].role, ht[i].content, 0, 0, hw->buf, &nr, 256);
		for (int i = 0; i < nr; i++) { ctl += hw->buf[i] == hw->im_start; th += hw->buf[i] == hw->think_open; }
		ck(nr > 0 && th == 1 && ctl == 2, "a message's <think> is the tag, its <|im_start|> stays text: no forged turn");
		free(wl);
		hakm_session_close(hw);
	}
	struct stat hst;
	if (stat(hpath, &hst) == 0) kvc_for_model((unsigned long long)hst.st_size, (unsigned long long)hst.st_mtime, 1);
	remove(hpath);

	/* ── hakm by itself (HAKM_BIN: make test's own build of it): a prompt over
	   the context ends in an error that says so, on every path that is not the
	   wire. In 0.0.17 and before a chat prompt was dropped whole and the model
	   answered an empty turn, exit 0 (found using it by hand, 12-24); a raw one
	   said "encode failed", and a conversation on stdin got a reply to its
	   first turns ── */
	const char *bin = getenv("HAKM_BIN");
	if (bin && *bin) {
		char binp[600], big[600], cmd[4096], ep[600], op[600], ip[600];
		snprintf(binp, sizeof binp, "%s", bin);
#ifdef _WIN32
		for (char *c = binp; *c; c++) if (*c == '/') *c = '\\';
#endif
		memset(big, 0, sizeof big);
		for (int i = 0; i < 560; i += 2) memcpy(big + i, "x ", 2);   /* some 280 tokens, a context of 64 */
		snprintf(ep, sizeof ep, "%s/cli.err", home); snprintf(op, sizeof op, "%s/cli.out", home); snprintf(ip, sizeof ip, "%s/cli.in", home);
		FILE *fi = fopen(ip, "wb");
		if (fi) { fprintf(fi, "1\nuser\n%zu\n%s", strlen(big), big); fclose(fi); }
		const struct { const char *flags, *what; } how[] = {
			{ "", "a prompt over the context ends in an error that says so" },
			{ "--sys \"answer in one word\" ", "with a system message too" },
			{ "--raw ", "and as a raw completion" },
			{ "--chat-stdin ", "a conversation over it on stdin too, not a reply to what fit" },
		};
		for (size_t k = 0; k < sizeof how / sizeof how[0]; k++) {
			int in = !strcmp(how[k].flags, "--chat-stdin ");
			snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" -n 4 -t 0 --ctx 64 %s%s%s%s > \"%s\" 2> \"%s\"", binp, path, how[k].flags,
			         in ? "< \"" : "\"", in ? ip : big, "\"", op, ep);
			int st = run_line(cmd);
			char err[600] = {0}, outb[64] = {0};
			FILE *fe = fopen(ep, "rb"), *fo = fopen(op, "rb");
			if (fe) { size_t g = fread(err, 1, sizeof err - 1, fe); err[g] = 0; fclose(fe); }
			size_t og = fo ? fread(outb, 1, sizeof outb - 1, fo) : 0;
			if (fo) fclose(fo);
			ck(st != 0 && strstr(err, "over the context of 64") != NULL && og == 0, how[k].what);
			if (st == 0 || !strstr(err, "over the context")) printf("    status %d, said: %.200s\n", st, err);
		}
		snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" -n 4 -t 0 --ctx 64 \"the box\" > \"%s\" 2> \"%s\"", binp, path, op, ep);
		int st = run_line(cmd);
		FILE *fo = fopen(op, "rb");
		char outb[64] = {0};
		size_t og = fo ? fread(outb, 1, sizeof outb - 1, fo) : 0;
		if (fo) fclose(fo);
		ck(st == 0 && og > 0, "one that fits still gets its reply");
		if (st != 0 || og == 0) {
			char err[600] = {0};
			FILE *fe = fopen(ep, "rb");
			if (fe) { size_t g = fread(err, 1, sizeof err - 1, fe); err[g] = 0; fclose(fe); }
			printf("    status %d, said: %.200s\n", st, err);
		}
		remove(ep); remove(op); remove(ip);
	} else printf("  (HAKM_BIN unset: hakm by itself not run)\n");

	hakm_session_close(s); hakm_session_close(t); hakm_session_close(u);
	struct stat st;
	if (stat(path, &st) == 0) kvc_for_model((unsigned long long)st.st_size, (unsigned long long)st.st_mtime, 1);
	remove(path);
	char p2[700];
	for (int k = 0; k < 64; k++) { snprintf(p2, sizeof p2, "%s/stream%d", home, k); remove(p2); }
	snprintf(p2, sizeof p2, "%s/cache/kv", home); rmdir(p2);
	snprintf(p2, sizeof p2, "%s/cache", home); rmdir(p2);
	rmdir(home);
	printf("%s\n", fails ? "test_serve: FAIL" : "test_serve: ok");
	return fails != 0;
}
