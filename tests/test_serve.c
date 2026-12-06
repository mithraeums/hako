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
   of the turn. ASan. */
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
