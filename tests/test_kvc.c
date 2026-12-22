/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_kvc.c — the on-disk KV prefix must round-trip exactly, and must be a
 * MISS (never a crash, never a wrong hit) for a corrupted header, a truncated
 * body, a different model, a different prefix and a bypass. Synthetic context,
 * no weights; runs under ASan from `make test_kvc`. */
#include "../src/kvcache.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <utime.h>
#include <unistd.h>
#include "../src/plat.h"
#include "tmpdir.h"

#ifdef _WIN32
#define setenv(k, v, o) plat_setenv(k, v)
#define unsetenv(k) plat_unsetenv(k)
#endif

/* rm -rf, or with a suffix only the files in dir that end in it; no shell,
   so Windows runs it too */
static void rm_in(const char *dir, const char *suffix) {
	DIR *d = opendir(dir);
	if (!d) return;
	struct dirent *e;
	char p[1024];
	while ((e = readdir(d))) {
		if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
		size_t n = strlen(e->d_name), s = suffix ? strlen(suffix) : 0;
		if (suffix && (n < s || strcmp(e->d_name + n - s, suffix))) continue;
		snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
		struct stat st;
		if (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) { rm_in(p, NULL); rmdir(p); }
		else remove(p);
	}
	closedir(d);
	if (!suffix) rmdir(dir);
}

static int fails = 0;
#define CK(cond, msg) do { if (cond) printf("  ok   %s\n", msg); \
	else { printf("  FAIL %s\n", msg); fails++; } } while (0)

/* two kv heads, so a head's run sits max_seq rows from the next: a load into
   another max_seq must move each head, not only each layer */
static hakm_ctx *ctx_new(int n_layers, int kv_dim, int max_seq) {
	hakm_ctx *c = calloc(1, sizeof(*c));
	c->n_layers = n_layers; c->kv_dim = kv_dim; c->max_seq = max_seq;
	c->n_kv_layers = n_layers;   /* every layer attends, as hakm_ctx_new counts them */
	c->n_kv_heads = 2; c->head_dim = kv_dim / 2;
	c->k_cache = calloc((size_t)n_layers * max_seq * kv_dim, sizeof(hakm_kv_t));
	c->v_cache = calloc((size_t)n_layers * max_seq * kv_dim, sizeof(hakm_kv_t));
	return c;
}
static void ctx_free(hakm_ctx *c) { free(c->k_cache); free(c->v_cache); free(c); }

static void fill(hakm_ctx *c, int n, unsigned seed) {
	for (int l = 0; l < c->n_layers; l++)
		for (int h = 0; h < c->n_kv_heads; h++)
			for (int s = 0; s < n; s++)
				for (int d = 0; d < c->head_dim; d++) {
					size_t i = hakm_kv_off(c, l, h) + (size_t)s * c->head_dim + d;
					size_t v = (((size_t)l * n + s) * c->n_kv_heads + h) * c->head_dim + d;
					c->k_cache[i] = (hakm_kv_t)(seed + v * 7 + 1);
					c->v_cache[i] = (hakm_kv_t)(seed + v * 13 + 2);
				}
	c->pos = n;
}

static int same_prefix(const hakm_ctx *a, const hakm_ctx *b, int n) {
	for (int l = 0; l < a->n_layers; l++)
		for (int h = 0; h < a->n_kv_heads; h++) {
			size_t off = hakm_kv_off(a, l, h), off2 = hakm_kv_off(b, l, h);
			size_t span = (size_t)n * a->head_dim * sizeof(hakm_kv_t);
			if (memcmp(a->k_cache + off, b->k_cache + off2, span)) return 0;
			if (memcmp(a->v_cache + off, b->v_cache + off2, span)) return 0;
		}
	return 1;
}

static void touch(const char *path, const char *body) {
	FILE *f = fopen(path, "wb"); fputs(body, f); fclose(f);
}

static long file_size(const char *p) { struct stat st; return stat(p, &st) == 0 ? (long)st.st_size : -1; }

/* a hybrid: two GDN layers' states beside one attention layer, tiny widths */
static hakm_ctx *hy_new(int max_seq) {
	hakm_ctx *c = ctx_new(1, 8, max_seq);
	c->n_gdn = 2; c->g_kh = 1; c->g_vh = 2; c->g_kd = 3; c->g_vd = 3; c->g_taps = 4; c->g_qkv = 2 * 1 * 3 + 2 * 3;
	c->g_conv = calloc(hakm_gdn_conv_floats(c) + 1, sizeof(float));
	c->g_s = calloc(hakm_gdn_s_floats(c), sizeof(float));
	for (int k = 0; k < HAKM_CKPTS; k++) c->ckpt[k].pos = -1;
	return c;
}
static void hy_free(hakm_ctx *c) {
	for (int k = 0; k < HAKM_CKPTS; k++) { free(c->ckpt[k].conv); free(c->ckpt[k].s); }
	free(c->g_conv); free(c->g_s); ctx_free(c);
}
/* the state a seed stands for, and whether a state (live, or a slot's) is it */
static float st_val(int seed, size_t i, int s) { return s ? -1000.0f * seed - 0.25f * (float)i : 1000.0f * seed + 0.5f * (float)i; }
static void st_fill(hakm_ctx *c, int seed) {
	for (size_t i = 0; i < hakm_gdn_conv_floats(c); i++) c->g_conv[i] = st_val(seed, i, 0);
	for (size_t i = 0; i < hakm_gdn_s_floats(c); i++) c->g_s[i] = st_val(seed, i, 1);
}
static int st_is(const hakm_ctx *c, const float *conv, const float *s, int seed) {
	if (!conv || !s) return 0;
	for (size_t i = 0; i < hakm_gdn_conv_floats(c); i++) if (conv[i] != st_val(seed, i, 0)) return 0;
	for (size_t i = 0; i < hakm_gdn_s_floats(c); i++) if (s[i] != st_val(seed, i, 1)) return 0;
	return 1;
}
static int kept(const hakm_ctx *c) { int n = 0; for (int k = 0; k < HAKM_CKPTS; k++) n += c->ckpt[k].pos > 0; return n; }
static void live_path(const char *home, char *out, size_t cap) {
	char kd[400];
	snprintf(kd, sizeof kd, "%s/cache/kv", home);
	out[0] = 0;
	DIR *d = opendir(kd);
	for (struct dirent *e; d && (e = readdir(d)); ) {
		size_t l = strlen(e->d_name);
		if (l > 9 && !strcmp(e->d_name + l - 9, ".live.kvc")) snprintf(out, cap, "%s/%s", kd, e->d_name);
	}
	if (d) closedir(d);
}

int main(void) {
	char home[256];
	char name[64];
	snprintf(name, sizeof(name), "hakm_kvc_%ld", (long)getpid());
	snprintf(home, sizeof(home), "%s", tmp_path(name));
	plat_mkdir(home, 0700);
	setenv("HAKO_HOME", home, 1);
	char model[300], model2[300];
	snprintf(model, sizeof(model), "%s/fake.mlf2", home);
	snprintf(model2, sizeof(model2), "%s/other.mlf2", home);
	touch(model, "not really weights, only an identity");
	touch(model2, "a different model");

	int toks[40];
	for (int i = 0; i < 40; i++) toks[i] = 1000 + i * 3;
	const int N = 32;

	printf("round trip\n");
	hakm_ctx *a = ctx_new(3, 8, 64);
	fill(a, N, 17);
	CK(kvc_save(a, model, toks, N) == 0, "save succeeds");
	char path[1200];
	CK(kvc_path(path, sizeof(path), a, model, toks, N), "entry path resolves");
	long want = 56 + N * 4 + 2L * 3 * N * 8 * (long)sizeof(hakm_kv_t);
	CK(file_size(path) == want, "file holds header + tokens + used rows only (no max_seq tail)");

	hakm_ctx *b = ctx_new(3, 8, 128);          /* a bigger context: still loads */
	CK(kvc_load(b, model, toks, N) == N, "load into a different max_seq restores N positions");
	CK(b->pos == N, "pos set to the prefix length");
	CK(same_prefix(a, b, N), "K and V rows are bit-identical after the round trip");
	ctx_free(b);

	printf("misses\n");
	b = ctx_new(3, 8, 64);
	int other[40]; memcpy(other, toks, sizeof(toks)); other[N - 1] ^= 1;
	CK(kvc_load(b, model, other, N) == 0 && b->pos == 0, "different prefix is a miss");
	CK(kvc_load(b, model, toks, N - 1) == 0, "shorter prefix is a miss (its own key)");
	CK(kvc_load(b, model2, toks, N) == 0, "different model file is a miss");
	hakm_ctx *w = ctx_new(3, 16, 64);
	CK(kvc_load(w, model, toks, N) == 0, "different kv_dim is a miss");
	ctx_free(w);
	hakm_ctx *tiny = ctx_new(3, 8, 16);
	CK(kvc_load(tiny, model, toks, N) == 0, "prefix longer than max_seq is refused");
	ctx_free(tiny);

	setenv("HAKM_KV_CACHE", "0", 1);
	CK(kvc_load(b, model, toks, N) == 0, "HAKM_KV_CACHE=0 bypasses the load");
	CK(kvc_save(a, model, toks, N) == -1, "HAKM_KV_CACHE=0 bypasses the save");
	unsetenv("HAKM_KV_CACHE");
	CK(kvc_load(b, model, toks, N) == N, "cache is back once the bypass is lifted");

	printf("size cap\n");
	setenv("HAKM_KV_CACHE_MAX_MB", "1", 1);   /* this entry is far under 1MB */
	CK(kvc_save(a, model, toks, N) == 0, "an entry under the cap still saves");
	setenv("HAKM_KV_CACHE_MAX_MB", "0", 1);
	CK(kvc_save(a, model, toks, N) == 0, "cap 0 means no cap");
	{	/* a cap that never refuses anything is not a tested cap: 8MB entry, 1MB cap */
		int big_n = 1024;
		hakm_ctx *big = ctx_new(8, 256, big_n);
		int *bt = malloc((size_t)big_n * sizeof(int));
		for (int i = 0; i < big_n; i++) bt[i] = i * 5 + 1;
		fill(big, big_n, 3);
		setenv("HAKM_KV_CACHE_MAX_MB", "1", 1);
		CK(kvc_save(big, model, bt, big_n) == -1, "an oversize entry is refused by the cap");
		setenv("HAKM_KV_CACHE_MAX_MB", "64", 1);
		CK(kvc_save(big, model, bt, big_n) == 0, "…and saves once the cap allows it");
		char bp[1200];
		if (kvc_path(bp, sizeof(bp), big, model, bt, big_n)) unlink(bp);
		free(bt); ctx_free(big);
	}
	unsetenv("HAKM_KV_CACHE_MAX_MB");

	printf("damage\n");
	/* corrupt a header byte */
	FILE *f = fopen(path, "r+b"); fseek(f, 5, SEEK_SET); fputc('x', f); fclose(f);
	memset(b->k_cache, 0, (size_t)3 * 64 * 8 * sizeof(hakm_kv_t)); b->pos = 0;
	CK(kvc_load(b, model, toks, N) == 0 && b->pos == 0, "corrupted header is a miss");
	CK(kvc_save(a, model, toks, N) == 0 && kvc_load(b, model, toks, N) == N, "rewritten after the bad file");
	/* truncate the body */
	CK(truncate(path, want - 100) == 0, "the body cut 100 bytes short");
	b->pos = 0;
	CK(kvc_load(b, model, toks, N) == 0 && b->pos == 0, "truncated body is a miss, pos stays 0");
	/* model changed on disk (new mtime + size) */
	kvc_save(a, model, toks, N);
	sleep(1);
	touch(model, "same name, new weights, new size");
	CK(kvc_load(b, model, toks, N) == 0, "model file changed → old entry ignored");
	CK(kvc_save(a, model, toks, N) == 0 && kvc_load(b, model, toks, N) == N, "…and a fresh entry works");

	/* --- eviction: one file per distinct system prompt, nothing ever deleted
	   them. 359MB had piled up on the author's box before anyone looked, and
	   the device this has to behave on is a phone. --- */
	{
		char kvdir[400];
		snprintf(kvdir, sizeof(kvdir), "%s/cache/kv", home);
		rm_in(kvdir, ".kvc");

		/* three 1MB stand-ins with distinct, increasing mtimes */
		char p1[500], p2[500], p3[500];
		snprintf(p1, sizeof(p1), "%s/aaaa000000000001.kvc", kvdir);
		snprintf(p2, sizeof(p2), "%s/aaaa000000000002.kvc", kvdir);
		snprintf(p3, sizeof(p3), "%s/aaaa000000000003.kvc", kvdir);
		const char *paths[3] = { p1, p2, p3 };
		for (int i = 0; i < 3; i++) {
			FILE *f = fopen(paths[i], "wb");
			CK(f != NULL, "eviction fixture created");
			if (!f) break;
			static char blob[1048576];
			fwrite(blob, 1, sizeof(blob), f);
			fclose(f);
			if (i < 2) sleep(1);            /* distinct mtimes, oldest first */
		}

		/* a save cut off mid-write (a killed process, an iOS app suspended)
		   leaves its .tmp: an old one goes, one being written now stays */
		char t_old[520], t_new[520];
		snprintf(t_old, sizeof(t_old), "%s.4242.tmp", p1);
		snprintf(t_new, sizeof(t_new), "%s.4243.tmp", p2);
		FILE *tf = fopen(t_old, "wb"); if (tf) { fputs("half", tf); fclose(tf); }
		tf = fopen(t_new, "wb"); if (tf) { fputs("half", tf); fclose(tf); }
		struct utimbuf ago = { time(NULL) - 3600, time(NULL) - 3600 };
		CK(utime(t_old, &ago) == 0, "a .tmp an hour old");

		setenv("HAKM_KV_DIR_MAX_MB", "0", 1);        /* 0 disables */
		kvc_evict(NULL);
		CK(file_size(p1) > 0, "a budget of 0 evicts nothing");
		CK(file_size(t_old) < 0, "a .tmp left an hour ago is swept, budget or not");
		CK(file_size(t_new) > 0, "a fresh .tmp (a save in progress) stays");
		remove(t_new);

		setenv("HAKM_KV_DIR_MAX_MB", "2", 1);        /* 3MB present, keep 2 */
		kvc_evict(NULL);
		CK(file_size(p1) < 0, "over budget: the OLDEST entry goes first");
		CK(file_size(p3) > 0, "the newest entry survives");

		/* the file just written is exempt even when it is the oldest */
		setenv("HAKM_KV_DIR_MAX_MB", "1", 1);
		kvc_evict(p2);
		CK(file_size(p2) > 0, "the keep path is never evicted");
		unsetenv("HAKM_KV_DIR_MAX_MB");
	}

	/* --- a hybrid (Qwen3.5): a GDN state cannot step back, so a file is
	   worth something only with the states it can go back to --- */
	printf("hybrid\n");
	{
		const int HN = 24;
		hakm_ctx *h = hy_new(64);
		fill(h, HN, 5);
		/* states kept at 8 (slot 0, the system message's) and 16 (slot 2); the live one at 24 */
		st_fill(h, 1); h->pos = 8;  hakm_ckpt_save(h, 0);
		st_fill(h, 2); h->pos = 16; hakm_ckpt_save(h, 2);
		st_fill(h, 3); h->pos = HN;
		CK(kvc_save(h, model, toks, 12) == -1, "a hybrid's prefix with no state at its end is not written: the rows alone would be wrong");
		CK(kvc_save(h, model, toks, 8) == 0, "a hybrid's prefix at a kept state is written");
		char hp[1200];
		kvc_path(hp, sizeof hp, h, model, toks, 8);
		long sb = (long)(hakm_gdn_conv_floats(h) + hakm_gdn_s_floats(h)) * (long)sizeof(float);
		CK(file_size(hp) == 56 + 8 * 4 + 2L * 8 * 8 * (long)sizeof(hakm_kv_t) + 4 + 8 + sb,
		   "its file: the rows, then a count, a position and slot, and the state");
		hakm_ctx *g = hy_new(64);
		CK(kvc_load(g, model, toks, 8) == 8 && g->pos == 8, "it loads into a new context, which stands at its end");
		CK(same_prefix(h, g, 8) && st_is(g, g->g_conv, g->g_s, 1) && g->ckpt[0].pos == 8 &&
		   st_is(g, g->ckpt[0].conv, g->ckpt[0].s, 1) && kept(g) == 1,
		   "the rows, the live state and checkpoint slot 0 hold what was kept, bit for bit");
		hakm_ctx *flat = ctx_new(1, 8, 64);
		CK(kvc_load(flat, model, toks, 8) == 0 && flat->pos == 0, "a model without GDN layers misses a hybrid's file");
		ctx_free(flat);

		CK(kvc_save_live(h, model, toks, HN) == 0, "a hybrid's conversation is written");
		char lp[1300];
		live_path(home, lp, sizeof lp);
		CK(file_size(lp) == 56 + HN * 4 + 2L * HN * 8 * (long)sizeof(hakm_kv_t) + 4 + 3 * 8 + 3 * sb,
		   "with its three states: both checkpoints and the live one");
		hakm_reset(g);
		CK(kvc_load_live(g, model, toks, HN) == HN && st_is(g, g->g_conv, g->g_s, 3) && g->ckpt[0].pos == 8 &&
		   g->ckpt[2].pos == 16 && st_is(g, g->ckpt[2].conv, g->ckpt[2].s, 2) && kept(g) == 2,
		   "all of it shared: the live state, and each checkpoint back in its slot");
		int t2[40];
		memcpy(t2, toks, sizeof t2);
		t2[20] ^= 1;
		hakm_reset(g);
		CK(kvc_load_live(g, model, t2, HN) == 16 && g->pos == 16 && st_is(g, g->g_conv, g->g_s, 2) &&
		   same_prefix(h, g, 16) && kept(g) == 2, "a request that parts at 20 lands on the state kept at 16, its rows with it");
		t2[5] ^= 1;
		hakm_reset(g);
		CK(kvc_load_live(g, model, t2, HN) == 0 && g->pos == 0 && kept(g) == 0,
		   "one that parts at 5, before every kept state: a miss, nothing kept from the file");
		long lsz = file_size(lp);
		CK(truncate(lp, lsz - 7) == 0, "the live file cut 7 bytes short, inside its last state");
		hakm_reset(g);
		CK(kvc_load_live(g, model, toks, HN) == 0 && g->pos == 0 && kept(g) == 0,
		   "a miss, and no checkpoint from the part that did read");
		/* the live state stands at 24, not 20: the checkpoints at or before 20 are written */
		CK(kvc_save_live(h, model, toks, 20) == 0 && file_size(lp) == 56 + 20 * 4 + 2L * 20 * 8 * (long)sizeof(hakm_kv_t) + 4 + 2 * 8 + 2 * sb,
		   "a conversation saved short of the live state keeps only its checkpoints");
		hakm_reset(g);
		CK(kvc_load_live(g, model, toks, 20) == 16 && st_is(g, g->g_conv, g->g_s, 2), "and loads back to the one at 16");
		hy_free(g); hy_free(h);
	}

	ctx_free(a); ctx_free(b);
	rm_in(home, NULL);
	printf(fails ? "test_kvc: %d FAILED\n" : "test_kvc: all passed\n", fails);
	return fails ? 1 : 0;
}
