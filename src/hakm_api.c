/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* hakm_api.c — the engine as a library. See hakm_api.h.
 *
 * A session holds the model, the tokenizer, and the KV cache with the tokens
 * it holds. hakm_serve (the agent's wire) and hakm_chat (a message list) both
 * run turn(): the cached prefix reused, the rest prefilled, then a reply
 * that a stop, the loop guard or a closed tool call can end. hakm --serve is
 * hakm_serve on stdin and stdout, so the CLI and an app that links the
 * engine give the same replies.
 */
#include "hakm_api.h"
#include "session.h"
#include "kvcache.h"
#include "sample.h"

#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "plat.h"

double hakm_wall(void)
{
	struct timeval t; gettimeofday(&t, NULL);
	return (double)t.tv_sec + (double)t.tv_usec * 1e-6;
}

void hakm_params_default(hakm_params *p)
{
	if (!p) return;
	memset(p, 0, sizeof *p);
	p->n_new = 512;
	p->temp  = 0.7f;
	p->top_p = 0.9f;
	p->top_k = 40;
	p->seed  = 0;
	p->rep_penalty = 1.0f;   /* off by default — keeps greedy tool-call output exact */
	p->rep_window  = 64;
	p->think = 0;
}

void hakm_session_close(hakm_session *s)
{
	if (!s) return;
	tok_free(s->tok);
	hakm_ctx_free(s->ctx);
	free(s->path); free(s->buf); free(s->kv_toks); free(s->out);
	pthread_mutex_destroy(&s->lock);
	free(s);
}

hakm_session *hakm_session_open(const char *mlf2_path, int max_seq)
{
	if (!mlf2_path) return NULL;
	if (max_seq <= 0) max_seq = 2048;
	hakm_session *s = calloc(1, sizeof *s);
	if (!s) return NULL;
	if (pthread_mutex_init(&s->lock, NULL) != 0) { free(s); return NULL; }
	s->t_open = hakm_wall();
	s->max_seq = max_seq;
	s->ctx = hakm_ctx_new(mlf2_path, max_seq);
	s->tok = s->ctx ? tok_new(&s->ctx->model) : NULL;
	size_t pl = strlen(mlf2_path) + 1;
	s->path = malloc(pl);
	s->buf = malloc((size_t)max_seq * sizeof(int));
	s->kv_toks = malloc((size_t)max_seq * sizeof(int));
	s->ocap = 4096;
	s->out = malloc(s->ocap);
	if (!s->tok || !s->path || !s->buf || !s->kv_toks || !s->out) { hakm_session_close(s); return NULL; }
	memcpy(s->path, mlf2_path, pl);
	s->im_start = tok_id(s->tok, "<|im_start|>");
	s->im_end   = tok_id(s->tok, "<|im_end|>");
	s->think_open = s->think_close = -1;
	if (tok_id(s->tok, "<think>") >= 0 && tok_id(s->tok, "</think>") >= 0) {
		s->think_open  = tok_id(s->tok, "<think>");
		s->think_close = tok_id(s->tok, "</think>");
		s->think_lead  = s->ctx->model.h.arch == MLF2_ARCH_QWEN35;
	}
	return s;
}

const char *hakm_session_arch(const hakm_session *s)
{
	return s ? mlf2_arch_name(s->ctx->model.h.arch) : "";
}

const char *hakm_session_tools(const hakm_session *s)
{
	return s ? mlf2_tools_name(s->ctx->model.h.tools) : "";
}

int hakm_session_ctxlen(const hakm_session *s)
{
	return s ? s->max_seq : 0;
}

/* a plain int under __atomic, like the compute pool's: lock-free on every
   target, so the store is safe in a signal handler */
void hakm_session_stop(hakm_session *s)
{
	if (s) __atomic_store_n(&s->stop, 1, __ATOMIC_RELAXED);
}
static int stop_asked(const hakm_session *s) { return __atomic_load_n(&s->stop, __ATOMIC_RELAXED); }
static void stop_clear(hakm_session *s) { __atomic_store_n(&s->stop, 0, __ATOMIC_RELAXED); }

/* ── rendering ── */

int hakm_push_text(const hakm_tok *tk, const char *str, int *buf, int *n, int max)
{
	int got = tok_encode(tk, str, buf + *n, max - *n);
	if (got < 0) return -1;
	*n += got;
	return 0;
}

int hakm_push_id(int id, int *buf, int *n, int max)
{
	if (id < 0 || *n >= max) return -1;
	buf[(*n)++] = id;
	return 0;
}

int hakm_chatml_turn(const hakm_session *s, const char *role, const char *text,
                     int open, int think, int *buf, int *n, int max)
{
	const hakm_tok *tk = s->tok;
	if (hakm_push_id(s->im_start, buf, n, max)) return -1;
	if (hakm_push_text(tk, role, buf, n, max)) return -1;
	if (hakm_push_text(tk, "\n", buf, n, max)) return -1;
	if (text && hakm_push_text(tk, text, buf, n, max)) return -1;
	if (open && !think && s->think_open >= 0 &&
	    (hakm_push_id(s->think_open, buf, n, max) || hakm_push_text(tk, "\n\n", buf, n, max) ||
	     hakm_push_id(s->think_close, buf, n, max) || hakm_push_text(tk, "\n\n", buf, n, max))) return -1;
	if (open && think && s->think_lead &&
	    (hakm_push_id(s->think_open, buf, n, max) || hakm_push_text(tk, "\n", buf, n, max))) return -1;
	if (!open) {
		if (hakm_push_id(s->im_end, buf, n, max)) return -1;
		if (hakm_push_text(tk, "\n", buf, n, max)) return -1;
	}
	return 0;
}

int hakm_think_led(const hakm_session *s, const int *buf, int n)
{
	return s->think_lead && n >= 2 && buf[n - 2] == s->think_open;
}

/* Message i of a request into s->buf at *n. Past the context, *ovf sticks and
   the rest renders nothing, so a wire caller still reads the frame through. */
static void add_msg(hakm_session *s, int i, const char *role, const char *text,
                    int *n, int *sys_end, int *ovf)
{
	if (*ovf) return;
	if (hakm_chatml_turn(s, role, text, 0, 0, s->buf, n, s->max_seq)) { *ovf = 1; return; }
	if (i == 0 && !strcmp(role, "system")) *sys_end = *n;
}

/* ── the turn ── */

const float *hakm_feed(hakm_session *s, const int *toks, int n)
{
	/* 64, not 16 since the packed kernels: eight weight rows packed once serve
	   four times the rows, so a 2,400-token prefill takes 30 s instead of 44 on
	   the 3B (4-core iMac), 44 instead of 65 on qwen3-4b. 128 adds 4%, and a
	   stop waits for the chunk under way */
	static int B = 0;
	if (!B) {
		const char *e = getenv("HAKM_BATCH");
		B = (e && atoi(e) > 0) ? atoi(e) : 64;
	}
	hakm_ctx *c = s->ctx;
	const float *lg = NULL;
	for (int i = 0; i < n && c->pos < c->max_seq && !stop_asked(s); ) {
		int chunk = n - i < B ? n - i : B;
		/* the logits of the chunk that ends the feed, or fills the context,
		   are the only ones read: the rest skip the vocab matmul */
		if (i + chunk < n && chunk < c->max_seq - c->pos) {
			if (!hakm_prefill_batch(c, toks + i, chunk)) break;
		} else if (!(lg = hakm_forward_batch(c, toks + i, chunk))) break;
		i += chunk;
	}
	return lg;
}

typedef int (*emit_fn)(const char *chunk, int len, void *ud);

/* keep the GDN state at pos in the slot that holds the earliest one, slot 0
   being the system message's; nothing when a slot holds pos already */
static void ckpt_keep(hakm_ctx *c)
{
	int k = 1;
	if (c->pos <= 0) return;
	for (int i = 0; i < HAKM_CKPTS; i++) if (c->ckpt[i].pos == c->pos) return;
	for (int i = 2; i < HAKM_CKPTS; i++) if (c->ckpt[i].pos < c->ckpt[k].pos) k = i;
	hakm_ckpt_save(c, k);
}

/* One turn. s->buf[0..n) is the whole conversation with the assistant header
   open; sys_end is where its system message ends (0 = none), head where the
   messages end and that header starts. The cache is
   kept up to the first token that differs and rolled back there (at most to
   n-1: the last token is always fed, generation needs its logits fresh), and
   only the rest is prefilled. Then the reply: until eos, n_new, a stop, a
   loop or a closed tool call, each piece to emit as it is sampled. The reply
   collects in s->out; s->last says what happened. Returns tokens kept. */
static int turn(hakm_session *s, int n, int sys_end, int head, sampler *sp, int n_new,
                emit_fn emit, void *ud)
{
	hakm_ctx *c = s->ctx;
	hakm_tok *tk = s->tok;
	hakm_turn *st = &s->last;
	pthread_mutex_lock(&s->lock);
	memset(st, 0, sizeof *st);
	st->n = n; st->sys_end = sys_end; st->head = head;
	st->usage = plat_usage(&st->cpu0, &st->pg0) == 0;
	st->t0 = hakm_wall();
	if (s->dbg) fprintf(stderr, "[dbg: request arrived %.3fs after start]\n", st->t0 - s->t_open);

	/* The conversation hakm_session_save kept, when the OS ended the last
	   process between turns (an app sent to the background): as far as this
	   request shares it. Short of the system message it is dropped, and the
	   system message's own file below gets its turn. */
	if (s->kv_n == 0 && n > 1 && kvc_enabled()) {
		int got = kvc_load_live(c, s->path, s->buf, n - 1);
		if (got > 0 && got >= sys_end) {
			memcpy(s->kv_toks, s->buf, (size_t)got * sizeof(int));
			s->kv_n = got; s->kvc_saved = 1; st->live = got;
			fprintf(stderr, "[kvc: conversation restored, %d of %d tokens (%.2fs)]\n", got, n, hakm_wall() - st->t0);
		} else hakm_rewind(c, 0);
	}

	/* The on-disk prefix is the SYSTEM message: identical on every turn of
	   every session for one agent build, and the bulk of a cold prefill.
	   Anything after it changes per session, so it is not worth a file.
	   Loaded once per session (the first turn with nothing cached), saved
	   once (the first time it was prefilled, see save_prefix). */
	if (s->kv_n == 0 && sys_end > 0 && sys_end < n && kvc_enabled()) {
		int got = kvc_load(c, s->path, s->buf, sys_end);
		if (got) { memcpy(s->kv_toks, s->buf, (size_t)got * sizeof(int)); s->kv_n = got; s->kvc_saved = 1; }
		st->kvc = got;
		fprintf(stderr, got ? "[kvc: hit — %d tokens restored (%.2fs)]\n"
		                    : "[kvc: miss — %d tokens will be prefilled]\n",
		        got ? got : sys_end, hakm_wall() - st->t0);
	}
	int p = 0;
	while (p < s->kv_n && p < n - 1 && s->kv_toks[p] == s->buf[p]) p++;
	/* a cache forgets the rest; a GDN state cannot step back, so it goes back
	   to the latest checkpoint at or before p and those tokens are fed again */
	p = hakm_rewind(c, p);
	st->cached = p;
	st->prefix_fresh = (sys_end > 0 && p < sys_end && sys_end < n);
	for (int i = p; i < n; i++) s->kv_toks[i] = s->buf[i];
	if (!c->n_gdn) hakm_feed(s, s->buf + p, n - p);
	else {
		/* where the next request most likely parts from this one: the end of
		   the system message (another chat) and the end of the messages, where
		   the open assistant header starts (the reply comes back as a message
		   there, and an empty think block the header holds does not; the same
		   request again lands there too). A GDN state is kept at both; a stop
		   between leaves the rest unfed */
		int q = (head > 0 && head < n) ? head : n - 1;
		int se = (p < sys_end && sys_end < q) ? sys_end : -1;
		if (se > 0) {
			hakm_feed(s, s->buf + p, se - p);
			if (c->pos == se) hakm_ckpt_save(c, 0);
		}
		if (se < 0 || c->pos == se) {
			if (c->pos < q) hakm_feed(s, s->buf + c->pos, q - c->pos);
			if (c->pos == q) ckpt_keep(c);
			if (c->pos >= q && c->pos < n) hakm_feed(s, s->buf + c->pos, n - c->pos);
		}
	}
	/* c->pos, not n: a stop (or a failed chunk) leaves the tail part fed,
	   and the next request's prefix match resumes from there */
	s->kv_n = c->pos;
	st->fed = (s->kv_n == n);
	st->stopped = stop_asked(s);
	st->t1 = hakm_wall();
	long pg1;
	if (st->usage) st->usage = plat_usage(&st->cpu1, &pg1) == 0;

	/* nothing to sample from if the prefill did not finish */
	s->olen = 0;
	int gen = 0, halt = 0;
	char piece[16];
	sampler_reset_hist(sp);
	/* the prompt opened <think> (think=1 on qwen3.5): the reply says so first,
	   so a host reads it as it reads a qwen3 reply that opened its own */
	if (st->fed && hakm_think_led(s, s->buf, n)) {
		int w = tok_decode_id(tk, s->think_open, piece, (int)sizeof(piece) - 1);
		piece[w++] = '\n';
		memcpy(s->out, piece, (size_t)w); s->olen = (size_t)w;
		if (emit && emit(piece, w, ud)) { halt = 1; st->stopped = 1; }
	}
	while (!halt && st->fed && gen < n_new && c->pos < c->max_seq) {
		if (stop_asked(s)) { st->stopped = 1; break; }
		int id = sample_token(sp, c->logits, c->vocab);
		if (id == tok_eos(tk)) break;
		int w = tok_decode_id(tk, id, piece, sizeof(piece));
		if (s->olen + (size_t)w >= s->ocap) {
			char *t = realloc(s->out, s->ocap * 2);
			if (!t) break;
			s->out = t; s->ocap *= 2;
		}
		memcpy(s->out + s->olen, piece, (size_t)w); s->olen += (size_t)w;
		if (emit && w > 0 && emit(piece, w, ud)) halt = 1;
		hakm_forward(c, id);
		s->kv_toks[s->kv_n++] = id;	/* kv_toks == fed tokens; kv_n tracks c->pos */
		gen++;
		/* A greedy loop (the same list lines over and over) runs to the cap.
		   Keep one copy, drop the rest from the reply AND the cache, so the
		   next turn's history matches and never shows the model its own loop. */
		int keep = 0, lp = sample_loop_tail(s->kv_toks + n, gen, &keep);
		if (lp) {
			for (int k = n + keep; k < s->kv_n; k++)
				s->olen -= (size_t)tok_decode_id(tk, s->kv_toks[k], piece, sizeof(piece));
			/* back to the first copy: a GDN state goes back to the prompt's
			   checkpoint and feeds the kept part again */
			int at = hakm_rewind(c, n + keep);
			if (at < n + keep) hakm_feed(s, s->kv_toks + at, n + keep - at);
			s->kv_n = c->pos; gen = keep; st->looped = lp;
			break;
		}
		/* Stop the moment a tool call closes. The agent's Qwen dialect is one
		   <tool_call>…</tool_call> per turn: emit it, hand off, wait for the
		   observation. Stopping here means a call can never be truncated
		   mid-JSON by n_new, and no wasted "now run it in your terminal"
		   epilogue burns tokens after the call. </write_file> is the raw-body
		   file-write channel (no JSON escaping of the file content) — same
		   one-shot, hand-off rule. */
		if ((s->olen >= 12 && memcmp(s->out + s->olen - 12, "</tool_call>",  12) == 0) ||
		    (s->olen >= 13 && memcmp(s->out + s->olen - 13, "</write_file>", 13) == 0)) break;
		if (halt) { st->stopped = 1; break; }
	}
	st->gen = gen;
	pthread_mutex_unlock(&s->lock);
	return gen;
}

/* After the reply is out, so nobody waits on the write. Only a system
   message that was prefilled whole is worth a file. */
static void save_prefix(hakm_session *s)
{
	const hakm_turn *st = &s->last;
	if (s->kvc_saved || !st->prefix_fresh || s->kv_n < st->sys_end || !kvc_enabled()) return;
	pthread_mutex_lock(&s->lock);
	s->kvc_saved = 1;
	double ts = hakm_wall();
	int rc = kvc_save(s->ctx, s->path, s->kv_toks, st->sys_end);
	fprintf(stderr, rc == 0 ? "[kvc: saved %d-token prefix (%.2fs)]\n"
	                        : "[kvc: could not save %d-token prefix (%.2fs)]\n",
	        st->sys_end, hakm_wall() - ts);
	pthread_mutex_unlock(&s->lock);
}

/* over the context: the cache starts over, as the E frame tells the caller */
static void reset_cache(hakm_session *s)
{
	pthread_mutex_lock(&s->lock);
	hakm_reset(s->ctx); s->kv_n = 0;
	pthread_mutex_unlock(&s->lock);
}

int hakm_session_save(hakm_session *s)
{
	if (!s) return -1;
	pthread_mutex_lock(&s->lock);
	int n = s->kv_n, rc = -1;
	if (n > 0) {
		double ts = hakm_wall();
		rc = kvc_save_live(s->ctx, s->path, s->kv_toks, n);
		if (rc == 0) fprintf(stderr, "[kvc: conversation saved, %d tokens (%.2fs)]\n", n, hakm_wall() - ts);
		else         fprintf(stderr, "[kvc: could not save the conversation, %d tokens]\n", n);
	}
	pthread_mutex_unlock(&s->lock);
	return rc;
}

/* reads only, through the mapping: no lock, a turn may be running */
int hakm_session_warm(hakm_session *s)
{
	if (!s || !s->ctx) return -1;
	mlf2_prefault(&s->ctx->model);
	return 0;
}

static void init_sampler(sampler *sp, const hakm_params *p)
{
	sampler_init(sp, p->temp, p->top_p, p->top_k, p->seed);
	sampler_set_rep(sp, p->rep_penalty, p->rep_window);
}

/* ── the two ways in ── */

int hakm_chat(hakm_session *s, const hakm_msg *msgs, int n_msgs,
              const hakm_params *p,
              int (*emit)(const char *chunk, int len, void *ud), void *ud)
{
	if (!s || !msgs || n_msgs <= 0) return -1;
	if (s->im_start < 0 || s->im_end < 0) return -1;   /* needs a ChatML model */
	hakm_params dp;
	if (!p) { hakm_params_default(&dp); p = &dp; }
	stop_clear(s);   /* a stop aimed at the last turn (it finished first) is stale now */

	int n = 0, sys_end = 0, ovf = 0;
	for (int i = 0; i < n_msgs; i++)
		add_msg(s, i, msgs[i].role ? msgs[i].role : "user", msgs[i].content, &n, &sys_end, &ovf);
	int head = n;
	if (ovf || hakm_chatml_turn(s, "assistant", NULL, 1, p->think, s->buf, &n, s->max_seq)) {
		reset_cache(s);
		return -1;
	}
	sampler sp;
	init_sampler(&sp, p);
	int gen = turn(s, n, sys_end, head, &sp, p->n_new, emit, ud);
	save_prefix(s);
	return gen;
}

static int t_frame(const char *piece, int len, void *ud)
{
	/* one frame per token: the caller is a terminal waiting to show it, and a
	   token is already the natural unit */
	FILE *out = ud;
	fprintf(out, "T %d\n", len);
	fwrite(piece, 1, (size_t)len, out);
	fflush(out);
	return 0;
}

int hakm_serve(hakm_session *s, FILE *in, FILE *out, const hakm_params *p)
{
	if (!s || !in || !out) return -1;
	if (s->im_start < 0 || s->im_end < 0) return -1;
	hakm_params dp;
	if (!p) { hakm_params_default(&dp); p = &dp; }
	sampler sp;
	init_sampler(&sp, p);
	char hdr[64];
	while (fgets(hdr, sizeof(hdr), in)) {
		stop_clear(s);   /* a stop aimed at the last turn (it finished first) is stale now */
		int nmsgs = 0, req_new = 0, mt = -1, want_stream = 0;
		if (sscanf(hdr, "%d %d %d %d", &nmsgs, &req_new, &mt, &want_stream) < 1 || nmsgs <= 0) return -1;
		if (req_new <= 0 || req_new > 65536) req_new = p->n_new;
		/* temperature in millis, from this request on: the agent sends 0 on
		   tool turns to force greedy sampling (same prompt, same tool call).
		   Absent (mt < 0, old frames) leaves it as it was. */
		if (mt >= 0) sp.temp = mt / 1000.0f;

		int n = 0, ovf = 0, sys_end = 0;
		for (int i = 0; i < nmsgs; i++) {
			char role[64];
			if (!fgets(role, sizeof(role), in)) return -1;
			size_t rl = strlen(role); while (rl && (role[rl-1] == '\n' || role[rl-1] == '\r')) role[--rl] = 0;
			if (!fgets(hdr, sizeof(hdr), in)) return -1;
			long clen = atol(hdr);
			if (clen < 0) clen = 0;
			char *content = malloc((size_t)clen + 1);
			if (!content) return -1;
			size_t got = clen ? fread(content, 1, (size_t)clen, in) : 0;
			content[got] = 0;
			if (got != (size_t)clen) { free(content); return -1; }
			/* past the context, the frame is still read through: the stream stays synced */
			add_msg(s, i, role, content, &n, &sys_end, &ovf);
			free(content);
		}
		int head = n;
		if (ovf || hakm_chatml_turn(s, "assistant", NULL, 1, p->think, s->buf, &n, s->max_seq)) {
			const char *msg = "conversation exceeds context window — trim history or raise --ctx";
			fprintf(out, "E %lu\n", (unsigned long)strlen(msg)); fwrite(msg, 1, strlen(msg), out); fflush(out);
			reset_cache(s);
			continue;
		}

		int gen = turn(s, n, sys_end, head, &sp, req_new, want_stream ? t_frame : NULL, out);
		const hakm_turn *st = &s->last;
		fprintf(out, "R %lu\n", (unsigned long)s->olen);   /* not %zu: MinGW gcc checks printf as Microsoft's */
		fwrite(s->out, 1, s->olen, out);
		fflush(out);
		double t2 = hakm_wall(), cpu2 = 0;
		long pg2 = 0;
		/* cpu seconds of the prefill and of the reply (every thread: two busy
		   threads make twice the wall time), and the pages read from storage */
		char use[80] = "";
		if (st->usage && plat_usage(&cpu2, &pg2) == 0)
			snprintf(use, sizeof use, ", cpu %.1fs + %.1fs, %ld page-ins", st->cpu1 - st->cpu0, cpu2 - st->cpu1, pg2 - st->pg0);
		fprintf(stderr, "[serve: %d cached + %d prefilled (%.1fs) + %d generated (%.1fs, %.2f tok/s)%s]\n",
		        st->cached, s->kv_n - gen - st->cached, st->t1 - st->t0, gen, t2 - st->t1,
		        gen > 0 ? gen / (t2 - st->t1) : 0.0, use);
		if (st->stopped && !st->fed) fprintf(stderr, "[serve: stopped mid-prefill, %d of %d tokens in the cache]\n", s->kv_n, n);
		else if (st->stopped)        fprintf(stderr, "[serve: stopped after %d generated]\n", gen);
		if (st->looped) fprintf(stderr, "[serve: reply looped on a %d-token span; cut to one copy]\n", st->looped);
		save_prefix(s);
	}
	return 0;
}
