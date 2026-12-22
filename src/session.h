/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* session.h — inside a hakm_session, for the engine's own CLI and the tests.
 * Programs that embed the engine use hakm_api.h alone. */
#pragma once
#include "hakm_api.h"
#include "model.h"
#include "bpe.h"

#include <pthread.h>
#include <stddef.h>

/* what the last turn did: the stats line, and what the tests check */
typedef struct {
	int n;              /* prompt tokens, assistant header included */
	int sys_end;        /* where the system message ends (0 = none) */
	int head;           /* where the messages end: the open assistant header starts there */
	int kvc;            /* positions restored from the disk cache */
	int live;           /* positions restored from hakm_session_save's file */
	int cached;         /* positions reused from the live cache */
	int gen;            /* tokens kept in the reply */
	int fed;            /* the whole prompt went in */
	int stopped;        /* a stop (or emit) ended the turn */
	int looped;         /* period of the loop cut from the reply, 0 = none */
	int prefix_fresh;   /* the system message was prefilled this turn */
	double t0, t1;      /* turn start, prefill end */
	double cpu0, cpu1;  /* process cpu seconds at each (plat_usage) */
	long pg0;           /* page-ins at the start */
	int usage;          /* cpu0, cpu1 and pg0 were read */
} hakm_turn;

struct hakm_session {
	hakm_ctx *ctx;
	hakm_tok *tok;
	char     *path;                     /* the model file: the disk cache keys on it */
	int       max_seq;
	int       im_start, im_end;         /* ChatML control ids, or -1 */
	int       think_open, think_close;  /* qwen3's <think> pair, or -1 */
	int       think_lead;               /* qwen3.5: think=1 opens <think> in the prompt */
	int      *buf;                      /* the request, rendered (max_seq) */
	int      *kv_toks;                  /* the tokens whose KV entries are valid */
	int       kv_n;                     /* == ctx->pos between turns */
	int       kvc_saved;                /* the disk prefix was loaded or saved */
	char     *out;                      /* the reply of the turn */
	size_t    olen, ocap;
	int       stop;                     /* hakm_session_stop; __atomic */
	pthread_mutex_t lock;               /* a turn, or a save from another thread */
	int       dbg;                      /* hakm --debug */
	double    t_open;
	hakm_turn last;
};

/* Append text as BPE ids, or one id, to buf at *n. 0 ok, -1 past max. */
int hakm_push_text(const hakm_tok *tk, const char *s, int *buf, int *n, int max);
int hakm_push_id(int id, int *buf, int *n, int max);

/* One ChatML turn, [im_start]role\n{text}[im_end]\n, into buf at *n; open=1
 * leaves the assistant header open for the reply. A model whose vocab has
 * <think> (qwen3) reasons before it answers unless the block comes already
 * empty: that is its own template's non-thinking mode, and think=0 asks for
 * it. think=1 leaves it to the model, except qwen3.5: left to itself it
 * closes the block at once, so it gets <think>\n, its template's thinking
 * mode. 0 ok, -1 past max. */
int hakm_chatml_turn(const hakm_session *s, const char *role, const char *text,
                     int open, int think, int *buf, int *n, int max);

/* 1 when buf[0..n) ends in that open <think>: the reply text starts with
 * "<think>\n" then, as a qwen3 reply that opens its own does. */
int hakm_think_led(const hakm_session *s, const int *buf, int n);

/* Prefill toks through the model in batched chunks (HAKM_BATCH, default 64):
 * each weight row streams once a chunk instead of once a token, and only the
 * chunk that ends the feed (or fills the context) runs the vocab matmul. A
 * stop ends it between chunks; ctx->pos says how far it got. Returns the
 * logits after the last token that went in, NULL when a stop or a failed
 * chunk cut the feed short, or nothing went in. */
const float *hakm_feed(hakm_session *s, const int *toks, int n);

double hakm_wall(void);
