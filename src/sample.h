/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* sample.h — logit sampling: greedy, temperature, top-k, top-p, rep penalty. */
#pragma once
#include <stdint.h>

#define SAMPLER_HIST_MAX 256   /* ring capacity for the repetition window */

typedef struct {
	float    temp;    /* <= 0 => greedy argmax */
	float    top_p;   /* 0 => disabled */
	int      top_k;   /* 0 => disabled */
	uint64_t rng;     /* xorshift state; seed non-zero */

	/* Repetition penalty (CTRL-style): recent token logits are divided by
	 * rep_penalty (positive logits) or multiplied (negative). 1.0 => OFF.
	 * Default OFF so greedy structured output (tool-call JSON) stays exact. */
	float    rep_penalty;
	int      rep_window;                  /* recent tokens penalized; 0 => OFF */
	int      hist[SAMPLER_HIST_MAX];      /* ring of recently sampled ids */
	int      hlen;                        /* entries written (caps at MAX) */
	int      hpos;                        /* ring write cursor */
} sampler;

void sampler_init(sampler *s, float temp, float top_p, int top_k, uint64_t seed);

/* Enable/disable the repetition penalty and clear the history ring. penalty<=1
 * or window<=0 disables it. window is clamped to SAMPLER_HIST_MAX. */
void sampler_set_rep(sampler *s, float penalty, int window);

/* Clear the recent-token history (call at the start of each new reply). */
void sampler_reset_hist(sampler *s);

/* Pick a token id from logits[0..n). Mutates s->rng and the history ring. */
int sample_token(sampler *s, float *logits, int n);

/* Loop guard. A greedy reply that starts repeating itself never stops on its
 * own (same context, same pick) until the token cap. If t[0..n) ends in a run
 * of back-to-back copies of one span (at least three, and at least
 * SAMPLE_LOOP_RUN tokens), return that span's length in tokens and set *keep to
 * the tokens worth keeping: everything before the repeating began, plus one
 * copy. Else return 0. Content repeats too (a board's three blank rows, a
 * "----" rule, "0, 0, 0"), so a short run is left alone, and a span under
 * SAMPLE_LOOP_SHORT tokens must run SAMPLE_LOOP_SHORT_RUN before it counts. */
#define SAMPLE_LOOP_SHORT     8
#define SAMPLE_LOOP_RUN       64
#define SAMPLE_LOOP_SHORT_RUN 256
#define SAMPLE_LOOP_MAX       512
int sample_loop_tail(const int *t, int n, int *keep);
