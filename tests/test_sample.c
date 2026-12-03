/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_sample.c — the serve loop guard. sample_loop_tail must name the span of
 * a reply that repeats itself three times in a row, on the token the third copy
 * completes and not before, and must leave content alone: two copies, a short
 * run like "0, 0, 0", a span past the cap. Pure token arrays, no weights; runs
 * under ASan from `make test_sample`. */
#include "../src/sample.h"
#include <stdio.h>
#include <stdlib.h>

static int fails = 0;
#define CK(cond, msg) do { if (cond) printf("  ok   %s\n", msg); \
	else { printf("  FAIL %s\n", msg); fails++; } } while (0)

/* a prefix of distinct ids, then reps copies of a span of len distinct ids */
static int build(int *t, int pre, int len, int reps) {
	int n = 0;
	for (int i = 0; i < pre; i++) t[n++] = 100000 + i;
	for (int r = 0; r < reps; r++)
		for (int i = 0; i < len; i++) t[n++] = 200000 + i;
	return n;
}

/* the first n at which the guard fires, feeding t one token at a time */
static int keep;
static int first_fire(const int *t, int n, int *span) {
	for (int k = 1; k <= n; k++) {
		int p = sample_loop_tail(t, k, &keep);
		if (p) { *span = p; return k; }
	}
	*span = 0;
	return 0;
}

int main(void) {
	int *t = malloc(4096 * sizeof(int));
	int n, at, span;

	for (int i = 0; i < 600; i++) t[i] = i;
	CK(first_fire(t, 600, &span) == 0, "600 distinct tokens never fire");
	CK(sample_loop_tail(t, 0, &keep) == 0 && sample_loop_tail(t, 1, &keep) == 0, "empty and one-token replies are no loop");

	n = build(t, 30, 50, 2);
	CK(first_fire(t, n, &span) == 0, "two copies of a 50-token span are not a loop yet");

	/* "the same 4 list lines over and over" */
	n = build(t, 30, 50, 5);
	at = first_fire(t, n, &span);
	CK(at == 30 + 3 * 50 && span == 50, "a 50-token span fires on the token that completes its third copy");
	CK(keep == 30 + 50, "keep is the prefix and exactly one copy");

	n = build(t, 0, 50, 3);
	CK(sample_loop_tail(t, n, &keep) == 50 && keep == 50, "a reply that is nothing but the loop keeps one copy");

	/* one sentence over and over: three copies are not 64 tokens yet */
	n = build(t, 30, 15, 8);
	at = first_fire(t, n, &span);
	CK(at == 30 + SAMPLE_LOOP_RUN && span == 15 && keep == 30 + 15, "a 15-token span fires once its run is SAMPLE_LOOP_RUN tokens");

	/* content: a tic-tac-toe board's three blank rows, a 4x4 zero matrix */
	n = build(t, 30, 12, 3);
	CK(first_fire(t, n, &span) == 0, "three identical 12-token rows are content");
	n = build(t, 30, 15, 4);
	CK(first_fire(t, n, &span) == 0, "four identical 15-token rows are content");

	/* a short-period run counts only past SAMPLE_LOOP_SHORT_RUN */
	n = 0;
	for (int i = 0; i < 20; i++) t[n++] = 300000 + i;
	for (int i = 0; i < 200; i++) t[n++] = (i & 1) ? 11 : 13;   /* "0, 0, 0, ..." */
	CK(first_fire(t, n, &span) == 0, "a 200-token run of period 2 is content");
	for (int i = 200; i < 600; i++) t[n++] = (i & 1) ? 11 : 13;
	at = first_fire(t, n, &span);
	CK(at == 20 + SAMPLE_LOOP_SHORT_RUN && span == 2 && keep == 22, "past SAMPLE_LOOP_SHORT_RUN it fires as period 2, never as a longer span");
	n = 0;
	for (int i = 0; i < 20; i++) t[n++] = 300000 + i;
	for (int i = 0; i < 100; i++) t[n++] = 7;                    /* "-----" */
	CK(first_fire(t, n, &span) == 0, "a 100-token run of one token is content");

	n = build(t, 5, SAMPLE_LOOP_MAX, 3);
	CK(sample_loop_tail(t, n, &keep) == SAMPLE_LOOP_MAX, "a span of exactly SAMPLE_LOOP_MAX fires");
	n = build(t, 5, SAMPLE_LOOP_MAX + 1, 3);
	CK(sample_loop_tail(t, n, &keep) == 0, "a span past SAMPLE_LOOP_MAX is left alone");

	/* a loop whose copies end in a short run ("\n\n\n") still fires once the
	   tail moves past the run */
	n = 0;
	for (int i = 0; i < 20; i++) t[n++] = 400000 + i;
	for (int r = 0; r < 4; r++) {
		for (int i = 0; i < 30; i++) t[n++] = 500000 + i;
		t[n++] = 9; t[n++] = 9; t[n++] = 9;
	}
	at = first_fire(t, n, &span);
	CK(at == 20 + 3 * 33 + 1 && span == 33, "a span that ends in a repeated token fires one token later");
	CK(keep == 20 + 33, "and the copy kept starts where the repeating began, not at the phase it was found");

	free(t);
	if (fails) { printf("test_sample: %d FAILED\n", fails); return 1; }
	printf("test_sample: all passed\n");
	return 0;
}
