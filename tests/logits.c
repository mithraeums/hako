/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* logits.c — the last token's logits after the given token ids, one a line,
   for tests/qwen35_ref.py to hold against its reference. A batched prefill,
   or token by token with LOGITS_DECODE=1. */
#include "../src/model.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
	if (argc < 3) { fprintf(stderr, "usage: logits FILE TOKEN...\n"); return 2; }
	int n = argc - 2;
	int *toks = malloc(sizeof(int) * (size_t)n);
	if (!toks) return 1;
	for (int i = 0; i < n; i++) toks[i] = atoi(argv[i + 2]);
	hakm_ctx *c = hakm_ctx_new(argv[1], n + 8);
	if (!c) { free(toks); return 1; }
	const char *e = getenv("LOGITS_DECODE");
	const float *lg = NULL;
	if (e && *e == '1') for (int i = 0; i < n; i++) lg = hakm_forward(c, toks[i]);
	else lg = hakm_forward_batch(c, toks, n);
	if (lg) for (int v = 0; v < c->vocab; v++) printf("%.9g\n", lg[v]);
	hakm_ctx_free(c);
	free(toks);
	return lg ? 0 : 1;
}
