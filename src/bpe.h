/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* bpe.h — Qwen2 byte-level BPE tokenizer, loaded from the MLF2 tok blob. */
#pragma once
#include "loader.h"

typedef struct hakm_tok hakm_tok;

hakm_tok *tok_new(const hakm_model *m);
void      tok_free(hakm_tok *t);

/* Encode UTF-8 text into token ids. Returns count, or -1 on overflow.
 * A Qwen model's text is composed (NFC) and cut into pieces by Qwen's own rule,
 * as Hugging Face does both, so its ids are Hugging Face's.
 * Qwen3.5's tags (<tool_call>, <think>, ... never <|im_start|>) come out as
 * their ids, as Hugging Face finds them in text; Qwen2.5's and Qwen3's stay
 * pieces, as hako's prompt for them was made. A trainer-made model's text is
 * cut as the trainer cut it: one optional leading space and the bytes up to
 * the next space, at most 2048 of them. */
int tok_encode(const hakm_tok *t, const char *text, int *out, int max);

/* How text is cut into pieces before the merges: the trainer's rule (also
 * llama's until one is checked), Qwen2's (Qwen2 and Qwen3), Qwen3.5's (marks
 * count as letters). tok_piece is the end of the piece that starts at text[i],
 * i < len; tok_encode runs it, and the tests check it against Hugging Face. */
enum { TOK_SPACE, TOK_QWEN2, TOK_QWEN35 };
size_t tok_piece(int rule, const char *text, size_t i, size_t len);

/* Decode one token id, appending its bytes to `out` (returns bytes written). */
int tok_decode_id(const hakm_tok *t, int id, char *out, int max);

/* Exact vocab lookup of a literal string (e.g. "<|im_start|>"); -1 if absent.
 * Used to inject special/control tokens that must not be BPE-encoded. */
int tok_id(const hakm_tok *t, const char *literal);

int tok_eos(const hakm_tok *t);
