/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_tok: text into pieces the way each model learned it, Qwen's tags in text,
 * its text composed (NFC), and no byte lost. Each Qwen row is what Hugging
 * Face's tokenizers (0.21) cuts from the text with that model's regex (its Split
 * pre-tokenizer alone, before any NFC), each NFC row what its normalizer gives;
 * the trainer's rows are its own cut, which its models and the Spelaeum chain
 * were made with. */
#include "../src/bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
static void ck(int c, const char *w) { printf("  %s %s\n", c ? "ok  " : "FAIL", w); if (!c) fails++; }

static const struct { int rule; const char *text, *pieces; } CUTS[] = {
	{ TOK_QWEN2, "\n    return x;", "\n|   | return| x|;" },
	{ TOK_QWEN35, "\n    return x;", "\n|   | return| x|;" },
	{ TOK_QWEN2, "a  b   c    d", "a| | b|  | c|   | d" },
	{ TOK_QWEN35, "a  b   c    d", "a| | b|  | c|   | d" },
	{ TOK_QWEN2, "don't I'll we've 'S 'ſun ''s '''re 'still", "don|'t| I|'ll| we|'ve| '|S| '|ſun| ''|s| '''|re| '|still" },
	{ TOK_QWEN35, "don't I'll we've 'S 'ſun ''s '''re 'still", "don|'t| I|'ll| we|'ve| '|S| '|ſun| ''|s| '''|re| '|still" },
	{ TOK_QWEN2, "x86_64 v0.0.17 1,000,000 3.14", "x|8|6|_|6|4| v|0|.|0|.|1|7| |1|,|0|0|0|,|0|0|0| |3|.|1|4" },
	{ TOK_QWEN35, "x86_64 v0.0.17 1,000,000 3.14", "x|8|6|_|6|4| v|0|.|0|.|1|7| |1|,|0|0|0|,|0|0|0| |3|.|1|4" },
	{ TOK_QWEN2, "  \n  \n  x", "  \n  \n| | x" },
	{ TOK_QWEN35, "  \n  \n  x", "  \n  \n| | x" },
	{ TOK_QWEN2, "trail   \nnext", "trail|   \n|next" },
	{ TOK_QWEN35, "trail   \nnext", "trail|   \n|next" },
	{ TOK_QWEN2, "\t\tfoo(bar);", "\t|\tfoo|(bar|);" },
	{ TOK_QWEN35, "\t\tfoo(bar);", "\t|\tfoo|(bar|);" },
	{ TOK_QWEN2, "nbsp\302\240\302\240x", "nbsp|\302\240|\302\240x" },
	{ TOK_QWEN35, "nbsp\302\240\302\240x", "nbsp|\302\240|\302\240x" },
	{ TOK_QWEN2, "foo\343\200\200bar\342\200\250baz\302\205q", "foo|\343\200\200bar|\342\200\250baz|\302\205q" },
	{ TOK_QWEN35, "foo\343\200\200bar\342\200\250baz\302\205q", "foo|\343\200\200bar|\342\200\250baz|\302\205q" },
	{ TOK_QWEN2, "end   ", "end|   " },
	{ TOK_QWEN35, "end   ", "end|   " },
	{ TOK_QWEN2, "( 123 ) [a]", "(| |1|2|3| )| [|a|]" },
	{ TOK_QWEN35, "( 123 ) [a]", "(| |1|2|3| )| [|a|]" },
	{ TOK_QWEN2, "\r\n\r\n  x\r\ny", "\r\n\r\n| | x|\r\n|y" },
	{ TOK_QWEN35, "\r\n\r\n  x\r\ny", "\r\n\r\n| | x|\r\n|y" },
	{ TOK_QWEN2, "lone\rcr", "lone|\r|cr" },
	{ TOK_QWEN35, "lone\rcr", "lone|\r|cr" },
	{ TOK_QWEN2, "it’s ‘quoted’ “x”", "it|’s| ‘|quoted|’| “|x|”" },
	{ TOK_QWEN35, "it’s ‘quoted’ “x”", "it|’s| ‘|quoted|’| “|x|”" },
	{ TOK_QWEN2, "😀👍🏽 🇺🇸!", "😀👍🏽| 🇺🇸!" },
	{ TOK_QWEN35, "😀👍🏽 🇺🇸!", "😀👍🏽| 🇺🇸!" },
	{ TOK_QWEN2, "ह\340\244\277न\340\245\215द\340\245\200 म\340\245\207\340\244\202", "ह|\340\244\277न|\340\245\215द|\340\245\200| म|\340\245\207\340\244\202" },
	{ TOK_QWEN35, "ह\340\244\277न\340\245\215द\340\245\200 म\340\245\207\340\244\202", "ह\340\244\277न\340\245\215द\340\245\200| म\340\245\207\340\244\202" },
	{ TOK_QWEN2, "ภาษาไทย", "ภาษาไทย" },
	{ TOK_QWEN35, "ภาษาไทย", "ภาษาไทย" },
	{ TOK_QWEN2, "e\314\201 ő", "e|\314\201| ő" },
	{ TOK_QWEN35, "e\314\201 ő", "e\314\201| ő" },
	{ TOK_QWEN2, "x\034y \034 z", "x|\034y| \034| z" },
	{ TOK_QWEN35, "x\034y \034 z", "x|\034y| \034| z" },
	{ TOK_QWEN2, "中文，日本語。", "中文|，日本語|。" },
	{ TOK_QWEN35, "中文，日本語。", "中文|，日本語|。" },
	{ TOK_QWEN2, "²½Ⅻ٣", "²|½|Ⅻ|٣" },
	{ TOK_QWEN35, "²½Ⅻ٣", "²|½|Ⅻ|٣" },
	{ TOK_QWEN2, "a+=b->c::d", "a|+=|b|->|c|::|d" },
	{ TOK_QWEN35, "a+=b->c::d", "a|+=|b|->|c|::|d" },
	{ TOK_QWEN2, "  x", " | x" },
	{ TOK_QWEN35, "  x", " | x" },
	{ TOK_QWEN2, " !x", " !|x" },
	{ TOK_QWEN35, " !x", " !|x" },
	{ TOK_QWEN2, " 5", " |5" },
	{ TOK_QWEN35, " 5", " |5" },
	{ TOK_QWEN2, "'", "'" },
	{ TOK_QWEN35, "'", "'" },
	{ TOK_QWEN2, "\314\201x", "\314\201x" },
	{ TOK_QWEN35, "\314\201x", "\314\201x" },
	{ TOK_QWEN2, "?\314\201", "?\314\201" },
	{ TOK_QWEN35, "?\314\201", "?\314\201" },
	{ TOK_QWEN2, "a\342\200\215b", "a|\342\200\215b" },
	{ TOK_QWEN35, "a\342\200\215b", "a|\342\200\215b" },
	{ TOK_QWEN2, "Ω\315\205", "Ω|\315\205" },
	{ TOK_QWEN35, "Ω\315\205", "Ω\315\205" },
	{ TOK_QWEN2, "'s'S'ſ'T'RE'Ve'm'LL'd'x", "'s|'S|'ſ|'T|'RE|'Ve|'m|'LL|'d|'x" },
	{ TOK_QWEN35, "'s'S'ſ'T'RE'Ve'm'LL'd'x", "'s|'S|'ſ|'T|'RE|'Ve|'m|'LL|'d|'x" },
	{ TOK_SPACE, "\n    return x;", "\n| | | | return| x;" },
	{ TOK_SPACE, "a  b   c    d", "a| | b| | | c| | | | d" },
	{ TOK_SPACE, "don't I'll we've 'S 'ſun ''s '''re 'still", "don't| I'll| we've| 'S| 'ſun| ''s| '''re| 'still" },
};

/* Text as typed, and as Hugging Face's NFC (on Unicode 9.0's tables) gives it:
   what a Qwen model's ids are made from */
static const struct { const char *text, *nfc; } NFCS[] = {
	{ "cafe\314\201.txt", "caf\303\251.txt" },   /* a macOS file name: e and a combining acute */
	{ "\341\204\222\341\205\241\341\206\253\341\204\200\341\205\263\341\206\257", "\355\225\234\352\270\200" },   /* Hangul typed as letters */
	{ "\342\204\246 \342\204\252 \342\204\253", "\316\251 K \303\205" },   /* ohm, kelvin and angstrom signs: the letters */
	{ "\357\244\200\360\257\240\200\360\257\240\203", "\350\261\210\344\270\275\360\240\204\242" },   /* compatibility ideographs: the unified ones */
	{ "e\314\201\314\243 \303\251\314\243", "\341\272\271\314\201 \341\272\271\314\201" },   /* a mark of a lower class goes first, even out of a composed letter */
	{ "\340\245\230", "\340\244\225\340\244\274" },   /* a letter NFC keeps in parts */
	{ "a\315\204", "\303\244\314\201" },   /* a mark that is two marks */
	{ "a\314\243\314\202 a\314\202\314\202", "\341\272\255 \303\242\314\202" },   /* a mark joins past a lower class, not past its own */
	{ "a\341\267\266\314\201", "a\341\267\266\314\201" },   /* a mark newer than Unicode 9.0 is a starter there */
	{ "\360\221\244\265\360\221\244\260", "\360\221\244\265\360\221\244\260" },   /* nor composed where 13.0 made the pair one character */
	{ "\316\261\314\223\314\200\315\205 \341\275\261", "\341\276\202 \316\254" },   /* three marks into one Greek letter; oxia to tonos */
	{ "\343\201\213\343\202\231", "\343\201\214" },   /* kana and its voicing mark */
	{ "\357\254\254\360\235\205\240", "\327\251\326\274\327\201\360\235\205\230\360\235\205\245\360\235\205\256" },   /* text that grows: 2x, then 3x */
	{ "a>\314\270 naive na\303\257ve \344\270\255\346\226\207", "a\342\211\257 naive na\303\257ve \344\270\255\346\226\207" },   /* a sign and its overlay compose; composed text stays */
	/* hakm's own (text that is not UTF-8 never reaches Hugging Face): such a byte
	   passes as it is and stands between */
	{ "e\377\314\201 \303e\314\201", "e\377\314\201 \303\303\251" },
};

/* the cut of text under a rule, pieces joined by '|' into out; -1 if a piece is empty */
static int cut(int rule, const char *text, char *out, size_t max) {
	size_t len = strlen(text), w = 0;
	for (size_t i = 0; i < len;) {
		size_t e = tok_piece(rule, text, i, len);
		if (e <= i || e > len || w + (e - i) + 2 > max) return -1;
		if (i) out[w++] = '|';
		memcpy(out + w, text + i, e - i);
		w += e - i;
		i = e;
	}
	out[w] = 0;
	return 0;
}

/* A byte-level tokenizer with no merges, so an id is its byte; then two tags
   and a control token. The blob as hf2mlf.py writes it. */
static unsigned char *blob_new(size_t *len) {
	static const struct { int type; const char *s; } extra[] = { { 4, "<tool_call>" }, { 4, "</tool_call>" }, { 3, "<|im_start|>" } };
	unsigned char *b = malloc(16384), *p = b + 8;
	int n = 259, nm = 0;
	memcpy(b, &n, 4); memcpy(b + 4, &nm, 4);
	for (int i = 0, extra_cp = 256; i < n; i++) {
		unsigned char s[16]; int sl, type = 1;
		if (i < 256) {   /* GPT-2's byte -> code point map, as in bpe.c */
			int printable = (i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF);
			int cp = printable ? i : extra_cp++;
			if (cp < 0x80) { s[0] = (unsigned char)cp; sl = 1; }
			else { s[0] = (unsigned char)(0xC0 | cp >> 6); s[1] = (unsigned char)(0x80 | (cp & 0x3F)); sl = 2; }
		} else {
			type = extra[i - 256].type; sl = (int)strlen(extra[i - 256].s);
			memcpy(s, extra[i - 256].s, (size_t)sl);
		}
		*p++ = (unsigned char)type; memcpy(p, &sl, 4); p += 4; memcpy(p, s, (size_t)sl); p += sl;
	}
	*len = (size_t)(p - b);
	return b;
}

/* text's ids under the byte tokenizer (an id is its byte) are want's bytes */
static int ids_are(const hakm_tok *t, const char *text, const char *want) {
	int ids[256], k = tok_encode(t, text, ids, 256);
	if (k != (int)strlen(want)) return 0;
	for (int i = 0; i < k; i++) if (ids[i] != (unsigned char)want[i]) return 0;
	return 1;
}

static hakm_tok *tok_for(unsigned char *blob, size_t len, uint32_t arch) {
	hakm_model m;
	memset(&m, 0, sizeof m);
	m.tok = blob; m.map = blob; m.map_size = len; m.h.arch = arch;
	return tok_new(&m);
}

int main(void) {
	printf("test_tok\n");
	static const char *const RULE[] = { "the trainer's", "Qwen2's", "Qwen3.5's" };
	for (int rule = TOK_SPACE; rule <= TOK_QWEN35; rule++) {
		int rows = 0, good = 0;
		for (size_t r = 0; r < sizeof CUTS / sizeof CUTS[0]; r++) {
			if (CUTS[r].rule != rule) continue;
			char got[512];
			rows++;
			if (!cut(rule, CUTS[r].text, got, sizeof got) && !strcmp(got, CUTS[r].pieces)) good++;
			else printf("    %s rule: want [%s] got [%s]\n", RULE[rule], CUTS[r].pieces, got);
		}
		char what[160];
		snprintf(what, sizeof what, "%s rule cuts its %d texts as %s", RULE[rule], rows,
		         rule == TOK_SPACE ? "the trainer cut its text" : "Hugging Face cuts them");
		ck(rows > 0 && good == rows, what);
	}

	size_t blen;
	unsigned char *blob = blob_new(&blen);
	hakm_tok *q2 = tok_for(blob, blen, MLF2_ARCH_QWEN2), *q3 = tok_for(blob, blen, MLF2_ARCH_QWEN3),
	         *q35 = tok_for(blob, blen, MLF2_ARCH_QWEN35), *own = tok_for(blob, blen, MLF2_ARCH_HAKO);
	ck(q2 && q3 && q35 && own, "the byte tokenizer loads under qwen2, qwen3, qwen3.5 and the trainer's arch");
	if (!q2 || !q3 || !q35 || !own) return 1;

	/* Qwen3.5's tags in text are their ids, as Hugging Face finds them; Qwen2.5's
	   and Qwen3's stay pieces (bpe.c: hako-sho's bench fell with them as ids). A
	   control token stays text on every model, so a message cannot forge a turn */
	int ids[64], k35 = tok_encode(q35, "x<tool_call>y</tool_call>", ids, 64);
	ck(k35 == 4 && ids[0] == 'x' && ids[1] == 256 && ids[2] == 'y' && ids[3] == 257, "a qwen3.5 model's tags in text are their ids");
	int k2 = tok_encode(q2, "x<tool_call>y</tool_call>", ids, 64), k3 = tok_encode(q3, "<tool_call>", ids, 64);
	ck(k2 == 25 && k3 == 11 && ids[0] == '<', "a qwen2 or qwen3 model's tags stay pieces");
	int kc = tok_encode(q35, "<|im_start|>", ids, 64);
	ck(kc == 12 && ids[0] == '<', "its <|im_start|> in text stays text");
	int ko = tok_encode(own, "<tool_call>", ids, 64);
	ck(ko == 11, "a trainer-made model keeps its pieces");

	/* a Qwen model's text in NFC first, as Hugging Face composes it before the
	   cut; a tag found before, as there; a trainer-made model's as typed */
	int nrow = (int)(sizeof NFCS / sizeof NFCS[0]), good = 0;
	for (int r = 0; r < nrow; r++) {
		int g = ids_are(q2, NFCS[r].text, NFCS[r].nfc) && ids_are(q35, NFCS[r].text, NFCS[r].nfc);
		if (!g) printf("    NFC row %d: want [%s]\n", r, NFCS[r].nfc);
		good += g;
	}
	char stack[128] = "a", want[128] = "\303\241";   /* forty marks by class, the order within one kept */
	for (int i = 0; i < 20; i++) { strcat(stack, "\314\201\314\226"); strcat(want, "\314\226"); }
	for (int i = 0; i < 19; i++) strcat(want, "\314\201");
	ck(good == nrow && ids_are(q2, stack, want), "a qwen model's text is composed (NFC) as Hugging Face composes it");
	int kt = tok_encode(q35, "<tool_call>\314\270", ids, 64);
	ck(kt == 3 && ids[0] == 256 && ids[1] == 0314 && ids[2] == 0270, "a tag is found first: its > and an overlay stay apart");
	ck(ids_are(own, "cafe\314\201", "cafe\314\201"), "a trainer-made model's text stays as typed");

	/* nothing lost: a long unbroken run (a minified JSON line, a base64 blob) and
	   bytes that are not UTF-8, all back out of the ids */
	size_t tl = 5000 + 1 + 3000 + 12;
	char *text = malloc(tl + 1);
	memset(text, 'a', 5000); text[5000] = ' '; memset(text + 5001, '=', 3000);
	memcpy(text + 8001, "\xff\xfe\xc3( ok\xe2\x82\xac\xe2\x82", 12); text[8013] = 0;
	tl = strlen(text);
	int *big = malloc((tl + 16) * sizeof(int)), kb = tok_encode(q2, text, big, (int)tl + 16);
	char *back = malloc(tl + 1);
	size_t bl = 0;
	for (int i = 0; i < kb; i++) bl += (size_t)tok_decode_id(q2, big[i], back + bl, (int)(tl - bl));
	back[bl] = 0;
	ck(kb == (int)tl && bl == tl && !memcmp(back, text, tl), "every byte of a 5000-byte run and of broken UTF-8 comes back");
	int ks = tok_encode(own, text, big, (int)tl + 16);
	ck(ks == 2048 + 2048 + 8, "the trainer's rule still keeps 2048 bytes of a piece, as its text was cut");
	free(big); free(back); free(text);
	tok_free(q2); tok_free(q3); tok_free(q35); tok_free(own); free(blob);
	printf(fails ? "test_tok: %d FAILED\n" : "test_tok: all passed\n", fails);
	return fails ? 1 : 0;
}
