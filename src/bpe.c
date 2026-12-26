/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/*
 * bpe.c — Qwen2 byte-level BPE.
 *
 * Loads token strings + merge ranks from the MLF2 tokenizer blob (which carries
 * the GGUF gpt2 tokenizer verbatim). Implements GPT2 byte<->unicode mapping and
 * rank-greedy merging. Qwen models' text is composed (NFC) and split into
 * pieces by Qwen's own rule, trainer-made ones' by the trainer's (see bpe.h).
 */
#include "bpe.h"
#include "unicat.h"
#include "../include/mlf2.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── open-addressing string->int hash ─────────────────────────────────────── */
typedef struct { const char *key; int klen; int val; } hslot;
typedef struct { hslot *s; int cap; } hmap;

static uint64_t fnv(const char *p, int n) {
	uint64_t h = 1469598103934665603ULL;
	for (int i = 0; i < n; i++) { h ^= (unsigned char)p[i]; h *= 1099511628211ULL; }
	return h;
}
static void hm_init(hmap *m, int cap) {
	if (cap < 1) cap = 1;   /* a tokenizer with no merges: an empty map, never a modulo by zero */
	m->cap = cap; m->s = calloc(cap, sizeof(hslot));
	for (int i = 0; i < cap; i++) m->s[i].val = -1;
}
static void hm_put(hmap *m, const char *k, int klen, int val) {
	uint64_t i = fnv(k, klen) % m->cap;
	while (m->s[i].key) {
		if (m->s[i].klen == klen && !memcmp(m->s[i].key, k, klen)) { m->s[i].val = val; return; }
		i = (i + 1) % m->cap;
	}
	m->s[i].key = k; m->s[i].klen = klen; m->s[i].val = val;
}
static int hm_get(const hmap *m, const char *k, int klen) {
	uint64_t i = fnv(k, klen) % m->cap;
	while (m->s[i].key) {
		if (m->s[i].klen == klen && !memcmp(m->s[i].key, k, klen)) return m->s[i].val;
		i = (i + 1) % m->cap;
	}
	return -1;
}

/* ── tokenizer ────────────────────────────────────────────────────────────── */
struct hakm_tok {
	int n_tokens, n_merges;
	const char **tok_ptr;   /* token string starts (into mlf2 blob) */
	int         *tok_len;
	hmap vocab;             /* token string -> id */
	hmap merge;             /* "a b" -> rank */
	int  byte_enc[256];     /* byte -> mapped codepoint */
	int  cp2byte[512];      /* mapped codepoint -> byte (-1 if none) */
	int  eos;
	int  rule;              /* TOK_SPACE, TOK_QWEN2 or TOK_QWEN35: how text is cut into pieces */
	int  tag[16], n_tag;    /* qwen3.5: its tags (<tool_call>, <think>, ...) found in text */
};

static void build_byte_maps(hakm_tok *t) {
	for (int i = 0; i < 512; i++) t->cp2byte[i] = -1;
	int n = 0;
	for (int b = 0; b < 256; b++) {
		int printable = (b >= '!' && b <= '~') ||
		                (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
		int cp = printable ? b : (256 + n);
		if (!printable) n++;
		t->byte_enc[b] = cp;
		t->cp2byte[cp] = b;
	}
}

/* UTF-8 encode a codepoint into buf, return bytes. */
static int utf8_put(int cp, char *buf) {
	if (cp < 0x80) { buf[0] = (char)cp; return 1; }
	static const int lead[5] = { 0, 0, 0xC0, 0xE0, 0xF0 };
	int n = cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
	for (int k = n - 1; k > 0; k--, cp >>= 6) buf[k] = (char)(0x80 | (cp & 0x3F));
	buf[0] = (char)(lead[n] | cp);
	return n;
}
/* Decode one UTF-8 codepoint from p (<=2 bytes here), return codepoint, set *adv. */
static int utf8_get(const char *p, int *adv) {
	unsigned char c = (unsigned char)p[0];
	if (c < 0x80) { *adv = 1; return c; }
	*adv = 2; return ((c & 0x1F) << 6) | ((unsigned char)p[1] & 0x3F);
}

/* printable ASCII only: a token stored so is its own text (no byte mapping) */
static int plain(const unsigned char *p, int len) {
	for (int i = 0; i < len; i++) if (p[i] < '!' || p[i] > '~') return 0;
	return 1;
}

hakm_tok *tok_new(const hakm_model *m) {
	/* Every length comes from the file: bound each read by the end of the
	   mapping, so a corrupt or truncated tokenizer fails instead of walking off. */
	const unsigned char *p = m->tok;
	const unsigned char *end = (const unsigned char *)m->map + m->map_size;
	if (!p || p + 8 > end) goto corrupt0;
	hakm_tok *t = calloc(1, sizeof(*t));
	if (!t) return NULL;
	memcpy(&t->n_tokens, p, 4);
	memcpy(&t->n_merges, p + 4, 4);
	p += 8;
	if (t->n_tokens <= 0 || t->n_merges < 0 || t->n_tokens > (1 << 24) || t->n_merges > (1 << 24)) goto corrupt;
	/* Qwen's models read text as Hugging Face cuts it; a trainer-made model (and,
	   until one is checked, llama) as the trainer cut its text */
	t->rule = m->h.arch == MLF2_ARCH_QWEN35 ? TOK_QWEN35 :
	          m->h.arch == MLF2_ARCH_QWEN2 || m->h.arch == MLF2_ARCH_QWEN3 ? TOK_QWEN2 : TOK_SPACE;

	t->tok_ptr = malloc((size_t)t->n_tokens * sizeof(char *));
	t->tok_len = malloc((size_t)t->n_tokens * sizeof(int));
	if (!t->tok_ptr || !t->tok_len) goto corrupt;
	hm_init(&t->vocab, t->n_tokens * 2);
	for (int i = 0; i < t->n_tokens; i++) {
		/* record: u8 type, u32 len, bytes */
		if (end - p < 5) goto corrupt;
		int type = *p++;
		int len; memcpy(&len, p, 4); p += 4;
		if (len < 0 || end - p < len) goto corrupt;
		t->tok_ptr[i] = (const char *)p;
		t->tok_len[i] = len;
		hm_put(&t->vocab, (const char *)p, len, i);
		/* Qwen's tags as Hugging Face finds them in text: the user-defined
		   added tokens (TT_USER: <tool_call>, <tool_response>, <think> and
		   their ends), never a control token (<|im_start|>: text must not
		   forge a turn). The tool prompt names <tool_call> in the system
		   message, and Qwen3.5 calls no tool when it comes as plain pieces.
		   Qwen2.5 and Qwen3 keep them as pieces: as ids, hako-sho wrote every
		   call in hako's raw <write_file> form (its bench 11 of 43, 27 with
		   pieces, 12-23), so that waits on a prompt made for them */
		if (type == 4 && t->rule == TOK_QWEN35 && t->n_tag < 16 && len > 1 && p[0] == '<' && plain(p, len))
			t->tag[t->n_tag++] = i;
		p += len;
	}
	hm_init(&t->merge, t->n_merges * 2);
	for (int i = 0; i < t->n_merges; i++) {
		if (end - p < 4) goto corrupt;
		int len; memcpy(&len, p, 4); p += 4;
		if (len < 0 || end - p < len) goto corrupt;
		hm_put(&t->merge, (const char *)p, len, i);   /* rank = i */
		p += len;
	}
	build_byte_maps(t);
	t->eos = (int)m->h.eos_id;
	return t;
corrupt:
	tok_free(t);
corrupt0:
	fprintf(stderr, "hakm: corrupt tokenizer in the model file\n");
	return NULL;
}

void tok_free(hakm_tok *t) {
	if (!t) return;
	free(t->tok_ptr); free(t->tok_len);
	free(t->vocab.s); free(t->merge.s);
	free(t);
}

int tok_eos(const hakm_tok *t) { return t->eos; }

int tok_id(const hakm_tok *t, const char *literal) {
	return hm_get(&t->vocab, literal, (int)strlen(literal));
}

/*
 * BPE-merge one pretokenized piece. `work` holds the byte-encoded bytes of the
 * piece; off[]/len[] describe `n` symbols as spans into `work`. Because only
 * adjacent symbols are ever merged, their spans stay contiguous — a merge just
 * grows len[i] and drops entry i+1, no byte movement. Emits ids into out.
 */
static int bpe_piece(const hakm_tok *t, const char *work, int *off, int *len,
                     int n, int *out, int oi, int max) {
	char pair[2048];
	for (;;) {
		int best_rank = 0x7fffffff, best = -1;
		for (int i = 0; i + 1 < n; i++) {
			int a = len[i], b = len[i + 1];
			if (a + 1 + b > (int)sizeof(pair)) continue;
			memcpy(pair, work + off[i], a);
			pair[a] = ' ';
			memcpy(pair + a + 1, work + off[i + 1], b);
			int r = hm_get(&t->merge, pair, a + 1 + b);
			if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
		}
		if (best < 0) break;
		len[best] += len[best + 1];            /* spans are contiguous */
		for (int j = best + 1; j + 1 < n; j++) { off[j] = off[j + 1]; len[j] = len[j + 1]; }
		n--;
	}
	for (int i = 0; i < n; i++) {
		if (oi >= max) return -1;
		int id = hm_get(&t->vocab, work + off[i], len[i]);
		if (id < 0) return -1;        /* unknown symbol — shouldn't happen */
		out[oi++] = id;
	}
	return oi;
}

/* ── pieces ───────────────────────────────────────────────────────────────── */
/* The code point at s (n > 0 bytes left), its length in *len; a byte that
   starts no well-formed UTF-8 sequence is -1, one byte long. */
static int u8_next(const unsigned char *s, size_t n, int *len) {
	unsigned c = s[0];
	*len = 1;
	if (c < 0x80) return (int)c;
	int k = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 ? 2 : 0;
	if (!k || c > 0xF4 || (size_t)k > n) return -1;
	int cp = (int)(c & (0x3Fu >> (k - 1)));
	for (int j = 1; j < k; j++) {
		if ((s[j] & 0xC0) != 0x80) return -1;
		cp = cp << 6 | (s[j] & 0x3F);
	}
	if ((k == 3 && cp < 0x800) || (k == 4 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp <= 0xDFFF))
		return -1;
	*len = k;
	return cp;
}

/* A code point's class (unicat.h) under a rule: Qwen3.5's counts marks as
   letters, Qwen2's as other. */
static int uc_class(int cp, int rule) {
	if (cp < 0x80) {
		if (cp < 0) return UC_O;
		if ((cp | 0x20) >= 'a' && (cp | 0x20) <= 'z') return UC_L;
		if (cp >= '0' && cp <= '9') return UC_N;
		return cp == ' ' || (cp >= '\t' && cp <= '\r') ? UC_S : UC_O;
	}
	int c = UC_O;
	for (int lo = 0, hi = (int)(sizeof uc_ranges / sizeof uc_ranges[0]) - 1; lo <= hi;) {
		int mid = (lo + hi) / 2;
		if ((uint32_t)cp < uc_ranges[mid][0]) hi = mid - 1;
		else if ((uint32_t)cp > uc_ranges[mid][1] >> 2) lo = mid + 1;
		else { c = (int)(uc_ranges[mid][1] & 3); break; }
	}
	return c == UC_M ? (rule == TOK_QWEN35 ? UC_L : UC_O) : c;
}

typedef struct { int cp, cls, len; } uch;
static uch uc_at(const unsigned char *s, size_t i, size_t n, int rule) {
	uch u;
	u.cp = u8_next(s + i, n - i, &u.len);
	u.cls = uc_class(u.cp, rule);
	return u;
}
/* the end of the run of class k that starts at s[i] */
static size_t uc_run(const unsigned char *s, size_t i, size_t n, int rule, int k) {
	for (uch u; i < n && (u = uc_at(s, i, n, rule)).cls == k;) i += (size_t)u.len;
	return i;
}

/* After an apostrophe, s[i..] starting s t re ve m ll d in any case (ſ folds
   to s): the length of that ending, else 0. */
static size_t contraction(const unsigned char *s, size_t i, size_t n) {
	static const char *const end[] = { "s", "t", "re", "ve", "m", "ll", "d" };
	for (int k = 0; k < 7; k++) {
		size_t j = i;
		const char *e = end[k];
		for (; *e; e++) {
			if (j < n && (s[j] | 0x20) == *e) j++;
			else if (*e == 's' && j + 1 < n && s[j] == 0xC5 && s[j + 1] == 0xBF) j += 2;   /* U+017F */
			else break;
		}
		if (!*e) return j - i;
	}
	return 0;
}

/* The end of the piece that starts at s[i] under Qwen's rule, the regex
     (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
   taking the first alternative that matches there, as Hugging Face does.
   Qwen3.5's regex puts \p{M} beside each \p{L}, which uc_class does. */
static size_t piece_qwen(const unsigned char *s, size_t i, size_t n, int rule) {
	uch a = uc_at(s, i, n, rule);
	size_t j = i + (size_t)a.len, k;
	int nl = a.cp == '\r' || a.cp == '\n';
	if (a.cp == '\'' && (k = contraction(s, j, n))) return j + k;
	if (a.cls == UC_L) return uc_run(s, i, n, rule, UC_L);
	if (a.cls != UC_N && !nl && j < n && uc_at(s, j, n, rule).cls == UC_L) return uc_run(s, j, n, rule, UC_L);
	if (a.cls == UC_N) return j;
	if (a.cls == UC_O || (a.cp == ' ' && j < n && uc_at(s, j, n, rule).cls == UC_O)) {
		size_t e = uc_run(s, a.cls == UC_O ? i : j, n, rule, UC_O);
		while (e < n && (s[e] == '\r' || s[e] == '\n')) e++;
		return e;
	}
	/* white space: through its last CR or LF; else all of it at the end of the
	   text; else all but its last character, which goes with what follows;
	   else the one character */
	size_t e = i, last = i, past_nl = 0;
	for (uch u; e < n && (u = uc_at(s, e, n, rule)).cls == UC_S;) {
		last = e;
		e += (size_t)u.len;
		if (u.cp == '\r' || u.cp == '\n') past_nl = e;
	}
	if (past_nl) return past_nl;
	return e == n || last == i ? e : last;
}

size_t tok_piece(int rule, const char *text, size_t i, size_t len) {
	const unsigned char *s = (const unsigned char *)text;
	if (rule != TOK_SPACE) return piece_qwen(s, i, len, rule);
	if (s[i] == ' ') i++;                   /* one leading space, then up to the next */
	while (i < len && s[i] != ' ') i++;
	return i;
}

/* ── NFC ──────────────────────────────────────────────────────────────────────
   Hugging Face composes a Qwen model's text before cutting it (each Qwen
   tokenizer's normalizer: NFC, on Unicode 9.0's tables, unicat.h): every
   character into its canonical parts, the marks after a base in class order,
   then composed back. So "e" and a combining acute, as a macOS file name can
   carry them, reach the model as the "é" it learned. */

#define NFC_NRUNS (int)(sizeof uc_nfd_runs / sizeof uc_nfd_runs[0])
#define NFC_RAW   0x200000   /* a byte that starts no UTF-8: kept as it is, a starter that composes with nothing */

static int uc_ccc_of(int cp) {
	if (cp < 0x300) return 0;
	for (int lo = 0, hi = (int)(sizeof uc_ccc / sizeof uc_ccc[0]) - 1; lo <= hi;) {
		int mid = (lo + hi) / 2, first = (int)(uc_ccc[mid] & 0x1FFFF);
		if (cp < first) hi = mid - 1;
		else if (cp > first + (int)(uc_ccc[mid] >> 17 & 0x7F)) lo = mid + 1;
		else return (int)(uc_ccc[mid] >> 24);
	}
	return 0;
}

/* The run of uc_nfd_runs that holds code point v (by 0) or entry v (by 18):
   the last one starting at or before it. */
static int nfd_run(int v, int by) {
	int lo = 0, hi = NFC_NRUNS - 1;
	while (lo < hi) {
		int mid = (lo + hi + 1) / 2;
		if ((int)(uc_nfd_runs[mid] >> by & (by ? 0xFFF : 0x3FFFF)) <= v) lo = mid;
		else hi = mid - 1;
	}
	return lo;
}

/* cp's entry in uc_nfd, -1 if it has no canonical parts */
static int nfd_entry(int cp) {
	if (cp < (int)(uc_nfd_runs[0] & 0x3FFFF)) return -1;
	int r = nfd_run(cp, 0), k = (int)(uc_nfd_runs[r] >> 18) + cp - (int)(uc_nfd_runs[r] & 0x3FFFF);
	int end = r + 1 < NFC_NRUNS ? (int)(uc_nfd_runs[r + 1] >> 18) : (int)(sizeof uc_nfd / sizeof uc_nfd[0]);
	return k < end ? k : -1;
}

/* the character a and b compose into, -1 if none */
static int nfc_pair(int a, int b) {
	if (b < 0x300) return -1;
	if (b >= 0x1161 && b <= 0x1175)   /* Hangul: a leading consonant and a vowel */
		return a >= 0x1100 && a <= 0x1112 ? 0xAC00 + ((a - 0x1100) * 21 + b - 0x1161) * 28 : -1;
	if (b >= 0x11A8 && b <= 0x11C2)   /* that syllable and a trailing consonant */
		return a >= 0xAC00 && a <= 0xD7A3 && (a - 0xAC00) % 28 == 0 ? a + b - 0x11A7 : -1;
	int s = 0;
	for (int lo = 1, hi = (int)(sizeof uc_nfd_b / sizeof uc_nfd_b[0]) - 1; lo <= hi && !s;) {
		int mid = (lo + hi) / 2;
		if ((int)uc_nfd_b[mid] < b) lo = mid + 1; else if ((int)uc_nfd_b[mid] > b) hi = mid - 1; else s = mid;
	}
	uint32_t key = (uint32_t)a << 7 | (uint32_t)s;
	for (int lo = 0, hi = (int)(sizeof uc_nfc / sizeof uc_nfc[0]) - 1; s && lo <= hi;) {
		int mid = (lo + hi) / 2, k = uc_nfc[mid];
		uint32_t e = uc_nfd[k], at = (e & 0x3FFFF) << 7 | (e >> 18 & 0x7F);
		if (at < key) lo = mid + 1;
		else if (at > key) hi = mid - 1;
		else { int r = nfd_run(k, 18); return (int)(uc_nfd_runs[r] & 0x3FFFF) + k - (int)(uc_nfd_runs[r] >> 18); }
	}
	return -1;
}

/* cp in all its canonical parts onto o[n..], each with its class << 24; the new n */
static size_t nfd_put(uint32_t *o, size_t n, int cp) {
	int k = nfd_entry(cp);
	if (k < 0) { o[n] = (uint32_t)cp | (uint32_t)uc_ccc_of(cp) << 24; return n + 1; }
	n = nfd_put(o, n, (int)(uc_nfd[k] & 0x3FFFF));
	int s = (int)(uc_nfd[k] >> 18 & 0x7F);
	return s ? nfd_put(o, n, (int)uc_nfd_b[s]) : n;
}

/* a run of marks into class order, the order within a class kept */
static void marks_sort(uint32_t *m, size_t n) {
	uint32_t *t = n > 32 ? malloc(n * sizeof *t) : NULL;
	if (!t) {   /* a short run (or no memory): insertion */
		for (size_t i = 1; i < n; i++) {
			uint32_t v = m[i];
			size_t j = i;
			for (; j && m[j - 1] >> 24 > v >> 24; j--) m[j] = m[j - 1];
			m[j] = v;
		}
		return;
	}
	size_t at[257] = { 0 };   /* a long one (a page of stacked marks) by counting, not n squared */
	for (size_t i = 0; i < n; i++) at[(m[i] >> 24) + 1]++;
	for (int c = 1; c < 257; c++) at[c] += at[c - 1];
	for (size_t i = 0; i < n; i++) t[at[m[i] >> 24]++] = m[i];
	memcpy(m, t, n * sizeof *m);
	free(t);
}

/* text[0..len) in NFC: *out a new buffer of *n bytes, or NULL when no byte
   leads a code point from U+0300 up (then nothing changes); -1 out of memory.
   Bytes that are not UTF-8 pass as they are. */
static int nfc(const unsigned char *s, size_t len, char **out, size_t *n) {
	size_t k = 0, w = 0, st = 0;
	*out = NULL;
	while (k < len && s[k] < 0xCC) k++;
	if (k == len) return 0;
	/* at most 3 code points from 2 bytes (U+01D5), 3x the bytes (U+1D1C0) */
	uint32_t *c = malloc((len + len / 2 + 2) * sizeof *c);
	char *o = malloc(3 * len + 1);
	if (!c || !o) { free(c); free(o); return -1; }
	k = 0;
	for (size_t i = 0; i < len;) {
		int l, cp = u8_next(s + i, len - i, &l);
		if (cp < 0) c[k++] = NFC_RAW | s[i];
		else k = nfd_put(c, k, cp);
		i += (size_t)l;
	}
	for (size_t a = 0, b; a < k; a = b + 1) {
		for (b = a; b < k && c[b] >> 24; b++) {}
		if (b - a > 1) marks_sort(c + a, b - a);
	}
	/* composed back: a mark joins the last starter unless a starter or a mark of
	   its class or higher stands between; a starter joins it only right after */
	int last = -1, x;   /* the class of the last one kept since that starter; -1 before any */
	for (size_t r = 0; r < k; r++) {
		int cp = (int)(c[r] & 0xFFFFFF), cc = (int)(c[r] >> 24);
		if (last >= 0 && (last == 0 || last < cc) && (x = nfc_pair((int)c[st], cp)) >= 0) { c[st] = (uint32_t)x; continue; }
		if (!cc) st = w;
		if (!cc || last >= 0) last = cc;
		c[w++] = c[r];
	}
	*n = 0;
	for (size_t r = 0; r < w; r++) {
		int cp = (int)(c[r] & 0xFFFFFF);
		if (cp >= NFC_RAW) o[(*n)++] = (char)(cp & 0xFF);
		else *n += (size_t)utf8_put(cp, o + *n);
	}
	free(c);
	*out = o;
	return 0;
}

/* Encode text[0..len) (no tags in it), cut into pieces, into out from oi; the new oi, -1 past max. */
static int encode_cut(const hakm_tok *t, const char *text, size_t len, int *out, int oi, int max) {
	const unsigned char *s = (const unsigned char *)text;
	for (size_t i = 0; i < len;) {
		size_t a = i;
		i = tok_piece(t->rule, text, i, len);
		/* A piece past 2048 bytes goes in parts of 2048, none of it lost (Hugging
		   Face may cut the token at a part's edge otherwise). The trainer's rule
		   keeps the first 2048, as the trainer cut its text. */
		size_t stop = t->rule == TOK_SPACE && i - a > 2048 ? a + 2048 : i;
		while (a < stop) {
			size_t b = stop - a > 2048 ? a + 2048 : stop;
			/* each byte one initial symbol: 1-2 bytes of mapped-codepoint UTF-8 */
			char work[4096]; int off[2048], ln[2048], n = 0, w = 0;
			for (; a < b; a++, n++) {
				off[n] = w;
				ln[n] = utf8_put(t->byte_enc[s[a]], work + w);
				w += ln[n];
			}
			if ((oi = bpe_piece(t, work, off, ln, n, out, oi, max)) < 0) return -1;
		}
	}
	return oi;
}

/* encode_cut, a Qwen model's text in NFC first */
static int encode_span(const hakm_tok *t, const char *text, size_t len, int *out, int oi, int max) {
	char *nf = NULL;
	size_t nl = 0;
	if (t->rule != TOK_SPACE && nfc((const unsigned char *)text, len, &nf, &nl) < 0) return -1;
	oi = encode_cut(t, nf ? nf : text, nf ? nl : len, out, oi, max);
	free(nf);
	return oi;
}

int tok_encode(const hakm_tok *t, const char *text, int *out, int max) {
	size_t len = strlen(text), a = 0, i = 0;
	int oi = 0;
	while (t->n_tag && i < len) {
		int hit = -1;
		if (text[i] == '<')
			for (int k = 0; k < t->n_tag; k++) {
				int id = t->tag[k], l = t->tok_len[id];
				if ((size_t)l <= len - i && !memcmp(text + i, t->tok_ptr[id], (size_t)l) &&
				    (hit < 0 || l > t->tok_len[hit])) hit = id;
			}
		if (hit < 0) { i++; continue; }
		if ((oi = encode_span(t, text + a, i - a, out, oi, max)) < 0 || oi >= max) return -1;
		out[oi++] = hit;
		i += (size_t)t->tok_len[hit];
		a = i;
	}
	return encode_span(t, text + a, len - a, out, oi, max);
}

int tok_decode_id(const hakm_tok *t, int id, char *out, int max) {
	if (id < 0 || id >= t->n_tokens) return 0;
	const char *p = t->tok_ptr[id];
	int len = t->tok_len[id], w = 0;
	for (int k = 0; k < len; ) {
		int adv; int cp = utf8_get(p + k, &adv); k += adv;
		int b = (cp < 512) ? t->cp2byte[cp] : -1;
		if (b >= 0 && w < max) out[w++] = (char)b;
	}
	return w;
}
