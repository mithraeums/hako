/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* kvcache.h — persist a KV-cache prefix to disk, so the next process skips
 * the prefill it already paid for.
 *
 * The agent's system prompt is ~2,200 tokens and identical every turn; the
 * resident --serve loop reuses it within a process, but a fresh process (every
 * agent launch) prefilled it again — the whole "warming the model" wait. This
 * writes the first n_prefix positions of every layer's K and V to
 * ~/.hako/cache/kv/<key>.kvc and reads them back when the same model sees the
 * same prefix tokens again.
 *
 * File = header + prefix token ids + K + V, each layer by layer and within a
 * layer kv head by kv head, n_prefix rows of head_dim a head (version 2; the
 * version 1 files, rows of kv_dim, are a miss). Only the used rows are
 * written, never the empty tail of max_seq, and the file is independent of
 * max_seq: it loads into any context that has room for n_prefix.
 *
 * A model with GDN layers (Qwen3.5) has K and V for its attention layers
 * only, and a GDN state cannot be cut back to a shorter prefix the way rows
 * can, so its file also carries states, each with its position and the
 * checkpoint slot it goes back in: a count (uint32), the positions and slots
 * (int32 pairs, oldest first), then each state's conv floats and S floats.
 * A prefix file holds the state at its end; the live file every checkpoint
 * and the live state. A load puts the checkpoints back and lands on the
 * latest state at or before what the request shares, as hakm_rewind would.
 * The header says how many floats a state has (0 without GDN layers: a model
 * without them writes the same file as before the states).
 *
 * The key names the model (size + mtime), the KV element type, the layout
 * (n_layers, kv_dim) and an FNV-1a hash of the prefix token ids. Everything in
 * the key is ALSO in the header and re-checked on load; the tokens are stored
 * and compared verbatim, so a hash collision cannot serve the wrong prefix. A
 * bad, short or foreign file is a miss, never a crash. */
#pragma once
#include "model.h"

/* Try to fill the cache with a stored prefix of toks[0..n). Returns the number
 * of positions restored (c->pos is set to it), or 0 on a miss. The caller then
 * prefills from that position. n is the split point (see kvc_prefix_len). A
 * model with GDN layers gets the state at n too, kept in checkpoint slot 0;
 * on a miss the context is reset. */
int kvc_load(hakm_ctx *c, const char *model_path, const int *toks, int n);

/* Store positions [0..n) of the live cache for toks[0..n). Returns 0 on
 * success, -1 if the cache could not be written (disk is optional). A model
 * with GDN layers needs the state at n, a checkpoint there or the live state
 * standing at n: without one nothing is written (-1). */
int kvc_save(const hakm_ctx *c, const char *model_path, const int *toks, int n);

/* The live conversation, for a process the OS may end between turns (an iOS
 * app in the background): one file per model, <key>.live.kvc, replaced by
 * each save. kvc_load_live restores the longest run of its tokens that
 * toks[0..n) starts with, so a conversation that went on, or went elsewhere
 * after the system message, still gets what it shares; the stored tokens are
 * checked against the header's hash. Returns the positions restored (c->pos
 * is set to it), 0 on a miss. kvc_save_live: 0 written, -1 not. A model with
 * GDN layers restores up to the latest state kept at or before what toks
 * shares, so it may restore less than that, and a request that parts before
 * every kept state is a miss. */
int kvc_load_live(hakm_ctx *c, const char *model_path, const int *toks, int n);
int kvc_save_live(const hakm_ctx *c, const char *model_path, const int *toks, int n);

/* Cache is bypassed when HAKM_KV_CACHE=0 is in the environment or
 * kvc_disable() was called (the --no-kv-cache flag). */
void kvc_disable(void);
int  kvc_enabled(void);

/* Path of the entry for this (model, prefix); for diagnostics. Returns 0 and
 * an empty string when no cache dir can be resolved. */
int kvc_path(char *out, size_t cap, const hakm_ctx *c, const char *model_path,
             const int *toks, int n);

/* Count (remove=0) or delete (remove=1) the cache entries that belong to the
 * model file with this size + mtime — the identity the entries are keyed on.
 * Returns the number of entries seen. Used by `hakm list` and `hakm rm`. */
/* Trim the cache directory to HAKM_KV_DIR_MAX_MB (default 1024, 0 = never),
   deleting oldest first. `keep` is a path that is never evicted; pass NULL to
   consider everything. Called automatically after a successful kvc_save. */
void kvc_evict(const char *keep);

int kvc_for_model(unsigned long long size, unsigned long long mtime, int remove);
