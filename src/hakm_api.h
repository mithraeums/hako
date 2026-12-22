/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* hakm_api.h — the engine as a library.
 *
 * One header to run the hako engine inside another program, with no
 * subprocess, socket or server: link libhakm.a (the engine objects and
 * hakm_api) and open a session. The weights stay resident in it, and so does
 * the KV cache with the tokens behind it, so a request that repeats the last
 * one's start (the system prompt, earlier turns) prefills only what is new.
 *
 * Two ways in, both running the same turn:
 *   hakm_serve  the wire hakm --serve speaks to the hako agent, on any two
 *               streams: a host that cannot spawn hakm (an iOS app) gives the
 *               agent the same engine over its own transport
 *   hakm_chat   one turn from a message list, the reply through a callback
 * hakm --serve itself is hakm_serve on stdin and stdout.
 */
#pragma once
#include <stdint.h>
#include <stdio.h>

typedef struct hakm_session hakm_session;

/* One chat message. role is "system" | "user" | "assistant". */
typedef struct {
	const char *role;
	const char *content;
} hakm_msg;

/* Sampling / decode controls. hakm_params_default fills them; override after. */
typedef struct {
	int      n_new;   /* max new tokens for the reply (default 512) */
	float    temp;    /* temperature; 0 => greedy (default 0.7) */
	float    top_p;   /* nucleus; 0 => off (default 0.9) */
	int      top_k;   /* top-k; 0 => off (default 40) */
	uint64_t seed;    /* rng seed; 0 => time-seeded */
	float    rep_penalty; /* repetition penalty; <=1 => off (default off) */
	int      rep_window;  /* recent tokens penalized (default 64) */
	int      think;   /* 1 lets a qwen3 model reason first; 0 (default) hands
	                     it an empty <think> block, its non-thinking mode.
	                     qwen3.5 gets its <think> opened (it would close it at
	                     once), and the reply starts "<think>\n" as qwen3's does */
} hakm_params;

void hakm_params_default(hakm_params *p);

/* Open a resident session over an MLF2 weight file. max_seq caps the context
 * window (KV cache). Returns NULL on load failure. One session runs one turn
 * at a time: give each thread that serves its own session. */
hakm_session *hakm_session_open(const char *mlf2_path, int max_seq);
void          hakm_session_close(hakm_session *s);

/* Model info for banners / discovery. Safe to call after open. */
const char *hakm_session_arch(const hakm_session *s);   /* e.g. "qwen2" */
/* How the model calls a tool, from its chat template: "qwen-xml" (Qwen3.5),
 * "qwen-json" (Qwen2.5, Qwen3), "unset" (the file does not say) or "unknown"
 * (newer than this engine). What `hakm MODEL --info` prints as tools=, for a
 * host that links the engine and has no --info to run. */
const char *hakm_session_tools(const hakm_session *s);
int         hakm_session_ctxlen(const hakm_session *s);  /* max_seq */

/* Stop the turn in flight, hakm_serve's or hakm_chat's: a prefill ends after
 * the chunk it is in, a reply before its next token. The reply so far is
 * kept, and so is the cache, so the next request resumes from it. Safe from
 * another thread and from a signal handler. A stop that lands between turns
 * is dropped when the next turn starts. */
void hakm_session_stop(hakm_session *s);

/* Keep the conversation for the next process: the session's KV cache and the
 * tokens behind it, one file per model in the disk cache dir (see
 * hakm_serve), replaced by each save. The first turn of a later session
 * restores as much of it as its request starts with, so a host the OS ends
 * between turns (an iOS app in the background) comes back without the long
 * prefill. About 36 KB a token for a 3B model, ~150 MB at 4096, written once
 * a save. A model with GDN layers (Qwen3.5) adds its kept states, up to five
 * (20 MB each on the 0.8B and the 2B, 53 MB on the 4B and the 9B), and comes
 * back to the latest one its request shares. Safe from another thread: it
 * waits for a turn in flight to end, and hakm_session_stop first ends that
 * sooner. Never call it from emit.
 * Returns 0 when written, -1 when nothing was cached or the write failed. */
int hakm_session_save(hakm_session *s);

/* Read the weights back into memory. They are mapped from the file, and a
 * phone takes pages it thinks are idle while the user reads or types, so the
 * next turn first waits for storage (seconds there). Call it when that wait
 * can hide behind the user: after open, when the app comes to the front,
 * when the input gets focus. It changes nothing and takes no lock, so it is
 * safe from any thread and during a turn; never during hakm_session_close.
 * Pages that stayed cost almost nothing to walk. It reads on four threads,
 * three of them its own (on Apple systems at the caller's QoS), since storage
 * serves several reads at once: 1.9 GB in about 1.6 s on an iPhone 12 Pro Max.
 * Returns 0, -1 for no session. */
int hakm_session_warm(hakm_session *s);

/* The version of the wire below, said by `hakm --version` ("hakm vX wire N").
 * Bump it only for a change an older hako would misread: a new frame it does
 * not know, a field that means something else. A field an older hakm ignores
 * (temp_millis and stream came that way) keeps the number. hako reads it to
 * name a mismatch, where before it saw only "no local engine answered"
 * (HKM_WIRE in hako.c, and no version at all counts as 1). A bump ships
 * with a hako release that knows it. */
#define HAKM_WIRE 1

/* Serve the hako agent's wire, requests from `in` and replies to `out`,
 * until `in` ends or a frame desyncs. Request:
 *   "N [n_new [temp_millis [stream]]]\n"   then N x ( role\n len\n <len bytes> )
 * every request the whole conversation. Reply on `out`:
 *   T <len>\n <len bytes>   one per token as sampled, when stream is 1
 *   R <len>\n <len bytes>   the reply
 *   E <len>\n <len bytes>   an error (the conversation is over the context;
 *                           the cache was reset)
 * A reply ends at eos, n_new (else p->n_new), a stop, a closed </tool_call>
 * or </write_file> (the agent runs it and comes back), or a loop: one span
 * three times running is cut to its first copy, in the reply and the cache.
 * The T frames already showed the copies; R is the reply. temp_millis sets
 * the temperature from that request on (the agent sends 0 for tool turns).
 * Stats go to stderr, one line a turn. A system message that opens the
 * conversation is kept on disk too ($HAKO_HOME/cache/kv, else
 * ~/.hako/cache/kv; HAKM_KV_CACHE=0 turns it off), so the next process
 * starts with it. p = NULL takes the defaults.
 * Returns 0 when `in` ended, -1 on a desynced frame or a model without
 * ChatML tokens. */
int hakm_serve(hakm_session *s, FILE *in, FILE *out, const hakm_params *p);

/* Run one chat turn over the full message list: the caller owns the history
 * and sends all of it each call, as on the wire, and the session reuses what
 * its cache already holds. `emit` gets the reply in UTF-8 pieces as they
 * decode; a non-zero return ends the reply after that piece. emit may be
 * NULL. The reply ends as hakm_serve's does.
 *
 * Returns the tokens in the reply (>=0), or -1 on error (over the context:
 * the cache is reset). */
int hakm_chat(hakm_session *s, const hakm_msg *msgs, int n_msgs,
              const hakm_params *p,
              int (*emit)(const char *chunk, int len, void *ud), void *ud);
