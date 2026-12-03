/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/*
 * hakm — hako native inference CLI.  No ollama, no llama.cpp.
 *
 *   hakm <model> [opts] [PROMPT...]     model = id | org/id | path/to.mlf2
 *   hakm list                            installed models (~/.hako/models)
 *   hakm pull <id|org/id>                fetch from huggingface.co (resumable)
 *   hakm rm <id>                         remove a model + its KV cache entries
 *
 * Modes:
 *   PROMPT given, --raw   : raw text completion of PROMPT
 *   PROMPT given          : single ChatML turn (system optional via --sys)
 *   no PROMPT             : interactive multi-turn chat REPL (KV cache reused)
 *
 * Options:
 *   -n N        max new tokens per reply (default 128)
 *   -t F        temperature (default 0.7; 0 = greedy)
 *   -p F        top-p nucleus (default 0.9)
 *   -k N        top-k (default 40)
 *   -s N        rng seed (default time)
 *   --sys TEXT  system prompt (chat modes)
 *   --raw       raw completion instead of ChatML
 *   --info      print model info and exit
 *   --chat-stdin   one-shot: read a framed conversation from stdin, render
 *                  ChatML, print ONLY the reply to stdout (stats to stderr).
 *                  Wire for the hako agent's subprocess transport. Frame:
 *                    N\n                      (message count)
 *                    role\n len\n <len bytes>  (repeated N times)
 *   --serve     resident: serve framed conversations from stdin in a loop,
 *                  reusing the KV cache across requests (prefix-matched, only
 *                  the unseen tail is prefilled). Request = chat-stdin frame
 *                  with an optional per-request token cap: "N [n_new]\n" then
 *                  N x ( role\n len\n <len bytes> ). Response on stdout:
 *                    R <len>\n <len bytes>   (assistant reply)
 *                    E <len>\n <len bytes>   (error; KV cache was reset)
 *                  Exits on EOF / desynced frame. Stats land on stderr.
 *                  SIGUSR1 stops the turn in flight (prefill or decode): the
 *                  R carries what was generated so far (empty mid-prefill),
 *                  the process and its KV cache stay, and the next request
 *                  picks up from the matching prefix. A signal that lands
 *                  between turns is dropped when the next request arrives.
 *                  A reply that loops (one span three times in a row) is cut
 *                  back to one copy and ends there.
 *   --ctx N     context window in tokens (default 2048)
 *   --no-kv-cache  do not read or write the on-disk KV prefix
 *                  (~/.hako/cache/kv; HAKM_KV_CACHE=0 does the same)
 */
#include "../src/model.h"
#include "../src/kvcache.h"
#include "../src/models.h"
#include "../src/bpe.h"
#include "../src/sample.h"
#include "../src/quant.h"
#include "../src/plat.h"

#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

static double wall(void) {
	struct timeval t; gettimeofday(&t, NULL);
	return (double)t.tv_sec + (double)t.tv_usec * 1e-6;
}

/* Read the weights in while the user is still typing. --serve is started by the
   agent at launch and the first request lands seconds later; without this the
   first turn pays the whole 1.8GB page-in itself (measured 8s on this box with
   a cold page cache, 0s when warm). Pure prefetch: no state, safe to abandon. */
static void *prefault_thread(void *arg) {
	hakm_ctx *c = arg;
	double t0 = wall();
	size_t n = mlf2_prefault(&c->model);
	if (getenv("HAKM_DEBUG_PREFAULT"))
		fprintf(stderr, "[dbg: prefaulted %.0fMB in %.2fs]\n", n / 1048576.0, wall() - t0);
	return NULL;
}

/* append BPE-encoded text to buf at *n; returns 0 ok, -1 overflow. */
static int push_text(const hakm_tok *tk, const char *s, int *buf, int *n, int max) {
	int got = tok_encode(tk, s, buf + *n, max - *n);
	if (got < 0) return -1;
	*n += got;
	return 0;
}
static int push_id(int id, int *buf, int *n, int max) {
	if (id < 0 || *n >= max) return -1;
	buf[(*n)++] = id;
	return 0;
}

/* Perplexity over a text file: windows of `win` tokens, each scored on its
 * second half so every scored token has at least win/2 of context (the usual
 * convention, so numbers compare with other tools at the same window). The
 * point is comparing files of ONE model (bf16 vs q8_0 vs q4_k): the tokenizer's
 * simplified pretokenizer is the same for all of them. */
static int run_ppl(hakm_ctx *c, const hakm_tok *tk, const char *file, int win, int chunks) {
	FILE *f = fopen(file, "rb");
	if (!f) { fprintf(stderr, "hakm: cannot read %s\n", file); return 1; }
	fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
	char *text = malloc((size_t)sz + 1);
	int *toks = malloc(((size_t)sz + 16) * sizeof(int));
	if (!text || !toks || fread(text, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(text); free(toks); return 1; }
	fclose(f); text[sz] = 0;
	int n = tok_encode(tk, text, toks, (int)sz + 16);
	free(text);
	int have = n / win;
	if (chunks <= 0 || chunks > have) chunks = have;
	if (chunks < 1) { fprintf(stderr, "hakm: %s is %d tokens, shorter than one %d-token window\n", file, n, win); free(toks); return 1; }
	double nll = 0, t0 = wall();
	long scored = 0, bytes = 0;
	for (int k = 0; k < chunks; k++) {
		hakm_reset(c);
		double s = hakm_score_batch(c, toks + (size_t)k * win, win, win / 2 - 1);
		if (s < 0) { fprintf(stderr, "hakm: scoring failed\n"); free(toks); return 1; }
		nll += s; scored += win - win / 2;
		char b[256];   /* the bytes scored: bits per byte compares models with different tokenizers */
		for (int i = win / 2; i < win; i++) bytes += tok_decode_id(tk, toks[(size_t)k * win + i], b, sizeof b);
		fprintf(stderr, "\r  chunk %d/%d  ppl %.4f  (%.0f tok/s)", k + 1, chunks, exp(nll / scored), (double)(k + 1) * win / (wall() - t0));
	}
	fprintf(stderr, "\n");
	printf("ppl %.4f over %ld tokens (%d windows of %d), %.4f bits per byte\n",
	       exp(nll / scored), scored, chunks, win, nll / log(2.0) / (double)bytes);
	free(toks);
	return 0;
}

/* --serve's stop: set by SIGUSR1, read between prefill chunks and before each
 * sampled token. Only --serve installs the handler. Windows has no SIGUSR1, so
 * there the caller still stops a turn by ending the process. */
static volatile sig_atomic_t g_stop = 0;
#if defined(SIGUSR1) && !defined(_WIN32)
static void on_stop(int s) { (void)s; g_stop = 1; }
#endif

/* Feed tokens through the model in batched chunks; return last logits.
 * Batched prefill streams each weight row once per chunk instead of once per
 * token (HAKM_BATCH overrides the chunk size; decode stays token-at-a-time).
 * A stop ends it between chunks; c->pos says how far it got. */
static const float *feed(hakm_ctx *c, const int *toks, int n) {
	static int B = 0;
	if (!B) {
		const char *e = getenv("HAKM_BATCH");
		B = (e && atoi(e) > 0) ? atoi(e) : 16;
	}
	const float *lg = NULL;
	for (int i = 0; i < n && c->pos < c->max_seq && !g_stop; ) {
		int chunk = n - i < B ? n - i : B;
		const float *t = hakm_forward_batch(c, toks + i, chunk);
		if (!t) break;
		lg = t;
		i += chunk;
	}
	return lg;
}

/* Sample + stream a reply from the given starting logits. Stops on eos or cap.
 * Returns tokens actually generated (callers report HONEST tok/s — counting
 * the requested cap inflated the rate ~4x whenever eos came early). */
static int generate(hakm_ctx *c, hakm_tok *tk, sampler *sp,
                    const float *logits, int n_new) {
	char buf[16];
	int g = 0;
	sampler_reset_hist(sp);
	for (; g < n_new && c->pos < c->max_seq; g++) {
		int id = sample_token(sp, c->logits, c->vocab);
		(void)logits;
		if (id == tok_eos(tk)) break;
		int w = tok_decode_id(tk, id, buf, sizeof(buf));
		fwrite(buf, 1, w, stdout); fflush(stdout);
		hakm_forward(c, id);
	}
	putchar('\n'); fflush(stdout);   /* before the stats line, which goes to unbuffered stderr */
	return g;
}

/* One-shot prefill+decode with HONEST split timing. The combined (n+gen)/wall
 * figure hid a slow decode behind a fast prefill (or vice-versa); report the
 * prefill and decode rates separately, like the --serve path already does. */
static void run_oneshot(hakm_ctx *c, hakm_tok *tk, sampler *sp,
                        const int *buf, int n, int n_new) {
	double t0 = wall();
	const float *lg = feed(c, buf, n);
	double t1 = wall();
	int gen = generate(c, tk, sp, lg, n_new);
	double t2 = wall();
	double pt = t1 - t0, dt = t2 - t1;
	fprintf(stderr,
	        "[%.1fs wall: %d prefilled (%.1fs, %.2f tok/s) + %d generated (%.1fs, %.2f tok/s)]\n",
	        t2 - t0, n, pt, pt > 0 ? n / pt : 0.0,
	        gen, dt, dt > 0 ? gen / dt : 0.0);
}

/* Text after the open assistant header. A model whose vocab has <think> (qwen3)
 * reasons before answering unless the block is given to it already empty; that
 * is its own template's non-thinking mode. --think leaves it to the model. */
static int g_think_open = -1, g_think_close = -1;

/* Build a ChatML turn into buf: [im_start]role\n{text}[im_end]\n , optionally
 * leaving the assistant header open for generation. */
static int chatml_turn(const hakm_tok *tk, int im_start, int im_end,
                       const char *role, const char *text, int open,
                       int *buf, int *n, int max) {
	if (push_id(im_start, buf, n, max)) return -1;
	if (push_text(tk, role, buf, n, max)) return -1;
	if (push_text(tk, "\n", buf, n, max)) return -1;
	if (text && push_text(tk, text, buf, n, max)) return -1;
	if (open && g_think_open >= 0 &&
	    (push_id(g_think_open, buf, n, max) || push_text(tk, "\n\n", buf, n, max) ||
	     push_id(g_think_close, buf, n, max) || push_text(tk, "\n\n", buf, n, max))) return -1;
	if (!open) {
		if (push_id(im_end, buf, n, max)) return -1;
		if (push_text(tk, "\n", buf, n, max)) return -1;
	}
	return 0;
}

#ifndef HAKM_VERSION
#define HAKM_VERSION "0.0.11"
#endif

/* the x86-64-v3 builds check first, and say so on an older CPU rather than
   die on the first AVX2 instruction (an installer tries this build, then falls
   back). cpuid itself, since not every toolchain links __builtin_cpu_supports */
#if defined(__x86_64__) && defined(__AVX2__)
#include <cpuid.h>
static int cpu_avx2_fma(void) {
	unsigned a, b, c, d, lo, hi;
	if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
	if (!(c & (1u << 12)) || !(c & (1u << 27))) return 0;      /* FMA, OSXSAVE */
	__asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
	if ((lo & 6) != 6) return 0;                               /* the OS keeps YMM */
	if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
	return (b >> 5) & 1;                                       /* AVX2 */
}
#endif

int main(int argc, char **argv) {
	plat_init();
#if defined(__x86_64__) && defined(__AVX2__)
	if (!cpu_avx2_fma()) {
		fprintf(stderr, "hakm: this build needs AVX2 and FMA, which this CPU lacks: install the plain x86_64 build\n");
		return 1;
	}
#endif
	if (argc >= 2 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-v"))) {
		printf("hakm v%s (build %s %s)\n", HAKM_VERSION, __DATE__, __TIME__);
		return 0;
	}
	/* --help used to be taken as a model path: "open: No such file or directory". */
	if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
		FILE *o = argc < 2 ? stderr : stdout;
		fprintf(o,
			"hakm v%s — the hako engine. Usually started by hako; run it directly to test a model.\n\n"
			"  hakm list                 models in ~/.hako/models\n"
			"  hakm pull <id>            download one (hako-sho, hako-koi)\n"
			"  hakm rm <id>              remove one\n"
			"  hakm quantize <model> <out> <type>   rewrite at q4_k (the q4_k_m mix), q6_k, q8_0, f16 or f32\n"
			"  hakm <model> [PROMPT]     one completion (model = id, org/id or a .mlf2 path)\n\n"
			"options: -n N tokens  -t F temperature  -p F top-p  -k N top-k  -s N seed\n"
			"         --rep F --rep-window N   repetition penalty\n"
			"         --sys TEXT  --raw  --think  --info  --chat-stdin  --serve  --no-kv-cache\n"
			"         --ppl FILE [--chunks N] [--ctx N]   perplexity (windows of 512 unless --ctx)\n"
			"env:     HAKM_THREADS  HAKM_KV_DIR_MAX_MB (cache budget, 0 = unbounded)  HAKM_PREFAULT=0|1\n",
			HAKM_VERSION);
		return argc < 2 ? 1 : 0;
	}
	if (argc >= 2 && !strcmp(argv[1], "list")) return hakm_list() >= 0 ? 0 : 1;
	if (argc >= 2 && !strcmp(argv[1], "quantize")) {
		if (argc != 5) { fprintf(stderr, "usage: %s quantize <model> <out.mlf2> q4_k|q6_k|q8_0|f16|f32\n", argv[0]); return 1; }
		char in[4096];
		if (hakm_resolve(argv[2], in, sizeof in) != 0) { fprintf(stderr, "hakm: bad model id '%s'\n", argv[2]); return 1; }
		return hakm_quantize(in, argv[3], argv[4]) == 0 ? 0 : 1;
	}
	if (argc >= 2 && (!strcmp(argv[1], "pull") || !strcmp(argv[1], "rm"))) {
		if (argc < 3) { fprintf(stderr, "usage: %s %s <id>\n", argv[0], argv[1]); return 1; }
		int rc = 0;
		for (int i = 2; i < argc; i++)
			rc |= (argv[1][0] == 'p' ? hakm_pull(argv[i]) : hakm_rm(argv[i])) != 0;
		return rc;
	}
	char resolved[1400];
	if (hakm_resolve(argv[1], resolved, sizeof(resolved)) != 0) {
		fprintf(stderr, "hakm: bad model id '%s'\n", argv[1]); return 1;
	}
	const char *path = resolved, *sys = NULL, *ppl = NULL;
	int ctx_set = 0, chunks = 8;
	int n_new = 128, top_k = 40, info = 0, raw = 0, chat_stdin = 0, serve = 0, dbg = 0, think = 0;
	int max_seq = 2048;
	float temp = 0.7f, top_p = 0.9f, rep = 1.0f;
	int rep_win = 64;
	uint64_t seed = (uint64_t)time(NULL);
	char prompt[8192] = {0};

	for (int i = 2; i < argc; i++) {
		if      (!strcmp(argv[i], "-n") && i + 1 < argc) n_new = atoi(argv[++i]);
		else if (!strcmp(argv[i], "-t") && i + 1 < argc) temp  = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "-k") && i + 1 < argc) top_k = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--rep") && i + 1 < argc) rep = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--rep-window") && i + 1 < argc) rep_win = atoi(argv[++i]);
		else if (!strcmp(argv[i], "-s") && i + 1 < argc) seed  = strtoull(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--sys") && i + 1 < argc) sys = argv[++i];
		else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) { max_seq = atoi(argv[++i]); ctx_set = 1; }
		else if (!strcmp(argv[i], "--ppl") && i + 1 < argc) ppl = argv[++i];
		else if (!strcmp(argv[i], "--chunks") && i + 1 < argc) chunks = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--raw"))  raw = 1;
		else if (!strcmp(argv[i], "--think")) think = 1;
		else if (!strcmp(argv[i], "--chat-stdin")) chat_stdin = 1;
		else if (!strcmp(argv[i], "--serve")) serve = 1;
		else if (!strcmp(argv[i], "--info")) info = 1;
		else if (!strcmp(argv[i], "--no-kv-cache")) kvc_disable();
		else if (!strcmp(argv[i], "--debug")) dbg = 1;
		else { if (prompt[0]) strncat(prompt, " ", sizeof(prompt) - strlen(prompt) - 1);
		       strncat(prompt, argv[i], sizeof(prompt) - strlen(prompt) - 1); }
	}

	if (ppl && !ctx_set) max_seq = 512;
	if (max_seq <= 0) max_seq = 2048;
	double t_start = wall();
	hakm_ctx *c = hakm_ctx_new(path, max_seq);
	if (!c) {
		fprintf(stderr, "hakm: failed to load %s\n", path);
		if (strcmp(path, argv[1])) fprintf(stderr, "  (resolved from '%s' — `hakm pull %s` to install it, `hakm list` to see what is)\n", argv[1], argv[1]);
		return 1;
	}
	double t_ctx = wall();

	/* Total parameter count = sum of element counts over every tensor in the
	   directory (product of its dims). Reported in billions like the model name. */
	double params = 0.0;
	for (uint32_t t = 0; t < c->model.h.n_tensors; t++) {
		const mlf2_tensor *w = &c->model.tensors[t];
		double ne = 1.0;
		for (uint32_t dd = 0; dd < w->n_dims; dd++) ne *= (double)w->dims[dd];
		params += ne;
	}

	fprintf(stderr,
	        "hakm: hako engine · arch %s · %.2f%s params · %d layers · "
	        "d_model %d · heads %d/%d (GQA) · ffn %d · vocab %d · ctx %d · rope_theta %.0f\n",
	        mlf2_arch_name(c->model.h.arch), params >= 1e9 ? params / 1e9 : params / 1e6,
	        params >= 1e9 ? "B" : "M", c->n_layers, c->d_model, c->n_heads, c->n_kv_heads,
	        c->ffn_dim, c->vocab, max_seq, (double)c->rope_theta);
	if (c->n_experts) fprintf(stderr, "hakm: experts %d per layer · %d per token\n", c->n_experts, c->n_used);
	if (info) { hakm_ctx_free(c); return 0; }

	hakm_tok *tk = tok_new(&c->model);
	if (!tk) { hakm_ctx_free(c); return 1; }
	double t_tok = wall();
	if (dbg) fprintf(stderr, "[dbg: ctx_new %.3fs (mmap + %.0fMB KV alloc) · tok_new %.3fs]\n",
	                 t_ctx - t_start,
	                 2.0 * c->n_layers * max_seq * c->kv_dim * sizeof(hakm_kv_t) / 1048576.0,
	                 t_tok - t_ctx);
	sampler sp; sampler_init(&sp, temp, top_p, top_k, seed);
	sampler_set_rep(&sp, rep, rep_win);
	int im_start = tok_id(tk, "<|im_start|>");
	int im_end   = tok_id(tk, "<|im_end|>");
	if (!think && tok_id(tk, "<think>") >= 0 && tok_id(tk, "</think>") >= 0) {
		g_think_open = tok_id(tk, "<think>"); g_think_close = tok_id(tk, "</think>");
	}
	int chat_ok  = (im_start >= 0 && im_end >= 0);

	if (ppl) { int rc = run_ppl(c, tk, ppl, max_seq, chunks); tok_free(tk); hakm_ctx_free(c); return rc; }

	int *buf = malloc(max_seq * sizeof(int));

	/* ── raw completion ── */
	if (raw && prompt[0]) {
		int n = 0;
		if (push_text(tk, prompt, buf, &n, max_seq)) { fprintf(stderr, "encode failed\n"); return 1; }
		fputs(prompt, stdout); fflush(stdout);
		run_oneshot(c, tk, &sp, buf, n, n_new);
		goto done;
	}

	if (!chat_ok) { fprintf(stderr, "hakm: no ChatML special tokens; use --raw\n"); goto done; }

	/* ── resident serve loop (persistent agent transport, KV cache reused) ──
	   Same frame as --chat-stdin, repeated until EOF, with an optional
	   per-request token cap on the header line ("N n_new\n"). Each request is
	   the FULL conversation; we prefix-match its rendered tokens against what
	   is already in the KV cache and prefill only the unseen tail — the system
	   prompt and prior turns cost nothing after the first request. Reply is
	   length-prefixed ("R <len>\n<bytes>"); errors use "E".

	   A 4th header field asks for streaming: each token then ships as it is
	   sampled ("T <len>\n<bytes>") and the usual "R" still follows with the
	   whole reply, so the caller's parsing is unchanged and a caller that does
	   not ask sees exactly the old protocol. */
	if (serve) {
		pthread_t pf;
		/* Prefaulting pulls the WHOLE model into resident memory to make the
		   first turn fast. That is a good trade on a desktop and a fatal one
		   on a 32-bit phone: a ~1.9GB model plus a few hundred MB of f32 KV
		   does not fit in a 32-bit address space, and the process is killed
		   partway through the first prefill with no message of its own — which
		   is exactly what iSh did. Off by default where a pointer is 4 bytes;
		   HAKM_PREFAULT=1 forces it back on, =0 forces it off anywhere. */
		const char *pfe = getenv("HAKM_PREFAULT");
		int pf_want = (sizeof(void *) > 4);
		if (pfe && *pfe == '0') pf_want = 0;
		if (pfe && *pfe == '1') pf_want = 1;
		int pf_on = pf_want && pthread_create(&pf, NULL, prefault_thread, c) == 0;
		int *kv_toks = malloc(max_seq * sizeof(int));
		int kv_n = 0;	/* tokens whose KV entries are valid; == c->pos between requests */
		/* The on-disk prefix is the SYSTEM message: identical on every turn of
		   every session for one agent build, and the bulk of a cold prefill.
		   Anything after it changes per session, so it is not worth a file.
		   Loaded once per process (the first request that has no in-process
		   cache), saved once per process (the first time it was prefilled). */
		int kvc_saved = 0;
#if defined(SIGUSR1) && !defined(_WIN32)
		/* SA_RESTART: a stop that lands while we wait for the next request
		   must not turn the blocked read into an EOF. A blocked signal mask
		   survives exec, and a parent that forks from a thread with SIGUSR1
		   blocked (hako 0.4.5 did) would leave every stop pending forever:
		   unblock it here. The compute pool starts later from this thread,
		   so its workers inherit the open mask too. */
		struct sigaction sa;
		memset(&sa, 0, sizeof sa);
		sa.sa_handler = on_stop;
		sa.sa_flags = SA_RESTART;
		sigemptyset(&sa.sa_mask);
		sigaction(SIGUSR1, &sa, NULL);
		sigset_t us;
		sigemptyset(&us);
		sigaddset(&us, SIGUSR1);
		pthread_sigmask(SIG_UNBLOCK, &us, NULL);
#endif
		char hdr[64];
		while (kv_toks && fgets(hdr, sizeof(hdr), stdin)) {
			/* a stop aimed at the last turn (it finished first) is stale now */
			g_stop = 0;
			int nmsgs = 0, req_new = 0, mt = -1, want_stream = 0;
			if (sscanf(hdr, "%d %d %d %d", &nmsgs, &req_new, &mt, &want_stream) < 1 || nmsgs <= 0) break;
			if (req_new <= 0 || req_new > 65536) req_new = n_new;
			/* Optional 3rd header field = per-request temperature in millis
			   (mt/1000). The agent sends 0 on tool turns to force greedy
			   sampling — same prompt → same tool call, every time. Absent (mt<0,
			   old frames / --chat-stdin) leaves the CLI -t default untouched. */
			if (mt >= 0) sp.temp = mt / 1000.0f;

			int n = 0, overflow = 0, sync_lost = 0, sys_end = 0;
			for (int i = 0; i < nmsgs; i++) {
				char role[64];
				if (!fgets(role, sizeof(role), stdin)) { sync_lost = 1; break; }
				size_t rl = strlen(role); while (rl && (role[rl-1] == '\n' || role[rl-1] == '\r')) role[--rl] = 0;
				if (!fgets(hdr, sizeof(hdr), stdin)) { sync_lost = 1; break; }
				long clen = atol(hdr);
				if (clen < 0) clen = 0;
				char *content = malloc((size_t)clen + 1);
				if (!content) { sync_lost = 1; break; }
				size_t got = clen ? fread(content, 1, (size_t)clen, stdin) : 0;
				content[got] = 0;
				if (got != (size_t)clen) { free(content); sync_lost = 1; break; }
				/* keep consuming the frame even after overflow so the stream stays synced */
				if (!overflow && chatml_turn(tk, im_start, im_end, role, content, 0, buf, &n, max_seq))
					overflow = 1;
				if (i == 0 && !overflow && !strcmp(role, "system")) sys_end = n;
				free(content);
			}
			if (sync_lost) break;
			if (!overflow && chatml_turn(tk, im_start, im_end, "assistant", NULL, 1, buf, &n, max_seq))
				overflow = 1;
			if (overflow) {
				const char *msg = "conversation exceeds context window — trim history or raise --ctx";
				printf("E %lu\n", (unsigned long)strlen(msg)); fwrite(msg, 1, strlen(msg), stdout); fflush(stdout);
				hakm_reset(c); kv_n = 0;
				continue;
			}

			/* Prefix match, then roll the cache back to the divergence point.
			   Clamp to n-1 so at least the last token is fed — generation needs
			   its logits fresh. */
			double t0 = wall();
			if (dbg) fprintf(stderr, "[dbg: request arrived %.3fs after start]\n", t0 - t_start);
			int from_disk = 0;
			if (kv_n == 0 && sys_end > 0 && sys_end < n && kvc_enabled()) {
				from_disk = kvc_load(c, path, buf, sys_end);
				if (from_disk) { memcpy(kv_toks, buf, (size_t)from_disk * sizeof(int)); kv_n = from_disk; kvc_saved = 1; }
				fprintf(stderr, from_disk ? "[kvc: hit — %d tokens restored (%.2fs)]\n"
				                          : "[kvc: miss — %d tokens will be prefilled]\n",
				        from_disk ? from_disk : sys_end, wall() - t0);
			}
			int p = 0;
			while (p < kv_n && p < n - 1 && kv_toks[p] == buf[p]) p++;
			c->pos = p;
			int prefix_fresh = (sys_end > 0 && p < sys_end && sys_end < n);
			for (int i = p; i < n; i++) kv_toks[i] = buf[i];
			feed(c, buf + p, n - p);   /* batched prefill of the unseen tail */
			/* c->pos, not n: a stop (or a failed chunk) leaves the tail part
			   fed, and the next request's prefix match resumes from there */
			kv_n = c->pos;
			int stopped = g_stop, looped = 0, fed = (kv_n == n);
			double t1 = wall();

			/* Generate into a buffer; the reply ships length-prefixed in one piece.
			   Nothing to sample from if the prefill did not finish. */
			size_t ocap = 4096, olen = 0;
			char *out = malloc(ocap);
			int gen = 0;
			char piece[16];
			sampler_reset_hist(&sp);
			while (out && fed && gen < req_new && c->pos < c->max_seq) {
				if (g_stop) { stopped = 1; break; }
				int id = sample_token(&sp, c->logits, c->vocab);
				if (id == tok_eos(tk)) break;
				int w = tok_decode_id(tk, id, piece, sizeof(piece));
				if (olen + (size_t)w >= ocap) {
					char *t = realloc(out, ocap * 2);
					if (!t) break;
					out = t; ocap *= 2;
				}
				memcpy(out + olen, piece, (size_t)w); olen += (size_t)w;
				if (want_stream && w > 0) {
					/* One frame per token: the caller is a terminal waiting to
					   show it, and a token is already the natural unit. */
					printf("T %d\n", w);
					fwrite(piece, 1, (size_t)w, stdout);
					fflush(stdout);
				}
				hakm_forward(c, id);
				kv_toks[kv_n++] = id;	/* keep kv_toks == fed tokens; kv_n tracks c->pos */
				gen++;
				/* A greedy loop (the same list lines over and over) runs to the
				   cap. Keep one copy, drop the rest from the reply AND the cache,
				   so the next turn's history matches and never shows the model
				   its own loop. The streamed T frames already showed the extra
				   copies; the R is the reply. */
				int keep = 0, lp = sample_loop_tail(kv_toks + n, gen, &keep);
				if (lp) {
					for (int k = n + keep; k < kv_n; k++)
						olen -= (size_t)tok_decode_id(tk, kv_toks[k], piece, sizeof(piece));
					kv_n = n + keep; c->pos = kv_n; gen = keep; looped = lp;
					break;
				}
				/* Stop the moment a tool call closes. The agent's Qwen dialect is
				   one <tool_call>…</tool_call> per turn: emit it, hand off, wait
				   for the observation. Stopping here means a call can never be
				   truncated mid-JSON by req_new, and no wasted "now run it in
				   your terminal" epilogue burns tokens after the call.
				   </write_file> is the raw-body file-write channel (no JSON
				   escaping of the file content) — same one-shot, hand-off rule. */
				if ((olen >= 12 && memcmp(out + olen - 12, "</tool_call>",  12) == 0) ||
				    (olen >= 13 && memcmp(out + olen - 13, "</write_file>", 13) == 0)) break;
			}
			printf("R %lu\n", (unsigned long)olen);   /* not %zu: MinGW gcc checks printf as Microsoft's */
			if (out) fwrite(out, 1, olen, stdout);
			fflush(stdout);
			free(out);
			double t2 = wall();
			fprintf(stderr, "[serve: %d cached + %d prefilled (%.1fs) + %d generated (%.1fs, %.2f tok/s)]\n",
			        p, kv_n - gen - p, t1 - t0, gen, t2 - t1, gen > 0 ? gen / (t2 - t1) : 0.0);
			if (stopped && !fed) fprintf(stderr, "[serve: stopped mid-prefill, %d of %d tokens in the cache]\n", kv_n, n);
			else if (stopped)    fprintf(stderr, "[serve: stopped after %d generated]\n", gen);
			if (looped) fprintf(stderr, "[serve: reply looped on a %d-token span; cut to one copy]\n", looped);
			/* After the reply is on the wire, so nobody waits on the write.
			   Only a prefix that was fed whole is worth a file. */
			if (!kvc_saved && prefix_fresh && kv_n >= sys_end && kvc_enabled()) {
				kvc_saved = 1;
				double ts = wall();
				int rc = kvc_save(c, path, kv_toks, sys_end);
				fprintf(stderr, rc == 0 ? "[kvc: saved %d-token prefix (%.2fs)]\n"
				                        : "[kvc: could not save %d-token prefix (%.2fs)]\n",
				        sys_end, wall() - ts);
			}
		}
		if (pf_on) pthread_join(pf, NULL);
		free(kv_toks);
		goto done;
	}

	/* ── one-shot framed conversation from stdin (agent subprocess wire) ──
	   Frame: "N\n" then N × ( "role\n" "len\n" <len bytes> ). Reply → stdout
	   only; the agent reads stdout, stats land on stderr. */
	if (chat_stdin) {
		char hdr[64];
		if (!fgets(hdr, sizeof(hdr), stdin)) { fprintf(stderr, "hakm: empty stdin\n"); goto done; }
		int nmsgs = atoi(hdr);
		if (nmsgs <= 0) { fprintf(stderr, "hakm: no messages\n"); goto done; }

		int n = 0, overflow = 0;
		for (int i = 0; i < nmsgs; i++) {
			char role[64];
			if (!fgets(role, sizeof(role), stdin)) { fprintf(stderr, "hakm: short frame (role)\n"); goto done; }
			size_t rl = strlen(role); while (rl && (role[rl-1] == '\n' || role[rl-1] == '\r')) role[--rl] = 0;

			if (!fgets(hdr, sizeof(hdr), stdin)) { fprintf(stderr, "hakm: short frame (len)\n"); goto done; }
			long clen = atol(hdr);
			if (clen < 0) clen = 0;

			char *content = malloc((size_t)clen + 1);
			if (!content) { fprintf(stderr, "hakm: oom\n"); goto done; }
			size_t got = clen ? fread(content, 1, (size_t)clen, stdin) : 0;
			content[got] = 0;

			if (chatml_turn(tk, im_start, im_end, role, content, 0, buf, &n, max_seq)) overflow = 1;
			free(content);
			if (overflow) break;   /* ran past ctx — generate from what fit */
		}
		if (chatml_turn(tk, im_start, im_end, "assistant", NULL, 1, buf, &n, max_seq)) {
			fprintf(stderr, "hakm: prompt over ctx budget\n"); goto done;
		}
		if (overflow) fprintf(stderr, "hakm: conversation truncated to ctx %d\n", max_seq);

		run_oneshot(c, tk, &sp, buf, n, n_new);
		goto done;
	}

	/* ── single-shot chat ── */
	if (prompt[0]) {
		int n = 0;
		if (sys) chatml_turn(tk, im_start, im_end, "system", sys, 0, buf, &n, max_seq);
		chatml_turn(tk, im_start, im_end, "user", prompt, 0, buf, &n, max_seq);
		chatml_turn(tk, im_start, im_end, "assistant", NULL, 1, buf, &n, max_seq);
		run_oneshot(c, tk, &sp, buf, n, n_new);
		goto done;
	}

	/* ── interactive multi-turn REPL (KV cache reused across turns) ── */
	fprintf(stderr, "hakm chat — multi-turn, ctx %d. blank line or EOF to quit.\n", max_seq);
	int first = 1;
	char line[8192];
	for (;;) {
		fputs("\n> ", stderr);
		if (!fgets(line, sizeof(line), stdin)) break;
		size_t L = strlen(line);
		if (L && line[L - 1] == '\n') line[--L] = 0;
		if (L == 0) break;

		int n = 0;
		if (first && sys) chatml_turn(tk, im_start, im_end, "system", sys, 0, buf, &n, max_seq);
		first = 0;
		chatml_turn(tk, im_start, im_end, "user", line, 0, buf, &n, max_seq);
		chatml_turn(tk, im_start, im_end, "assistant", NULL, 1, buf, &n, max_seq);

		if (c->pos + n >= max_seq) { fprintf(stderr, "[context full — restarting]\n"); hakm_reset(c); first = 1; }
		const float *lg = feed(c, buf, n);
		generate(c, tk, &sp, lg, n_new);
	}

done:
	free(buf);
	tok_free(tk);
	hakm_ctx_free(c);
	return 0;
}
