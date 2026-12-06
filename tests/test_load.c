/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* test_load.c — the loader must refuse a damaged model file, never crash on it.
   A download cut short keeps a valid header; that used to be a SIGSEGV. And
   mlf2_prefault, the warm call, must bring in every page of the mapping. */
#include "../src/loader.h"
#include "../src/bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tmpdir.h"
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static int fails = 0;
static void ck(int c, const char *w) { printf("  %s %s\n", c ? "ok  " : "FAIL", w); if (!c) fails++; }

#ifndef _WIN32
/* pages of a mapping in memory, or -1 where mincore will not say */
static long in_core(const void *base, size_t size, size_t pg) {
	size_t n = (size + pg - 1) / pg;
	unsigned char *v = malloc(n);
	long in = -1;
	if (v && mincore((void *)base, size, (void *)v) == 0) {
		in = 0;
		for (size_t i = 0; i < n; i++) in += v[i] & 1;
	}
	free(v);
	return in;
}

/* The warm call reads four spans on threads of its own: every page has to
   come in, a short last one too, and nothing past the end may be touched.
   MADV_RANDOM keeps the kernel from reading ahead around a touch, so a page
   the spans skip stays out. The file's pages are dropped from the cache first
   (fadvise where there is one, an invalidating msync on macOS); a system that
   keeps them anyway (tmpfs) skips the case. */
static void prefault_case(const char *p, size_t size) {
	size_t pg = (size_t)sysconf(_SC_PAGESIZE);
	char what[96];
	unsigned char *buf = calloc(1, size);
	int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0600);
	int wrote = buf && fd >= 0 && write(fd, buf, size) == (ssize_t)size && fsync(fd) == 0;
	free(buf);
	if (fd >= 0) close(fd);
	snprintf(what, sizeof what, "a %zu-byte file to warm is written", size);
	if (!wrote) { ck(0, what); return; }
	fd = open(p, O_RDONLY);
	if (fd < 0) { ck(0, what); return; }
#ifdef POSIX_FADV_DONTNEED
	posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
	void *sh = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
	if (sh != MAP_FAILED) { msync(sh, size, MS_INVALIDATE); munmap(sh, size); }
	hakm_model m;
	memset(&m, 0, sizeof m);
	m.map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (m.map == MAP_FAILED) { ck(0, "the file maps"); return; }
	m.map_size = size;
	posix_madvise(m.map, size, POSIX_MADV_RANDOM);
	long n = (long)((size + pg - 1) / pg), before = in_core(m.map, size, pg);
	if (before < 0 || before > n / 2) {
		printf("  skip warming %zu bytes: this system keeps the file's pages\n", size);
	} else {
		snprintf(what, sizeof what, "warm reads all %ld pages of %zu bytes (%ld were in)", n, size, before);
		ck(mlf2_prefault(&m) == size && in_core(m.map, size, pg) == n, what);
	}
	munmap(m.map, size);
}
#endif

/* header + one tensor + a tokenizer blob, with the tensor's data at `data_end` */
static void write_model(const char *path, uint64_t tensor_bytes, int32_t n_tokens, int32_t tok_len) {
	mlf2_header h; memset(&h, 0, sizeof h);
	memcpy(h.magic, MLF2_MAGIC, 4);
	h.version = MLF2_VERSION; h.n_tensors = 1;
	h.tensors_off = sizeof h;
	h.tokenizer_off = sizeof h + sizeof(mlf2_tensor);
	h.data_off = 512;
	mlf2_tensor t; memset(&t, 0, sizeof t);
	snprintf(t.name, sizeof t.name, "token_embd.weight");
	t.n_dims = 1; t.dims[0] = tensor_bytes; t.nbytes = tensor_bytes;
	unsigned char buf[600]; memset(buf, 0, sizeof buf);
	memcpy(buf, &h, sizeof h);
	memcpy(buf + h.tensors_off, &t, sizeof t);
	unsigned char *k = buf + h.tokenizer_off;
	int32_t nm = 0;
	memcpy(k, &n_tokens, 4); memcpy(k + 4, &nm, 4);
	k[8] = 1; memcpy(k + 9, &tok_len, 4); memcpy(k + 13, "a", 1);
	FILE *f = fopen(path, "wb"); fwrite(buf, 1, sizeof buf, f); fclose(f);   /* data: bytes 512..599 */
}

int main(void) {
	const char *p = tmp_path("hakm-test-load.mlf2");
	hakm_model m;

	write_model(p, 64, 1, 1);
	ck(mlf2_open(p, &m) == 0, "a complete file opens");
	hakm_tok *t = tok_new(&m);
	ck(t != NULL, "and its tokenizer loads");
	tok_free(t); mlf2_close(&m);

	write_model(p, 1u << 30, 1, 1);
	ck(mlf2_open(p, &m) != 0, "a tensor past the end of the file is refused (truncated download)");

	write_model(p, UINT64_MAX - 100, 1, 1);
	ck(mlf2_open(p, &m) != 0, "an offset+size that overflows is refused");

	write_model(p, 64, 1, 1 << 30);
	ck(mlf2_open(p, &m) == 0, "header fine, tokenizer hostile");
	ck(tok_new(&m) == NULL, "a token length past the end is refused, not read");
	mlf2_close(&m);

	write_model(p, 64, -5, 1);
	mlf2_open(p, &m);
	ck(tok_new(&m) == NULL, "a negative token count is refused");
	mlf2_close(&m);

#ifndef _WIN32
	size_t pg = (size_t)sysconf(_SC_PAGESIZE);
	prefault_case(p, 1);
	prefault_case(p, 8 * pg);
	prefault_case(p, 37 * pg + 123);
#endif

	remove(p);
	printf(fails ? "test_load: %d FAILED\n" : "test_load: all passed\n", fails);
	return fails ? 1 : 0;
}
