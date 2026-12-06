/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* loader.c — MLF2 mmap + tensor directory. */
#include "loader.h"
#ifdef HAKM_GPU
#include "gpu.h"
#endif

#include <errno.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "plat.h"

int mlf2_open(const char *path, hakm_model *m) {
	memset(m, 0, sizeof(*m));

	size_t size = 0;
	void *base = plat_map(path, &size);
	if (!base) return -1;

	if (size < sizeof(mlf2_header)) {
		fprintf(stderr, "hakm: file too small\n");
		plat_unmap(base, size); return -1;
	}
	memcpy(&m->h, base, sizeof(mlf2_header));

	if (memcmp(m->h.magic, MLF2_MAGIC, 4) != 0) {
		fprintf(stderr, "hakm: bad magic (not MLF2)\n");
		plat_unmap(base, size); return -1;
	}
	if (m->h.version != MLF2_VERSION) {
		fprintf(stderr, "hakm: unsupported MLF2 version %u\n", m->h.version);
		plat_unmap(base, size); return -1;
	}
	/* 64-bit, overflow-safe: on a 32-bit build n_tensors * sizeof wrapped. */
	uint64_t fsz = (uint64_t)size;
	uint64_t dir_bytes = (uint64_t)m->h.n_tensors * sizeof(mlf2_tensor);
	if (m->h.tensors_off > fsz || dir_bytes > fsz - m->h.tensors_off ||
	    m->h.data_off > fsz || m->h.tokenizer_off > fsz) {
		fprintf(stderr, "hakm: corrupt offsets\n");
		plat_unmap(base, size); return -1;
	}
	/* Every tensor must lie inside the file. A download cut short keeps a
	   perfectly valid header, and the first read past the end was a SIGSEGV
	   with no message — so say what it is, and how big it should be. */
	const mlf2_tensor *dir = (const mlf2_tensor *)((const unsigned char *)base + m->h.tensors_off);
	uint64_t need = m->h.data_off;
	for (uint32_t i = 0; i < m->h.n_tensors; i++) {
		const mlf2_tensor *t = &dir[i];
		if (t->n_dims > 4 || memchr(t->name, '\0', MLF2_MAX_NAME) == NULL ||
		    t->data_off > UINT64_MAX - m->h.data_off ||
		    t->nbytes > UINT64_MAX - m->h.data_off - t->data_off) {
			fprintf(stderr, "hakm: corrupt tensor directory (entry %u)\n", i);
			plat_unmap(base, size); return -1;
		}
		uint64_t end = m->h.data_off + t->data_off + t->nbytes;
		if (end > need) need = end;
	}
	if (need > fsz) {
		fprintf(stderr, "hakm: model file is incomplete — %.0f of %.0f MB. "
		        "The download was cut short: run `hakm pull <id>` again (it resumes).\n",
		        fsz / 1048576.0, need / 1048576.0);
		plat_unmap(base, size); return -1;
	}

	m->map      = base;
	m->map_size = size;
	m->tensors  = (const mlf2_tensor *)((const unsigned char *)base + m->h.tensors_off);
	m->data     = (const unsigned char *)base + m->h.data_off;
	m->tok      = (const unsigned char *)base + m->h.tokenizer_off;
	return 0;
}

void mlf2_close(hakm_model *m) {
#ifdef HAKM_GPU
	if (m->map) gpu_forget(m->map, m->map_size);
#endif
	if (m->map) plat_unmap((void *)m->map, m->map_size);
	m->map = NULL;
}

const mlf2_tensor *mlf2_find(const hakm_model *m, const char *name) {
	for (uint32_t i = 0; i < m->h.n_tensors; i++)
		if (strncmp(m->tensors[i].name, name, MLF2_MAX_NAME) == 0)
			return &m->tensors[i];
	return NULL;
}

const void *mlf2_data(const hakm_model *m, const mlf2_tensor *t) {
	return m->data + t->data_off;
}

/* One span of the mapping: hint it (the kernel can then read ahead in big
   chunks), then touch one byte a page so it is resident even where the hint
   is a no-op. `volatile` keeps the reads; a plain load here is dead code to
   the optimizer and the pages never arrive. */
typedef struct { const unsigned char *base; size_t a, b, step; } pf_span;

static void *pf_touch(void *arg) {
	const pf_span *s = arg;
	if (s->b <= s->a) return NULL;
	plat_willneed(s->base + s->a, s->b - s->a);
	const volatile unsigned char *p = s->base;
	unsigned char sink = 0;
	for (size_t off = s->a; off < s->b; off += s->step) sink ^= p[off];
	(void)sink;
	return NULL;
}

size_t mlf2_prefault(const hakm_model *m) {
	if (!m->map || !m->map_size) return 0;
	/* Four spans at once. A thread waits on one read at a time and storage
	   serves several together: cold, on the i3's SSD, 1.9 GB came in 1.85 s
	   on one thread, 1.28 on two, 0.96 on three and 0.85 on four, the drive's
	   speed (eight were no faster). A thread that will not start leaves its
	   span to this one. On Apple systems a new thread runs at the default
	   QoS, not its creator's, so the three take the caller's: a warm called
	   from a background queue then yields to the app's own reads as one
	   thread did. */
	enum { SPANS = 4 };
	pthread_attr_t *atp = NULL;
#ifdef __APPLE__
	pthread_attr_t at;
	if (pthread_attr_init(&at) == 0) {
		pthread_attr_set_qos_class_np(&at, qos_class_self(), 0);
		atp = &at;
	}
#endif
	size_t step = plat_pagesize();
	if (step == 0 || step > m->map_size) step = 4096;
	size_t per = (m->map_size / SPANS + step - 1) / step * step, a = 0;
	pf_span sp[SPANS];
	pthread_t th[SPANS];
	int up[SPANS] = { 0 };
	for (int i = 0; i < SPANS; i++) {
		size_t b = i + 1 < SPANS && m->map_size - a > per ? a + per : m->map_size;
		sp[i] = (pf_span){ m->map, a, b, step };
		if (i && b > a) up[i] = pthread_create(&th[i], atp, pf_touch, &sp[i]) == 0;
		a = b;
	}
	pf_touch(&sp[0]);
	for (int i = 1; i < SPANS; i++) {
		if (up[i]) pthread_join(th[i], NULL);
		else pf_touch(&sp[i]);
	}
	if (atp) pthread_attr_destroy(atp);
	return m->map_size;
}
