/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* tmpdir.h: a scratch file's path in the system's temp dir: TMPDIR, else
 * Windows' TEMP, else /tmp (a stock Windows has no /tmp). Four buffers turn,
 * so one statement can hold two paths. */
#ifndef HAKM_TEST_TMPDIR_H
#define HAKM_TEST_TMPDIR_H
#include <stdio.h>
#include <stdlib.h>

static const char *tmp_path(const char *name) {
	static char buf[4][1024];
	static int k;
	const char *d = getenv("TMPDIR");
	if (!d || !*d) d = getenv("TEMP");
	if (!d || !*d) d = "/tmp";
	char *b = buf[k++ & 3];
	snprintf(b, sizeof buf[0], "%s/%s", d, name);
	return b;
}
#endif
