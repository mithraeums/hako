/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/* plat.h: the few things POSIX and Windows spell differently, in one place.
 * Everything else in hakm is ISO C plus pthreads (MinGW ships winpthreads).
 * Include it after the system headers. On Windows the build defines
 * _FILE_OFFSET_BITS=64 (the Makefile), so stat() sees a 4 GB model whole. */
#ifndef HAKM_PLAT_H
#define HAKM_PLAT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <fcntl.h>
#include <io.h>

static inline int plat_ncpu(void) { SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }
static inline double plat_mono(void) {   /* seconds on a clock that never steps */
	LARGE_INTEGER t, f;
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return (double)t.QuadPart / (double)f.QuadPart;
}
static inline void plat_sleep_ms(unsigned ms) { Sleep(ms); }
static inline int plat_mkdir(const char *p, int mode) { (void)mode; return _mkdir(p); }
static inline int plat_setenv(const char *k, const char *v) { return _putenv_s(k, v); }
static inline int plat_unsetenv(const char *k) { return _putenv_s(k, ""); }
/* MSVCRT's rename fails when the target exists; POSIX's replaces it */
static inline int plat_rename(const char *from, const char *to) {
	return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
}
/* --serve frames are length-prefixed bytes: text mode would turn \n into \r\n
   and stop at the first ^Z. a console gets UTF-8 */
static inline void plat_init(void) {
	_setmode(_fileno(stdin), _O_BINARY);
	_setmode(_fileno(stdout), _O_BINARY);
	SetConsoleOutputCP(CP_UTF8);
}
/* stock Windows sets USERPROFILE, not HOME; hako sets HOME for its children */
static inline const char *plat_home(void) {
	const char *h = getenv("HOME");
	return (h && *h) ? h : getenv("USERPROFILE");
}
/* the whole file, read-only. FILE_SHARE_DELETE lets `hakm pull` or `rm`
   replace a model another hakm still has mapped, as on POSIX */
static inline void *plat_map(const char *path, size_t *size) {
	HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL,
	                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (f == INVALID_HANDLE_VALUE) { fprintf(stderr, "hakm: open %s: Windows error %lu\n", path, GetLastError()); return NULL; }
	LARGE_INTEGER sz;
	if (!GetFileSizeEx(f, &sz) || sz.QuadPart < 0 || (uint64_t)sz.QuadPart > (uint64_t)SIZE_MAX) {
		fprintf(stderr, "hakm: cannot size %s\n", path); CloseHandle(f); return NULL;
	}
	if (sz.QuadPart == 0) { fprintf(stderr, "hakm: file too small\n"); CloseHandle(f); return NULL; }
	HANDLE mp = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
	CloseHandle(f);
	if (!mp) { fprintf(stderr, "hakm: map %s: Windows error %lu\n", path, GetLastError()); return NULL; }
	void *base = MapViewOfFile(mp, FILE_MAP_READ, 0, 0, 0);
	CloseHandle(mp);   /* the view keeps the mapping alive */
	if (!base) { fprintf(stderr, "hakm: map %s: Windows error %lu\n", path, GetLastError()); return NULL; }
	*size = (size_t)sz.QuadPart;
	return base;
}
static inline void plat_unmap(void *base, size_t size) { (void)size; UnmapViewOfFile(base); }
static inline void plat_willneed(const void *base, size_t size) { (void)base; (void)size; }
static inline size_t plat_pagesize(void) { SYSTEM_INFO si; GetSystemInfo(&si); return si.dwPageSize; }
static inline int plat_usage(double *cpu, long *pageins) { (void)cpu; (void)pageins; return -1; }
/* hakm-train --nice: Windows has classes, not levels; 10 and up is idle */
static inline int plat_nice(int n) {
	return SetPriorityClass(GetCurrentProcess(), n >= 10 ? IDLE_PRIORITY_CLASS : BELOW_NORMAL_PRIORITY_CLASS) ? 0 : -1;
}

#else
#include <fcntl.h>
#include <sys/mman.h>
#ifndef __wasi__   /* WASI has no rusage or priorities; its header stops the build without an emulation */
#include <sys/resource.h>
#endif
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* iOS runs no other program, and its SDK does not even declare system():
   an app that links the engine downloads the model itself */
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#define PLAT_NO_SPAWN 1
#endif
#endif

static inline int plat_ncpu(void) { return (int)sysconf(_SC_NPROCESSORS_ONLN); }
static inline double plat_mono(void) {   /* seconds on a clock that never steps */
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static inline void plat_sleep_ms(unsigned ms) { usleep(ms * 1000u); }
static inline int plat_mkdir(const char *p, int mode) { return mkdir(p, (mode_t)mode); }
static inline int plat_setenv(const char *k, const char *v) { return setenv(k, v, 1); }
static inline int plat_unsetenv(const char *k) { return unsetenv(k); }
static inline int plat_rename(const char *from, const char *to) { return rename(from, to); }
static inline void plat_init(void) {}
static inline const char *plat_home(void) { return getenv("HOME"); }
static inline void *plat_map(const char *path, size_t *size) {
	int fd = open(path, O_RDONLY);
	if (fd < 0) { perror("hakm: open"); return NULL; }
	struct stat st;
	if (fstat(fd, &st) < 0) { perror("hakm: fstat"); close(fd); return NULL; }
	/* off_t is 64-bit even on 32-bit musl; size_t is not. Without this a 4.7GB
	   model truncates to ~0.4GB, every header offset still validates because
	   they all live in the first few MB, and the first tensor read past the
	   mapping is a SIGBUS with no message. */
	if (st.st_size < 0 || (uintmax_t)st.st_size > (uintmax_t)SIZE_MAX) {
		fprintf(stderr, "hakm: model is %ju bytes, too large for a %zu-bit build\n",
		        (uintmax_t)st.st_size, sizeof(size_t) * 8);
		close(fd);
		return NULL;
	}
	void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (base == MAP_FAILED) { perror("hakm: mmap"); return NULL; }
	*size = (size_t)st.st_size;
	return base;
}
static inline void plat_unmap(void *base, size_t size) { munmap(base, size); }
/* posix_madvise, not madvise: the POSIX spelling is declared by every libc
   without extra feature macros, while plain madvise is a BSD extension
   that musl hides behind them. Same hint, one less thing to configure. */
static inline void plat_willneed(const void *base, size_t size) { (void)posix_madvise((void *)base, size, POSIX_MADV_WILLNEED); }
static inline size_t plat_pagesize(void) { return (size_t)sysconf(_SC_PAGESIZE); }
/* the process's cpu seconds so far (every thread, user and system) and the
   page faults that had to read storage: a turn's share of each says whether
   its cores were busy and whether the weights had to come back from disk */
#ifdef __wasi__   /* Spelaeum's page builds the trainer for WASI, which has neither */
static inline int plat_usage(double *cpu, long *pageins) { (void)cpu; (void)pageins; return -1; }
static inline int plat_nice(int n) { (void)n; return -1; }
#else
static inline int plat_usage(double *cpu, long *pageins) {
	struct rusage ru;
	if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
	*cpu = (double)ru.ru_utime.tv_sec + (double)ru.ru_stime.tv_sec + (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e6;
	*pageins = ru.ru_majflt;
	return 0;
}
static inline int plat_nice(int n) { return setpriority(PRIO_PROCESS, 0, n); }
#endif
#endif

#endif
