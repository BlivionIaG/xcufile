/* SPDX-License-Identifier: Apache-2.0 */
/*
 * xcufile_writetest.c - M3 gate: cuFileWrite through nvfs, then read it back both ways; plus a map/unmap cycle counter.
 *
 *   xcufile_writetest write [FILE] [SIZE]   deterministic pattern -> cuFileWrite -> pread verify -> cuFileRead into a
 *                                           second buffer -> compare. FILE must be on a filesystem with O_DIRECT (ext4).
 *   xcufile_writetest cycles [N] [FILE]     N x (cuFileBufRegister + 1 MiB cuFileRead + cuFileBufDeregister); the
 *                                           caller compares /proc/meminfo (CmaFree after drop_caches, Slab) around it.
 *
 * Owner: GdsPort.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "xcufile.h"

#define CHECK(expr)                                                              \
	do {                                                                     \
		CUfileError_t _e = (expr);                                       \
		if (_e.err != CU_FILE_SUCCESS) {                                 \
			fprintf(stderr, "FAIL %s: %s (%s)\n", #expr,             \
				cuFileGetErrorString(_e),                        \
				cuFileGetErrorStringErrorCode(_e));              \
			return 3;                                                \
		}                                                                \
	} while (0)

static void fill_pattern(uint8_t *p, size_t n, uint32_t seed)
{
	for (size_t i = 0; i < n; i++)
		p[i] = (uint8_t)((i * 131u + seed) >> 3);
}

static int do_write(const char *path, size_t size)
{
	uint8_t *src = NULL, *ref = NULL;
	if (cuMemAllocHost((void **)&src, size) != CUDA_SUCCESS) {
		fprintf(stderr, "FAIL cuMemAllocHost src\n");
		return 2;
	}
	ref = malloc(size);
	if (!ref)
		return 2;
	fill_pattern(src, size, 0x1234);

	int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
	if (fd < 0 || ftruncate(fd, (off_t)size) < 0) {
		fprintf(stderr, "FAIL open/ftruncate %s\n", path);
		return 2;
	}

	CHECK(cuFileDriverOpen());
	CUfileDescr_t descr;
	memset(&descr, 0, sizeof descr);
	descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
	descr.handle.fd = fd;
	CUfileHandle_t fh = NULL;
	CHECK(cuFileHandleRegister(&fh, &descr));
	CHECK(cuFileBufRegister(src, size, 0));

	CHECK(cuFileWrite(fh, src, size, 0, 0));
	if (fsync(fd) < 0) {
		fprintf(stderr, "FAIL fsync\n");
		return 3;
	}

	/* 1. plain page-cache read of what nvfs wrote */
	if (pread(fd, ref, size, 0) != (ssize_t)size) {
		fprintf(stderr, "FAIL pread verify\n");
		return 3;
	}
	size_t diff = 0, first = 0;
	int have = 0;
	for (size_t i = 0; i < size; i++) {
		if (ref[i] != src[i]) {
			diff++;
			if (!have) {
				first = i;
				have = 1;
			}
		}
	}
	printf("write->pread: %zu of %zu bytes differ%s%zu\n", diff, size, have ? ", first at " : "",
	       have ? first : 0);

	/* 2. read it back through nvfs into a second buffer */
	uint8_t *back = NULL;
	if (cuMemAllocHost((void **)&back, size) != CUDA_SUCCESS)
		return 2;
	memset(back, 0, size);
	CHECK(cuFileBufRegister(back, size, 0));
	CHECK(cuFileRead(fh, back, size, 0, 0));
	size_t diff2 = 0;
	for (size_t i = 0; i < size; i++)
		if (back[i] != src[i])
			diff2++;
	printf("write->cuFileRead: %zu of %zu bytes differ\n", diff2, size);

	CHECK(cuFileBufDeregister(back));
	CHECK(cuFileBufDeregister(src));
	CHECK(cuFileHandleDeregister(fh));
	CHECK(cuFileDriverClose());
	cuMemFreeHost(back);
	cuMemFreeHost(src);
	free(ref);
	close(fd);
	if (diff || diff2) {
		fprintf(stderr, "FAIL write data mismatch\n");
		return 4;
	}
	printf("PASS cuFileWrite survives both reads\n");
	return 0;
}

static int do_bench(const char *path, size_t total, size_t chunk)
{
	uint8_t *buf = NULL;
	if (cuMemAllocHost((void **)&buf, chunk) != CUDA_SUCCESS)
		return 2;
	int fd = open(path, O_RDONLY);
	if (fd < 0) {
		fprintf(stderr, "FAIL open %s\n", path);
		return 2;
	}
	CHECK(cuFileDriverOpen());
	CUfileDescr_t descr;
	memset(&descr, 0, sizeof descr);
	descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
	descr.handle.fd = fd;
	CUfileHandle_t fh = NULL;
	CHECK(cuFileHandleRegister(&fh, &descr));
	CHECK(cuFileBufRegister(buf, chunk, 0));

	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	for (size_t off = 0; off < total; off += chunk)
		CHECK(cuFileRead(fh, buf, chunk, (off_t)off, 0));
	clock_gettime(CLOCK_MONOTONIC, &t1);
	double secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;
	double gib = (double)total / (1024.0 * 1024.0 * 1024.0);
	printf("bench: %zu MiB in %.3f s = %.2f GiB/s (%zu KiB chunks)\n", total >> 20, secs, gib / secs,
	       chunk >> 10);

	CHECK(cuFileBufDeregister(buf));
	CHECK(cuFileHandleDeregister(fh));
	CHECK(cuFileDriverClose());
	cuMemFreeHost(buf);
	close(fd);
	return 0;
}

static int do_cycles(int cycles, const char *path)
{
	const size_t size = 1u << 20;
	uint8_t *ref = malloc(size);
	if (!ref)
		return 2;
	int fd = open(path, O_RDONLY);
	if (fd < 0 || pread(fd, ref, size, 0) != (ssize_t)size)
		return 2;

	CHECK(cuFileDriverOpen());
	CUfileDescr_t descr;
	memset(&descr, 0, sizeof descr);
	descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
	descr.handle.fd = fd;
	CUfileHandle_t fh = NULL;
	CHECK(cuFileHandleRegister(&fh, &descr));

	int bad = 0;
	for (int c = 0; c < cycles; c++) {
		uint8_t *buf = NULL;
		if (cuMemAllocHost((void **)&buf, size) != CUDA_SUCCESS)
			return 2;
		CUfileError_t e = cuFileBufRegister(buf, size, 0);
		if (e.err == CU_FILE_SUCCESS) {
			e = cuFileRead(fh, buf, size, 0, 0);
			if (e.err != CU_FILE_SUCCESS || memcmp(buf, ref, size) || cuFileBufDeregister(buf).err)
				bad++;
		} else {
			bad++;
		}
		cuMemFreeHost(buf);
		if (bad > 3)
			break;
	}
	CHECK(cuFileHandleDeregister(fh));
	CHECK(cuFileDriverClose());
	free(ref);
	close(fd);
	printf("cycles: %d run, %d bad\n", cycles, bad);
	if (bad) {
		fprintf(stderr, "FAIL map/unmap cycles\n");
		return 4;
	}
	printf("PASS %d register/read/deregister cycles\n", cycles);
	return 0;
}

int main(int argc, char **argv)
{
	if (cuInit(0) != CUDA_SUCCESS)
		return 2;
	CUcontext ctx;
	if (cuCtxCreate(&ctx, 0, 0) != CUDA_SUCCESS)
		return 2;
	int rc;
	if (argc >= 2 && !strcmp(argv[1], "write"))
		rc = do_write(argc > 2 ? argv[2] : "/var/tmp/xcufile-wtest.bin",
			      argc > 3 ? strtoull(argv[3], NULL, 0) : 4u << 20);
	else if (argc >= 2 && !strcmp(argv[1], "bench"))
		rc = do_bench(argc > 2 ? argv[2] : "/var/tmp/gds-bench.bin",
			      argc > 3 ? strtoull(argv[3], NULL, 0) : 512u << 20,
			      argc > 4 ? strtoull(argv[4], NULL, 0) : 4u << 20);
	else if (argc >= 2 && !strcmp(argv[1], "cycles"))
		rc = do_cycles(argc > 2 ? atoi(argv[2]) : 100,
			       argc > 3 ? argv[3] : "/var/tmp/gds-bench.bin");
	else {
		fprintf(stderr, "usage: %s write [FILE] [SIZE] | cycles [N] [FILE] | bench [FILE] [SIZE] [CHUNK]\n",
			argv[0]);
		rc = 2;
	}
	cuCtxDestroy(ctx);
	return rc;
}
