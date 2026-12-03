/* SPDX-License-Identifier: Apache-2.0 */
/*
 * xcufile_apitest.c - M2 gate: the public xcufile API reads a file through nvidia-fs and the bytes match.
 *
 * Steps: cuFileDriverOpen -> cuFileHandleRegister(O_RDONLY fd) -> cuFileBufRegister(cudaHostAlloc buffer) ->
 * cuFileRead at a 4 KiB buffer offset (exercises nvfs devptroff) -> compare against pread -> deregister.
 * Exit 0 = PASS. Owner: GdsPort.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static uint64_t fnv1a(const uint8_t *p, size_t n)
{
	uint64_t h = 1469598103934665603ull;
	for (size_t i = 0; i < n; i++) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

int main(int argc, char **argv)
{
	if (argc < 2) {
		fprintf(stderr, "usage: %s FILE [size] [file_offset] [buf_offset]\n", argv[0]);
		return 2;
	}
	size_t size = argc > 2 ? strtoull(argv[2], NULL, 0) : 1u << 20;
	off_t foff = argc > 3 ? strtoull(argv[3], NULL, 0) : 0;
	off_t boff = argc > 4 ? strtoull(argv[4], NULL, 0) : 0;
	size_t total = size + (size_t)boff;

	uint8_t *ref = malloc(size);
	if (!ref)
		return 2;
	int rfd = open(argv[1], O_RDONLY);
	if (rfd < 0 || pread(rfd, ref, size, foff) != (ssize_t)size) {
		fprintf(stderr, "FAIL reference read\n");
		return 2;
	}

	if (cuInit(0) != CUDA_SUCCESS)
		return 2;
	CUcontext ctx;
	if (cuCtxCreate(&ctx, 0, 0) != CUDA_SUCCESS)
		return 2;
	void *buf = NULL;
	if (cuMemAllocHost(&buf, total) != CUDA_SUCCESS)
		return 2;

	CHECK(cuFileDriverOpen());
	CUfileDescr_t descr;
	memset(&descr, 0, sizeof descr);
	descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
	descr.handle.fd = rfd;
	CUfileHandle_t fh = NULL;
	CHECK(cuFileHandleRegister(&fh, &descr));
	CHECK(cuFileBufRegister(buf, total, 0));

	CHECK(cuFileRead(fh, buf, size, foff, boff));

	size_t diff = 0, first = 0;
	int have = 0;
	for (size_t i = 0; i < size; i++) {
		if (((uint8_t *)buf)[boff + i] != ref[i]) {
			diff++;
			if (!have) {
				first = i;
				have = 1;
			}
		}
	}
	printf("xcufile read: %zu bytes from %lld into buf+%lld, host fnv1a %016llx\n",
	       size, (long long)foff, (long long)boff, (unsigned long long)fnv1a(ref, size));
	printf("compare: %zu of %zu differ%s%zu\n", diff, size, have ? ", first at " : "",
	       have ? first : 0);

	CHECK(cuFileBufDeregister(buf));
	CHECK(cuFileHandleDeregister(fh));
	CHECK(cuFileDriverClose());
	cuMemFreeHost(buf);
	cuCtxDestroy(ctx);
	free(ref);
	close(rfd);
	if (diff) {
		fprintf(stderr, "FAIL data mismatch\n");
		return 4;
	}
	printf("PASS xcufile API read is byte-identical\n");
	return 0;
}
