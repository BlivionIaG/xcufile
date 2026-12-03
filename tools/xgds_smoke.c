/* SPDX-License-Identifier: Apache-2.0 */
/*
 * xgds_smoke.c - xcufile milestone 1: one cuFile-style read through nvidia-fs, proving the data path reaches nvfs.
 *
 * Why: libcufile refuses Xavier, so xcufile speaks to nvidia-fs directly (docs/decisions/0022, docs/projects/xcufile.md).
 *      M1 is the smallest honest experiment: map a buffer, MAP it with nvfs, ask nvfs to read the file into it, then
 *      compare every byte. The kprobe on nvfs_dma_map_sg_attrs must also fire - a correct copy without it is POSIX.
 *
 * Requires (on the 64 KiB kernel, arch-mainline-L5 = 6.18.63-xavier4k-gpu):
 *   modprobe nvidia_p2p nvidia_fs   (modules from the gds64k build, 0407 + 0408 in the OOT set)
 * Build (on the board):
 *   gcc -O2 -Wall -I. -o xgds_smoke tools/xgds_smoke.c \
 *     -I/usr/local/cuda-12.6/targets/aarch64-linux/include -L/usr/lib/aarch64-linux-gnu -lcuda
 * Run:
 *   ./xgds_smoke FILE [--size BYTES] [--offset BYTES] [--buf host|device|managed] [--dev N] [--pdevinfo HEX]
 * Exit: 0 PASS (bytes identical), 2 usage/IO, 3 ioctl/kernel refusal, 4 data mismatch.
 * Owner: GdsPort.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "nvfs_abi.h"

#define ARG_BUF 256 /* nvfs_ioctl copies sizeof(union nvfs_ioctl_param_union); always pass a buffer at least that big */

static void die(const char *what)
{
	fprintf(stderr, "FAIL %s: %s\n", what, strerror(errno));
	exit(3);
}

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
		fprintf(stderr, "usage: %s FILE [--size BYTES] [--offset BYTES] [--buf host|device|managed] [--dev N] [--pdevinfo HEX]\n",
			argv[0]);
		return 2;
	}
	const char *path = argv[1];
	size_t size = 1u << 20, offset = 0;
	const char *kind = "host";
	int devn = 0;
	uint64_t pdevinfo = NVFS_PDEVINFO(0, 1, 0, 0) | (1ull << NVFS_PDEVINFO_NVME_BIT);
	for (int i = 2; i < argc; i++) {
		if (!strcmp(argv[i], "--size") && i + 1 < argc)
			size = strtoull(argv[++i], NULL, 0);
		else if (!strcmp(argv[i], "--offset") && i + 1 < argc)
			offset = strtoull(argv[++i], NULL, 0);
		else if (!strcmp(argv[i], "--buf") && i + 1 < argc)
			kind = argv[++i];
		else if (!strcmp(argv[i], "--dev") && i + 1 < argc)
			devn = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--pdevinfo") && i + 1 < argc)
			pdevinfo = strtoull(argv[++i], NULL, 0);
		else {
			fprintf(stderr, "unknown argument %s\n", argv[i]);
			return 2;
		}
	}
	size = (size + NVFS_BLOCK_SIZE - 1) & ~(size_t)(NVFS_BLOCK_SIZE - 1);
	if (!size || (offset & (NVFS_BLOCK_SIZE - 1))) {
		fprintf(stderr, "size must be >0 and offset 4 KiB aligned\n");
		return 2;
	}

	/* reference contents through the page cache */
	uint8_t *ref = malloc(size);
	int rfd = open(path, O_RDONLY);
	if (rfd < 0 || !ref)
		die("open/alloc reference");
	for (size_t got = 0; got < size;) {
		ssize_t r = pread(rfd, ref + got, size - got, (off_t)(offset + got));
		if (r <= 0)
			die("pread reference");
		got += (size_t)r;
	}
	close(rfd);
	printf("file %s: %zu bytes at %zu, host fnv1a %016llx\n", path, size, offset,
	       (unsigned long long)fnv1a(ref, size));

	/* CUDA: one buffer of the requested kind */
	if (cuInit(0) != CUDA_SUCCESS)
		die("cuInit");
	CUdevice dev;
	CUcontext ctx;
	if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS || cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS)
		die("cuDeviceGet/cuCtxCreate");
	CUdeviceptr buf = 0, dptr = 0;
	if (!strcmp(kind, "host")) {
		if (cuMemAllocHost((void **)&buf, size) != CUDA_SUCCESS)
			die("cuMemAllocHost");
		cuMemHostGetDevicePointer(&dptr, (void *)buf, 0);
	} else if (!strcmp(kind, "managed")) {
		if (cuMemAllocManaged(&buf, size, CU_MEM_ATTACH_GLOBAL) != CUDA_SUCCESS)
			die("cuMemAllocManaged");
		dptr = buf;
	} else if (!strcmp(kind, "device")) {
		if (cuMemAlloc(&buf, size) != CUDA_SUCCESS)
			die("cuMemAlloc");
		dptr = buf;
	} else {
		fprintf(stderr, "--buf must be host|device|managed\n");
		return 2;
	}
	printf("buffer kind %s: user VA 0x%llx, device VA 0x%llx\n", kind,
	       (unsigned long long)buf, (unsigned long long)dptr);

	/* nvfs device + shadow VMA (the kernel checks vma->vm_private_data == mgroup) */
	char devpath[32];
	snprintf(devpath, sizeof devpath, "/dev/nvidia-fs%d", devn);
	int nfd = open(devpath, O_RDWR);
	if (nfd < 0)
		die(devpath);
	size_t shadow_len = (size + 0xFFFFu) & ~(size_t)0xFFFFu; /* whole 64 KiB pages */
	void *shadow = mmap(NULL, shadow_len, PROT_READ | PROT_WRITE, MAP_SHARED, nfd, 0);
	if (shadow == MAP_FAILED)
		die("mmap shadow");
	printf("nvfs %s: shadow VMA 0x%llx (%zu bytes)\n", devpath,
	       (unsigned long long)(uintptr_t)shadow, shadow_len);

	/*
	 * End-fence page: nvfs pins this user page at MAP time (get_user_pages_fast) and writes the completion
	 * fence there for async IO. Sync IO does not use the value, but MAP refuses a zero address (-EINVAL).
	 */
	void *fence = NULL;
	if (posix_memalign(&fence, 4096, 4096))
		die("alloc end-fence page");
	memset(fence, 0, 4096);

	/* MAP: pin the GPU buffer (nvidia_p2p_get_pages on the user VA) and bind it to the shadow VMA */
	uint8_t argbuf[ARG_BUF];
	memset(argbuf, 0, sizeof argbuf);
	nvfs_ioctl_map_t *m = (nvfs_ioctl_map_t *)argbuf;
	m->size = (int64_t)size;
	m->pdevinfo = pdevinfo;
	m->cpuvaddr = (uint64_t)(uintptr_t)shadow;
	m->gpuvaddr = (uint64_t)buf; /* user VA: get_user_pages pins these pages */
	m->sbuf_block = (uint32_t)(shadow_len / NVFS_BLOCK_SIZE);
	m->end_fence_addr = (uint64_t)(uintptr_t)fence;
	m->is_bounce_buffer = 0;
	if (ioctl(nfd, NVFS_IOCTL_MAP, argbuf) < 0)
		die("NVFS_IOCTL_MAP");
	printf("NVFS_IOCTL_MAP ok (pdevinfo 0x%llx)\n", (unsigned long long)pdevinfo);

	/* READ through nvfs: fd must be O_DIRECT, devptroff is the offset inside the GPU buffer */
	int ffd = open(path, O_RDONLY | O_DIRECT);
	if (ffd < 0)
		die("open O_DIRECT");
	struct stat st;
	if (fstat(ffd, &st) < 0)
		die("fstat");
	memset(argbuf, 0, sizeof argbuf);
	nvfs_ioctl_ioargs_t *io = (nvfs_ioctl_ioargs_t *)argbuf;
	io->cpuvaddr = (uint64_t)(uintptr_t)shadow;
	io->offset = (loff_t)offset;
	io->size = size;
	io->fd = ffd;
	io->sync = 1;
	io->optype = 0; /* READ */
	io->file_args.inum = st.st_ino;
	io->file_args.generation = 0; /* Linux inode generation is not exposed; nvfs only compares when non-zero */
	io->file_args.majdev = (uint32_t)major(st.st_dev);
	io->file_args.mindev = (uint32_t)minor(st.st_dev);
	io->file_args.devptroff = 0;
	if (ioctl(nfd, NVFS_IOCTL_READ, argbuf) < 0)
		die("NVFS_IOCTL_READ");
	printf("NVFS_IOCTL_READ ok (ioctl_return %lld)\n", (long long)io->ioctl_return);

	/* compare: host-visible memory directly, device memory through DtoH */
	uint8_t *back = malloc(size);
	if (!back)
		return 2;
	if (!strcmp(kind, "device"))
		cuMemcpyDtoH(back, buf, size);
	else
		memcpy(back, (void *)(uintptr_t)buf, size);
	size_t diff = 0, first = 0;
	int have_first = 0;
	for (size_t i = 0; i < size; i++) {
		if (back[i] != ref[i]) {
			diff++;
			if (!have_first) {
				first = i;
				have_first = 1;
			}
		}
	}
	printf("compare: %zu of %zu bytes differ%s%zu\n", diff, size,
	       have_first ? ", first at " : "", have_first ? first : 0);

	close(ffd);
	munmap(shadow, shadow_len);
	close(nfd);
	if (!strcmp(kind, "device"))
		cuMemFree(buf);
	else if (!strcmp(kind, "managed"))
		cuMemFree(buf);
	else
		cuMemFreeHost((void *)buf);
	cuCtxDestroy(ctx);
	free(back);
	free(ref);
	free(fence);

	if (diff) {
		fprintf(stderr, "FAIL data mismatch\n");
		return 4;
	}
	printf("PASS data identical (now check the kprobe: nvfs_dma_map_sg_attrs > 0)\n");
	return 0;
}
