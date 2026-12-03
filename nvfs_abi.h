/* SPDX-License-Identifier: Apache-2.0 */
/*
 * nvfs_abi.h - Minimal Linux ioctl wire-ABI definitions for /dev/nvidia-fs*.
 *
 * Clean-room userspace interoperability header defining only the factual ioctl
 * command codes, constants, and packed C struct layouts required to exchange
 * buffers and direct-IO descriptors with an installed nvidia-fs kernel module.
 * Runtime compatibility is checked via /proc/driver/nvidia-fs/version during
 * cuFileDriverOpen().
 *
 * Owner: GdsPort.
 */
#ifndef XCUFILE_NVFS_ABI_H
#define XCUFILE_NVFS_ABI_H

#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/types.h>

#define NVFS_MAGIC 't'
#define NVFS_IOCTL_REMOVE _IOW(NVFS_MAGIC, 1, int)
#define NVFS_IOCTL_READ _IOW(NVFS_MAGIC, 2, int)
#define NVFS_IOCTL_MAP _IOW(NVFS_MAGIC, 3, int)
#define NVFS_IOCTL_WRITE _IOW(NVFS_MAGIC, 4, int)

#define NVFS_BLOCK_SIZE 4096u
#define NVFS_GPU_PAGE_SIZE (64ull << 10)
#define NVFS_GPU_PAGE_MASK (~(NVFS_GPU_PAGE_SIZE - 1))

/* Peer PCI device identifier: (domain << 32) | ((bus & 0xff) << 8) | ((dev & 0x1f) << 3) | (fn & 0x7), with bit 17 indicating NVMe */
#define NVFS_PDEVINFO_NVME_BIT 17u
#define NVFS_PDEVINFO(dom, bus, dev, fn) \
	(((uint64_t)(dom) << 32) | ((uint64_t)(bus) << 8) | ((dev) << 3) | (fn))

struct nvfs_ioctl_map_s {
	int64_t size;
	uint64_t pdevinfo;
	uint64_t cpuvaddr;
	uint64_t gpuvaddr;
	uint64_t end_fence_addr;
	uint32_t sbuf_block;
	uint16_t is_bounce_buffer;
	uint8_t padding[2];
} __attribute__((packed, aligned(8)));
typedef struct nvfs_ioctl_map_s nvfs_ioctl_map_t;

struct nvfs_file_args {
	ino_t inum;
	uint32_t generation;
	uint32_t majdev;
	uint32_t mindev;
	uint64_t devptroff;
} __attribute__((packed, aligned(8)));
typedef struct nvfs_file_args nvfs_file_args_t;

struct nvfs_ioctl_ioargs {
	uint64_t cpuvaddr;
	loff_t offset;
	uint64_t size;
	uint64_t end_fence_value;
	int64_t ioctl_return;
	nvfs_file_args_t file_args;
	int fd;
	uint8_t sync : 1;
	uint8_t hipri : 1;
	uint8_t allowreads : 1;
	uint8_t use_rkeys : 1;
	uint8_t optype : 3; /* 0 = READ, 1 = WRITE */
	uint8_t reserved : 1;
	uint8_t padding[3];
} __attribute__((packed, aligned(8)));
typedef struct nvfs_ioctl_ioargs nvfs_ioctl_ioargs_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(nvfs_ioctl_map_t) == 48, "nvfs_ioctl_map_t ABI size");
_Static_assert(sizeof(nvfs_file_args_t) == 32, "nvfs_file_args_t ABI size");
_Static_assert(sizeof(nvfs_ioctl_ioargs_t) == 80, "nvfs_ioctl_ioargs_t ABI size");
#endif

#endif
