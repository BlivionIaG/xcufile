/* SPDX-License-Identifier: Apache-2.0 */
/*
 * xcufile.c - cuFile-subset implementation over nvidia-fs (the GDS data path), for the Xavier port.
 *
 * Data path (proven in M1, docs/research/omarchy-port/39-gds-port.md §10):
 *   open /dev/nvidia-fsN -> mmap() a shadow VMA -> NVFS_IOCTL_MAP (pins the CUDA buffer via nvidia_p2p and binds it
 *   to that VMA) -> per IO: NVFS_IOCTL_READ/WRITE with the file opened O_DIRECT. nvfs maps the NVMe request through
 *   nvidia-fs and the GPU page tables; the kernel side is xavier_os/kernel-mainline (0003 + nv-p2p 0407..0409).
 *
 * Alignment: the nvfs data path requires 4 KiB aligned file offsets and sizes (the file fd is O_DIRECT), and the
 * documented cuFile contract is the same. Unaligned requests are refused instead of silently bounced.
 *
 * Owner: GdsPort.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "xcufile.h"
#include "nvfs_abi.h"

#define XGDS_SHADOW_ALIGN 0x10000ull /* whole 64 KiB pages in the shadow VMA */
#define XGDS_GPU_PAGE 0x10000ull      /* nvfs GPU page on the 64 KiB kernel (GPU_PAGE_SIZE) */
#define XGDS_ARG_BUF 256             /* nvfs copies sizeof(union nvfs_ioctl_param_union) */

struct xgds_buffer {
	struct xgds_buffer *next;
	const void *base;
	size_t size;
	void *shadow;
	size_t shadow_len;
};

struct CUfileHandle_st {
	int fd;      /* O_DIRECT descriptor of the same file */
	dev_t dev;
	ino_t ino;
};

static int g_fs_fd = -1;
static void *g_fence;
static struct xgds_buffer *g_buffers;

static CUfileError_t ok(void)
{
	CUfileError_t e = { CU_FILE_SUCCESS, "success" };
	return e;
}

static CUfileError_t err(int code, const char *what)
{
	CUfileError_t e;
	switch (code) {
	case EINVAL:
	case ENOTSUP:
		e.err = CU_FILE_INVALID_VALUE;
		break;
	case EBADF:
	case ENODEV:
	case ENXIO:
		e.err = CU_FILE_DRIVER_NOT_INITIALIZED;
		break;
	default:
		e.err = CU_FILE_IO_ERROR;
		break;
	}
	e.err_str = what;
	return e;
}

static CUfileError_t open_fs(void)
{
	if (g_fs_fd >= 0)
		return ok();
	for (int i = 0; i < 16; i++) {
		char path[32];
		snprintf(path, sizeof path, "/dev/nvidia-fs%d", i);
		int fd = open(path, O_RDWR);
		if (fd >= 0) {
			g_fs_fd = fd;
			break;
		}
	}
	if (g_fs_fd < 0)
		return err(errno, "no /dev/nvidia-fs* (load nvidia_p2p and nvidia_fs)");
	if (!g_fence) {
		if (posix_memalign(&g_fence, 4096, 4096))
			return err(ENOMEM, "end-fence page");
		memset(g_fence, 0, 4096);
	}
	return ok();
}

CUfileError_t cuFileDriverOpen(void)
{
	return open_fs();
}

CUfileError_t cuFileDriverClose(void)
{
	while (g_buffers) {
		struct xgds_buffer *b = g_buffers;
		g_buffers = b->next;
		munmap(b->shadow, b->shadow_len);
		free(b);
	}
	if (g_fs_fd >= 0)
		close(g_fs_fd);
	g_fs_fd = -1;
	free(g_fence);
	g_fence = NULL;
	return ok();
}

const char *cuFileGetErrorString(CUfileError_t e)
{
	return e.err_str ? e.err_str : "";
}

const char *cuFileGetErrorStringErrorCode(CUfileError_t e)
{
	switch (e.err) {
	case CU_FILE_SUCCESS: return "CU_FILE_SUCCESS";
	case CU_FILE_IO_ERROR: return "CU_FILE_IO_ERROR";
	case CU_FILE_INVALID_VALUE: return "CU_FILE_INVALID_VALUE";
	case CU_FILE_DRIVER_NOT_INITIALIZED: return "CU_FILE_DRIVER_NOT_INITIALIZED";
	case CU_FILE_NOT_SUPPORTED: return "CU_FILE_NOT_SUPPORTED";
	case CU_FILE_INTERNAL_ERROR: return "CU_FILE_INTERNAL_ERROR";
	default: return "CU_FILE_UNKNOWN_ERROR";
	}
}

CUfileError_t cuFileHandleRegister(CUfileHandle_t *fh, CUfileDescr_t *descr)
{
	if (!fh || !descr || descr->type != CU_FILE_HANDLE_TYPE_OPAQUE_FD)
		return err(EINVAL, "cuFileHandleRegister needs an OPAQUE_FD descriptor");
	char path[64];
	snprintf(path, sizeof path, "/proc/self/fd/%d", descr->handle.fd);
	/* A cuFile handle is one fd for reads and writes: reopen with the access the caller had. */
	int oflags = fcntl(descr->handle.fd, F_GETFL);
	int acc = (oflags >= 0 && (oflags & O_ACCMODE) != O_RDONLY) ? O_RDWR : O_RDONLY;
	int fd = open(path, acc | O_DIRECT);
	if (fd < 0)
		return err(errno, "reopen the file descriptor O_DIRECT");
	struct stat st;
	if (fstat(fd, &st) < 0) {
		int e = errno;
		close(fd);
		return err(e, "fstat");
	}
	struct CUfileHandle_st *h = calloc(1, sizeof *h);
	if (!h) {
		close(fd);
		return err(ENOMEM, "handle");
	}
	h->fd = fd;
	h->dev = st.st_dev;
	h->ino = st.st_ino;
	*fh = h;
	return ok();
}

CUfileError_t cuFileHandleDeregister(CUfileHandle_t fh)
{
	if (!fh)
		return err(EINVAL, "cuFileHandleDeregister(NULL)");
	close(fh->fd);
	free(fh);
	return ok();
}

CUfileError_t cuFileBufRegister(const void *devPtr, size_t size, int flags)
{
	(void)flags;
	CUfileError_t e = open_fs();
	if (e.err != CU_FILE_SUCCESS)
		return e;
	if (!devPtr || !size)
		return err(EINVAL, "cuFileBufRegister needs a buffer and a size");

	size_t shadow_len = (size + XGDS_SHADOW_ALIGN - 1) & ~(XGDS_SHADOW_ALIGN - 1);
	void *shadow = mmap(NULL, shadow_len, PROT_READ | PROT_WRITE, MAP_SHARED, g_fs_fd, 0);
	if (shadow == MAP_FAILED)
		return err(errno, "mmap the nvidia-fs shadow VMA");

	uint8_t arg[XGDS_ARG_BUF];
	memset(arg, 0, sizeof arg);
	nvfs_ioctl_map_t *m = (nvfs_ioctl_map_t *)arg;
	m->size = (int64_t)size;
	m->cpuvaddr = (uint64_t)(uintptr_t)shadow;
	m->gpuvaddr = (uint64_t)(uintptr_t)devPtr; /* user VA that nvidia_p2p pins */
	m->sbuf_block = (uint32_t)(shadow_len / NVFS_BLOCK_SIZE);
	m->end_fence_addr = (uint64_t)(uintptr_t)g_fence;
	m->pdevinfo = NVFS_PDEVINFO(0, 1, 0, 0) | (1ull << NVFS_PDEVINFO_NVME_BIT);
	if (ioctl(g_fs_fd, NVFS_IOCTL_MAP, arg) < 0) {
		int en = errno;
		munmap(shadow, shadow_len);
		return err(en, "NVFS_IOCTL_MAP (buffer not pinnable? host/device memory only)");
	}

	struct xgds_buffer *b = calloc(1, sizeof *b);
	if (!b) {
		munmap(shadow, shadow_len);
		return err(ENOMEM, "buffer record");
	}
	b->base = devPtr;
	b->size = size;
	b->shadow = shadow;
	b->shadow_len = shadow_len;
	b->next = g_buffers;
	g_buffers = b;
	return ok();
}

CUfileError_t cuFileBufDeregister(const void *devPtr)
{
	for (struct xgds_buffer **pp = &g_buffers; *pp; pp = &(*pp)->next) {
		struct xgds_buffer *b = *pp;
		if (b->base == devPtr) {
			*pp = b->next;
			munmap(b->shadow, b->shadow_len);
			free(b);
			return ok();
		}
	}
	return err(EINVAL, "buffer is not registered");
}

static struct xgds_buffer *find_buffer(const void *buf, size_t size)
{
	for (struct xgds_buffer *b = g_buffers; b; b = b->next) {
		uintptr_t lo = (uintptr_t)b->base, hi = lo + b->size;
		uintptr_t p = (uintptr_t)buf;
		if (p >= lo && p + size <= hi)
			return b;
	}
	return NULL;
}

static CUfileError_t do_io(CUfileHandle_t fh, void *buf, size_t size, off_t file_offset, off_t buf_offset,
			   int write_op)
{
	if (!fh)
		return err(EINVAL, "handle is NULL");
	if (!size)
		return ok();
	if ((file_offset & (NVFS_BLOCK_SIZE - 1)) || (size & (NVFS_BLOCK_SIZE - 1)) ||
	    ((uintptr_t)buf & (NVFS_BLOCK_SIZE - 1)))
		return err(EINVAL, "file offset, size and buffer must be 4 KiB aligned");
	struct xgds_buffer *b = find_buffer(buf, size);
	if (!b)
		return err(EINVAL, "buffer is not registered (cuFileBufRegister)");

	uint64_t gpu_off = (uint64_t)((uintptr_t)buf - (uintptr_t)b->base) + (uint64_t)buf_offset;
	CUfileError_t ret = ok();

	for (size_t done = 0; done < size;) {
		uint64_t o = gpu_off + done;
		uint64_t in_page = o & (XGDS_GPU_PAGE - 1);
		size_t chunk = size - done;

		/*
		 * nvfs only accepts an IO that starts inside a 64 KiB GPU page (non-zero devptroff)
		 * when the whole IO stays in that page; an IO on a page boundary has no size limit.
		 * So an unaligned request is split once: the tail of that page, then the rest.
		 */
		if (in_page && chunk > XGDS_GPU_PAGE - in_page)
			chunk = (size_t)(XGDS_GPU_PAGE - in_page);

		uint8_t arg[XGDS_ARG_BUF];
		memset(arg, 0, sizeof arg);
		nvfs_ioctl_ioargs_t *io = (nvfs_ioctl_ioargs_t *)arg;
		io->cpuvaddr = (uint64_t)(uintptr_t)b->shadow;
		io->offset = (loff_t)file_offset + (loff_t)done;
		io->size = chunk;
		io->fd = fh->fd;
		io->sync = 1;
		io->optype = write_op ? 1 : 0;
		io->file_args.inum = fh->ino;
		io->file_args.generation = 0;
		io->file_args.majdev = (uint32_t)major(fh->dev);
		io->file_args.mindev = (uint32_t)minor(fh->dev);
		io->file_args.devptroff = o;
		if (ioctl(g_fs_fd, write_op ? NVFS_IOCTL_WRITE : NVFS_IOCTL_READ, arg) < 0)
			return err(errno, write_op ? "NVFS_IOCTL_WRITE" : "NVFS_IOCTL_READ");
		if ((size_t)io->ioctl_return != chunk)
			return err(EIO, "short transfer");
		done += chunk;
	}
	return ret;
}

CUfileError_t cuFileRead(CUfileHandle_t fh, void *buf, size_t size, off_t file_offset, off_t buf_offset)
{
	return do_io(fh, buf, size, file_offset, buf_offset, 0);
}

CUfileError_t cuFileWrite(CUfileHandle_t fh, void *buf, size_t size, off_t file_offset, off_t buf_offset)
{
	return do_io(fh, buf, size, file_offset, buf_offset, 1);
}
