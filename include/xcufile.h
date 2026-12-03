/* SPDX-License-Identifier: Apache-2.0 */
/*
 * xcufile.h - a small, source-compatible subset of NVIDIA's cuFile API for the Xavier GDS port.
 *
 * Why: NVIDIA's libcufile rejects Xavier ("Model Not Supported"), but nvidia-fs exposes the MAP/READ/WRITE ioctls
 * that the GDS data path needs. This header keeps the calls a cuFile consumer already makes
 * (cuFileDriverOpen, cuFileHandleRegister, cuFileBufRegister, cuFileRead/Write) so such a consumer can be pointed at
 * xcufile instead, without touching its code. Only the synchronous, single-GPU surface is implemented.
 *
 * Decision and evidence: docs/decisions/0022-xcufile-opensource-gds.md, docs/research/omarchy-port/39-gds-port.md.
 * Maturity: M1 passed (byte-exact reads through nvfs at 64 KiB - 4 MiB); write/async are not gate-tested yet.
 */
#ifndef XCUFILE_H
#define XCUFILE_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	CU_FILE_SUCCESS = 0,
	CU_FILE_IO_ERROR = 1,
	CU_FILE_INVALID_VALUE = 2,
	CU_FILE_DRIVER_NOT_INITIALIZED = 3,
	CU_FILE_NOT_SUPPORTED = 4,
	CU_FILE_INTERNAL_ERROR = 5,
	CU_FILE_UNKNOWN_ERROR = 6,
} CUfileOpError;

typedef struct {
	CUfileOpError err;
	const char *err_str;
} CUfileError_t;

typedef enum {
	CU_FILE_HANDLE_TYPE_OPAQUE_FD = 1,
} CUfileFileHandleType;

typedef struct {
	CUfileFileHandleType type;
	union {
		int fd;
	} handle;
} CUfileDescr_t;

typedef struct CUfileHandle_st *CUfileHandle_t;

CUfileError_t cuFileDriverOpen(void);
CUfileError_t cuFileDriverClose(void);
const char *cuFileGetErrorString(CUfileError_t err);
const char *cuFileGetErrorStringErrorCode(CUfileError_t err);

CUfileError_t cuFileHandleRegister(CUfileHandle_t *fh, CUfileDescr_t *descr);
CUfileError_t cuFileHandleDeregister(CUfileHandle_t fh);

/* devPtr: a CUDA device pointer (cudaMalloc / cudaHostAlloc via UVA / cudaMallocManaged) */
CUfileError_t cuFileBufRegister(const void *devPtr, size_t size, int flags);
CUfileError_t cuFileBufDeregister(const void *devPtr);

CUfileError_t cuFileRead(CUfileHandle_t fh, void *buf, size_t size, off_t file_offset, off_t buf_offset);
CUfileError_t cuFileWrite(CUfileHandle_t fh, void *buf, size_t size, off_t file_offset, off_t buf_offset);

#ifdef __cplusplus
}
#endif

#endif
