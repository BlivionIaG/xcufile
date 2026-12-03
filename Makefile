# SPDX-License-Identifier: Apache-2.0
# xcufile - cuFile subset over nvidia-fs (Xavier GDS port). Owner: GdsPort.
# On the board (the 64 KiB L5 boot with nvidia_p2p + nvidia_fs loaded):
#   make && make apitest && ./tools/../build/xcufile_apitest FILE 1048576
CC ?= gcc
CFLAGS ?= -O2 -g -Wall -Wextra -fPIC
CPPFLAGS += -Iinclude -I.
CUDA_INC ?= /usr/local/cuda-12.6/targets/aarch64-linux/include
BUILD := build

LIB := $(BUILD)/libxcufile.so.0
OBJ := $(BUILD)/xcufile.o

all: $(LIB) $(BUILD)/libxcufile.so

$(BUILD):
	mkdir -p $@

$(OBJ): src/xcufile.c include/xcufile.h nvfs_abi.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ src/xcufile.c

$(LIB): $(OBJ)
	$(CC) -shared -Wl,-soname,libxcufile.so.0 -o $@ $(OBJ)

$(BUILD)/libxcufile.so: $(LIB)
	ln -sf libxcufile.so.0 $@

apitest: $(BUILD)/xcufile_apitest

$(BUILD)/xcufile_apitest: tools/xcufile_apitest.c $(LIB) include/xcufile.h | $(BUILD)
	$(CC) $(CPPFLAGS) -I$(CUDA_INC) $(CFLAGS) -o $@ tools/xcufile_apitest.c \
		-L$(BUILD) -lxcufile -L/usr/lib/aarch64-linux-gnu -lcuda -Wl,-rpath,'$$ORIGIN'

writetest: $(BUILD)/xcufile_writetest

$(BUILD)/xcufile_writetest: tools/xcufile_writetest.c $(LIB) include/xcufile.h | $(BUILD)
	$(CC) $(CPPFLAGS) -I$(CUDA_INC) $(CFLAGS) -o $@ tools/xcufile_writetest.c \
		-L$(BUILD) -lxcufile -L/usr/lib/aarch64-linux-gnu -lcuda -Wl,-rpath,'$$ORIGIN'

smoke: $(BUILD)/xgds_smoke

$(BUILD)/xgds_smoke: tools/xgds_smoke.c nvfs_abi.h | $(BUILD)
	$(CC) $(CPPFLAGS) -I$(CUDA_INC) $(CFLAGS) -o $@ tools/xgds_smoke.c \
		-L/usr/lib/aarch64-linux-gnu -lcuda

clean:
	rm -rf $(BUILD)

.PHONY: all apitest smoke clean
