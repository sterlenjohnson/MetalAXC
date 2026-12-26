CC      ?= clang
CFLAGS  ?= -O2 -g
CFLAGS  += -std=c11 -D_DARWIN_C_SOURCE -Wall -Wextra -Wpedantic -Wshadow -MMD -MP -Ibuild
LDFLAGS ?=

METAL      := xcrun -sdk macosx metal
METALLIB   := xcrun -sdk macosx metallib
# fast-math stays OFF until the kernels reach oracle parity
METALFLAGS := -O2 -fno-fast-math -gline-tables-only -MMD -MP -Isrc

# A built llama.cpp checkout, the reference of test-dequant: make test-dequant GGML_DIR=...
GGML_DIR ?= $(HOME)/llama.cpp
GGML_INC := -isystem $(GGML_DIR)/ggml/include -isystem $(GGML_DIR)/ggml/src
GGML_LIB := -L$(GGML_DIR)/build/bin -lggml-base -Wl,-rpath,$(GGML_DIR)/build/bin

TARGET := build/metalaxc
AIR    := build/metalaxc.air
MLIB   := build/metalaxc.metallib
SRCS   := $(wildcard src/*.c)
OBJS   := $(SRCS:src/%.c=build/%.o)
OBJS   += $(patsubst src/%.m,build/%.o,$(wildcard src/*.m))
FRAMEWORKS := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -framework AudioToolbox -framework Accelerate

all: $(TARGET)

# The offline Metal toolchain is optional; when present this builds a
# precompiled library, otherwise the backend compiles MSL at runtime.
metallib: $(MLIB)

$(AIR): src/sengine.metal src/quant_tables.h | build
	$(METAL) $(METALFLAGS) -c $< -o $@

$(MLIB): $(AIR)
	$(METALLIB) $< -o $@

build/msl_source.h: src/sengine.metal src/quant_tables.h tools/embed.py | build
	python3 tools/embed.py src/sengine.metal src/quant_tables.h > $@

build/metal_backend.o: build/msl_source.h

build/genx_source.h: src/genx.metal src/quant_tables.h tools/embed.py | build
	python3 tools/embed.py src/genx.metal src/quant_tables.h GX_MSL_SOURCE > $@

build/genx.o: build/msl_source.h build/genx_source.h

# the drafter's kernels use the weight formats of genx.metal
build/dflash_source.h: src/genx.metal src/dflash.metal src/quant_tables.h tools/embed.py | build
	cat src/genx.metal src/dflash.metal > build/dflash_all.metal
	python3 tools/embed.py build/dflash_all.metal src/quant_tables.h DF_MSL_SOURCE > $@

build/dflash.o: build/dflash_source.h

build/vision_source.h: src/vision.metal tools/embed.py | build
	python3 tools/embed.py src/vision.metal /dev/null VI_MSL_SOURCE > $@

build/vision.o: build/vision_source.h

# AVX2 + FMA + F16C only in the CPU expert kernels (Haswell and later)
build/cpu_expert.o: CFLAGS += -mavx2 -mfma -mf16c -O3

.PHONY: metallib

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS) $(FRAMEWORKS)
	ln -sf metalaxc build/sengine   # the old name, for scripts that still use it

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/%.o: src/%.m | build
	$(CC) $(CFLAGS) -fobjc-arc -c -o $@ $<

build:
	mkdir -p build

build/test_dequant: tests/test_dequant.c src/dequant.c src/dequant.h | build
	$(CC) $(CFLAGS) -Isrc $(GGML_INC) -o $@ tests/test_dequant.c src/dequant.c $(GGML_LIB)

test-dequant: build/test_dequant
	./build/test_dequant

PLE_TEST_SRCS := src/ple_cache.c src/model.c src/gguf.c src/dequant.c src/cpu.c
build/test_ple_cache: tests/test_ple_cache.c $(PLE_TEST_SRCS) src/ple_cache.h | build
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_ple_cache.c $(PLE_TEST_SRCS)

test-ple-cache: build/test_ple_cache
	./build/test_ple_cache

# The reader, tokenizer, slab and dequantizer: no model file, no GPU.
CORE_TEST_SRCS := src/slab.c src/cpu.c src/dequant.c src/gguf.c src/tokenizer.c
build/test_core: tests/test_core.c $(CORE_TEST_SRCS) | build
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_core.c $(CORE_TEST_SRCS)

test-core: build/test_core
	./build/test_core

# Tile attention kernels against each other on random data: GPU, no model file.
build/bench_attn: tests/bench_attn.m | build
	$(CC) -O2 -Wall -Wextra -fobjc-arc -o $@ $< $(FRAMEWORKS)

build/sengine_inlined.metal: src/sengine.metal src/quant_tables.h | build
	awk '/^#include "quant_tables.h"/ { while ((getline l < "src/quant_tables.h") > 0) print l; next } { print }' $< > $@

bench-attn: build/bench_attn build/sengine_inlined.metal
	./build/bench_attn build/sengine_inlined.metal 1 0 17 0 350 0 512 0 509 1003 512 3000

# Key block selection against a CPU sort: GPU, no model file.
build/bench_select: tests/bench_select.m | build
	$(CC) -O2 -Wall -Wextra -fobjc-arc -o $@ $< $(FRAMEWORKS)

bench-select: build/bench_select build/sengine_inlined.metal
	lockf /private/tmp/sengine-gpu.lock ./build/bench_select build/sengine_inlined.metal 1 2100 16 3000 64 9001 256 30000 256 129000

# Quantized KV rows and the decode attention against the CPU: GPU, no model file.
build/test_kvq: tests/test_kvq.m | build
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -mf16c -fobjc-arc -o $@ $< $(FRAMEWORKS)

test-kvq: build/test_kvq build/sengine_inlined.metal
	./build/test_kvq build/sengine_inlined.metal

# The general backend's matrix kernels against the CPU dequantizer: GPU, no model file.
build/genx_inlined.metal: src/genx.metal src/quant_tables.h | build
	awk '/^\#include "quant_tables.h"/ { while ((getline l < "src/quant_tables.h") > 0) print l; next } { print }' $< > $@

build/bench_genx: tests/bench_genx.m src/gx_format.c src/gx_format.h src/dequant.c src/gguf.c src/quant_tables.h | build
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -Isrc -fobjc-arc -o $@ tests/bench_genx.m src/gx_format.c src/dequant.c src/gguf.c $(FRAMEWORKS)

bench-genx: build/bench_genx build/genx_inlined.metal
	lockf /private/tmp/sengine-gpu.lock ./build/bench_genx build/genx_inlined.metal $(ARGS)

# The HTTP server against a stand-in engine: tools, queue, cancelling, restarts.
test-serve:
	python3 tests/test_serve.py

# Host-only tests: no model file, no GPU.
test: test-ple-cache test-core test-serve

# A real model behind the server: make test-model MODEL=file.gguf
test-model: $(TARGET)
	lockf -t 0 /private/tmp/sengine-gpu.lock python3 tests/test_model.py $(MODEL)

clean:
	rm -rf build

-include $(wildcard build/*.d)

.PHONY: all clean test test-serve test-model test-dequant test-ple-cache test-core test-kvq bench-attn bench-select bench-genx
