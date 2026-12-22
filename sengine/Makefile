CC      ?= clang
CFLAGS  ?= -O2 -g
CFLAGS  += -std=c11 -D_DARWIN_C_SOURCE -Wall -Wextra -Wpedantic -Wshadow -MMD -MP -Ibuild
LDFLAGS ?=

METAL      := xcrun -sdk macosx metal
METALLIB   := xcrun -sdk macosx metallib
# fast-math stays OFF until the kernels reach oracle parity
METALFLAGS := -O2 -fno-fast-math -gline-tables-only -MMD -MP -Isrc

# Reference ggml build used as the oracle by test-dequant.
GGML_DIR ?= /Users/sterlenjohnson/llama-attn
GGML_INC := -isystem $(GGML_DIR)/ggml/include -isystem $(GGML_DIR)/ggml/src
GGML_LIB := -L$(GGML_DIR)/build/bin -lggml-base -Wl,-rpath,$(GGML_DIR)/build/bin

TARGET := build/sengine
AIR    := build/sengine.air
MLIB   := build/sengine.metallib
SRCS   := $(wildcard src/*.c)
OBJS   := $(SRCS:src/%.c=build/%.o)
OBJS   += $(patsubst src/%.m,build/%.o,$(wildcard src/*.m))
FRAMEWORKS := -framework Metal -framework Foundation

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

# AVX2 + FMA + F16C only in the CPU expert kernels (Haswell and later)
build/cpu_expert.o: CFLAGS += -mavx2 -mfma -mf16c -O3

.PHONY: metallib

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS) $(FRAMEWORKS)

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

# Tile attention kernels against each other on random data: GPU, no model file.
build/bench_attn: tests/bench_attn.m | build
	$(CC) -O2 -Wall -Wextra -fobjc-arc -o $@ $< $(FRAMEWORKS)

build/sengine_inlined.metal: src/sengine.metal src/quant_tables.h | build
	awk '/^#include "quant_tables.h"/ { while ((getline l < "src/quant_tables.h") > 0) print l; next } { print }' $< > $@

bench-attn: build/bench_attn build/sengine_inlined.metal
	./build/bench_attn build/sengine_inlined.metal 1 0 17 0 350 0 512 0 509 1003 512 3000

# Quantized KV rows and the decode attention against the CPU: GPU, no model file.
build/test_kvq: tests/test_kvq.m | build
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -mf16c -fobjc-arc -o $@ $< $(FRAMEWORKS)

test-kvq: build/test_kvq build/sengine_inlined.metal
	./build/test_kvq build/sengine_inlined.metal

# Host-only tests: no model file, no GPU.
test: test-ple-cache

clean:
	rm -rf build

-include $(wildcard build/*.d)

.PHONY: all clean test test-dequant test-ple-cache test-kvq bench-attn
