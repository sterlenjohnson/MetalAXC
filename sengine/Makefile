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

CORE_TEST_SRCS := src/slab.c src/cpu.c src/dequant.c src/gguf.c src/tokenizer.c src/governor.c
build/test_core: tests/test_core.c $(CORE_TEST_SRCS) | build
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_core.c $(CORE_TEST_SRCS)

test-core: build/test_core
	./build/test_core

# Standalone Rust thermal/RAM governor helper daemon.
govd:
	cargo build --release --manifest-path govd/Cargo.toml

test-govd:
	cargo test --manifest-path govd/Cargo.toml

# Host-only tests: no model file, no GPU.
test: test-ple-cache test-core

clean:
	rm -rf build

-include $(wildcard build/*.d)

.PHONY: all clean test test-dequant test-ple-cache test-core govd test-govd
