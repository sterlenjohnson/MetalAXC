BUILD_DIR ?= build
SANITIZER_BUILD_DIR ?= build/sanitize
SANITIZER_FLAGS ?= -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined

CC      ?= clang
CFLAGS  ?= -O2 -g
override CFLAGS += -std=c11 -D_DARWIN_C_SOURCE -Wall -Wextra -Wpedantic -Wshadow -MMD -MP -I$(BUILD_DIR)
LDFLAGS ?=
NATIVE  ?= 0
LTO     ?= 0
ifeq ($(NATIVE),1)
override CFLAGS += -march=native
endif
ifeq ($(LTO),1)
override CFLAGS += -flto=thin
override LDFLAGS += -flto=thin
endif

METAL      := xcrun -sdk macosx metal
METALLIB   := xcrun -sdk macosx metallib
# fast-math stays OFF until the kernels reach oracle parity
METALFLAGS := -O2 -fno-fast-math -gline-tables-only -MMD -MP -Isrc

# A built llama.cpp checkout, the reference of test-dequant: make test-dequant GGML_DIR=...
GGML_DIR ?= $(HOME)/llama.cpp
GGML_INC := -isystem $(GGML_DIR)/ggml/include -isystem $(GGML_DIR)/ggml/src
GGML_LIB := -L$(GGML_DIR)/build/bin -lggml-base -Wl,-rpath,$(GGML_DIR)/build/bin

TARGET := $(BUILD_DIR)/metalaxc
AIR    := $(BUILD_DIR)/metalaxc.air
MLIB   := $(BUILD_DIR)/metalaxc.metallib
SRCS   := $(wildcard src/*.c)
OBJS   := $(SRCS:src/%.c=$(BUILD_DIR)/%.o)
OBJS   += $(patsubst src/%.m,$(BUILD_DIR)/%.o,$(wildcard src/*.m))
IOKIT_FW   := -framework IOKit -framework CoreFoundation
FRAMEWORKS := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -framework AudioToolbox -framework Accelerate $(IOKIT_FW)

all: $(TARGET)

# The offline Metal toolchain is optional; when present this builds a
# precompiled library, otherwise the backend compiles MSL at runtime.
metallib: $(MLIB)

$(AIR): src/sengine.metal src/quant_tables.h | $(BUILD_DIR)
	$(METAL) $(METALFLAGS) -c $< -o $@

$(MLIB): $(AIR)
	$(METALLIB) $< -o $@

$(BUILD_DIR)/msl_source.h: src/sengine.metal src/quant_tables.h tools/embed.py | $(BUILD_DIR)
	python3 tools/embed.py src/sengine.metal src/quant_tables.h > $@

$(BUILD_DIR)/metal_backend.o: $(BUILD_DIR)/msl_source.h

$(BUILD_DIR)/genx_source.h: src/genx.metal src/quant_tables.h tools/embed.py | $(BUILD_DIR)
	python3 tools/embed.py src/genx.metal src/quant_tables.h GX_MSL_SOURCE > $@

$(BUILD_DIR)/genx.o: $(BUILD_DIR)/msl_source.h $(BUILD_DIR)/genx_source.h

$(BUILD_DIR)/dattn_source.h: src/dattn.metal tools/embed.py | $(BUILD_DIR)
	python3 tools/embed.py src/dattn.metal /dev/null DA_MSL_SOURCE > $@

$(BUILD_DIR)/dattn.o: $(BUILD_DIR)/dattn_source.h

# the drafter's kernels use the weight formats of genx.metal
$(BUILD_DIR)/dflash_source.h: src/genx.metal src/dflash.metal src/quant_tables.h tools/embed.py | $(BUILD_DIR)
	cat src/genx.metal src/dflash.metal > $(BUILD_DIR)/dflash_all.metal
	python3 tools/embed.py $(BUILD_DIR)/dflash_all.metal src/quant_tables.h DF_MSL_SOURCE > $@

$(BUILD_DIR)/dflash.o: $(BUILD_DIR)/dflash_source.h

$(BUILD_DIR)/vision_source.h: src/vision.metal tools/embed.py | $(BUILD_DIR)
	python3 tools/embed.py src/vision.metal /dev/null VI_MSL_SOURCE > $@

$(BUILD_DIR)/vision.o: $(BUILD_DIR)/vision_source.h

# Haswell+ SIMD/bit-manip ISA (AVX2 + FMA + F16C + BMI1/2 + POPCNT + LZCNT) for hot C/ObjC TUs
SIMD_FLAGS := -mavx2 -mfma -mf16c -mbmi -mbmi2 -mpopcnt -mlzcnt
$(BUILD_DIR)/cpu.o $(BUILD_DIR)/cpu_expert.o $(BUILD_DIR)/skim.o $(BUILD_DIR)/serve_io.o \
$(BUILD_DIR)/gx_format.o $(BUILD_DIR)/tokenizer.o $(BUILD_DIR)/unified.o $(BUILD_DIR)/ple_cache.o \
$(BUILD_DIR)/gguf.o $(BUILD_DIR)/forward.o $(BUILD_DIR)/lookup.o $(BUILD_DIR)/dflash.o: CFLAGS += $(SIMD_FLAGS) -O3
# dequant.o keeps -ffp-contract=off so d*q-m matches ggml bit-for-bit in test-dequant
$(BUILD_DIR)/dequant.o: CFLAGS += $(SIMD_FLAGS) -O3 -ffp-contract=off

.PHONY: metallib

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS) $(FRAMEWORKS)
	ln -sf metalaxc $(BUILD_DIR)/sengine   # the old name, for scripts that still use it

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD_DIR)/%.o: src/%.m | $(BUILD_DIR)
	$(CC) $(CFLAGS) -fobjc-arc -c -o $@ $<

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_dequant: tests/test_dequant.c $(BUILD_DIR)/dequant.o src/dequant.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc $(GGML_INC) -o $@ tests/test_dequant.c $(BUILD_DIR)/dequant.o $(LDFLAGS) $(GGML_LIB)

test-dequant: $(BUILD_DIR)/test_dequant
	./$(BUILD_DIR)/test_dequant

# Qwen4's decode against saved CPU logits: make test-accuracy MODEL=... DRAFT=...
$(BUILD_DIR)/logits_ref: tests/logits_ref.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ tests/logits_ref.c

test-accuracy: $(TARGET) $(BUILD_DIR)/logits_ref
	./tests/test_accuracy.sh $(MODEL) $(DRAFT)

# Tests are linked from one object a source: a command with several sources
# writes the headers of only the last one into its .d file.
$(BUILD_DIR)/test_%.o: tests/test_%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -c -o $@ $<

$(BUILD_DIR)/test_%.o: tests/test_%.m | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -fobjc-arc -Wno-deprecated-declarations -c -o $@ $<

PLE_TEST_OBJS := $(addprefix $(BUILD_DIR)/,test_ple_cache.o ple_cache.o model.o gguf.o dequant.o cpu.o cpu_budget.o)
$(BUILD_DIR)/test_ple_cache: $(PLE_TEST_OBJS)
	$(CC) -o $@ $(PLE_TEST_OBJS) $(LDFLAGS) $(IOKIT_FW)

test-ple-cache: $(BUILD_DIR)/test_ple_cache
	./$(BUILD_DIR)/test_ple_cache

# The reader, tokenizer, slab, dequantizer and sampler: no model file, no GPU.
CORE_TEST_OBJS := $(addprefix $(BUILD_DIR)/,test_core.o slab.o cpu.o cpu_budget.o dequant.o gguf.o model.o tokenizer.o serve_io.o lookup.o)
$(BUILD_DIR)/test_core: $(CORE_TEST_OBJS)
	$(CC) -o $@ $(CORE_TEST_OBJS) $(LDFLAGS) $(IOKIT_FW)

$(BUILD_DIR)/test_dattn: $(addprefix $(BUILD_DIR)/,test_dattn.o dattn.o dotmake.o dotpatch.o)
	$(CC) -o $@ $^ $(FRAMEWORKS)

test-dattn: $(BUILD_DIR)/test_dattn
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/test_dattn

test-core: $(BUILD_DIR)/test_core
	./$(BUILD_DIR)/test_core

# Tile attention kernels against each other on random data: GPU, no model file.
$(BUILD_DIR)/bench_attn: tests/bench_attn.m | $(BUILD_DIR)
	$(CC) -O2 -Wall -Wextra -fobjc-arc -o $@ $< $(FRAMEWORKS)

$(BUILD_DIR)/sengine_inlined.metal: src/sengine.metal src/quant_tables.h | $(BUILD_DIR)
	awk '/^#include "quant_tables.h"/ { while ((getline l < "src/quant_tables.h") > 0) print l; next } { print }' $< > $@

bench-attn: $(BUILD_DIR)/bench_attn $(BUILD_DIR)/sengine_inlined.metal
	./$(BUILD_DIR)/bench_attn $(BUILD_DIR)/sengine_inlined.metal 1 0 17 0 350 0 512 0 509 1003 512 3000

# The 8-bit prompt product alone, checked against the CPU: MACs a clock do not depend on heat.
$(BUILD_DIR)/bench_dot: tests/bench_dot.m src/dotpatch.c src/dotmake.h | $(BUILD_DIR)
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -fobjc-arc -Isrc -o $@ tests/bench_dot.m src/dotpatch.c $(FRAMEWORKS) -framework IOKit

bench-dot: $(BUILD_DIR)/bench_dot $(BUILD_DIR)/sengine_inlined.metal
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/bench_dot $(BUILD_DIR)/sengine_inlined.metal mm_dot 512 64 64 64

# Joules by kind of work: arithmetic, the card's memory, PCIe, waiting. GPU, no model file; start it cool.
$(BUILD_DIR)/bench_joule: tests/bench_joule.m | $(BUILD_DIR)
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -fobjc-arc -o $@ $< $(FRAMEWORKS) -framework IOKit

bench-joule: $(BUILD_DIR)/bench_joule
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/bench_joule

# Key block selection against a CPU sort: GPU, no model file.
$(BUILD_DIR)/bench_select: tests/bench_select.m | $(BUILD_DIR)
	$(CC) -O2 -Wall -Wextra -fobjc-arc -o $@ $< $(FRAMEWORKS)

bench-select: $(BUILD_DIR)/bench_select $(BUILD_DIR)/sengine_inlined.metal
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/bench_select $(BUILD_DIR)/sengine_inlined.metal 1 2100 1 128000 4 30000 16 3000 64 9001 256 30000 256 129000

# Quantized KV rows and the decode attention against the CPU: GPU, no model file.
$(BUILD_DIR)/test_kvq: tests/test_kvq.m | $(BUILD_DIR)
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -mf16c -fobjc-arc -o $@ $< $(FRAMEWORKS)

test-kvq: $(BUILD_DIR)/test_kvq $(BUILD_DIR)/sengine_inlined.metal
	./$(BUILD_DIR)/test_kvq $(BUILD_DIR)/sengine_inlined.metal

# The general backend's matrix kernels against the CPU dequantizer: GPU, no model file.
$(BUILD_DIR)/genx_inlined.metal: src/genx.metal src/quant_tables.h | $(BUILD_DIR)
	awk '/^\#include "quant_tables.h"/ { while ((getline l < "src/quant_tables.h") > 0) print l; next } { print }' $< > $@

$(BUILD_DIR)/bench_genx: tests/bench_genx.m $(BUILD_DIR)/gx_format.o $(BUILD_DIR)/dequant.o $(BUILD_DIR)/gguf.o src/gx_format.h src/quant_tables.h | $(BUILD_DIR)
	$(CC) -O2 -Wall -Wextra -Wno-deprecated-declarations -Isrc -fobjc-arc -o $@ tests/bench_genx.m $(BUILD_DIR)/gx_format.o $(BUILD_DIR)/dequant.o $(BUILD_DIR)/gguf.o $(LDFLAGS) $(FRAMEWORKS)

bench-genx: $(BUILD_DIR)/bench_genx $(BUILD_DIR)/genx_inlined.metal
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/bench_genx $(BUILD_DIR)/genx_inlined.metal $(ARGS)

# The HTTP server against a stand-in engine: tools, queue, cancelling, restarts.
test-serve:
	python3 tests/test_serve.py

# DSpark drafters against the CPU, alone (test_dspark) and as the Qwen4 backend calls them
# (test_draft_backend, which includes metal_backend.m). GPU, small files made by the tests;
# LFM8 DSpark too if it is there. Exit status 77: no discrete GPU, nothing was tested.
DSPARK_TEST_OBJS := $(addprefix $(BUILD_DIR)/,test_dspark.o dflash.o dotmake.o dotpatch.o gx_format.o dequant.o gguf.o cpu.o)
$(BUILD_DIR)/test_dspark: $(DSPARK_TEST_OBJS)
	$(CC) -o $@ $(DSPARK_TEST_OBJS) $(LDFLAGS) $(FRAMEWORKS)

DRAFT_TEST_OBJS := $(BUILD_DIR)/test_draft_backend.o $(filter-out $(BUILD_DIR)/main.o $(BUILD_DIR)/metal_backend.o,$(OBJS))
$(BUILD_DIR)/test_draft_backend.o: $(BUILD_DIR)/msl_source.h
$(BUILD_DIR)/test_draft_backend.o: CFLAGS += -w   # metal_backend.o shows them
$(BUILD_DIR)/test_draft_backend: $(DRAFT_TEST_OBJS)
	$(CC) -o $@ $(DRAFT_TEST_OBJS) $(LDFLAGS) $(FRAMEWORKS)

test-dspark: $(BUILD_DIR)/test_dspark $(BUILD_DIR)/test_draft_backend
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/test_dspark
	lockf /private/tmp/sengine-gpu.lock ./$(BUILD_DIR)/test_draft_backend

$(BUILD_DIR)/test_skim: tests/test_skim.c $(BUILD_DIR)/skim.o
	$(CC) -O2 -Wall -Wextra -mf16c -o $@ tests/test_skim.c $(BUILD_DIR)/skim.o

test-skim: $(BUILD_DIR)/test_skim
	./$(BUILD_DIR)/test_skim

# Host-only tests: no model file, no GPU.
test: test-ple-cache test-core test-serve test-skim

# Host tests with ASan/UBSan in a separate tree; normal build artifacts are untouched.
test-sanitize:
	$(MAKE) -B BUILD_DIR=$(SANITIZER_BUILD_DIR) CFLAGS="$(SANITIZER_FLAGS)" LDFLAGS="$(SANITIZER_FLAGS)" test-core test-ple-cache test-serve

# A real model behind the server: make test-model MODEL=file.gguf
test-model: $(TARGET)
	lockf -t 0 /private/tmp/sengine-gpu.lock python3 tests/test_model.py $(MODEL)

# Opt-in GPU regression: force host chunks back during four serve turns.
test-missing-chunk: $(TARGET)
	lockf -t 0 /private/tmp/sengine-gpu.lock python3 tests/test_missing_chunk.py $(MODEL)

clean:
	rm -rf $(BUILD_DIR)

-include $(wildcard $(BUILD_DIR)/*.d)

.PHONY: all clean test test-sanitize test-serve test-accuracy test-model test-missing-chunk test-dequant test-ple-cache test-core test-skim test-dspark test-kvq bench-attn bench-dot bench-joule bench-select bench-genx
