# sengine: Qwen4-35B on a 2019 MacBook Pro

sengine is an inference engine written from scratch in C and Metal for one
machine: the 16-inch MacBook Pro with an Intel i9-9880H, 16 GB of RAM and a
Radeon Pro 5600M (8 GB). Its main model is **Qwen4-35B-A3B**, a
mixture-of-experts model whose 22.8 GiB file is larger than RAM.

It reads prompts at about 600 tokens per second and writes about 30.

Status on 2026-12-23, branch `sengine-df-all`. The reasons and measurements
behind it are in [`DESIGN.md`](DESIGN.md).

## Speed

File: `UD-IQ2_XS`. One or two runs each from a cool start; long runs get slower
as the machine heats up.

| Prompt | Time to read | Tokens/s |
|---:|---:|---:|
| 2,048 tokens | 3.3 s | 620 |
| 4,096 | 6.7 s | 611 |
| 12,288 | 21.7 s | 567 |
| 30,000 | 53 s | 562 |
| 75,000 | 178 s | 422 |
| 131,000 | 336 s | 390 |

| Writing | Tokens/s |
|---|---:|
| after a short question (400 tokens) | 37 |
| after 3,000 tokens (300 tokens) | 32 |
| after 30,000 (300 tokens) | 28 |
| after 129,000 (120 tokens) | 21 |

The 4,096-token prompt and the short question were timed on the current build, the
other rows shortly before the latest prompt speedup (about 2%).

### Against llama.cpp

Same file and machine, llama.cpp `ce04536` with Vulkan (MoltenVK) and the best
settings of those tried. One run each. sengine read real text, llama.cpp the
tokens of `llama-bench`.

| | sengine | llama.cpp | |
|---|---:|---:|---:|
| 2k prompt | 620 tok/s | 166 | 3.7x |
| 4k prompt | 611 | 176 | 3.5x |
| 12k prompt | 567 | 121 | 4.7x |
| 30k prompt | 562 | GPU error (tried once) | |
| writing | about 30 | 7-8 | about 4x |

llama.cpp needed a small local patch to run this model here (a missing barrier in
its `top_k_mask` shader under MoltenVK).

### Accuracy

Loss on 1,023 tokens of real text after an 11,264-token prompt, lower is better:
**1.219** with the 8-bit kernels in use, 1.224 with full 32-bit math. The
difference is within the error of the test (0.005). Both pick the same next token
96% of the time.

## Try it

You need Xcode's command line tools and both parts of the model file in one folder.

```sh
make
M=~/models/qwen4-raw/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
tools/ask.sh $M 'Explain in three sentences why the sky is blue.' 400
```

The last number is how many tokens it writes. The model thinks first, so leave it
a few hundred. The answer appears when all of them are done.

Settings go in front:

```sh
SG_CTX=32768 SG_SESSION=chat.sess tools/ask.sh $M 'your question' 400
```

| Setting | What it does |
|---|---|
| `SG_CTX=n` | Longest conversation, up to 262144. Default: just enough for the prompt and answer. The longest prompt tested is 131,000 tokens. More context leaves less VRAM for experts. |
| `SG_SESSION=file` | Saves the conversation state, so a long prompt that begins the same way is not read again in full. No gain on short prompts. |
| `SG_VRAM_GIB=n` | VRAM to use. `ask.sh` sets 7.0. |
| `SG_KV_TYPE=q8\|q4\|f32` | Precision of the attention memory. Default: q8, and q4 past 64k tokens. |
| `SG_USAGE=file` | Remembers which experts were used and loads those first next time. |
| `SG_RAM_KEEP=1` | Never gives RAM back to other apps. |
| `SG_PACE=1` | No pauses when the machine is hot. |

Close other GPU-heavy apps first, and run one model at a time.

## Use it from other programs

```bash
python3 tools/serve.py MODEL.gguf     # http://127.0.0.1:8090, 131072 tokens of context
```

| API | Address to enter |
|---|---|
| OpenAI chat and Responses | `http://127.0.0.1:8090/v1` |
| Anthropic Messages | `http://127.0.0.1:8090` |
| Ollama | `http://127.0.0.1:8090` |

The model name is `qwen4-35b-a3b` or `dory2-4b`, depending on the file, and any
API key works. Add `-nothink` to the name for answers without thinking, for
example as the small model that writes titles in OpenCode. Only this Mac can
connect. One request runs at a time, and a chat that continues reuses what was
already read. Tool calls work in the OpenAI and Anthropic APIs; with Ollama they
are untested. Images are refused.

One request runs at a time; others wait, and a waiting stream gets a keep-alive
line every 10 seconds. OpenCode by default writes a summary of a long
conversation in the background, at about 54,000 tokens of a 131,072-token
context. That is a second long request, and the conversation has to be read
again after it. Turn it off in `opencode.json`:

```json
"compaction": { "background": false }
```

The server keeps its 6.5 GiB of experts in RAM. `SG_RAM_KEEP=0` lets it give
some back when other programs need memory: that passed one short chat after a
fix, at roughly half the speed on a hot machine, so it is off. After an engine
error or a GPU reset the server stops and does not restart itself.

### Nemotron Dory 2 4B

```bash
python3 tools/serve.py NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf --loops 2
```

This model runs its 24 middle layers in a loop. `--loops` goes from 1 (fastest)
to 4 (most accurate); 2 is the default. It takes 5.3 GiB of VRAM with 131072
tokens of context at 2 loops, and nothing stays in RAM. The longest prompt tried
so far is 16384 tokens.

| Loops | Reads, 2048 tokens | Writes |
|---|---|---|
| 1 | 370 tok/s | 62 tok/s |
| 2 | 249 tok/s | 43 tok/s |
| 4 | 143 tok/s | 19 tok/s |
| 4, llama.cpp (PR 32766, Vulkan) | 39 tok/s | 5.3 tok/s |

One series on 2026-12-23. The machine was already warm for the 2 and 4 loop
rows, so they are on the low side. Through the server, on a hot machine, it wrote
14-22 tok/s at 2 loops. Checked against llama.cpp in fp32: the most likely token
is the same at 153 of 153 positions.

A short request that has nothing to do with a long conversation runs beside it,
so the conversation is not read again.

## Where the model lives

| Part | Size | Place |
|---|---:|---|
| Experts | 9.9 GiB | VRAM and RAM, each expert in one of them |
| Word-group table (PLE) | 10.8 GiB | SSD, about 1 KiB read per token |
| Everything else | 2 GiB | VRAM |

At 128k tokens it used 7.6 GiB of VRAM and at most 7.3 GiB of RAM.

**When other apps need memory** (less than 28% free), sengine gives RAM back in
256 MiB pieces and reads those experts from the SSD until there is room again.
In a test where another program took 4 GB during a 900-token answer, swap did not
grow (631 MB without this) and the answer took 32.5 s instead of 27.3. The text
was the same.

## What makes it fast

- **Prompts go through in blocks of 2,048 tokens**, so each weight is unpacked
  once for many tokens.
- **8-bit dot products.** The GPU has an instruction for them that Metal never
  uses. sengine patches it into its own compiled kernels, checks the result
  against the CPU at every start, and falls back to 16-bit math if anything is off.
- **Experts are placed by use.** The prompt shows which ones the answer will
  need, and those move to VRAM: 96-97% of the next 64 tokens' experts are found there.
- **One GPU submission per written token**, with the next prepared meanwhile.
- **Kernels shaped for this GPU**: few registers per thread, no memory rows exactly
  32 KB apart.

## Limits

- **No chat or server for Qwen4 yet**, and the menu-bar app does not use this
  engine. It answers one prompt per start, always picks the likeliest token, and
  shows the answer only at the end.
- **It does not stop by itself.** It writes the number of tokens asked for;
  `ask.sh` cuts the text at the end of the answer.
- `sengine metal-slabs` was built as a test command. It reports "mismatched vs CPU
  FAIL" and exits with 1 even when all went well, because `ask.sh` passes
  placeholder reference tokens.
- **Speculative decoding is off.** MTP is slower here. The DFlash 2 drafter ranged
  from 0.89x to 1.20x in its three-prompt test, and helps only with predictable text.
- **Heat.** After several long runs macOS slows the CPU, once to 20%, and a 12k prompt
  then took 72 s instead of 22. Let it cool before timing anything.
- **Ornith 1.5 gives wrong output on this branch.** Its support is on
  `sengine-bonsai2`, not merged yet.

## Tests

```sh
make test            # n-gram cache, no GPU or model needed
make test-kvq        # 8-bit and 4-bit attention memory
make bench-attn      # attention kernels
make bench-select    # block selection for long contexts, checked against a CPU sort
make test-dequant    # weight formats against ggml (needs a llama.cpp build)
```

## Files

```
src/metal_backend.m   Qwen4 on the GPU: memory, prompt blocks, decode
src/sengine.metal     its kernels
src/dotpatch.c        the 8-bit dot product patch
src/ple_cache.c       n-gram table reads from the SSD
src/stream.c          expert reads from the SSD
src/dflash.*          the DFlash 2 drafter
src/genx.*            the backend for other models (`sengine run MODEL.gguf`, `sengine serve`)
src/cpu.c, forward.c  slow CPU reference used to check the GPU
src/gguf.c, model.c, tokenizer.c   model file, parameters, tokenizer
tools/ask.sh          one question, one answer
DESIGN.md             design, measurements, what did not work
```
