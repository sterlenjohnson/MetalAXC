# MetalAXC: local AI on an Intel MacBook Pro

MetalAXC is a local LLM inference engine for the 16-inch 2019 Intel MacBook Pro. It runs
GGUF models on the AMD Radeon Pro 5600M under macOS, is written in C and Metal, and works
with apps through OpenAI, Anthropic and Ollama compatible APIs.

## Why I built this

I created this engine because Ollama only uses the CPU on an Intel Mac, and LM Studio
for Mac only supports the M series. Running T2 Linux showed me there was more potential in this
graphics card and this laptop. Yes, heat is the issue. But even though the Golden Gate
has closed on Intel Macs (yes, I know it's a bridge), there is still untapped potential
here, without having to go to Linux just yet.

## The details

MetalAXC is an LLM inference engine written from scratch in C and Metal (the name: Metal,
AMD, x86, C). It is built for one machine: the 16-inch 2019 MacBook Pro with an Intel
i9-9880H, 16 GB of RAM and a Radeon Pro 5600M with 8 GB.

- **It runs models larger than this Mac's memory.** The main one, Qwen4-35B-A3B, is a
  22.8 GiB file. From a cool start it reads prompts at up to 780 tokens per second and writes 38;
  on a hot Mac 340 and 30.
- **It is faster than llama.cpp here** on all 19 models compared, at a 2,048-token prompt.
- **It works with your apps** through the OpenAI, Anthropic and Ollama APIs. Tool calls
  were tested with the first two.
- **It reads pictures**, and with some models video and sound.
- **It drafts ahead** with DFlash and DFlash 2, which makes writing about 1.5 times as fast
  on the models that have a drafter.
- **Heat is the limit.** Full speed lasts 30 to 40 seconds from a cool start; see [Limits](#limits).

The code also calls it sengine, its working name. This page describes 2026-12-29. The reasons and measurements are in
[`DESIGN.md`](DESIGN.md).

## Speed

Qwen4-35B-A3B, file `UD-IQ2_XS`, 2026-12-27. One to four runs each from a cool start, only the
12,288 and 75,000 rows began on a warmer Mac. Long runs get slower as the machine heats up.

| Prompt | Time to read | Tokens/s |
|---:|---:|---:|
| 2,048 tokens | 2.6 s | 782 |
| 4,096 | 5.6 s | 737 |
| 12,288 | 18.2 s | 676 |
| 30,000 | 50 s | 602 |
| 75,000 | 182 s | 413 |
| 131,000 | 316 s | 414 |

| Writing | Tokens/s |
|---|---:|
| after a short question (300 tokens) | 42 |
| after 2,048 tokens (128 tokens) | 38 |
| after 12,288 (300 tokens) | 38 |
| after 30,000 (300 tokens) | 36 |
| after 131,000 (120 tokens) | 27 |

### On a hot Mac

After about 45 seconds of work macOS holds the graphics card at about 32 W in place of 50. So in long
sessions these numbers count: minutes 6 to 10 of ten minutes without a break, through the server,
each request a new text of about 7,000 tokens with 300 tokens written.

| | reads | writes | first token | whole request |
|---|---:|---:|---:|---:|
| Qwen4 | 342 | 30.1 | 20.5 s | 30.5 s |
| Qwen4 with DFlash 2 | 331 | 39.8 | 21.1 s | 28.7 s |
| Ornith 1.5 9B | 289 | 24.7 | 24.2 s | 36.3 s |

The same test gives results up to 9 % apart for Qwen4.

### Against llama.cpp

Same file and machine, llama.cpp `ce04536` with Vulkan (MoltenVK) and the best
settings of those tried, one run each; MetalAXC as above. MetalAXC read real text, llama.cpp the
tokens of `llama-bench`.

| | MetalAXC | llama.cpp | |
|---|---:|---:|---:|
| 2k prompt | 782 tok/s | 166 | 4.7x |
| 4k prompt | 737 | 176 | 4.2x |
| 12k prompt | 676 | 121 | 5.6x |
| 30k prompt | 602 | GPU error (tried once) | |
| writing | about 38 | 7-8 | about 5x |

llama.cpp needed a small local patch to run this model here (a missing barrier in
its `top_k_mask` shader under MoltenVK).

### Other models against llama.cpp

A 2,048-token prompt, then 128 tokens written; tokens per second from a cool machine.
MetalAXC on 2026-12-27, one or two runs each on the same text; llama.cpp on 2026-12-26, two or
three runs, on the tokens of `llama-bench`. Models with experts in RAM write faster or slower
depending on the text: Cascade 3 wrote 74 on another one. llama.cpp `ce04536` (Dory 2: PR 32766) on MoltenVK with
flash attention off (two to three times faster here than on).

<!-- models -->
| Model | reads | llama.cpp | writes | llama.cpp |
|---|---:|---:|---:|---:|
| Qwen4 35B | 782 | 151 | 38.2 | 7.6 |
| Gemma 4 26B | 984 | 38 | 29.6 | 9.3 |
| gpt-oss 20B | 1,082 | 74 | 35.4 | 9.3 |
| Qwen3.6 35B | 970 | 70 | 40.7 | 9.2 |
| Cascade 3 30B | 1,050 | 223 | 28.8 | 19.0 |
| Inkling 2 Mini 26B | 404 | 73 (one run) | 31.2 | 7.4 |
| Mistral 5 Nano 95B ¶ | 353 | 93 | 9.7 | 6.2 |
| LFM2.5 24B | 1,423 | 397 | 112.7 | 47.4 |
| LFM2.5 8B | 2,470 | 767 | 182.9 | 70.4 |
| OLMoE 7B | 3,043 | 763 | 195.7 | 56.3 |
| Bonsai 2.5 27B, Q2_0 (7.7 GB) | 163 | 56 (one run) | 27.2 | 7.4 |
| Bonsai 2.5 27B, PTQ1_0 (6.0 GB) | 162 | cannot run it | 27.3 |  |
| Gemma 4 12B | 381 | 92 | 36.9 | 3.4 to 9.4, short of memory |
| Ornith 1.5 9B | 616 | 220 | 52.4 | 24.2 |
| Bonsai 2 9B | 612 | 250 | 88.6 | 28.8 |
| Bonsai 8B, ternary | 630 | 200 | 95.1 | 30.5 |
| Bonsai 8B, 1-bit | 624 | 202 | 115.2 | 31.9 |
| Qwen3.5 4B | 1,106 | 393 | 85.4 | 37.5 |
| Qwen3.5 2B | 2,749 | 980 | 179.0 | 58.6 |
| Qwen3.5 0.8B ‖ | 5,493 | 1,644 | 289 | 137 |
| Dory 2 4B, 2 loops | 870 | 107 | 65.0 | 10.5 |
| Dory 2 4B, 3 loops | 659 | 78 | 49.5 | 7.5 |
| Dory 2 4B, 4 loops | 530 | 63 | 40.3 | 6.0 |

¶ Its 26.8 GB fit neither on the card nor in RAM, so a part of the experts is read from the SSD for every
token. Measured on 2026-12-27 on both sides, llama.cpp `fd36a77cf` with `--moe-cache-fit` and a local patch, the same tokens,
MetalAXC with 4.5 GiB of experts in RAM. It now takes up to 6.5, which writes about as fast.
Start the server with `--ctx 8192` for it: that is what was tested, and a longer context takes room from the experts.

‖ Measured on 2026-12-28 on both sides, two runs each, llama.cpp `fd36a77cf`.

Long prompts, 16,384 tokens, 64 written, one run each after the same three minutes of rest. These are
from 2026-12-26, before the latest speedups, and were not measured again.

| Model | reads | writes |
|---|---:|---:|
| OLMoE 7B | 1,265 | 87.7 |
| Qwen3.5 2B | 1,638 | 144.2 |
| LFM2.5 8B | 1,453 | 136.6 |
| LFM2.5 24B | 877 | 86.9 |
| Cascade 3 30B | 649 | 53.0 |
| Qwen3.5 4B | 589 | 50.2 |
| Qwen3.6 35B | 583 | 28.2 |
| Qwen4 35B | 568 | 29.2 |
| gpt-oss 20B | 521 | 29.0 |
| Dory 2 4B, 2 loops | 500 | 44.0 |
| Gemma 4 26B | 485 | 14.6 |
| Ornith 1.5 9B | 354 | 31.7 |
| Inkling 2 Mini 26B | 299 | 26.5 |
| Bonsai 8B, 1-bit * | 223 | 26.6 |
| Bonsai 2 9B * | 210 | 22.6 |
| Bonsai 8B, ternary * | 141 | 22.0 |
| Gemma 4 12B * | 112 | 13.8 |
| Bonsai 2.5 27B, PTQ1_0 * | 63 | 3.2 |

\* These runs were long enough for macOS to slow the Mac down before they ended, so they show heat as much as the engine.

Both files of Bonsai 2.5 27B write the same text; the PTQ1_0 file leaves more room for a long
context. Models too big for the card ran in llama.cpp with the experts of some layers on the CPU
(Inkling 9, Gemma 26B 17, gpt-oss 12). The prompt is plain text, which chat models are not
made for: Gemma 4 and gpt-oss ramble on it in both programs, and answer properly in their chat format.

### Accuracy

Loss on 1,023 tokens of real text after an 11,264-token prompt, lower is better:
**1.219** with the 8-bit kernels in use, 1.224 with full 32-bit math. The
difference is within the error of the test (0.005). Both pick the same next token
96% of the time. That was before the kernels of 2026-12-27; the test after them, against
saved results of full 32-bit math on the CPU, passes (KL 0.0086, limit 0.01).

## Try it

You need:

- A 16-inch 2019 MacBook Pro with a Radeon Pro 5600M (8 GB) and 16 GB of RAM (the only tested setup)
- macOS 26 (the version it is tested on)
- Xcode's command line tools (`xcode-select --install`)
- Both parts of the model file in one folder

Get the model from Hugging Face: both files in the
[`UD-IQ2_XS` folder of `unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XS).

```sh
git clone https://github.com/sterlenjohnson/MetalAXC.git
cd MetalAXC
make                           # builds build/metalaxc
python3 tools/doctor.py        # checks that this Mac can run it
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
| `SG_PACE=auto` | Rests a quarter of the time in long prompts once the Mac is hot. A request takes about 5 % longer with it. |
| `SG_CPU_MODE=dynamic` | Container-style CFS CPU governor that scales threads and duty smoothly on a `.01`–`.99` fractional scale from GPU temperature, `xcpm` thermal state, and context length (default: off). See [CPU budget and heat management](#cpu-budget-and-heat-management). |
| `SG_CPU_PREFILL`, `SG_CPU_DECODE` | Per-phase CPU budget: fixed fractional (`4.5`, `15.99`, `0.50`), thread@duty (`8@50`, `16@75%`), or dynamic `.01`–`.99` band (`7.01-7.99`, `7.x`, `1.x`). |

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

The model name is `qwen4-35b-a3b`, `dory2-4b` or, for the others, the
file's name in small letters without `.gguf`. Any API key works. Add `-nothink` to the name for answers without thinking, for
example as the small model that writes titles in OpenCode. Only this Mac can
connect. One request runs at a time, and a chat that continues reuses what was
already read. Tool calls work in the OpenAI and Anthropic APIs; with Ollama they
are untested. Pictures need the model's encoder file, see below.

One request runs at a time; others wait, and a waiting stream gets a keep-alive
line every 10 seconds. OpenCode by default writes a summary of a long
conversation in the background, at about 54,000 tokens of a 131,072-token
context. That is a second long request, and the conversation has to be read
again after it. Turn it off in `opencode.json`:

```json
"compaction": { "background": false }
```

Container clients on macOS
--------------------------

Docker Desktop and Podman 5 examples that connect Open WebUI to this Mac's
MetalAXC server are in [`compose/`](compose/). They document the required
`--listen` and `--allow-host` opt-ins; the normal server invocation remains
localhost-only.

### CPU budget and heat management

Because the i9-9880H and Radeon Pro 5600M share one heat pipe, unbounded CPU helper threads
compete with the GPU for the same thermal budget. MetalAXC includes an opt-in Docker/CFS-style
CPU governor (`src/cpu_budget.*`) with a lock-free atomic quota fast path and 1-period burst
credit (so short GPU staging copies are not stalled after idle CPU gaps):

```sh
# Full dynamic mode: glides 15.99t (cool/short) -> >=2.99t prefill, 0.50t decode (hot/long)
SG_CPU_MODE=dynamic python3 tools/serve.py MODEL.gguf

# Pinned .01-.99 dynamic bands: 8 physical cores on prefill (7.99t -> 7.01t), 2w on decode (1.99t -> 1.01t)
SG_CPU_PREFILL=7.01-7.99 SG_CPU_DECODE=1.01-1.99 python3 tools/serve.py MODEL.gguf

# Shorthand band syntax ("N.x" expands to N.01..N.99)
SG_CPU_PREFILL=7.x SG_CPU_DECODE=1.x tools/ask.sh $M 'your question' 400
SG_CPU_PREFILL=4.x SG_CPU_DECODE=0.x tools/ask.sh $M 'your question' 400

# Fixed fractional cores or explicit thread@duty% limits
SG_CPU_PREFILL=4.5 SG_CPU_DECODE=1.5 tools/ask.sh $M 'your question' 400
SG_CPU_PREFILL=8@50 SG_CPU_DECODE=4@25 tools/ask.sh $M 'your question' 400
```

| Setting | What it does |
|---|---|
| `SG_CPU_MODE=off\|fixed\|dynamic` | Enables the CPU governor (`off` by default when no `SG_CPU_*` variable is set). |
| `SG_CPU_PREFILL`, `SG_CPU_DECODE`, `SG_CPU_LOAD` | Per-phase budget: fixed (`0.01`–`16`, e.g. `4.5`, `15.99`, `0.50`), `threads@duty` (`8@50`, `8@1%`, `16@99%`), or dynamic band (`7.01-7.99`, `7.01..7.99`, `7.x`). |
| `SG_CPU_DYNAMIC_STYLE=hybrid\|threads\|duty` | How `dynamic` maps effective cores to workers and duty (default: `hybrid`). Every dynamic target snaps to `.01`–`.99` so CFS headroom stays active. |
| `SG_CPU_MAX_THREADS`, `SG_CPU_MIN_THREADS` | Upper worker cap (default: logical CPUs, up to 16) and lower effective-CPU floor (default: `0.50`, range `0.01`–`16`). |
| `SG_CPU_PERIOD_MS=n` | CFS quota window in ms (default: `20`, range `5`–`200`). |
| `SG_CPU_BREATH=0\|1\|<frac>` | Opt-in GPU tile thermal breath in `dynamic` mode (default: `0`/off; `1` ramps up to 15% pause once hot). |
| `SG_CPU_DECODE_QOS=default\|utility` | Optional utility QoS for decode helper threads (default: `default`). |
| `SG_CPU_TRACE=1` | Prints target/actual `%CPU`, GPU °C, `xcpm` level, and phase every 2 s to stderr. |

Measured on Qwen4-35B-A3B (`UD-IQ2_XS` Dynamic v3.5, 2026-12-29):
- **128k (`131,072` + `128` tokens):** `SG_CPU_MODE=dynamic` from a cool start (`60 °C`, `xcpm 58`) read at **426.2 tok/s** (`307.5 s`, 98% GPU busy, 55% avg CPU, `23.5 tok/s` writing); `SG_CPU_PREFILL=7.01-7.99 SG_CPU_DECODE=1.01-1.99` from a warm start (`67 °C`, `xcpm 74`, with 2 GiB OS RAM give-back) wrote at **26.4 tok/s** (`4.84 s`) and read at `301.8 tok/s` (`434.3 s`, 60% avg CPU).
- **4k back-to-back hot (`81–86 °C`):** `4.x / 0.x` read at **673.7 tok/s** and wrote at **35.0 tok/s**; `dynamic` read at **656.4 tok/s** and wrote at **34.8 tok/s**.

**Several agents.** `--slots 2 --ctx 65536` keeps two Qwen4 conversations in VRAM,
65,536 tokens each, for the space of one with 131,072. Requests still run one
after the other, but neither agent has to read its conversation again after the
other's turn. Ready-made settings for Pi and OpenCode are in [`examples/`](examples).

**In the background:** `python3 tools/service.py start MODEL.gguf --slots 2 --ctx 65536`,
then `status` and `stop`. It does not start at login.

**When something fails**, the agent gets an error that says so, and the next
request starts the engine again, at most 3 times an hour. After a GPU reset the
engine stays off, because loading it on a GPU that hangs can take the Mac down:
restart the Mac first. `GET /health` tells the state. `python3 tools/doctor.py
MODEL.gguf` checks the Mac and the model file before a start.

The server keeps its 6.5 GiB of experts in RAM. `SG_RAM_KEEP=0` lets it give
some back when other programs need memory: that passed one short chat after a
fix, at roughly half the speed on a hot machine, so it is off.

### Nemotron Dory 2 4B (experimental)

```bash
python3 tools/serve.py NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf --loops 2
```

This model runs its 24 middle layers in a loop. `--loops` goes from 1 (fastest)
to 4 (most accurate); 2 is the default. It takes 5.3 GiB of VRAM with 131072
tokens of context at 2 loops, and nothing stays in RAM. Its tool calls are less
reliable than Qwen4's: once it wrote made-up call syntax and then repeated one
word, which the server now cuts off. `--temp 0.6` helped (9 of 9 calls right).

At 2 loops it reads 2,048 tokens at 870 tok/s and writes 65 (2026-12-27). Older numbers at 2 loops,
2026-12-23, not measured again: a 4,096-token prompt at 438 tok/s and a
16,384-token prompt at about 370-410, both from a cool start; 211-223 on a hot
machine. In agent use on a hot machine it slows down with length: 351 tok/s at
9,000 tokens, 126 at 54,000 and 68 at 111,000, and it writes 23 to 12 tok/s.

Before the 8-bit kernels it read 2,048 tokens at 370, 249 and 143 tok/s with 1, 2
and 4 loops; llama.cpp (PR 32766, Vulkan) read at 39 and wrote at 5.3 tok/s with 4
loops. Checked against llama.cpp in fp32 (also before the 8-bit kernels): the most
likely token is the same at 153 of 153 positions.

A short request that has nothing to do with a long conversation runs beside it,
so the conversation is not read again.

### Pictures, video and sound

```bash
python3 tools/serve.py Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-F16.gguf
build/metalaxc run gemma-4-12b-it.gguf --mmproj mmproj-F16.gguf --image page.png ...
```

`--mmproj` takes the encoder file that is published next to the model. What a model
can take depends on how it was trained:

| Model | pictures | video | sound |
|---|---|---|---|
| Qwen4 35B, Qwen3.6 35B, Qwen3.5, Ornith 1.5, Bonsai 2 | yes | yes | no |
| Bonsai 2.5 27B, Inkling 2 Mini | yes | no | no |
| Gemma 4 12B | yes | yes | yes |
| Gemma 4 26B | yes | yes | no |
| gpt-oss, OLMoE, LFM2.5, Cascade 3, Bonsai 8B, Dory 2 | no | no | no |

The encoder runs on the graphics card, takes about 0.35 GB of VRAM while it reads
and none afterwards. A picture is also sent by OpenAI, Anthropic and Ollama clients
in the usual way.

### Drafting: Qwen4 and the Qwen3.5 family

```bash
python3 tools/serve.py Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --draft Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
python3 tools/serve.py Ornith-1.5-9B-Q4_K_M.gguf --ctx 32768 --draft ornith-1.5-9b-dflash2-Q4_K_M.gguf
```

Qwen3.5 4B, Ornith 1.5 9B and Bonsai 2 9B run entirely in VRAM. `--draft` takes a
DFlash or DFlash 2 drafter made for the same model (Qwen4: DFlash 2 only): a small network that guesses the next
seven tokens (three for Qwen4), which the model then checks in one step. Writing 128 or
160 tokens after three short questions (2026-12-25), next to llama.cpp once it is warm:

| Model | plain | with drafts | llama.cpp plain | with drafts |
|---|---:|---:|---:|---:|
| Qwen4 35B | 38 tok/s | 57 | 6.1 | 3.0 |
| Qwen3.5 4B | 73 | 117 | 45.9 | 18.3 |
| Ornith 1.5 9B | 45 | 79 | 26.9 | 15.8 |
| Bonsai 2 9B (ternary) | 67 | 102 | 33.8 | 11.1 |

After a prompt of 2,000 tokens, 2026-12-27: Qwen4 writes 65 tok/s with drafts (plain 38), Qwen3.5 4B 131 (85),
Ornith 1.5 9B 76 (52). On a hot Mac Qwen4 gains about a third and Ornith a quarter; Ornith then reads
7 % slower, so for a very long prompt with a short answer leave its drafter off.

In a chat the gain is smaller: 59 to 84 tok/s for Qwen3.5 4B, 37 to 45 for Qwen4, where
stories gain nothing and lists and rewrites the most. MTP, the other kind of drafter,
gave llama.cpp about 6 to 9 % on Ornith 1.5 and Qwen4, and made Gemma 4 slower.

Without a drafter the server guesses from the text itself: what followed the same words
earlier in the chat. Having a file edited goes 2.8 times as fast that way with Qwen3.5 4B (241 tok/s
instead of 87) and 3.2 times with Ornith 1.5, quoting 1.3 times, a story stays the same. It works
for models that fit into VRAM, needs no option, and `GX_LOOKUP=0` turns it off. With a drafter
both are used. For `metalaxc run` the option is `--lookup`.

A guess counts only if it is the token the model itself picks, so drafts do not
make answers worse. The text can still differ from an undrafted run, because the
rounding differs slightly. Without a server: `build/metalaxc run MODEL.gguf --draft FILE`.
The server was tested with Qwen4, Qwen3.6, Qwen3.5 4B and Bonsai 2.5 27B.

### A question about a long text (optional, loses accuracy)

A small model can choose the part of a long prompt that a larger one reads. Both need the same
tokenizer; Qwen3.5 2B was tested with Ornith 1.5 9B, Qwen3.6 and Qwen4:

```sh
build/metalaxc run Qwen3.5-2B-Q4_K_M.gguf --ids-file long.ids --skim short.ids --keep 25
build/metalaxc run Ornith-1.5-9B-Q4_K_M.gguf --ids-file short.ids --gen 200
```

With 8,069 tokens Ornith's first word came after 10.2 s instead of 15.5. On a Mac that is hot
already it was 10.2 instead of 22.3 (Qwen3.6: 8.0 instead of 13.4; Qwen4: 8.8 instead of 18.6). A
fact hidden in the text was found every time, 8 tries a model. For a summary, or anything that needs the whole text, leave it off: the model
never sees the other 75 %.

## The models and where they come from

Every file used for the numbers in this README, all from Hugging Face. Thanks to the people who
trained these models, and to those who made and shared the small versions. Each model has its own
license, on its page.

| Model | Made by | File used (quant) | Quantized and shared by |
|---|---|---|---|
| Qwen4 35B-A3B | Qwen (Alibaba) | `UD-IQ2_XS`, two parts | [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen4 35B-A3B, also tested § | Qwen (Alibaba) | `GSQ-RCO-IQ3_XXS`, `ngram-BF16` | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Qwen4 35B-A3B, also tested § | Qwen (Alibaba) | `UD-IQ4_XS`, two parts | [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen3.6 35B-A3B | Qwen (Alibaba) | `UD-IQ3_XXS`, `UD-IQ2_M` † | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) |
| Qwen3.5 4B | Qwen (Alibaba) | `Q4_K_M` | [unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) |
| Qwen3.5 2B | Qwen (Alibaba) | `Q4_K_M` | [unsloth](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) |
| Qwen3.5 0.8B | Qwen (Alibaba) | `Q4_K_M` | [unsloth](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) |
| Gemma 4 26B-A4B | Google | `qat-UD-Q4_K_XL` | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) |
| Gemma 4 12B | Google | `qat-UD-Q4_K_XL` | [unsloth](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) |
| gpt-oss 20B | OpenAI | `Q4_K_M` | [unsloth](https://huggingface.co/unsloth/gpt-oss-20b-GGUF) |
| Mistral 5 Nano 95B-A7B (NemoChonk Nano Preview) | Mistral AI | `UD-IQ2_XXS` | [unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) |
| Inkling 2 Mini 26B | Thinking Machines | `UD-Q2_K_XL` | [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |
| Nemotron Cascade 3 30B-A3B | NVIDIA | `LayerFit-Q2_0`, `LayerFit-Q2_0_M` | [netprojects](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) |
| Nemotron Dory 2 4B | NVIDIA | `Q4_K_M` | [maternion](https://huggingface.co/maternion/Nemotron-Labs-Dory2.0-4B-GGUF) |
| LFM2.5 24B-A2B | Liquid AI | `UD-IQ2_XXS` | [unsloth](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF) |
| LFM2.5 8B-A1B | Liquid AI | `Q5_K_M` | [LiquidAI](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) |
| OLMoE 7B (1B-7B-0924) | Ai2 | `Q4_K_M` | [bartowski](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF) |
| Ornith 1.5 9B | Ornith AI | `Q4_K_M` ‡ | [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF) |
| Bonsai 2.5 27B, ternary | Prism ML | `Q2_0`, `PTQ1_0` | [prism-ml](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-gguf) |
| Bonsai 2 9B, ternary | Prism ML | `Q2_0` | [prism-ml](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) |
| Bonsai 8B, ternary | Prism ML | `Q2_0_g64` †, `Q2_0` | [prism-ml](https://huggingface.co/prism-ml/Ternary-Bonsai-8B-gguf) |
| Bonsai 8B, 1-bit | Prism ML | `Q1_0` | [prism-ml](https://huggingface.co/prism-ml/Bonsai-8B-gguf) |

† No longer on the test machine: the source is the repository that publishes a file of that name.
The others match their repository's file by size; Dory 2 is a slightly older upload.
‡ Some runs used a copy with its output matrix requantized to Q5_K here.

§ They run, but `UD-IQ2_XS` is the better choice on this Mac. On two texts (1,436 tokens) neither
of the larger files predicted the next token measurably better:

| Qwen4 file | tok/s | Loss, man page | Loss, prose and code |
|---|---|---|---|
| `UD-IQ2_XS` | 37 | 2.044 | 1.880 |
| `UD-IQ2_XS` with the BF16 n-gram table | 37 | 2.028 | 1.880 |
| `GSQ-RCO-IQ3_XXS` | 19 | 2.109 | 1.922 |
| `UD-IQ4_XS` | 12 to 14 | 2.063 | 1.892 |

The BF16 n-gram table is ISTA-DASLab's `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, 41 GB instead of the
11.5 GB of unsloth's (IQ4_NL), and works with either model: put it, or a link to it, next to the first
part under the second part's name (`...-00002-of-00002.gguf`). With `UD-IQ2_XS` it lowered the loss
on the man page by 0.016 ± 0.006 and changed nothing on prose and code; with GSQ-RCO it changed
nothing on either. Speed is the same: a 1,856-token prompt takes 3.0 s. It is worth it only with disk
space to spare. As a server GSQ-RCO needs `SG_TILE=1024` and `--ctx 8192`. The experts of `UD-IQ4_XS` do not fit in VRAM and RAM
together: 6 GiB of them stay on the SSD and are read when used, and a drafter does not work with it.

Drafters, the small helper models for `--draft`:

| For | Kind | Trained by | File used | Shared by |
|---|---|---|---|---|
| Qwen4 35B-A3B | DFlash 2 | RadixArk | `Q4_K_M` | [gufo-org](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) |
| Qwen3.5 4B | DFlash 2 | SpaceB-Lab | `Q4_K_M` | [oneiron-dev](https://huggingface.co/oneiron-dev/Qwen3.5-4B-DFlash2-GGUF) |
| Ornith 1.5 9B | DFlash 2 | Oneiron | `Q4_K_M` | [oneiron-dev](https://huggingface.co/oneiron-dev/Ornith-1.5-9B-DFlash2-GGUF) |
| Ornith 1.5 9B | DFlash | Ornith AI | `Q4_K_M` | [aminya](https://huggingface.co/aminya/Ornith-1.5-9B-DFlash-GGUF) |
| Bonsai 2 9B | DFlash 2 | Prism ML, adapted by ARRANCORE | `Q4_K_M-TQ2_K_Q4_K-DV98304` | [ARRANCORE](https://huggingface.co/ARRANCORE/DFlash2-Ternary-Bonsai-2-9B-llama.cpp) |
| Gemma 4 26B-A4B | DFlash 2 | Oneiron, from z-lab's DFlash | `Q4_0_D2` | [oneiron-dev](https://huggingface.co/oneiron-dev/gemma-4-26B-A4B-it-DFlash2-GGUF) |
| Gemma 4 26B-A4B | DFlash | z-lab | `Q4_K_M` | [Anbeeld](https://huggingface.co/Anbeeld/gemma-4-26B-A4B-it-DFlash-GGUF) |
| Gemma 4 12B | DFlash | z-lab | `Q4_K_M` | [Anbeeld](https://huggingface.co/Anbeeld/gemma4-12B-it-DFlash-GGUF) |
| Gemma 4 12B | MTP | Google | `Q8_0` | [Janvitos](https://huggingface.co/Janvitos/gemma-4-12B-it-qat-assistant-MTP-Q8_0-GGUF) |
| Cascade 3 30B-A3B | DFlash 2 | leventct | `Q4_K_M` | [LeVraiCNL](https://huggingface.co/LeVraiCNL/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-GGUF) |
| LFM2.5 8B-A1B | DSpark | Liquid AI | `Q4_K_M` | [LiquidAI](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF) |

The picture and sound encoders (`mmproj` files) come from the same repositories as their models.

## Where the model lives

| Part | Size | Place |
|---|---:|---|
| Experts | 9.9 GiB | VRAM and RAM, each expert in one of them |
| Word-group table (PLE) | 10.8 GiB | SSD, about 1 KiB read per token |
| Everything else | 2 GiB | VRAM |

At 128k tokens it used 7.6 GiB of VRAM and at most 7.3 GiB of RAM.

**When other apps need memory** (less than 28% free), MetalAXC gives RAM back in
256 MiB pieces and reads those experts from the SSD until there is room again.
In a test where another program took 4 GB during a 900-token answer, swap did not
grow (631 MB without this) and the answer took 32.5 s instead of 27.3. The text
was the same.

## What makes it fast

- **Prompts go through in blocks of 2,048 tokens** (512 for dense models), so each weight is
  unpacked once for many tokens.
- **Experts load while the GPU computes.** During a layer's attention a second queue brings that
  layer's experts from RAM.
- **8-bit dot products.** The GPU has an instruction for them that Metal never
  uses. MetalAXC patches it into its own compiled kernels, checks the result
  against the CPU at every start, and falls back to 16-bit math if anything is off.
- **Experts are placed by use.** The prompt shows which ones the answer will
  need, and those move to VRAM: 96-97% of the next 64 tokens' experts are found there
  on Qwen4. The other mixture-of-experts models move theirs again every 16 tokens.
- **One GPU submission per written token**, with the next prepared meanwhile.
- **Kernels shaped for this GPU**: few registers per thread, no memory rows exactly
  32 KB apart.

## Limits

- **One GPU.** Only the Radeon Pro 5600M (8 GB) in a Mac with 16 GB of RAM is
  tested. Without a discrete AMD GPU it stops with a message; on another one it
  warns.
- **Models:** Qwen4-35B-A3B is the main one. The server also has chat formats
  for the Qwen3.5 and Qwen3.6 family, Gemma 4, Inkling 2 Mini, Dory 2 and Cascade 3, which are
  newer and less tested. gpt-oss, OLMoE, LFM2.5 and Bonsai 8B run from the command line only.
- **Heat.** Full speed lasts 30 to 40 seconds from a cool start. In long agent
  work expect a bit under half of the reading speeds above and half to four fifths of the writing
  speeds ([measured](#on-a-hot-mac)), and let it cool before timing anything.
- `tools/ask.sh` always writes the number of tokens asked for and cuts the text at
  the end of the answer. The server stops where the model does.
- `build/metalaxc metal-slabs` was built as a test command. Without `SG_FREE_RUN=1`, which
  `ask.sh` sets, it first works out the answer on the CPU to compare with: that takes minutes.
- **Qwen4 drafts only with DFlash 2.** Its own MTP head is slower here.
- **Gemma 4 26B gains nothing from drafts.** Its DFlash and DFlash 2 drafters load with `run --draft`
  and the text stays right, but half its experts are in system memory and every drafted token reads
  its own: two tokens take twice as long as one. The server does not offer it.

## Tests

```sh
make test            # n-gram cache, and the server against a stand-in engine; no GPU or model
make test-sanitize   # ASan/UBSan host tests in the separate build/sanitize directory
make test-missing-chunk MODEL=file.gguf   # optional GPU: four turns with host chunks given back
make test-model MODEL=file.gguf   # a real model: saved answers, tools, two conversations, restart
make test-accuracy MODEL=qwen4.gguf DRAFT=drafter.gguf   # against saved results: Qwen4, and the models in tests/ref; under a minute
make test-kvq        # 8-bit and 4-bit attention memory
make test-dspark     # DSpark drafters against the CPU
make bench-attn      # attention kernels
python3 tools/abbench.py MODEL.gguf --a 'build/metalaxc' --b 'OTHER_BUILD VAR=1'   # two builds or settings, A B B A, cool
python3 tools/soakbench.py MODEL.gguf   # ten minutes through the server: speed, watts and joules a token of every minute
make bench-dot       # the 8-bit prompt product: work per clock, checked against the CPU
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
src/cpu_budget.*      container-style CFS CPU quota and dynamic thermal/context governor
src/dflash.*          the DFlash and DFlash 2 drafters
src/lookup.*          drafts from the text itself
src/see.c, vision.*, unified.c   pictures, video and sound
src/genx.*            the backend for other models (`build/metalaxc run`, `build/metalaxc serve`)
src/cpu.c, forward.c  slow CPU reference used to check the GPU
src/gguf.c, model.c, tokenizer.c   model file, parameters, tokenizer
tools/ask.sh          one question, one answer
tools/serve.py        the HTTP server; service.py runs it in the background, doctor.py checks the Mac
compose/              macOS Docker Desktop and Podman 5 examples for Open WebUI
examples/             settings for Pi and OpenCode
DESIGN.md             design, measurements, what did not work
```

MIT license, see [`LICENSE`](LICENSE). Parts follow or copy code from ggml (llama.cpp), see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
