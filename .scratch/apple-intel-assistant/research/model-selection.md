# Ticket 01-model-selection — Candidate instruction-tuned GGUF chat models for the Radeon Pro 5600M (8 GB VRAM / 16 GB RAM, llama.cpp over Vulkan/MoltenVK)

Scope: a conversational assistant on the 2019 16" MacBook Pro (MacBookPro16,4), discrete **AMD Radeon Pro 5600M**, **8 GB HBM2** (non‑UMA) + **16 GB** system RAM, running **llama.cpp over Vulkan/MoltenVK**. This is a decode‑bound, 8 GB‑VRAM‑constrained machine: the only correct fast GPU path is Vulkan/MoltenVK (native Metal is corrupt on discrete AMD here; ROCm is unavailable on macOS). See `MBP2019_5600M_OPTIMIZATION.md` for the backend decision and the already‑validated tuning envelope (backend=vulkan, `-ngl 99`, `-t 8`, `-b 128`, flash‑attn off, context 2048→4096, Q4_K_M sweet spot).

Hardware envelope (primary): 8‑core i9‑9880H, 16 GB DDR4, dGPU 8 GB HBM2 @ 394 GB/s, PCIe link to host ~7–8 GB/s per direction (≈50× slower than HBM2) — so **keep the working set on the HBM2 and minimise PCIe traffic**. Sources: Apple tech specs `https://support.apple.com/en-us/111932`; AMD Radeon Pro 5600M press release `https://ir.amd.com/news-events/press-releases/detail/954`; backend/tuning rationale `MBP2019_5600M_OPTIMIZATION.md` §1–§2, §4.

---

## Selection rules (derived from the envelope + this repo's own A/B evidence)

1. **Quant = Q4_K_M** is the quality/size sweet spot for 7–8B on this box (fits the 5600M with KV + compute headroom). Higher quants (Q6/Q8) push a 7–8B toward the 8 GB ceiling once KV/compute are added. Source: `MBP2019_5600M_OPTIMIZATION.md` §3 P7 (model‑guidance table) and the llama.cpp quant reference showing Llama‑3.1‑8B Q4_K_M = **4.58 GiB** (`https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md`, "Memory/Disk Requirements", Llama 3.1 8B: Original 32.1 GB → Quantized Q4_K_M 4.9 GB).
2. **Fully offload (`-ngl 99`)** everything that fits in 8 GB so weights stay in HBM2. A model whose file size exceeds ~6.5 GB cannot fully offload and becomes PCIe‑bound (every leftover layer crosses the ~7–8 GB/s link per token). Source: `MBP2019_5600M_OPTIMIZATION.md` §3 P1 and §4.
3. **Context 2048 (raise to 4096 only if needed); avoid 8192+ on mid/large models.** KV memory grows linearly with context and eats the 8 GB VRAM. Source: `MBP2019_5600M_OPTIMIZATION.md` §3 P5.
4. KV‑cache footprint (F16 KV) ≈ `2 × n_layers × n_kv_heads × head_dim × n_ctx × 2 bytes`. This formula is validated against this repo's own measurement for the 8B Q4_K_M: **~256 MiB F16 KV at 2048 ctx** ⇒ 0.125 MiB/token, which exactly matches `2×32×8×128×2048×2 = 256 MiB` for an Llama‑3.1‑class 8B (32 layers, 8 KV heads, 128‑dim). Compute buffers on the 8B Q4_K_M measured ~258 MiB at 2048 ctx. Source: `MBP2019_5600M_OPTIMIZATION.md` §3 P5 (cites `README.md` KV sizing).

---

## Recommended candidates

### Candidate A (default) — Llama 3.1 8B Instruct, Q4_K_M
- **GGUF:** `bartowski/meta-llama_Llama-3.1-8B-Instruct-GGUF` (imatrix quants; upstream `meta-llama/Llama-3.1-8B-Instruct`). File list/sizes are gated on HF, but the canonical Q4_K_M size is **4.58 GiB** (llama.cpp quant reference, `tools/quantize/README.md`).
- **Params:** 8B. **Architecture (for KV math):** 32 layers, 8 KV heads, head_dim 128 (consistent with repo's measured 0.125 MiB/token KV).
- **Native context:** 128K (rope_scaling long‑context training in the base model). **Recommended ctx here:** 2048 (4096 only if a task needs history).
- **VRAM footprint @2048:** weights 4.58 + KV 0.25 + compute ~0.25 ≈ **5.1 GiB** on the 5600M (fully offloaded, fast). @4096: KV 0.5 ⇒ **~5.3 GiB**.
- **RAM:** weights live in VRAM; 16 GB RAM is essentially free for the app/OS.
- **Expected speed:** **measured 20.45 gen tok/s on Vulkan** for an 8B Q4_K_M on this exact machine (`MBP2019_5600M_OPTIMIZATION.md` §3 P7, citing `RESULTS.md`). This is the proven baseline.
- **Trade‑off:** general‑purpose English/code chat; smaller KV headroom than GQA models but still comfortably fits. Best "fits and is fast" default.

### Candidate B — Qwen2.5‑7B Instruct, Q4_K_M
- **GGUF:** `bartowski/Qwen2.5-7B-Instruct-GGUF` (imatrix, HF release b3772). **Q4_K_M file size = 4.68 GB** (publisher file table: `https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF`). Tags: text‑generation / chat / conversational, Apache‑2.0. Prompt format ChatML (`<|im_start|>system…`).
- **Params:** 7B. **Architecture (config.json, primary):** `num_hidden_layers=28`, `num_key_value_heads=4`, `hidden_size=3584` ⇒ head_dim 128, `max_position_embeddings=32768`, `sliding_window=131072` (`https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json`).
- **Native context:** 32K (YaRN/RoPE). **Recommended ctx here:** 2048–4096.
- **VRAM footprint @2048:** weights 4.68 + KV `2×28×4×128×2048×2 = 112 MiB` (0.055 MiB/token) + compute ~0.20 ≈ **~5.0 GiB** fully offloaded. @4096: KV 224 MiB ⇒ **~5.15 GiB**.
- **RAM:** weights in VRAM; 16 GB RAM free.
- **Expected speed:** same decoder class as the 8B above — **~18–20 gen tok/s expected on Vulkan**, but not yet measured in this repo's `RESULTS.md`; should be A/B'd before locking in. (No local number ⇒ label as estimate.)
- **Trade‑off / why it's attractive:** **GQA with only 4 KV heads** makes its KV cache ~2.3× smaller than Llama‑3.1‑8B at equal context, so it leaves more VRAM headroom for a larger context (or RAG history) while being slightly smaller on disk. Multilingual + strong instruction following. Best pick if you want more context budget per token.

### Candidate C (quality‑up, accept slower) — Qwen2.5‑14B Instruct, Q4_K_M
- **GGUF:** `bartowski/Qwen2.5-14B-Instruct-GGUF`. **Q4_K_M file size = 8.99 GB** (publisher file table: `https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF`). Apache‑2.0, chat/conversational, ChatML.
- **Params:** 14B (HF reports ~15B). **Architecture (config.json, primary):** `num_hidden_layers=48`, `num_key_value_heads=8`, `hidden_size=5120` ⇒ head_dim 128, `max_position_embeddings=32768`, `sliding_window=131072` (`https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json`).
- **Native context:** 32K. **Recommended ctx here:** 2048 only (KV is large — see below).
- **VRAM/RAM footprint:** 8.99 GB **exceeds the 8 GB VRAM**, so it cannot fully offload; it must **partially offload into the 16 GB system RAM** (`-ngl` limited so leftover layers/weights sit in RAM and cross the ~7–8 GB/s PCIe link every token). KV @2048 = `2×48×8×128×2048×2 = 384 MiB` (0.1875 MiB/token), so even context must stay small. Total resident ≈ 8.99 GB + KV in the 16 GB pool alongside macOS/app.
- **Expected speed:** **not measured locally**; per the envelope, partial CPU offload is PCIe‑bound. The repo's analogous evidence (GPT‑OSS 20B Q4_K_M, `--n-cpu-moe 12`) ran **6.51 tok/s** with partial offload (`MBP2019_5600M_OPTIMIZATION.md` §3 P7 / §4, citing `RESULTS.md`). A 14B is smaller than 20B, so expect **roughly 8–14 gen tok/s**, materially slower than the fully‑offloaded 8B, and thermally hotter.
- **Trade‑off:** meaningfully better reasoning/instruction quality than 7–8B, but you pay in speed (PCIe‑bound) and must live within 16 GB RAM with little room for other apps. Use only when 7–8B quality is insufficient and you accept slower, hotter runs. Keep context at 2048.

---

## Size / context‑budget / quality trade‑offs (this machine)

| Model (Q4_K_M) | File | Fully offload? | VRAM @2048 | VRAM @4096 | KV/token | Quality | Speed (Vulkan) |
|---|---|---|---|---|---|---|---|
| Llama 3.1 8B Instruct | 4.58 GiB | **Yes** (~5.1 GiB) | ~5.1 GiB | ~5.3 GiB | 0.125 MiB | Good | **20.45 tok/s (measured)** |
| Qwen2.5‑7B Instruct | 4.68 GiB | **Yes** (~5.0 GiB) | ~5.0 GiB | ~5.15 GiB | 0.055 MiB | Good (multilingual) | ~18–20 tok/s (est.) |
| Qwen2.5‑14B Instruct | 8.99 GiB | **No** (partial→RAM) | n/a (RAM‑bound) | n/a | 0.188 MiB | Better | ~8–14 tok/s (est., PCIe‑bound) |

**Bottom line for the wayfinder ticket:** ship **Candidate A (Llama 3.1 8B Instruct Q4_K_M)** as the MVP default — it is the only one with a measured, fast, fully‑offloaded number on this exact GPU. **Candidate B (Qwen2.5‑7B Instruct Q4_K_M)** is the recommended alternative when you want a larger context/RAG budget (GQA → ~2.3× smaller KV) and multilingual strength; A/B it against A first. **Candidate C (Qwen2.5‑14B Instruct Q4_K_M)** is the quality‑up option only if A/B prove 7–8B insufficient, accepting PCIe‑bound slowdowns and tight 16 GB RAM. In all cases: Q4_K_M, context 2048 (max 4096), flash‑attn off, `-ngl 99`, `-t 8`, and run the correctness smoke test (`RUN_SMOKE=1`) because RDNA1/MoltenVK has a correctness‑regression history (`MBP2019_5600M_OPTIMIZATION.md` §2, issues #15846, #13450).

---

## References (primary)

- llama.cpp quant reference — Llama‑3.1‑8B Q4_K_M = 4.58 GiB; quant method/size tables: `https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md`
- bartowski Qwen2.5‑7B‑Instruct‑GGUF — file sizes (Q4_K_M 4.68 GB), chat template, imatrix quants: `https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF`
- bartowski Qwen2.5‑14B‑Instruct‑GGUF — file sizes (Q4_K_M 8.99 GB): `https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF`
- Qwen2.5‑7B‑Instruct config.json (layers 28, kv‑heads 4, hidden 3584, mpe 32768): `https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json`
- Qwen2.5‑14B‑Instruct config.json (layers 48, kv‑heads 8, hidden 5120, mpe 32768): `https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json`
- Local primary (this repo): `MBP2019_5600M_OPTIMIZATION.md` (§1 hardware, §2 backend, §3 P1/P5/P7 tuning, §4 PCIe); `CONTEXT.md`; `RESULTS.md` (measured 8B Q4_K_M = 20.45 gen tok/s, KV ~256 MiB @2048, GPT‑OSS 20B partial‑offload 6.51 tok/s).
- Apple tech specs (8 GB HBM2, 16 GB DDR4, i9): `https://support.apple.com/en-us/111932`
- AMD Radeon Pro 5600M (40 CU, 8 GB HBM2, 394 GB/s): `https://ir.amd.com/news-events/press-releases/detail/954`
- llama.cpp build/MoltenVK backend: `https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md`; MoltenVK: `https://github.com/KhronosGroup/MoltenVK`
