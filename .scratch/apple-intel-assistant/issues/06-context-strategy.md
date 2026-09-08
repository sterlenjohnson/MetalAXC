Type: grilling
Status: resolved
Blocked by: 01, 03, 05
Claimed by: opencode (2026-08-26)

## Resolution

**Hard invariant — the VRAM envelope (per user, 2026-08-26): the model (weights + KV cache + activations) must always stay inside the 5600M's 8 GB VRAM with ≥1.5 GB headroom and never spill to system RAM.** Spill forces layer offload to the 16 GB RAM over PCIe, which collapses decode speed and slows the whole machine. Enforced by:

1. **Full GPU offload, always:** `-ngl 99`. Never partial offload. On the 5600M there is no "some layers on CPU" middle ground that stays fast.
2. **Bounded context window:** default server `-c 8192`. Budget math for the chosen **Bonsai 8B Q4_K_M** (~4.7 GiB weights) with **Q8_0 KV cache**:
   - ctx 8192 → ≈5.6 GiB total (4.7 weights + ~0.6 Q8_0 KV + ~0.3 act) → **≥2 GiB headroom**. Safe default.
   - ctx 16384 → ≈6.1 GiB → only if headroom is confirmed; tight.
   - ctx 32768 → ≈7.3 GiB → **over budget; forbidden with Q4_K_M**.
   - If the user wants long context, switch to **Bonsai 8B Q1_0** (~1.16 GiB weights) where even 32768 fits (~3.5 GiB).
   - KV precision default **Q8_0** (near-F16 accuracy at ~half VRAM); use F16 only when headroom is explicitly confirmed.
3. **Client-side token cap (never exceed):** reserve system prompt + format (~256 tok) and a response budget (~1024 tok); the client never sends a prompt longer than `ctx - reserve`. The server `-c` is the hard ceiling that rejects over-length — so context growth can never trigger VRAM spill.
4. **Sliding-window + summarise for long chats:** keep system prompt + last N turns; when history + retrieved + current would exceed the prompt budget, **summarize the oldest turns into a rolling summary turn** (preferred over blind truncation) to preserve context while staying bounded.
5. **RAG windowing:** retrieve **k=4–5 chunks of ≤512 tokens** (≈2.0–2.5K tokens) — fits comfortably inside the 8192 prompt budget alongside conversation history.
6. **System-RAM protection:** because the model lives entirely in VRAM, the 16 GB system RAM stays free for macOS + the Tauri app + the on-disk `sqlite-vec` store + the `nomic-embed-text-v1.5` CPU embedder (~0.1 GiB). This avoids swap. If the startup estimate exceeds the envelope, **fail fast** (refuse to start) rather than degrade into spillover.

Serving flags (sidecar, inherits the harness Vulkan/MoltenVK env):
`./llama-server -hf prism-ml/Bonsai-8B-gguf:Q4_K_M -ngl 99 -c 8192 -ctk q8_0 -cva q8_0 -sm none -mg 0 -t 8 -fa off`

## Question

How should the assistant manage conversation + retrieved context within the 5600M's token/VRAM budget? Decide: max context size, KV-cache precision (F16 vs quantized), summarise-vs-truncate strategy for long chats, and how retrieved doc chunks are windowed into the prompt. Must keep decode speed and memory inside the proven envelope from `MBP2019_5600M_OPTIMIZATION.md`.
