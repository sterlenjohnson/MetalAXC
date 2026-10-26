# 10 - Degraded IQ2_XXS build: the upload-byte-halving bet

Status: wontfix (declined by the user - "not go to iq2"; artifacts purged)
Type: measurement + artifact
Feature: moe-expert-transfer
Depends on: Event 54 (byte-bound decode), Events 60/61 (arena 768), Event 64 (bytes/token rule)

## Disposition (Oct 26)

The user declined the IQ2_XXS degradation path. The quantize runs were killed;
the partial output and the bartowski imatrix were deleted (14 GiB free). The
dissection finding stands as record knowledge: the UD-IQ3_XXS file is experts
IQ2_S/IQ3_S + attention Q6_K + lm_head BF16. The byte-halving arithmetic
(31.0 MiB/token, ~45% expert bytes) remains unpriced by user choice.

Byte-side exploration continues on runtime knobs only (KV quantization,
arena, MTP) - no model-file IQ2.

## Context

Target file dissection: experts are IQ2_S gate/up + IQ3_S down (11372 MiB, 3.75 bpw
average), attention Q6_K, lm_head/embed BF16. The user authorized "go crazy with
making the model worse". Upload bytes per generated token is the regime's currency:
31.0 MiB/token nomtp. Halving expert bytes is the direct decode lever; freeing
device bytes opens arena 1024/1280 (the Event 28 hits curve's untested top).

## Build (running, `data/` will name the artifact)

llama-quantize --allow-requantize --imatrix bartowski Qwen_Qwen3.6-35B-A3B-imatrix.gguf
--tensor-type-file (246 ffn exps/shexp weights → iq2_xxs; 41 dense FFN → iq2_xxs;
93 attn weights → tq1_0; output/token_embd → q4_k) base q8_0, 6 threads.
Output: `~/models/Qwen3.6-35B-A3B-MTP-UD-IQ2XXS-DEG.gguf`.
Spec: /tmp/opencode/tensor_types.txt (committed copy: data/tensor_types_deg.txt).
Log: /tmp/opencode/quant_iq2deg.log (copy to data/ when done).

## A/B protocol (after build)

1. Sanity launch ctx 2048, n 64: text coherent? crash? (greedy md5 will NOT match
   family canonical - degraded file, expected).
2. 2k protocol ctx 131072: ARMS="768 1024 1280" (VRAM freed) - hits/uploaded/decode
   vs IQ3 ladder (62.48, 10770.55, 23.05; 768: 65.54/9892.90/23.99).
3. 32k protocol: arena 768 vs 1024 vs 1280.
4. MTP n2 arm on the degraded file (2k): upload/token vs 29.05.
5. llama-perplexity p2000: ppl IQ3 vs IQ2-DEG = the quality-price of the degradation.
6. Prefill rows ride the same runs.

## Decision bar

Decode +15% at 2k/32k AND coherent text AND recorded ppl cost → adopt as the
speed config (user mandate: prefill and decode must go up; quality drop accepted,
record the number).
