# 01 — NVFP4 on this card: the converter is the suspect, the dequant is proven

Status: ready-for-agent
Type: research
Feature: dory

## The evidence (Event 45)

- NVIDIA's own `NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4` checkpoint converts
  cleanly (795 tensors, 3.2 GiB, size-verified download) and measures
  **PPL 542584.57** against the model's 9.8208 — destroyed.
- The same GGML NVFP4 *type*, written from a requantized source, produces
  coherent 16-token greedy text — so the Vulkan (software LUT) dequant path
  stands, and the suspect is the converter's ModelOpt→GGUF scale mapping
  (8-bit block scales and the zero-point translation).
- The card has no OCP FP4 hardware (`fp4: 0`), so NVFP4 will stay on the generic
  dequant even once quality is fixed; its speed is Q5_K_M's (23.9 tok/s) against
  Q4_0's 39.3 — the format has to beat Q4_0's kernel to matter.

## The next step

Fix or replace the mapping: convert the ModelOpt state dict to GGML NVFP4 by
hand for one tensor, diff against the upstream converter's output, and measure
PPL on the corrected file. If the mapping needs an upstream conversation, the
reference numbers live here.

## Comments

*MXFP8 (the other native NVIDIA checkpoint format) has no ggml type at all —
out of scope until one exists.*
