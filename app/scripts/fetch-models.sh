#!/usr/bin/env bash
set -euo pipefail

# Downloads the GGUF models the assistant needs (skips files already present).
#   - Ornith-1.5-9B-Q4_K_M-outq5_K.gguf (chat model, ~5.2 GiB, served on GPU via llama-server). Built here:
#     the published Q4_K_M is downloaded, then only its Q6_K output tensor is requantized to Q5_K
#     (measured on Ornith 1.0: decode +2.2% for +0.32% perplexity, see engine/RESULTS.md). Needs llama-quantize from the Vulkan build.
#   - nomic-embed-text v1.5 Q4_K_M (embeddings, served CPU on a second port)
# Edit HF_BASE if you mirror to a self-hosted instance.

HF_BASE="https://huggingface.co"
MODELS_DIR="${MODELS_DIR:-models}"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-$HOME/llama.cpp/build-intdot-vulkan/bin/llama-quantize}"
mkdir -p "$MODELS_DIR"

fetch() {
  local repo="$1" file="$2" out="$3"
  local url="$HF_BASE/$repo/resolve/main/$file"
  if [ -f "$out" ]; then
    echo "skip (exists): $out"
    return
  fi
  echo "fetch $url -> $out"
  curl -L -o "$out" "$url"
}

BASE="$MODELS_DIR/Ornith-1.5-9B-Q4_K_M.gguf"
CHAT="$MODELS_DIR/Ornith-1.5-9B-Q4_K_M-outq5_K.gguf"
if [ -f "$CHAT" ]; then
  echo "skip (exists): $CHAT"
else
  fetch "ornith-ai/Ornith-1.5-9B-GGUF" "Ornith-1.5-9B-Q4_K_M.gguf" "$BASE"
  echo "requantize output tensor -> Q5_K: $CHAT"
  "$LLAMA_QUANTIZE" --allow-requantize --output-tensor-type q5_K "$BASE" "$CHAT" Q4_K_M 2
fi

fetch "nomic-ai/nomic-embed-text-v1.5-GGUF" "nomic-embed-text-v1.5-Q4_K_M.gguf" "$MODELS_DIR/nomic-embed-text-v1.5-Q4_K_M.gguf"

echo "done. assistant-core points the chat model at $CHAT by default."
