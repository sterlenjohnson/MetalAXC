#!/usr/bin/env bash
set -euo pipefail

# Downloads the GGUF models the assistant needs (skips files already present).
#   - Ternary-Bonsai-8B-Q2_0.gguf (chat model, 2.18 GiB, served on GPU via llama-server)
#   - nomic-embed-text v1.5 Q4_K_M (embeddings, served CPU on a second port)
# Edit HF_BASE if you mirror to a self-hosted instance.

HF_BASE="https://huggingface.co"
MODELS_DIR="${MODELS_DIR:-models}"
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

fetch "prism-ml/Ternary-Bonsai-8B-gguf" "Ternary-Bonsai-8B-Q2_0.gguf" "$MODELS_DIR/Ternary-Bonsai-8B-Q2_0.gguf"
fetch "nomic-ai/nomic-embed-text-v1.5-GGUF" "nomic-embed-text-v1.5-Q4_K_M.gguf" "$MODELS_DIR/nomic-embed-text-v1.5-Q4_K_M.gguf"

echo "done. config.rs points the chat model at models/Ternary-Bonsai-8B-Q2_0.gguf by default."
