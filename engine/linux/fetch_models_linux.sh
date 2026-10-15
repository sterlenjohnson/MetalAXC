#!/usr/bin/env bash
# Downloads the same models the macOS runs used (about 24 GB), plus the wikitext file for perplexity checks.
set -euo pipefail
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
mkdir -p "$MODELS_DIR" "$MODELS_DIR/eval"
export PATH="$HOME/.local/bin:$PATH"

hf download bartowski/OLMoE-1B-7B-0924-Instruct-GGUF OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --local-dir "$MODELS_DIR"
hf download LiquidAI/LFM2.5-8B-A1B-GGUF LFM2.5-8B-A1B-Q5_K_M.gguf --local-dir "$MODELS_DIR"
hf download unsloth/LFM2.5-24B-A2B-GGUF LFM2.5-24B-A2B-UD-IQ2_XXS.gguf --local-dir "$MODELS_DIR"
hf download ornith-ai/Ornith-1.0-9B-GGUF ornith-1.0-9b-Q4_K_M.gguf --local-dir "$MODELS_DIR"

if [ ! -f "$MODELS_DIR/eval/wiki.test.raw" ]; then
  python3 -I - "$MODELS_DIR/eval" <<'EOF'
import io, sys, urllib.request, zipfile
out = sys.argv[1]
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", timeout=120).read()))
open(out + "/wiki.test.raw", "wb").write(z.read("wikitext-2-raw/wiki.test.raw"))
EOF
fi
ls -l "$MODELS_DIR"
