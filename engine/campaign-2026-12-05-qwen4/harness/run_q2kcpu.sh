#!/bin/zsh
# Build the mixed GGUF: blk0-23 expert tensors IQ2_XS/IQ2_S -> Q2_K, everything else verbatim.
set -e
mkdir -p ~/models/qwen4q2k
cd /tmp/opencode
~/lin_work/strata-venv/bin/python mixed_gguf.py \
  ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  ~/models/qwen4q2k/Qwen4-35B-A3B-MIX-Q2KCPU-00001-of-00002.gguf \
  /tmp/opencode/iq2_to_q2k 0 23 ~/llama.cpp-q4r/build/bin/libggml-base.so
ln -sf /home/sterl/models/qwen4gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf \
  ~/models/qwen4q2k/Qwen4-35B-A3B-MIX-Q2KCPU-00002-of-00002.gguf
ls -lh ~/models/qwen4q2k/
# verify with gguf dump: types of blk.0/blk.24 experts
~/lin_work/strata-venv/bin/python - <<'EOF'
import sys
sys.path.insert(0, '/home/sterl/llama.cpp-q4r/gguf-py')
import gguf
r = gguf.GGUFReader('/home/sterl/models/qwen4q2k/Qwen4-35B-A3B-MIX-Q2KCPU-00001-of-00002.gguf')
for t in r.tensors:
    if t.name.startswith(('blk.0.ffn','blk.23.ffn','blk.24.ffn')) and 'exps' in t.name:
        print(t.name, t.tensor_type)
EOF
