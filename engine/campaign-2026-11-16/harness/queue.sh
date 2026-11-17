#!/usr/bin/env bash
# run stages in order; always restore GPU power settings on exit
cd "$(dirname "$0")"
trap 'python3 -c "from stages import *; restore_gpu()"; pkill -9 -f "llama-(server|perplexity) .*campaign-2026-11-16" 2>/dev/null' EXIT
for s in "$@"; do echo "=== stage $s $(date +%T)"; python3 stages.py ${s/:/ }; done
echo "=== queue done $(date +%T)"
