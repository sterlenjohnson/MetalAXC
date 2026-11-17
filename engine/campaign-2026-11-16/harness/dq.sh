#!/usr/bin/env bash
# dynamic queue: pops the first line of queue.txt each time; edit queue.txt to reorder. GPU settings restored on exit.
cd "$(dirname "$0")"
trap 'python3 -c "from stages import *; restore_gpu()"' EXIT
while true; do
  s=$(head -1 queue.txt 2>/dev/null); [ -z "$s" ] && break
  sed -i '1d' queue.txt
  echo "=== stage $s $(date +%T)"; python3 stages.py ${s/:/ }
done
echo "=== queue done $(date +%T)"
