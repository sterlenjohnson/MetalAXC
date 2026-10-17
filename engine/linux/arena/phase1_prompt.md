You are implementing Phase 1 of a design in llama.cpp. Read the design first:
/home/sterl/Projects/intel-mac-llama/engine/linux/arena/DESIGN.md

You are in a git worktree at ~/llama.cpp-arena on branch `vram-arena`. Work only inside this directory
(plus writing your notes file below). Do not touch ~/llama.cpp, ~/llama.cpp-ctx, ~/llama.cpp-moe or
anything under ~/models. Never run git push. Never delete files outside this worktree.

TASK: Phase 1 only, `--n-cpu-kv N` (per-layer KV placement), exactly as the design describes:
1. Study how `-nkvo` / `offload_kqv` works today: grep for offload_kqv in src/ (llama-kv-cache.cpp,
   llama-graph.cpp, llama-context.cpp, llama-model.cpp) and common/arg.cpp, tools/llama-bench.
2. Add `n_cpu_kv` to llama_context_params (include/llama.h, default 0 in llama_context_default_params),
   plumb it through cparams, and make the KV buffer type and the attention-op backend assignment
   per layer: attention layer index (count only layers that have a KV cache) < n_cpu_kv -> CPU,
   exactly like -nkvo does for all layers. -nkvo must still work and behave as before.
3. CLI: `--n-cpu-kv N` in common/arg.cpp (env LLAMA_ARG_N_CPU_KV), and `-nckv, --n-cpu-kv` in
   tools/llama-bench (as a sweepable int param like -ngl).
4. Log at load: which layers' KV went to CPU and the KV MiB on each device.

BUILD: configure once with
  cmake -B build-arena -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF
and build only the needed targets:
  cmake --build build-arena -j8 --target llama-bench llama-cli llama-perplexity
EVERY build command and EVERY command that runs a llama binary must be prefixed with the shared
GPU lock wrapper, because other agents are benchmarking this GPU:
  /tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-9f76-45d0-9c2f-139c477b720c/scratchpad/gpu.sh <command...>
Before building, check `df -h ~`; if under 1.2 GB free, stop and write that in your notes.
Always `export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` for runs.

TESTS (all through gpu.sh, keep each run short):
 a. Byte-identical with N=0: `build-arena/bin/llama-cli -m ~/models/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf -ngl 99 -no-cnv --temp 0 -n 64 -p "The history of the Roman empire" -st` (or llama-completion if llama-cli lacks those flags) and the same with ~/llama.cpp/build-vulkan/bin; md5 of the generated text must match.
 b. Perplexity: `llama-perplexity -m <OLMoE> -f ~/models/eval/wiki.test.raw -ngl 99 -fa 1 -c 512 --chunks 3` with --n-cpu-kv 0, 8, 16 and with -nkvo. 16 must equal -nkvo (OLMoE has 16 layers); all within 0.05% of N=0.
 c. Speed: `llama-bench -m <OLMoE> -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 32 -d 8192 -nckv 0,4,8,16 -r 1`.
Commit each working step on branch vram-arena with clear messages (no push).

NOTES: write /home/sterl/Projects/intel-mac-llama/engine/linux/arena/PHASE1_NOTES.md with: files changed and why,
the exact test commands and their outputs (md5s, PPLs, tok/s, VRAM from the load log), anything that did not work.
Be precise. Do not claim a test passed unless you saw the output.
