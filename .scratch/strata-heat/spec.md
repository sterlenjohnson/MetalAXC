# Feature: the Strata heat soak

## Goal

Make the 32k Strata run survive on this box, and say what actually decides it.

## Context

- `engine/strata-hip/RESULTS.txt` — the Strata work. Its "The 32k run: broken, with a profiled cap"
  section separates the heat wall into two phases with two different knobs, and its "The amdgpu fan
  is a phantom" section closes the blower question.
- `engine/linux/ORDER_OF_EVENTS.md` Event 26 — the same, for the llama.cpp side.
- `engine/linux/smc_cap_follow.py` — the SMC's own dGPU request, read from `smc_plimit_raw` and
  written as a cap through LACT's socket. Proven on llama.cpp's 128k run (Event 27), never tried on
  Strata.

## Decisions

- 2026-10-21 — The cap profile becomes a script, not a manual step: `engine/linux/strata_phase.sh`
  holds the cap at 20 W until the engine reports the cache ready, then raises it to the working
  floor, with the junction tap and the record's own 100 C watchdog.
- 2026-10-21 — The SMC-following arm is the one to try, because it is the only control that can be
  *both* fast and cool: the cap's ceiling is not the knob (the junction is flat against it), and a
  fixed floor costs the prefill its speed. The SMC asks for the GPU to come down when the shared
  pipe is hot, and a Strata prefill is exactly that.
