# 01 — The Strata 32k run: what decides the heat, and what does not

Status: ready-for-agent
Type: research
Feature: strata-heat

## Why this ticket exists

The 32k Strata run dies of heat. The record's Event 26 separates the wall into two phases with two
different knobs — the load phase wants a *low ceiling* (20 W until the engine reports its cache
ready) and the prefill phase wants a *low floor* (30 W, because the junction is flat against the
ceiling) — and the recipe was a manual step, so every run had to remember it.

One control was never tried on Strata: the SMC's own dGPU request, which is what saved the 35B's
128k llama.cpp run (Event 27). It is the only control that could be both fast and cool, because the
cap's ceiling is not the knob.

## The harness

`engine/linux/strata_phase.sh` — a 20 W cap through the load, the working floor for the prefill, a
lower one for the decode, the junction tap every second, and the record's own 100 C watchdog. The
cap is written through LACT's socket and *confirmed*, because an unconfirmed LACT change reverts
after five seconds.

The 32k prompt is the same one the record used: `lin_work/arena_ctx/prompts/p31000.txt` tokenized
with Strata's own `tools/strata_tokenizer.py` (32367 ids).

## The three arms

| arm | load | prefill | decode | prefill tok/s | decode tok/s | junction peak | outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| fixed 30 W | 20 W | 30 W | 30 W | 65.1 | — | 99 C | the decode was killed at 100 C |
| fixed 20 W | 20 W | 20 W | 20 W | 38.9 | 8.73 | **89 C** | completed |
| SMC-following | 20 W | SMC (floor 30, ceiling 45) | SMC | — | — | 100 C | killed in 49 s |
| **20/30/25** | 20 W | 30 W | **25 W** | **65.8** | **11.15** | **93 C** | **completed** |

## What the arms say

1. **The SMC's dGPU request is not a control for a Strata run.** Its step stays at **0** for the
   whole prefill — the follower makes exactly one decision (step 0 → its 45 W ceiling) — and the
   junction goes to the 100 C watchdog in 49 s. This is the opposite of the llama.cpp 128k case,
   where the SMC held its maximum relief step for 137 s and the follower held the junction at 89 C.
   It is the same as the Gemma 4 case (Event 29), and for the same reason: the SMC's step for the
   GPU is not raised by the situation the engine is in. So the cap's *floor* is the only control
   Strata has, and the recipe is 20 W through the load and 30 W for the prefill.
2. **The 30 W floor reproduces the record**: 32366 tokens prefilled at 65.1 tok/s against the
   record's 64.05, with the junction peaking at 99 C against the record's 99 C.
3. **The 30 W floor leaves no margin for the decode.** The prefill's plateau is 97-99 C and the
   watchdog is at 100 C, so the decode — which draws more power per token than the prefill — was
   killed at 100 C in this run, where the record's run finished. One degree decides it, which is
   why the script takes a separate decode cap.
4. **The 20 W floor is the safe one**: the junction peaks at 89 C, 11 C of margin, and the run
   completes — but the prefill costs 40% (38.9 against 65.1 tok/s) and the decode 40% (8.73 against
   the record's 14.52).

## The recipe, automated

`strata_phase.sh <tag> <prompt> <load_w> <prefill_w> <decode_w> <ctx> <tokens>`

**The answer is a third phase, not a lower floor.**  The prefill's plateau is 97-99 C at 30 W and
the watchdog is at 100 C, and the decode draws more power per token than the prefill does, so the
two cannot share a cap.  With the decode at 25 W the whole 32k run completes: 32366 tokens
prefilled at 65.8 tok/s (the record's 64.05), 128 tokens decoded at 11.15 tok/s, and the junction
peaking at **93 C** — seven degrees of margin where the 30 W run had none and the watchdog killed
it a degree over.  The decode's 11.15 against the record's 14.52 is the price of the margin.

So the recipe is **20 W through the load, 30 W for the prefill, 25 W for the decode**.

## Constraints

- The 32k Strata run needs ~11 GiB of host RAM for its expert arena; with the desktop open it is
  OOM-killed (the record's "Arena mode vs mmap").
- The CPU clamp (BD PROCHOT) fires during the prefill — several cores sit at 800 MHz in the
  telemetry — because the shared pipe is saturated. It is the same clamp as Event 22, and it costs
  the CPU pool its speed.
- One degree of junction decides the decode, so the arms are not repeatable without the cooling
  rule and the same cap profile.

## Comments

**The harness had a bug that the first run hid.** The phase switch ran in a subshell, and a
subshell cannot `wait` for the parent's child — so the subshell returned immediately and the
follower it had started was killed with it. The cap stayed at 20 W for a whole 32k run, which
looked like "the SMC does nothing" until the follower's own log line was read. The switch now runs
in the parent.
