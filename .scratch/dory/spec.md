# dory — Dory 1.0 4B as the everyday resident model

NVIDIA-Nemotron-Labs-Dory1.0-4B, fully GPU-resident on the 5600M (no expert
upload, no pinned host cache). The record's events: the loop ladder and KV rule
(Event 43), the 128k depth and its ring-timeout cure (Event 44), the native
format ladder and the NVFP4 verdict (Event 45). The harness is
`engine/linux/dory_loops.sh`; quality gates live in `data/dory_ppl.csv`.

The plan shape: make Dory the resident assistant that frees the 16 GB box from
the 35B's 6-GiB pinned expert cache, and keep the 35B as the depth model.

## Open fronts

1. Depth: 128k proven at 1 loop with `-ub 256`; the 2-loop row and the unforced
   256k decision hang off the ring-timeout cure.
2. Format: Q4_0 is the speed winner and needs a real quality gate (the
   requantized file double-rounds; NVIDIA's NVFP4 checkpoint converts to
   garbage - see Event 45).
3. The 32k cap sits between 35 W (85 C) and 40 W (watchdog death); a 37-38 W
   point is unmeasured.
