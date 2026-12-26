# CPU references for the i9-9880H (Coffee Lake, Skylake core) in the 2019 MBP

Saved 2026-12-07 for the CPU half of Qwen4 decode (24 expert layers on CPU, IQ2_S gate/up + IQ3_XXS down, AVX2 + FMA, no AVX-512/VNNI).
PDFs are not committed; re-download from the links.

| file | what | source |
|---|---|---|
| `intel-opt-manual-vol2.pdf` | Intel 64 and IA-32 Optimization Reference Manual, vol. 2 (356477-051, 187 pages): earlier microarchitectures incl. Skylake | [intel.com](https://cdrdv2-public.intel.com/930022/356477-051-optimization-reference-manual-vol2.pdf) |
| `agner-microarchitecture.pdf` | Agner Fog, microarchitecture of Intel/AMD CPUs (Skylake chapter: ports, caches, store forwarding) | [agner.org](https://www.agner.org/optimize/microarchitecture.pdf) |
| `agner-instruction_tables.pdf` | Agner Fog, latency/throughput per instruction (Skylake table: vpshufb, vpmaddubsw, vpdpbusd absent) | [agner.org](https://www.agner.org/optimize/instruction_tables.pdf) |
| `agner-optimizing_cpp.pdf` | Agner Fog, optimizing software in C++ | [agner.org](https://www.agner.org/optimize/optimizing_cpp.pdf) |
| `agner-optimizing_assembly.pdf` | Agner Fog, optimizing subroutines in assembly | [agner.org](https://www.agner.org/optimize/optimizing_assembly.pdf) |

Not saved: Intel Optimization Manual vol. 1 (current cores); its page gives no direct PDF link.

Measured 2026-12-07 (`bw.c`, AVX2 streaming read, 1 GiB): RAM read 21.8 GB/s with 1 thread, 29.8 with 2, 33.6-33.9 with 4-8, 31.8 with 16
(DDR4-2666 dual channel, ~42.7 GB/s theoretical). Qwen4's 24 CPU expert layers read ~200 MB per token -> ~6 ms at that bandwidth.

## CPU expert kernels (2026-12-07)

`mt.c` (ggml vec_dot over 128 MB of cold weights, OpenMP, GB/s of weights):

| kernel | 1t | 2t | 4t | 8t | 16t |
|---|---|---|---|---|---|
| IQ2_S (Qwen4 expert gate/up) | 3.6 | 7.1 | 11.9 | 19.5 | 19.7 |
| IQ3_XXS (expert down) | 3.1 | 6.0 | 10.3 | 16.7 | 18.9 |
| Q2_K | 10.3 | 18.3 | 26.7 | 31.7 | 33.4 |
| Q3_K | 9.1 | 16.2 | 26.7 | 30.1 | 33.1 |
| TQ2_0 (measured 2026-12-08, same method, q4base libs) | 11.3 | 21.3 | 29.3 | 31.1 | 32.5 |

TQ2_0 is RAM-bound like Q2_K (31.1 vs 30.8 GB/s at 8 threads) but its row is 528 B vs Q2_K's 672 B
per 2048 elements - 21% fewer bytes for the same element count - so a TQ2_0 expert set would read
~156 MB/token (~5.0 ms at 8t) vs Q2_K's ~198 MB (~6.4 ms) and IQ2_S/IQ3_XXS's ~206 MB (~11.2 ms).
Whether the ternary single-scale-per-256-block format survives the quality gate is the open question
(weighted optimal-scale splice v4, section 16 of the campaign report).

Qwen4 UD-IQ2_XS decode, 24 CPU expert layers: 129 MB IQ2_S + 77 MB IQ3_XXS per token -> 6.6 + 4.6 = 11.2 ms at 8 threads,
matching the 10.8 ms that `GGML_SCHED_TIMING` measured. The IQ kernels are compute-bound (lookup-table decode); K-quants reach RAM bandwidth.

Tried on the IQ2_S kernel (`iq2s.c`, `iq2s_st.c`, exact results in both):
- VPGATHERDQ for the grid lookups: 0.34x. Agner's table says 4 uops / 4 cycles, but this CPU runs the 2023 Gather Data Sampling
  ("Downfall") microcode mitigation (`/sys/devices/system/cpu/vulnerabilities/gather_data_sampling`), which makes gathers ~3x slower.
- Grid entries stored to a stack buffer and loaded as one vector (no vpinsrq/vinserti128 on port 5): 0.97-1.03x. Port 5 is not the limit.
