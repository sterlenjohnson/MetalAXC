# Strata 0.2.3 review: the tree stays, one kernel idea transfers to the port

**Status: no re-pin. Written 2026-10-23** from `~/strata-work/strata-repo` (`git fetch --tags origin`:
`v0.2.3` = `5c8dd322`, `v0.2.3.1` = `7ddc17a3`). Companion to [`REPIN_0.1.47.md`](REPIN_0.1.47.md).

## What 0.2.3 is

`strata --version` prints `strata 0.2.3 (build 0.1.48)`: the **app** is 0.2.3 and the **engine package is 0.1.48**,
one step past the 0.1.47 the earlier spike read. 1,842 commits separate `818845ea` (our re-pin candidate) from
`v0.2.3`, but the release notes are almost all app, Terminal and other-hardware work:

- Strix Halo (gfx1151) 8-bit hyper-connection weights, 8192 prompt chunks on Windows, its own tuning table.
- Intel Arc as a released SYCL engine package; DFlash2 drafter (opt-in, Terminal only; MTP stays the default).
- Agent-chat context handling, OS certificate store for HTTPS, Terminal launch stability, Mac Metal fixes.
- The "Gyro" trellis formats (TQ2_T, TQK6, TQK7) on CUDA, Metal, SYCL and the CPU.

None of that runs on the 5600M. Upstream still lists the Pro 5600M as **"untested on hardware"**, under
`gfx1011` (this card reports gfx1012) in `docs/OLDER_GPUS.md`; the only RDNA1 datapoint is an RX 5500 XT at
15.3 tok/s decode with IQ3_S, 8 GB, 8K prompt.

## The 35B verdict is unchanged

The family switch is still unconditional on `qwen35moe`, and the refusal is still in the tree:
`src/qwen35/q36_engine.cu:1075` ("experts are IQ2_S/IQ3_S, which the native expert kernels do not take").
So the earlier reasoning stands: the 35B on this box is the trellis build (IQ2_S gate/up, IQ3_S down), the new
path wants K-quant downs, and a K-quant build costs ~1.8x the expert bytes on a prefill that is already
PCIe-bound. **The re-pin stays off.** Nothing in 0.2.3 changes the answer for gfx1012, and upstream's
elastic K/V stays a backport (`REPIN_0.1.47.md`).

## What transfers to the Vulkan port

Of the docs that look relevant, `BATCHED_DMA`, `DISJOINT_EXPERT_CACHE`, `KV_PREFETCH` and `EXCHANGE_ROTATION`
are **already in 818845ea** (not new), and BATCHED_DMA is CUDA 13 only. The new, transferable item is one
commit, `5f81c5dc` ("Gyro decode (CUDA): trellis codebook in shared memory, 8-lane rows for the 160-dot
gate/up and the 40-dot down"), with these measurements on an RTX 3060, 24 groups, 1 token:

| kernel | before | after |
|---|---:|---:|
| Gyro-M gate/up | 221 us | 140 us |
| Gyro-M down | 182 us | 86 us |
| Gyro-S gate/up | 228 us | 157 us |
| Gyro-S down | 173 us | 89 us |

- **Mechanism.** The codebook lookups went through the global table: a warp's 32 random 2-byte reads touched
  about 20 L1 sectors each (ncu: 51M sectors for 2.8M requests). The kernels now stage the 4 KB codebook per
  block and take **4 rows per warp**, so a short row (K=160 for gate/up, K=40 for the down) leaves no lane idle.
  The sums keep the old reduction tree, so the output is **bit for bit** the old one (FNV hash gate).
- **Why it looked like it fit this box (the premise was wrong; see "Correction" below: single-token decode runs the float kernels, not these).** Event 34 puts the 35B's decode at 58.5 ms of a 64.9 ms token, with the IQ2_S and
  IQ3_S expert matmuls at 38-45 GB/s against a 390 GB/s ceiling. Event 36's rows-per-workgroup knob
  (`GGML_VK_MMVQ_ROWS`) was a null, but it varied rows per workgroup, not how a *short row* is spread across
  lanes. The 35B's down row is only FF 512 = 2 blocks of 256, so a lane-per-block mapping leaves most of a
  subgroup idle; that is exactly the shape upstream's 8-lane rows fix.
- **What may or may not transfer.** Whether the port's *mat-vec* kernels already stage the codebook in LDS is
  **not verified here** (the matmul family stages the 8 KiB IQ2_S grid, per `ggml_vk_matmul_int_shmem_support`);
  the assigned task checks it first. The CUDA-only batched-copy and Hopper/Blackwell items have no Vulkan
  equivalent.

## The 128k A/B of the ported kernels (clamp cleared)

`engine/linux/strata_vk_35b.sh`, `data/strata_vk_35b.csv`: 35 W, 128k, interleaved, 2 reps, build-vulkan at
`196fedb1b`, ported kernels against `GGML_VK_DISABLE_MMVQ=1`. BD PROCHOT was cleared first (all 16 CPUs
`0x6c005c`); `cpu_mhz_decode` was 1.5-2.0 GHz in every row.

| arm | prefill tok/s | decode tok/s | junction peak |
|---|---:|---:|---:|
| ported r1 | 127.51 | 16.78 | 91 C |
| float r1 | 124.35 | 17.47 | 93 C |
| float r2 | 125.14 | 16.51 | 93 C |
| ported r2 | 126.58 | 16.80 | 90 C |

**A null on both counts.** Prefill is +2.1% for the ported arm (+3.2% and +1.2% by rep) and decode is within
the spread (16.8 against 17.0 mean), all under the ~10% this box resolves. The ported kernels do not move the
128k bar, in either direction. **The first attempt was wrong for a different reason**: the same A/B run with
BD PROCHOT still set (the bit is volatile and was on after the 07:14 boot) pinned three of four decodes at
800 MHz and read 11.7 tok/s; those rows are kept as `data/strata_vk_35b_clamp_on.csv`, labelled clamp-on.
Every 128k decode taken on a freshly booted box needs `prochot.py status` first.

## Correction: decode does not run the q8_1 kernels

The first version of this note assumed the 35B's single-token decode ran the ported q8_1 mat-vec-id kernels and
that idle lanes there were the lever. **That premise was wrong.** At one token `MUL_MAT_ID` runs the *float*
per-type kernels (`mul_mat_vec_id_iq2_s_f32` / `iq3_s_f32`): `ggml_vk_iq_q8_1_mmvq_wins` needs >= 5 columns for
IQ2_S and >= 2 for IQ3_S (Event 20 gated it so on purpose), and the AMD branch of `ggml_vk_should_use_mmvq`
(`k < 2048`) also rules out the K=512 down. The perf logger shows decode as `MUL_MAT_ID_VEC`, the down fused
as `MUL_MAT_ID_MUL`.

The idea still transferred, to the float kernels. On this card RADV reports warp size 32, so a decode workgroup
is one 32-lane subgroup: the IQ3_S down (K=512, 2 blocks, 8 lanes per block) used 16 of 32 lanes, the IQ2_S
gate/up (K=2048) used all 32, and the codebook was already staged in LDS in every kernel. Branch
**`vk-iq-shortrow`** (`179eef443`, worktree `~/llama.cpp-shortrow`) cuts the subgroup into 16-lane row groups for
the K=512 down. Results: bit-identical (FNV hashes equal across 7 arms; `test-backend-ops -o MUL_MAT_ID`
947/947; the 35B's greedy 128-token decode has the same md5), **the down at one token 63-64 us -> 40-41 us
(-36%)**, in-model 105-110 -> 67-77 us per call. **End to end it is a null**: 23.51 median before, 23.19 after,
because it saves about 1.3 ms of a ~43 ms token (~3%). Rows-per-workgroup (`GGML_VK_IQ_ID_ROWS`): no effect,
a second confirmation of Event 36's null. Kept on, `GGML_VK_DISABLE_IQ_SHORTROW=1` reverts.

**What is left on the decode:** the IQ2_S gate/up, 74-89 us per call (about 105 ms of gate/up against 60 ms of
downs over 24 tokens), with no idle lanes. That is the next lever, and it is a bandwidth question, not a lane one.

## Next

1. The IQ2_S gate/up float kernel at one token (the largest remaining expert slice).
2. Fold the 128k and short-row results into `ORDER_OF_EVENTS.md` (Events 41-42).
