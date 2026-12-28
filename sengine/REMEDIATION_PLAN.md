# sengine remediation plan

Status: **complete; independent review approved**
Baseline: `f2de5d4` (`main`, local branch ahead of `origin/main`)
Execution branch: `sengine-remediation` in `/Users/sterlenjohnson/Projects/Intel-Mac-llama-remediation`
Checkpoints: 0.1 baseline and 0.2 triage are recorded in `c26953d`/`49cb1e7`; 0.3 sanitizer target is `269c7a5`; 1.1/1.2/1.3 are `32b5ea9`/`849c934`/`b4daa5e`; 2.1/2.2 are `e9aea33`/`771ddf7`; 3.1/3.2 are `e861336`/`8e1cf20`; 4.1/4.2/4.3 are `265779a`/`fbb7370`/`d8a46c0`; 5.1/5.2 are `cfec7df`/`da63535`. Review follow-ups are `d8d6a14`, `a265de7`, `0d16918`, and `6442de5`.
Scope: the incomplete C/Metal review in `.scratch/sengine/pi/report.md`, re-checked against the current tree. The old report is evidence to triage, not a list of confirmed bugs to fix blindly.

## 1. Goal and non-goals

Make malformed model files and serve requests fail safely, preserve correct-model behavior, and land each independently useful change as a local, tested commit.

This plan does **not** attempt to re-diagnose the already-known `ml_t_ffn` missing-chunk defect. It is tracked as a separate integration item in phase 5. It does not rewrite the Metal expert store merely to support every possible expert count: the current store and kernels are built around 256 experts, so early rejection is the default unless a real model requires support.

## 2. Research and triage findings

### 2.1 What is already fixed or incorrect in the old report

| Old claim | Current evidence | Plan treatment |
|---|---|---|
| `ple_ngram > 8` can overflow PLE stack arrays | `src/model.c:193` rejects values over 8 before `ple_rows` uses the fixed arrays | Keep as a regression test; do not duplicate the fix |
| Zero PLE vocabulary entries can cause division by zero | `src/model.c:214` rejects zero entries | Keep the guard; audit integer element types and other ranges |
| Tokenizer decode overflows for a token containing several code points | Current decode processes one UTF-8 sequence at a time and uses `cps[4]`/`off[5]` (`src/tokenizer.c:745-750`) | The old trigger is not valid. Add adversarial tests; do not change behavior without a failing case |
| BPE merge concatenation can exceed `cat_max` | Current allocation is `cat_max * 2 + 1` (`src/tokenizer.c:575`), and merge outputs are looked up rather than emitted directly | Not confirmed. Add a synthetic merge test; change code only if a test demonstrates a failure |
| `sg_gguf_tensor_nelements` can wrap | `src/gguf.c:561-576` now uses `__builtin_mul_overflow` and propagates `UINT64_MAX` | Keep the reader fix; audit model-side products separately |
| NaN sampling necessarily reads `id[keep - 1]` with `keep == 0` | `sv_draw` always admits the first candidate, so the old mechanism is not valid | Treat malformed sampling parameters as an input-contract problem, not a proven OOB |
| Expert location stride mismatch | Mixed `n_expert` writes and hard-coded `256` reads are present. `S.loc` is allocated at approximately `src/metal_backend.m:12126`, while `ml_shape_ok` is called later around lines 12530/12546 | High-priority ordering issue. Reproduce or reject unsupported shapes before any store placement |

The old draft also contains speculative PLE eviction, configuration, and allocation concerns. They are not confirmed findings and are not automatic scope. A new issue needs a reproducer first.

### 2.2 Concrete remaining work

1. **Checked arithmetic:** `src/model.c` still multiplies tensor row counts and vector element counts directly, and several metadata values are narrowed to `uint32_t` without a range check. Derived dimensions such as `n_embd_out`, SSM dimensions, and PLE head counts also need checked arithmetic.
2. **Metadata contracts:** GGUF metadata arrays have element types. Validate the types and ranges used by the model loader, including PLE layer/head fields, RoPE sections, compression ratios, and zero dimensions. Do not silently turn malformed values into zero or wrap them.
3. **Expert initialization order:** verify that unsupported routing shapes are rejected before `S.loc`, usage tables, slots, or host chunks are allocated. If non-256 experts are intentionally unsupported, enforce that at the public Metal entry point.
4. **Serve protocol:** both `src/metal_backend.m` and `src/genx.m` parse `G` requests with `strtoul`/`strtod` without consistently checking end pointers, conversion errors, finiteness, or ranges. Python already rejects non-finite floats in `tools/serve.py`; the native protocol needs the same contract.
5. **Regression coverage:** add synthetic GGUF, tokenizer, PLE, sampler, and protocol tests so already-fixed behavior cannot regress.

## 3. Execution and commit rules

Every numbered subphase below is a separate local commit gate.

- Use a clean branch or worktree based on `f2de5d4`; do not include the existing untracked `.scratch/` or `govd/` files.
- For each subphase, run its tests, `git diff --check`, and the relevant host-only suite. Fix and rerun before committing.
- Stage only the intended paths. Commit locally with `sengine: <subphase> <short description>`; record the resulting hash in the checklist. Never push as part of this plan.
- Validation-only subphases update this plan or a test log with the command results and commit that update; do not create empty commits.
- Keep each commit buildable independently. If a test requires a companion fix, make the test-only commit first only when it passes, or keep the smallest coherent change in one subphase.
- GPU/model tests are optional only when the required model/device is unavailable; record them as **skipped**, never as passed. Use the existing lockfile for GPU tests.
- Do not run `make clean` in the user's existing build tree. A sanitizer build must use a separate build directory or an explicit isolated target.
- If a suspected finding cannot be reproduced, record it as **not confirmed**, leave the code unchanged, and move on.

Standard host gate:

```sh
make test
make test-core
make test-ple-cache
make test-serve
make test-skim
git diff --check
```

Baseline result for this planning pass: `make test` passed at `f2de5d4` (PLE cache, core, server, and skim). No real-model or GPU test was run.

Execution result for 0.4: `make test-core`, `make test-ple-cache`, `make test-skim`, `make test-serve`, and `make test-sanitize` all passed in the isolated worktree. The sanitizer target uses `build/sanitize`; normal build artifacts remain separate.

Phase 1 result: host and sanitizer suites pass after each subphase. `build/metalaxc model` passes for the local Qwen4 UD-IQ2_XS model, including PLE and derived-dimension checks. `make test-model` and `make test-accuracy` are **skipped**: `tools/doctor.py` reports 12 GPU resets since startup and heat level 104, so the GPU is not ready for a safe integration run.

Phase 2 result: adversarial UTF-8 and full-cache PLE regressions pass under normal and sanitizer builds. The real Qwen4 tokenizer round trip (`hello, world! café`) passes. GPU accuracy/integration remains skipped for the same doctor-reported reset and thermal reasons.

Phase 3 result: the 256-expert invariant is enforced at both Metal store/test entry points. A shared `sg_expert_index` helper now covers the location and fixed-stride tables, with a full-table host indexing regression and a successful backend build. The real Qwen4 model check passes. GPU expert/KV/DSpark integration is **skipped** because the doctor still reports GPU resets and heat level 104.

Phase 4 result: both native backends use the shared strict parser and build successfully. Parser, sampler, Python parity, host, and sanitizer tests pass. Real-model native serve integration is **skipped** for the same doctor-reported GPU reset and thermal reasons.

Phase 5.1 result: the existing `guard-keep` and `guard-drop` logs record four completed turns and `0 layers left`; current source contains `ml_sv_even` and the missing-chunk guard from `8422f67`. No new GPU reproducer was run because the doctor reports resets and heat level 104.

Phase 5.2 result: added `tests/test_missing_chunk.py` and `make test-missing-chunk`. The opt-in test forces `SG_RAM_DROP=4`, runs four serve turns, verifies the give-back path and checks for missing-chunk/non-finite errors. No production fix was needed; the GPU execution is skipped for the documented device state. The script passes syntax checking and exits 77 when MODEL is absent.

Phase 5.3 result: `make test` and `make test-sanitize` pass after all changes. The rebuilt backend passes the real Qwen4 model and tokenizer round-trip checks. Real-model accuracy, server, multi-conversation, restart, and long-context GPU tests remain **skipped** because the doctor reports GPU resets and heat level 104.

Phase 6.1 result: the independent follow-up reviewer approved the branch. Integer-valued request validation, missing-chunk regression coverage, full location-index testing, and the truncated fixture were all verified; no unintended stride or pointer/index changes were found.

Phase 6.2 result: final `make test`, `make test-sanitize`, `make test-core`, backend build, real Qwen4 model check, and tokenizer round trip all pass. `tests/test_missing_chunk.py` passes syntax checking and exits 77 without MODEL. GPU-only integration remains skipped for the documented reset and thermal state.

Phase 6.3 result: `README.md` now documents the isolated sanitizer target and the opt-in missing-chunk regression target. The plan is complete; GPU-only tests remain explicitly skipped rather than reported as passing.

## 4. Phase 0 — baseline, triage, and test infrastructure

### 0.1 Pin the baseline and preserve local work

- Confirm the clean revision and create an isolated branch/worktree.
- Record the existing untracked paths and exclude them from every commit.

**Test:** `git status --short`, `git rev-parse HEAD`, and a clean-worktree check.

**Commit:** `sengine: 0.1 record remediation baseline` (baseline metadata in this plan or a tracker note).

### 0.2 Produce a finding disposition table

- Re-read every old finding against current source and the campaign notes.
- Mark each one `confirmed`, `already fixed`, `false positive`, or `needs reproducer`.
- Keep the known missing-chunk item in a separate tracker entry.

**Test:** all table rows have evidence and an owner; no row relies only on the old report.

**Commit:** `sengine: 0.2 triage review findings` (this plan or a tracker note).

### 0.3 Add an isolated sanitizer test path

- Add a documented ASan/UBSan host-test target or script using a separate build directory.
- Include `tests/test_core.c`, `tests/test_ple_cache.c`, and the server tests where practical.
- Do not replace the normal build artifacts.

**Test:** sanitizer build succeeds and the host tests pass without a sanitizer report.

**Commit:** `sengine: 0.3 add isolated sanitizer test target`.

### 0.4 Establish the repeatable baseline

- Run the standard host gate and record the result.
- Add a short `TESTING` note if the new sanitizer path needs invocation instructions.

**Test:** all selected commands exit zero.

**Commit:** `sengine: 0.4 record baseline test results`.

## 5. Phase 1 — GGUF and model-loader hardening

### 1.1 Centralize checked tensor arithmetic

- Introduce small checked multiply/add helpers for element counts, row counts, byte counts, and offsets.
- Reuse them in `sg_gguf_tensor_nelements`, `sg_gguf_tensor_nbytes`, `sg_model_matrix_at`, and `sg_model_vector`.
- Reject zero/invalid dimensions, overflow, non-representable `uint32_t` widths, invalid quantization block alignment, and `UINT64_MAX` sentinels before pointer arithmetic.
- Preserve valid split-shard and quantized-tensor behavior.

**Test:** valid GGUF round trips plus synthetic dimensions that overflow, have zero dimensions, or do not align to the ggml block size. Run `make test-core` and the sanitizer host tests.

**Commit:** `sengine: 1.1 check tensor size arithmetic`.

### 1.2 Validate metadata types, ranges, and derived dimensions

- Make `need_u32`/`opt_u32` reject negative and greater-than-`UINT32_MAX` values instead of truncating.
- Validate integer array element types before `arr_u64` use.
- Check `ple_layer < n_layer_all`, PLE n-gram/head products, RoPE sections, compression ratios, HC/SSM products, and embedding/vocabulary dimensions.
- Return a useful model-loading error; do not partially initialize a model.

**Test:** synthetic metadata for negative, oversized, wrong-type, zero, and out-of-range values must fail cleanly; valid metadata must still load. Run `make test-core`, `make test-ple-cache`, and sanitizer tests.

**Commit:** `sengine: 1.2 validate model metadata ranges`.

### 1.3 Add malformed-GGUF regression tests

- Extend the existing synthetic writer/tests with overflowing dimensions, bad tensor offsets, invalid types, and truncated data.
- Assert error messages and that no mapping, descriptor, or allocation is leaked.
- Keep the tests host-only and deterministic.

**Test:** new tests fail on the unfixed code for each confirmed case and pass after the fix; run under ASan/UBSan.

**Commit:** `sengine: 1.3 add malformed GGUF regression tests`.

### 1.4 Verify model compatibility

- Run the normal host suite after all phase 1 changes.
- If a real model is supplied, run `make test-model MODEL=file.gguf` and `make test-accuracy MODEL=file.gguf DRAFT=drafter.gguf` as available.

**Test:** host suite passes; real-model commands pass or are explicitly recorded as skipped.

**Commit:** `sengine: 1.4 verify model-loader changes`.

## 6. Phase 2 — tokenizer and PLE regression coverage

### 2.1 Adversarial tokenizer tests

- Cover truncated and invalid UTF-8, multiple code points in one token, overlong/surrogate/out-of-range sequences, and long merge rules.
- Decide and document whether malformed input is replaced with U+FFFD or rejected. RFC 3629 requires invalid sequences to be protected against; preserve current replacement behavior unless the project chooses strict rejection.
- Verify encode/decode round trips for valid ASCII, UTF-8, byte-level BPE, and special tokens.

**Test:** `make test-core` and sanitizer tests; any newly confirmed memory error gets its own fix commit before this gate.

**Commit:** `sengine: 2.1 add tokenizer adversarial regressions`.

### 2.2 PLE metadata and cache regressions

- Test PLE n-gram limits, head-count limits, empty vocabularies, wrong array types, invalid layer indices, and row/page boundaries.
- Add a cache eviction test only if a concrete stale-row reproducer is found; do not assume the speculative old-draft scenario is real.

**Test:** `make test-ple-cache`, `make test-core`, and sanitizer tests.

**Commit:** `sengine: 2.2 add PLE metadata and cache regressions`.

### 2.3 Tokenizer/PLE integration check

- Run the combined host suite and, when available, a real-model accuracy test.
- Update comments only where they explain a non-obvious invariant.

**Test:** all selected tests pass or are marked skipped with a reason.

**Commit:** `sengine: 2.3 verify tokenizer and PLE changes`.

## 7. Phase 3 — expert placement and routing shape

### 3.1 Reject unsupported shapes before allocation

- Move or duplicate the routing-shape check at the start of the Metal entry point that allocates the store.
- Prefer explicit rejection of `n_expert != 256` unless phase 3.2 proves support is required.
- Audit every public path (`sg_metal_slabs`, serve, layer/wave tests) so the check cannot be bypassed.

**Test:** a synthetic non-256-expert model is rejected before store allocation, with no ASan/UBSan finding; the normal 256-expert path still initializes.

**Commit:** `sengine: 3.1 reject unsupported expert shapes early`.

### 3.2 Prove or remove the stride ambiguity

- Build a small host-side indexing test around the location-table invariant.
- If non-256 experts must be supported, normalize all `loc`, usage, frequency, owner, and translation-table indexing to one stride and test it with a real or synthetic model.
- If support is not required, document the 256-expert invariant and add a guard/test instead of a large refactor.

**Test:** indexing test passes for the chosen invariant; GPU test runs when the required model/device exists.

**Commit:** `sengine: 3.2 lock expert location indexing invariant`.

### 3.3 Expert integration validation

- Run `make test-kvq` and `make test-dspark` where the device is available.
- Run a short real-model generation and a multi-turn serve test; use `/private/tmp/sengine-gpu.lock`.
- Record thermal/device limitations and do not use timing results as correctness evidence.

**Test:** correctness checks pass; performance is not a gate.

**Commit:** `sengine: 3.3 verify expert placement changes`.

## 8. Phase 4 — native serve request and sampler hardening

### 4.1 Add a shared, strict protocol parser

- Parse `G` fields with checked end pointers, `errno`, overflow checks, and exact field counts.
- Require finite `temperature >= 0` and `0 < top_p <= 1`; validate `top_k`, seed, prompt length, and token IDs.
- Use the same parser in `src/metal_backend.m` and `src/genx.m` (a small helper in `serve_io.c` is preferable to more duplication).
- Return a protocol error without crashing or consuming the next request.

**Test:** malformed numbers, `nan`, `inf`, negative values, trailing garbage, missing fields, and oversized values are rejected; valid requests retain their behavior.

**Commit:** `sengine: 4.1 add strict native serve parsing`.

### 4.2 Make the sampler total for invalid inputs

- Add defensive handling for non-finite logits/parameters and empty candidate sets.
- Use a deterministic safe fallback or an explicit error; do not rely on NaN comparisons to choose an index.
- Keep normal greedy, top-k, and top-p sampling behavior unchanged.

**Test:** direct `sg_sv_sample` tests for `n == 0`, NaN/Inf temperature and top-p, invalid ranges, and non-finite logits; run `make test-core`.

**Commit:** `sengine: 4.2 harden sampler edge cases`.

### 4.3 Protocol and Python parity tests

- Extend `tests/test_core.c`/`tests/test_serve.py` with native protocol cases and Python/C parity cases.
- Confirm Python's existing finite/range checks remain aligned with native validation.
- Add a bounded-input test for malformed or excessively long requests if the shared input buffer is changed.

**Test:** `make test-serve`, `make test-core`, and sanitizer host tests.

**Commit:** `sengine: 4.3 add serve protocol parity tests`.

### 4.4 Native serve integration

- Run a real-model serve smoke test with valid greedy and sampled requests, plus cancellation and a following valid request.
- Verify malformed requests do not poison the next request or leave the engine in a bad state.

**Test:** integration passes or is explicitly skipped for missing model/device.

**Commit:** `sengine: 4.4 verify native serve changes`.

## 9. Phase 5 — verify the separate missing-chunk mitigation and integration

### 5.1 Check the known defect against current HEAD

- Use the existing scratch reproducer/notes, not the old report's speculation.
- Current HEAD already contains mitigation from commit `8422f67` (`ml_sv_even` and the missing-chunk guard); determine whether a residual defect remains rather than assuming the fix is absent.
- Capture the exact prompt/decode state and host-chunk give-back if the reproducer still fails. Keep this work in a separate branch or clearly separated commit.

**Test:** the current mitigation passes the reproducer, or a deterministic residual failure is documented.

**Commit:** `sengine: 5.1 record missing-chunk verification`.

### 5.2 Fix only a reproduced residual defect

- If the current mitigation passes, add the multi-turn/host-chunk give-back regression test and change no production code.
- If it fails, fix the cause identified by the reproducer; do not reopen unrelated stride or sampler work here.
- Run `SG_SERVE_CHECK=1` where supported and the normal serve tests.

**Test:** reproducer passes before/after comparison and the multi-turn suite passes; a no-fix-needed result is recorded explicitly.

**Commit:** `sengine: 5.2 verify missing expert chunk regression`.

### 5.3 Full integration matrix

- Run host tests after every relevant commit.
- Run real-model accuracy, server, multi-conversation, restart, and long-context tests when models/devices are available.
- Use the project's cool/hot measurement rules for any performance claim; correctness is the gate here.

**Test:** all available integration tests pass; skipped items are listed explicitly.

**Commit:** `sengine: 5.3 run integration validation`.

## 10. Phase 6 — final review and documentation

### 6.1 Independent review

- Review the complete diff against `f2de5d4` for correctness, scope, error handling, and unintended behavior changes.
- Check that every old-report row has a disposition and every commit has its tests.

**Test:** review findings are resolved or explicitly accepted with rationale.

**Commit:** `sengine: 6.1 address final review`.

### 6.2 Final test run

- Run `make test`, the sanitizer host tests, and all available model/GPU integration targets.
- Run `git diff --check` and inspect the staged file list.

**Test:** final commands pass or have documented environment skips.

**Commit:** `sengine: 6.2 final validation`.

### 6.3 Update user-facing documentation

- Update `README.md`/`DESIGN.md` only for behavior changes or new test commands.
- Record the final commit hashes and any remaining unsupported model shapes or known limitations.

**Test:** documentation commands match the Makefile and the final tree.

**Commit:** `sengine: 6.3 document remediation results`.

## 11. Research sources

Repository evidence:

- `.scratch/sengine/pi/prompt.md`, `prompt2.md`, `report.md`, and `draft.txt`: original review request and incomplete output.
- `.scratch/sengine/campaign-2026-12-21.md`: later corrections and test history.
- `src/model.c`, `src/gguf.c`, `src/tokenizer.c`, `src/serve_io.c`, `src/metal_backend.m`, `src/genx.m`, and the corresponding tests/Makefile.

Primary external references used to guide validation:

- [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) — tensor dimensions, metadata types, array element counts, and tensor offsets.
- [Clang language extensions: checked arithmetic](https://clang.llvm.org/docs/LanguageExtensions.html) — `__builtin_mul_overflow` reports whether a result cannot be represented.
- [RFC 3629, UTF-8](https://www.rfc-editor.org/rfc/rfc3629.txt) — one-to-four-octet encoding and the requirement to protect decoders from invalid sequences.

These references guide the tests and invariants; they do not substitute for a local reproducer.

## 12. Decisions to make before execution

1. **Expert support:** recommend rejecting non-256-expert Metal models early. Supporting them requires a separate, tested stride redesign.
2. **Malformed UTF-8:** preserve replacement behavior or reject it strictly; document the choice before changing tokenizer semantics.
3. **Known missing-chunk defect:** keep its branch/reproducer separate from general hardening.
4. **Integration resources:** supply model/drafter paths and confirm GPU availability before marking model tests complete.
