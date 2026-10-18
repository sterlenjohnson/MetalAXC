#!/usr/bin/env python3
"""Two-pool placement planner for the 35B-A3B on this box (VRAM 8176 / VIS_VRAM 1024 / GTT 7933 MiB).

Why this exists: the engine exposes every knob (--moe-cache-mib, --n-cpu-moe, -ctk/-ctv, -ub) but
nothing derives them from what the card reports.  llama.cpp's only card-aware code is `--fit`, which
by design only adjusts *unset* arguments; with -ngl/--n-cpu-moe/-c all set it can only *warn*
("failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort") and the
run then dies at load with 'Not enough memory for command submission' / vk::Queue::submit:
ErrorDeviceLost.  This planner applies the budget *before* the run instead.

Measured per-unit constants (calibrated below; retrodiction printed with --retrodict):
  * 274.0 MiB of GTT per layer left on the CPU (--n-cpu-moe N)   [7398.00 MiB for 27 layers, from the loader]
  * ~520 MiB of GTT for everything else (--load-mode none embeddings + slot maps + staging)
  * KV bytes/token:  q8_0 10.65 KiB, q4_0 5.60 KiB, f16 21.3 KiB
  * non-expert weights + compute buffers ~5.9-6.1 GiB in VRAM, growing ~0.6 MiB per -ub unit

Death modes seen:
  (1) arena does not fit at load:  model_VRAM + arena > 8176  -> "Not enough memory for command submission"
  (2) total GPU-visible demand pushes GTT past its 7933 total, driver grows it to ~8900 and then the
      queue submit fails -> ErrorDeviceLost (uncatchable, process aborts)

Two rules, and they are different rules:
  * the death rule -- VRAM_PRED + VRAM_RESERVE <= 8176 *and* GTT_PRED <= 7933.  Both are calibrated on
    observed pass/fail, and both refuse (exit 3).  The GTT half used to be a warning only, which let
    ncm 28-30 pass the gate and then device-lose at load (arena/DYNAMIC-MEMORY-AUDIT.md section 5.2).
  * the frontier rule -- the largest arena worth *using* is WALL_MARGIN MiB below that wall.  Rows that
    peak at exactly 8167 decode at 21-24 tok/s; rows at <=8104 decode at 26+.  The last ~128 MiB of
    arena costs more than it buys, so --max-arena (and inner4.sh's arena=auto) stop short of the wall
    (arena/DYNAMIC-MEMORY-AUDIT.md section 3).  --wall-margin 0 reproduces the raw ceiling table.
"""
import argparse, os, re, sys

MIB = 1024 * 1024
VRAM_TOTAL = 8176          # mem_info_vram_total
VIS_VRAM   = 1024          # mem_info_vis_vram_total (the BAR window; the "host visible vidmem" trap)
GTT_TOTAL  = 7933          # mem_info_gtt_total

# per-unit budget
GTT_PER_LAYER = 274.0      # MiB of pinned host experts per --n-cpu-moe layer
GTT_OTHER     = 520.0      # MiB: --load-mode none weights + slot maps + upload staging
KV_PER_TOK    = {"f16": 21.3, "q8_0": 10.65, "q4_0": 5.60, "q8_0/q8_0": 10.65, "q8_0/q4_0": 8.1,
                 "q4_0/q4_0": 5.60, "f16/q8_0": 13.2, "f16/q4_0": 9.9}
W_BASE        = 2280.0     # MiB non-expert weights + compute buffers at ub=256 (host experts EXCLUDED)
W_PER_UB      = 0.64       # MiB per unit of -ub (compute buffers scale with ubatch)
VRAM_RESERVE  = 32.0       # measured worst case for a working row is ~27 MiB free => razor's edge
WALL_MARGIN   = 128.0      # MiB of arena left unused below the wall: the top of the pool is slower than
                           # it is worth (8167-peak rows 21-24 tok/s vs 26+ at <=8104), see the docstring
GTT_WARN      = 256.0      # MiB of GTT headroom below which policy() warns (n27 sits at +15)
GTT_MAX_NCM   = 26         # 274 MiB/layer: n27 leaves 15 MiB of the 7933 MiB pool; n26 leaves 289


def kv_mib(ctx, kv):
    return ctx * KV_PER_TOK.get(kv, 10.65) / 1024.0


def weights_mib(ub, ncm, n_layer=40):
    """VRAM-side weights + compute buffers: non-expert base + resident expert layers."""
    return W_BASE + W_PER_UB * (ub - 256) + GTT_PER_LAYER * (n_layer - ncm)


def predict(ctx, kv, ub, ncm, arena_mib):
    vram = weights_mib(ub, ncm) + kv_mib(ctx, kv) + arena_mib
    gtt = GTT_PER_LAYER * ncm + GTT_OTHER
    return vram, gtt


def verdict(ctx, kv, ub, ncm, arena_mib):
    """(ok, reason, vram, vram_free, gtt, gtt_free)

    Two death rules, both calibrated to discriminate the observed outcomes:
      * VRAM: an arena that does not fit beside the model is exactly the observed
        "Not enough memory for command submission" failure.
      * GTT: host experts past the 7933 MiB pool are the observed
        "radv/amdgpu: Not enough memory for command submission" + device-lost (ncm 30, twice).

    --n-cpu-moe 27 is deliberately NOT a refusal: 274*27+520 = 7918 fits, and n27 rows at small contexts
    do complete.  They sit 15 MiB from the edge of the pool though, so any additional GTT claimant (arena
    staging, -ub 512 compute spill) tips them over -- that is policy()'s warning, not a prediction.
    """
    vram, gtt = predict(ctx, kv, ub, ncm, arena_mib)
    vfree, gfree = VRAM_TOTAL - vram, GTT_TOTAL - gtt
    reasons = []
    if vfree < VRAM_RESERVE:
        reasons.append(f"VRAM over budget by {VRAM_RESERVE - vfree:.0f} MiB")
    if gfree < 0:
        reasons.append(f"GTT over budget by {-gfree:.0f} MiB")
    return (not reasons), "; ".join(reasons), vram, vfree, gtt, gfree


def policy(ncm, gtt_free):
    """Safety advice that is not a death prediction (reported alongside the verdict).

    Only GTT: n27 fits by +15 MiB of a 7933 MiB pool, and the observed failure at that margin is a
    device-lost (the driver grows the pool, then the submit fails).

    The wall itself gets no warning *on the prediction*: the planner's VRAM error inside one shape is
    ~+-130 MiB, the same size as the good/bad separation (measured: peaks 8027 and 8104 decodes 26.0-27.2
    vs peaks 8150 and 8167 at 21.2-24.4), so a prediction-based warning would be noise.  The arena
    *frontier* (--max-arena, WALL_MARGIN below the ceiling) is where the margin is enforced, and the
    exact ceiling is printed for a hand-picked arena.
    """
    w = []
    if gtt_free < GTT_WARN:
        w.append(f"GTT headroom only {gtt_free:+.0f} MiB (ncm {ncm}; keep one pinned process at a time)")
    return w


def arena_ceiling(ctx, kv, ub, ncm):
    """The largest arena the VRAM death rule accepts (the 8167 MiB wall)."""
    return VRAM_TOTAL - VRAM_RESERVE - weights_mib(ub, ncm) - kv_mib(ctx, kv)


def max_arena(ctx, kv, ub, ncm, margin=None):
    """The largest arena worth using: the ceiling minus the wall margin (see the module docstring)."""
    return arena_ceiling(ctx, kv, ub, ncm) - (WALL_MARGIN if margin is None else margin)


def max_ncm():
    """Largest --n-cpu-moe whose GTT demand still fits inside the pool (not just at its edge)."""
    return GTT_MAX_NCM


def load_rows(paths):
    """Parse our results.csv and their p35.csv into (tag, ctx, kv, ub, ncm, arena, vram, gtt, ok)."""
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for ln in open(p, errors="replace"):
            f = ln.rstrip("\n").split(",")
            if len(f) < 10 or f[0].startswith("#") or f[0] == "tag":
                continue
            tag = f[0]
            try:
                ctx = int(f[1])
            except ValueError:
                continue
            kv, ub, ncm, arena, vram, gtt, status = None, 256, None, None, None, None, ""
            # our results.csv layout
            if re.fullmatch(r"ncm\d+", f[4] or "") and re.fullmatch(r"ub\d+", f[5] or ""):
                ncm = int(f[4][3:]); ub = int(f[5][2:]); kv = f[7]; status = f[8]
                try: vram, gtt = float(f[13]), float(f[14])
                except ValueError: pass
                m = re.search(r"=__([0-9.]+)_MiB", f[20] if len(f) > 20 else "")
                if m: arena = float(m.group(1))
                elif f[2].isdigit(): arena = float(f[2])
            # their p35.csv layout
            else:
                try: arena = float(f[2]); ncm = int(f[3][3:])
                except ValueError: continue
                kv = f[4]; status = f[5]
                ub = 512   # their p35 harness ran -ub 512
                m = re.search(r"vram=\d+->(\d+)", ln); vram = float(m.group(1)) if m else None
                m = re.search(r"gtt=(\d+)", ln);         gtt  = float(m.group(1)) if m else None
            if arena is None or ncm is None or vram is None or gtt is None:
                continue
            rows.append(dict(tag=tag, ctx=ctx, kv=kv, ub=ub, ncm=ncm, arena=arena,
                             vram=vram, gtt=gtt, ok=status.startswith("OK")))
    return rows


def retrodict(paths):
    rows = load_rows(paths)
    print(f"{'tag':<26}{'ctx':>7}{'kv':>10}{'ub':>5}{'ncm':>4}{'arena':>7}"
          f"{'V pred/meas':>18}{'G pred/meas':>18}  death-rule vs observed")
    wsum = gsum = 0.0
    n = 0
    mism = []
    for r in rows:
        v, g = predict(r["ctx"], r["kv"], r["ub"], r["ncm"], r["arena"])
        ok, why, *_ = verdict(r["ctx"], r["kv"], r["ub"], r["ncm"], r["arena"])
        gfree = GTT_TOTAL - g
        dv, dg = r["vram"] - v, r["gtt"] - g
        if r["kv"] in KV_PER_TOK:
            wsum += dv; gsum += dg; n += 1
        mark = "ok " if ok == r["ok"] else "MISMATCH"
        if ok != r["ok"]:
            mism.append(r["tag"])
        vcell = f"{v:.0f} / {r['vram']:.0f}"
        gcell = f"{g:.0f} / {r['gtt']:.0f}"
        print(f"{r['tag']:<26}{r['ctx']:>7}{str(r['kv']):>10}{r['ub']:>5}{r['ncm']:>4}{r['arena']:>7.0f}"
              f"{vcell:>18}{gcell:>18}  {mark:<9}"
              f"{'pass' if ok else 'REFUSE'} / obs {'OK' if r['ok'] else 'FAIL'}"
              f"{'  ' + why if not ok else ''}"
              f"{'  [warn: ' + '; '.join(policy(r['ncm'], gfree)) + ']' if policy(r['ncm'], gfree) else ''}")
    if n:
        print(f"\nresidual over {n} rows: VRAM measured-predicted mean {wsum/n:+.0f} MiB, GTT {gsum/n:+.0f} MiB")
    print(f"death-rule mismatches: {len(mism)}/{len(rows)}" + (f"  -> {', '.join(mism)}" if mism else ""))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrodict", nargs="*", default=None)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--ub", type=int, default=256)
    ap.add_argument("--ncm", type=int)
    ap.add_argument("--arena", type=float)
    ap.add_argument("--max-arena", action="store_true",
                    help="print the largest arena (MiB, floored to a multiple of 128) worth using for "
                         "--ctx/--kv/--ub/--ncm: it passes the death rule and stays --wall-margin MiB "
                         "clear of the wall; bare integer; exit 3 if even arena 0 does not fit")
    ap.add_argument("--wall-margin", type=float, default=WALL_MARGIN,
                    help=f"MiB kept free below the VRAM wall when sizing the arena (default {WALL_MARGIN:.0f}; "
                         "0 = the raw ceiling)")
    ap.add_argument("--ceiling", action="store_true",
                    help="with --max-arena, print the raw ceiling instead (same as --wall-margin 0)")
    ap.add_argument("--csv", action="store_true",
                    help="machine-readable: vram_pred gtt_pred gtt_free verdict  (exit 3 if refused)")
    a = ap.parse_args()

    if a.retrodict is not None:
        paths = a.retrodict or [
            os.path.expanduser("~/lin_work/arena_ctx/results.csv"),
            "/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-9f76-45d0-9c2f-139c477b720c/scratchpad/p35.csv",
        ]
        retrodict(paths)
        return

    if not a.ctx:
        print(f"GTT budget: GTT_PER_LAYER {GTT_PER_LAYER} MiB, GTT_OTHER {GTT_OTHER} MiB, "
              f"GTT_MAX_NCM {GTT_MAX_NCM} -> max --n-cpu-moe = {max_ncm()}")
        print(f"\nmax arena (MiB) per context / KV / ub at --n-cpu-moe {GTT_MAX_NCM} (the safe policy);")
        print(f"usable = ceiling - {WALL_MARGIN:.0f} MiB, floored to 128:")
        print(f"{'ctx':>8}{'kv':>10}" + "".join(f"{'ub'+str(u):>9}" for u in (128, 256, 512))
              + f"{'ceiling':>10}")
        for ctx in (2048, 32768, 65536, 131072):
            for kv in ("f16", "q8_0", "q4_0"):
                cells = "".join(f"{max_arena(ctx, kv, u, GTT_MAX_NCM):>9.0f}" for u in (128, 256, 512))
                print(f"{ctx:>8}{kv:>10}{cells}{arena_ceiling(ctx, kv, 256, GTT_MAX_NCM):>10.0f}")
        print("\n(measured: 128k q8 fits 768, 1024 is the knife edge, 1280 does not fit; "
              "32k q8/ub512 fits 1792 but not 2048)")
        print(f"\nGTT headroom by --n-cpu-moe: " +
              ", ".join(f"n{n}: {GTT_TOTAL - (GTT_PER_LAYER*n + GTT_OTHER):+.0f} MiB"
                        for n in (24, 25, 26, 27)) +
              f"   (negative = REFUSE, < {GTT_WARN:.0f} = warn)")
        return

    ncm = a.ncm if a.ncm is not None else max_ncm()
    if a.max_arena:
        margin = 0.0 if a.ceiling else a.wall_margin
        ceil_ = arena_ceiling(a.ctx, a.kv, a.ub, ncm)
        if ceil_ < 0:
            print(f"REFUSE: ctx {a.ctx} kv {a.kv} ub {a.ub} ncm {ncm} does not fit even with arena 0 "
                  f"(short by {-ceil_:.0f} MiB)", file=sys.stderr)
            sys.exit(3)
        raw = max(0.0, ceil_ - margin)
        print(int(raw // 128 * 128))   # floor to 128 MiB; always passes verdict() since floor <= raw
        return
    if a.csv:
        ok, why, v, vf, g, gf = verdict(a.ctx, a.kv, a.ub, ncm, a.arena or 0.0)
        warn = policy(ncm, gf)
        print(f"{v:.0f} {g:.0f} {gf:+.0f} {'refuse' if not ok else 'warn' if warn else 'ok'}")
        sys.exit(0 if ok else 3)
    if a.arena is None:
        ceil_ = arena_ceiling(a.ctx, a.kv, a.ub, ncm)
        rec = max(0.0, max_arena(a.ctx, a.kv, a.ub, ncm)) // 128 * 128
        print(f"ctx {a.ctx} kv {a.kv} ub {a.ub} ncm {ncm}: ceiling {ceil_:.0f} MiB, "
              f"use <= {rec:.0f} MiB (ceiling - {WALL_MARGIN:.0f}, floored)")
        return
    ok, why, v, vf, g, gf = verdict(a.ctx, a.kv, a.ub, ncm, a.arena)
    print(f"ctx {a.ctx} kv {a.kv} ub {a.ub} ncm {ncm} arena {a.arena:.0f}")
    print(f"  VRAM {v:.0f} / {VRAM_TOTAL} (free {vf:+.0f})   GTT {g:.0f} / {GTT_TOTAL} (free {gf:+.0f})")
    print(f"  -> {'PASS' if ok else 'REFUSE: ' + why}")
    for w in policy(ncm, gf):
        print(f"  !! {w}")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
