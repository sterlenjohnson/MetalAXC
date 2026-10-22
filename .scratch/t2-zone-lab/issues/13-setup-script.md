# 13 — The setup script: exposing what the base T2 does not

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

One script that takes a machine from "a T2 MacBook Pro running Linux" to
"every knob the tool needs is exposed, wired and in a known state", and
that reports — first, before changing anything — which of those features the
base T2 did not expose and where they come from.

The base t2linux kernel gives the SMC's basic sensors: temperatures, fan
RPM, the plimit words. It does **not** give the knobs this tool needs. The
extras come from the out-of-tree `t2smc` module (the KaiT2en driver, built
here as `/lib/modules/7.2.8-310.t2.fc44.x86_64/extra/t2smc.ko`) and from a
patch series that is not in the mainline kernel yet.

## The feature table the script reports

| feature | base t2linux | with `t2smc` | who uses it |
|---|---|---|---|
| `battery_charge_limit` | no | yes (the SMC's `BCLM`) | the battery charge limit (ticket 08) |
| `charge_control_end_threshold` | `acpi-battery` only | yes | the charge limit's fallback path |
| `fanN_target` (hwmon) | no — only `APP0001:00/fanN_output` | yes | the fan as a live knob (ticket 09) |
| `smc_cpu_floor` | no | yes | the CPU floor, natively |
| `smc_dgpu_steps`, `smc_igpu_steps`, `smc_plimit_raw` | no | yes | the zone model — the SMC's own view of the shared budget |
| `smc_battery_*` (cycles, health, time to full, DOD) | no | yes | the battery panel |
| `smc_thermal_level_gpu` / `_cpu` / `_io` | no | yes | the zone's thermal levels |
| `power1_cap` on the dGPU | yes (amdgpu) | yes | the cap, through LACT |
| `pp_od_clk_voltage` | present but **empty** | present but empty | the clock panel (no OC on this card) |

The script prints this table with the *measured* state of this machine in the
third column, so a reader can see at a glance which rows are hardware limits
(the empty OD table) and which are a missing driver.

## What it does

**`--check` (no root).** Prints the table above, the running kernel and
module versions, the state of every service, the current cap, clamp, fan and
charge limit, and the record's recommended configuration for each depth.
Read-only, and it is the first thing to run when something looks wrong.

**`--setup` (root).**

1. **expose the extras.** Detect the SMC driver. If the running kernel
   provides only the base interfaces, install the `t2smc` module (DKMS, from
   the t2linux/kait2en sources) and load it; verify afterwards that
   `battery_charge_limit`, `fanN_target`, `smc_cpu_floor` and the sensor set
   are present. If they cannot be exposed, say exactly which ones are missing
   and which features of the tool are consequently unavailable — no silent
   degradation.
2. **install the userspace pieces**: the repo's `t2fan-gpu` (with the
   `t2smc` backend that the repo's copy is missing), LACT (already installed
   here; ensure `lactd` is enabled and its socket is group-accessible),
   the guard's unit and binaries, and the desktop entry.
3. **apply the safe defaults**, so the machine is in a known state
   afterwards: the cap at 40 W, the clamp cleared, the fans on `full` for
   benchmarking, the charge limit at 80 %, PL1/PL2 restored to 35/60 W.
4. **verify**, and print the state it left behind.

**`--restore`.** Puts the machine back the way the script found it: the
original cap, the original clamp bytes, the fans back to the SMC, the charge
limit back to 100.

## Rules

- **idempotent**: running it twice changes nothing the second time, and says
  so.
- **`--check` never needs root**, so it can be run by anything.
- **it never invents a feature**: if the OD table is empty, the clock row
  says "no overclock available on this card", not "off".
- it is the script the repo's own README points at, next to
  `engine/linux/setup_fedora.sh` (which builds llama.cpp and prints what the
  GPU exposes — a different job, and the two are linked).

## Acceptance

- `--check` prints the feature table with this machine's measured state, and
  every row it claims is present is actually readable.
- `--setup` on this machine reports the `t2smc` features as already exposed
  and does not try to rebuild the module.
- `--setup` on a base t2linux kernel without the module reports exactly which
  features it is missing and why the tool cannot do what it wants.
- `--setup` twice in a row leaves the same state and says "nothing to do".
- `--restore` puts back the cap, the clamp, the fan control and the charge
  limit it found.
