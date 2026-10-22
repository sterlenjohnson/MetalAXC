# 08 — The battery charge limit

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The battery is the one knob that is not about the benchmark at all, and the
one that is about the machine. This box's cell is old:

```
smc_battery_cycle_count        756
smc_battery_charge_full_uah    6966000     # 79 % of design
charge_full_design             8790000
battery_charge_limit           100         # the SMC's knob, no limit in force
```

756 cycles and 79 % of design capacity is a cell that has been through
something. Charging it to 100 % on every session, on a machine that spends
its life plugged in, is the wrong default.

## The knob

The T2's SMC exposes the same charge limit macOS uses for Battery Health
Management: `battery_charge_limit` on the `t2smc` hwmon device
(`/sys/class/hwmon/hwmon1/battery_charge_limit`, currently `100`, root-only).
The kernel also exposes `/sys/class/power_supply/BAT0/charge_control_end_threshold`
(also `100`) via `acpi-battery`. The SMC's own is the machine's own and the
one to own; the kernel's is the fallback for a kernel that exposes it and the
SMC one does not.

The limit is a percentage, 50–100, and 80 % is the obvious default for a
cell in this state.

## Two properties that make it different from every other knob

**It is sticky.** The guard persists it and re-applies it at start. It is
deliberately *not* restored to 100 on exit, and it is the one entry in the
restore list that is left out on purpose. A charge limit you have to re-apply
after every reboot is not a charge limit.

**It is visible.** Every surface shows the limit, the current charge, the
cycle count and the health, because a charge limit nobody can see is a
charge limit that gets blamed for a flat battery.

## The battery panel

- the limit in force, and the charge as a percentage;
- the cycle count and the health (`charge_full` against
  `charge_full_design`), which is the number that justifies the limit;
- the AC state (`ADP1/online`), the charge current and the time to full;
- the kernel's `capacity` and the SMC's `smc_battery_capacity_percent` side
  by side — on this box they disagree (78 % against 97 %), because the
  kernel's reading is a smoothed estimate and the SMC's is the real state of
  charge. The panel shows the SMC's and says which is which.

## The thing not to reinvent

The wider T2 world already has a GUI for this: KaiT2en's Fedora packages ship
`t2-smc-control`, for the charge limit and the SMC sensors. It is not
installed here and it cannot do the other six knobs, so it is not the tool —
but if this ticket ever narrows to "just the battery", the answer is that
program, not a new one.

## Acceptance

- Setting the limit writes the SMC's `battery_charge_limit`, reads it back,
  and the value survives a guard restart.
- The guard's exit does **not** restore the limit to 100.
- The panel shows the limit, the charge, the cycles and the health, and names
  which source each number came from.
- The measured effect is real: with the limit at 80 %, the battery stops
  charging at 80 % while the adapter is connected (the verification loop is
  in the `macbook-charge-limit` project's README: `current_now` goes to 0
  and the status becomes "Not charging").
