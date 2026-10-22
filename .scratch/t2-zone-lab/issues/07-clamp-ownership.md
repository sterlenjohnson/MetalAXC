# 07 — The guard owns MSR 0x1FC

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The clamp is the least discoverable knob on this machine and the one with the
largest consequence, so it gets its own ticket.

## What the clamp is, and what the record measured

The 800 MHz pin that the open items called "the clamp root cause needs root
access" is a hardware PROCHOT assertion from outside the CPU. The source is
the SMC, whose zone model shares one heatpipe and one power budget across the
dGPU and the CPU, so the GPU's heat makes the SMC tell the CPU to slow down.
The switch is MSR_POWER_CTL (`0x1FC`) bit 0, the BD PROCHOT enable bit.

The measured pair, same prompt, same 45 W cap, only bit 0 differing:

- clamp **on**, 64k: the prefill died at 104 °C after 51 200 of 63 094
  tokens; the CPU median was 1191 MHz and 45 % of the busy samples sat on the
  800 MHz floor.
- clamp **off**, 64k: the same prompt finished — 210.6 tok/s prefill, 19.2
  tok/s decode, 102 °C junction, the last CPU sample at 3899 MHz.
- clamp **on**, 32k: 262.4 tok/s prefill, 20.33 tok/s decode, junction 97 °C.
- clamp **off**, 32k: 259.0 / 21.48, junction 101 °C — and a repeat of that
  run was killed at 101 °C with 95 % of the prefill done.

So the clamp buys about 5 % of decode at 32k (inside the 20 % resolution
floor, so: free, not a win) and at 64k it is the difference between finishing
and dying. It is **not** a licence for the cap.

## What the guard does

- keeps bit 0 in the state the policy says, re-checking every tick, because
  the EC can put it back;
- writes it to all 16 CPUs and reads all 16 back, and complains if one CPU
  disagrees;
- saves the original value byte-for-byte the first time it changes anything,
  and restores it on exit;
- notices a reboot: the bit does not survive one, so the guard's state file
  carries the "cleared at" timestamp and the panel says when the clamp was
  last confirmed.

## The panel

- the live value of `0x1FC` on every CPU;
- whether bit 0 is set, in plain words ("the CPU still obeys the SMC");
- the measured consequence, from the pair above;
- the volatility note, because a tool that shows "clamp off" after a reboot,
  before anyone has checked, is worse than no tool.

## Acceptance

- The panel reflects the real MSR value, verified against
  `sudo python3 engine/linux/prochot.py status`.
- Clearing the bit leaves all 16 CPUs uniform, and the panel notices if one
  disagrees.
- Killing the guard restores the original `0x1FC` value on every CPU.
- An EC re-assertion, if it ever happens on this machine, is visible in the
  panel and in the log.

## Notes

`engine/linux/prochot.py` already does all of this in the shell, including
the byte-for-byte save and restore. The guard should reuse the logic, and
the script should keep working on its own — it is the record's provenance for
the clamp measurement.
