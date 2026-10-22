# 01 — The guard daemon: state, the tick loop, the socket

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The limiter half. One root process that owns the T2 zone for the life of the
session, so that changing a limit is a message on a socket rather than a
`sudo` and a service restart.

## The daemon

`t2-zone-guard`, root, installed as a systemd service with
`RuntimeDirectory=t2-zone-guard` for the socket.

State it holds:

```
cap_w          30..50      the dGPU package power cap (applied through LACT)
cpu_floor_mhz  2000..4000  the CPU frequency floor
clamp          on | off    MSR 0x1FC bit 0
fan            auto | full
charge_limit   50..100     the SMC's battery charge limit
depth          2k | 32k | 64k | 128k   the workload the policy is judged against
limiter        on | off    the thermal limiter (ticket 06)
```

## The tick

Every 0.25 s — the same cadence as the existing `t2-zone-power`, because the
SMC pushes back and a limit written once is not a limit held:

1. re-apply the CPU floor and the clamp (read back and compare, not just
   write);
2. re-check the clamp's MSR on every CPU and restore it if the EC put it back
   or if a resume cleared it;
3. read the sensors;
4. feed the thermal limiter's policy (ticket 06);
5. push a telemetry line to the subscribers.

The dGPU cap is *not* in the tick's write path: it goes through LACT's socket
(ticket 02), which holds its own settings. The tick only verifies that the
cap is where the policy says it should be, and complains if it is not.

## The socket

`/run/t2-zone-guard.sock`, a Unix stream socket, JSON per line, in LACT's
own shape so that one client library can speak to both:

```
{"command":"get"}
{"command":"set","args":{"cap_w":40,"cpu_floor_mhz":3000,"clamp":"off"}}
{"command":"subscribe"}
{"command":"policy","args":{"depth":"64k"}}
```

Rules:

- every argument is an integer in a known range or one of a closed set of
  strings, and an unknown key is an error, not a field to ignore;
- **no client string is ever passed to a shell** — the daemon writes sysfs
  files and MSRs itself, and that is the whole of its privileged surface;
- `set` is refused when the policy says the combination is lethal for the
  selected depth, unless the request carries `"force": true`, and the
  refusal names the measurement;
- a cap change is **pending** until it is confirmed, and reverts after five
  seconds if it is not — LACT's rule, and the reason it has one: "needed to
  avoid saving settings that instantly crash a system". A benchmark that
  survives five minutes at the new cap is a cap that was worth setting;
- the socket's group ownership is set so that the operator's group can reach
  it; nothing else on the system does.

## Restore on exit

The guard restores every limit it changed on `SIGTERM`/`SIGINT`, the way
`t2-zone-power` does: the CPU scaling_max_freq to the hardware default and
the clamp's MSR to the byte-for-byte original that was saved when it was first
changed. A crash must not leave the machine with a 3.0 GHz floor, a cleared
clamp and no way back.

**The battery's charge limit is deliberately not in that list** — it is
sticky (ticket 08).

## Acceptance

- `t2-zone-guard --once` prints the state as JSON and exits.
- `set` changes the CPU floor live, without restarting any service, and the
  value in `scaling_max_freq` follows within a second.
- An out-of-range value, an unknown key and a lethal combination are each
  refused with a specific message.
- A cap change that is not confirmed reverts after five seconds, and the
  guard logs both the change and the revert.
- Killing the guard with `SIGTERM` restores the CPU floor and the clamp.
- The socket survives a client that disconnects mid-stream.

## Notes

The systemd unit must order after `lactd.service` (it talks to LACT) and
after `t2-zonepower.service` (which it may have to reconfigure, ticket 02).
