# 11 — The GTK4 desktop view

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The same panels as the TUI, in a window, for when there is a desktop. It is
the **last** surface to be built, because the model layer it renders is
already proven by the CLI and the TUI.

## The library

`gtk4` (gtk4-rs) — 0.11.5 is current, the bindings are mature enough to be
in production apps, and the runtime (`gtk4` 4.22.5) is already installed on
this box.

Two things to know about it:

- it needs `gtk4-devel` at **build** time, which is not installed here (it is
  in the Fedora repos, and it will pull `graphene2-devel` with it). That is
  why the crate sits behind a cargo feature: the guard, the CLI and the TUI
  must build and install without it.
- **GTK is not thread-safe.** Every `gtk` call happens on the thread that
  called `init`, and work from other threads is scheduled onto it with
  `glib::idle_add` / `glib::timeout_add`. The socket reader therefore lives
  on its own thread and hands its state to the main loop; it never touches a
  widget.

## The panels

The same three as the TUI — the live state with the junction as the big
number and the sparkline, the "one place" list of every knob, and the
depth-budget table — rendered with GTK widgets instead of ratatui's cells.

The sparkline is the one part that needs a custom widget (a `DrawingArea`
with a Cairo path); everything else is stock: `Scale` for the numbers,
`ComboBoxText` and `SpinButton` for the knobs, a `Grid` for the table, and
a `Label` with markup for the cell annotations.

## The one thing the GUI must not do

**It must not perturb the measurement.** The desktop compositor already takes
1.0–1.4 GB of the dGPU's VRAM on this machine, so a GUI window during a
benchmark is a tax on a card with 8 GB, and its own rendering costs the
card's power budget too.

So the window is small, the telemetry arrives over the socket rather than
from a second sampler, and there is a **watch-only mode** that shows the
numbers without redrawing the sparkline continuously. The tool should also
say, when a benchmark is running, that the TUI is the surface that does not
cost anything.

## Acceptance

- The window opens with no root and with the guard stopped, and says so
  instead of showing stale zeros.
- Every knob in the TUI is in the window, with the same wording and the same
  order.
- The socket reader never touches a widget from its own thread.
- The GUI builds and runs with `gtk4-devel` installed, and the rest of the
  workspace builds without it.
- The window's own VRAM and power cost are measured — `mem_info_vram_used`
  before and after — and stated, so the operator can decide.
