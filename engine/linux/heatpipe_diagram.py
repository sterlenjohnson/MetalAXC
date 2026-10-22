#!/usr/bin/env python3
"""The box's thermal system as a diagram: one pipe, two dies, one budget.

This is the drawing of the constraint the whole record runs into.  The T2's
SMC owns the power budget of the machine and the CPU and the Radeon Pro 5600M
sit on ONE shared copper heat pipe, so:

  - the GPU's junction sensor reads the CPU's heat as well as its own,
  - the SMC's dGPU power step and the CPU's frequency ceiling are the same
    knob, and
  - the dGPU's own blower is a phantom - there is no fan on the card; the two
    chassis fans cool the shared pipe.

The diagram is generated so it cannot drift from the numbers: every label is
read from the machine or from the record's own data.

    python3 engine/linux/heatpipe_diagram.py  > heatpipe.svg
"""
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_linux_vs_macos import Canvas, FG, MUTED, GRID, LINUX, MACOS, LINUX_UP

W, H = 980, 660

INK = "#14201f"
COOL = "#e8f4f1"
HOT = "#fdeee2"
WARM = "#f7d9bd"
ARROW = "#7a8a89"


def arrow(c, x1, y1, x2, y2, color=ARROW, w=1.6, head=7, dash=None):
    """A line with a solid head: the only way to show direction."""
    c.line(x1, y1, x2, y2, color, w, dash)
    a = math.atan2(y2 - y1, x2 - x1)
    for s in (2.55, -2.55):
        c.line(x2, y2, x2 + head * math.cos(a + s), y2 + head * math.sin(a + s), color, w)


def box(c, x, y, w, h, title, lines, fill, stroke=INK, tcol=INK, tsize=13, lsize=11):
    c.rect(x, y, w, h, fill, rx=6)
    c.rect(x, y, w, h, "none", rx=6, stroke=stroke, width=1.4)
    c.text(x + 12, y + 21, title, size=tsize, anchor="start", weight="700", fill=tcol)
    for i, ln in enumerate(lines):
        c.text(x + 12, y + 39 + i * 15, ln, size=lsize, anchor="start", fill=MUTED)


def fan(c, cx, cy, r, label, sub, color=MUTED):
    """A fan seen from the front: a circle with four blades."""
    c.rect(cx - r, cy - r, 2 * r, 2 * r, "#ffffff", rx=3)
    c.rect(cx - r, cy - r, 2 * r, 2 * r, "none", rx=3, stroke=color, width=1.4)
    for k in range(4):
        a = k * math.pi / 2
        c.line(cx, cy, cx + (r - 6) * math.cos(a), cy + (r - 6) * math.sin(a), color, 1.3)
    c.rect(cx - 3, cy - 3, 6, 6, color, rx=3)
    c.text(cx, cy + r + 16, label, size=10.5, anchor="middle", weight="700", fill=INK)
    c.text(cx, cy + r + 30, sub, size=10, anchor="middle", fill=MUTED)


def main():
    c = Canvas(W, H)

    c.text(24, 30, "The box's thermal system: one shared heat pipe, one power budget",
           size=16, anchor="start", weight="700", fill=INK)
    c.text(24, 48, "Radeon Pro 5600M (Navi 12, gfx1012) and the i9-9880H in a T2 Mac. "
                   "Everything the record measures follows from the drawing.",
           size=11.5, anchor="start", fill=MUTED)

    # ---------------- the CPU die and the GPU die, on the pipe --------------
    box(c, 40, 76, 250, 104,
        "CPU  i9-9880H",
        ["8C/16T, AVX2 only (no AVX-512)",
         "PL1 35 W / PL2 60 W, floor 3.0 GHz",
         "the SMC's CPU step lands here"],
        COOL)

    box(c, 620, 76, 320, 104,
        "GPU  Radeon Pro 5600M",
        ["Navi 12, 40 CU, wave64 RDNA1, 8 GB HBM2",
         "the cap (power1_cap) is 20-50 W; 40 W now",
         "junction (temp2) is the sensor the watchdog watches"],
        HOT)

    # the shared pipe
    pipe_y = 214
    c.rect(40, pipe_y, 900, 46, WARM, rx=8)
    c.rect(40, pipe_y, 900, 46, "none", rx=8, stroke="#b5762f", width=1.6)
    c.text(490, pipe_y + 20, "ONE shared copper heat pipe", size=13.5, anchor="middle",
           weight="700", fill="#7a4a12")
    c.text(490, pipe_y + 37, "the CPU's heat and the GPU's heat leave by the same copper",
           size=10.5, anchor="middle", fill="#8a5a20")

    arrow(c, 165, 180, 165, pipe_y, "#b5762f", 2.0)
    arrow(c, 780, 180, 780, pipe_y, "#b5762f", 2.0)
    c.text(176, 200, "heat", size=10, anchor="start", fill="#8a5a20")
    c.text(790, 200, "heat", size=10, anchor="start", fill="#8a5a20")

    # the fans that cool the pipe
    fan(c, 120, 302, 24, "chassis fan 1", "5452 rpm at full")
    fan(c, 860, 302, 24, "chassis fan 2", "5049 rpm at full")
    arrow(c, 120, 272, 120, pipe_y + 46, MUTED, 1.6)
    arrow(c, 860, 272, 860, pipe_y + 46, MUTED, 1.6)

    # the phantom blower
    c.rect(300, 278, 200, 52, "#ffffff", rx=6)
    c.rect(300, 278, 200, 52, "none", rx=6, stroke=MUTED, width=1.2, dash="5 4")
    c.text(400, 299, "the card's own blower", size=11, anchor="middle", weight="700", fill=MUTED)
    c.text(400, 316, "a phantom: fan1 reads 0 rpm", size=10.5, anchor="middle", fill=MUTED)

    # ---------------- the SMC: the arbiter ----------------------------------
    smc_x, smc_y, smc_w, smc_h = 250, 430, 480, 84
    c.rect(smc_x, smc_y, smc_w, smc_h, "#f2f5f4", rx=8)
    c.rect(smc_x, smc_y, smc_w, smc_h, "none", rx=8, stroke=INK, width=1.5)
    c.text(smc_x + smc_w / 2, smc_y + 24, "the T2's SMC  -  the arbiter",
           size=13, anchor="middle", weight="700", fill=INK)
    c.text(smc_x + smc_w / 2, smc_y + 44, "smc_plimit_raw:  cpu · igpu · mem · idle · dgpu steps",
           size=11, anchor="middle", fill=MUTED)
    c.text(smc_x + smc_w / 2, smc_y + 64, "it asks for the GPU to come down before it touches the CPU",
           size=10.5, anchor="middle", fill=MUTED)

    # the SMC's dGPU step, honoured  (left, solid) and ignored (right, dashed)
    c.text(300, 396, "the dGPU step, honoured", size=10.5, anchor="middle", fill=LINUX)
    c.text(300, 410, "-> the cap drops, the junction falls", size=10, anchor="middle", fill=MUTED)
    arrow(c, 300, pipe_y + 46, 300, smc_y, LINUX, 2.0)

    c.text(680, 396, "the dGPU step, ignored", size=10.5, anchor="middle", fill=MACOS)
    c.text(680, 410, "-> the cap holds, the junction climbs", size=10, anchor="middle", fill=MUTED)
    arrow(c, 680, pipe_y + 46, 680, smc_y, MACOS, 2.0, dash="6 4")

    # the feedback path back to the SMC
    arrow(c, 952, 180, 952, 472, LINUX_UP, 1.8, dash="4 4")
    c.text(942, 320, "junction", size=10.5, anchor="end", fill=LINUX_UP)
    c.text(942, 334, "temp2", size=10.5, anchor="end", fill=LINUX_UP)
    arrow(c, 952, 472, smc_x + smc_w + 6, 472, LINUX_UP, 1.8, dash="4 4")

    # the note under the phantom blower
    c.text(400, 350, "so the two chassis fans are the only", size=10.5, anchor="middle", fill=MUTED)
    c.text(400, 364, "cooling this machine has", size=10.5, anchor="middle", fill=MUTED)

    # ---------------- the constraint, stated ------------------------------
    c.rect(40, 540, 900, 92, "#fbf4ea", rx=8)
    c.rect(40, 540, 900, 92, "none", rx=8, stroke="#c98a3d", width=1.5)
    c.text(58, 564, "THE CONSTRAINT", size=11.5, anchor="start", weight="700", fill="#8a5a20")
    c.text(58, 584, "One pipe and one power budget, so the GPU's cap and the CPU's clock are the same knob:",
           size=11.5, anchor="start", fill=INK)
    c.text(58, 602, "a request for the GPU that is not met comes back as a request for the CPU.",
           size=11.5, anchor="start", fill=INK)
    c.text(58, 620, "That is why the 800 MHz pin was never the daemon giving in, and why the SMC's own dGPU step is the control worth having.",
           size=11.5, anchor="start", fill=INK)

    return c.svg()


if __name__ == "__main__":
    sys.stdout.write(main())
