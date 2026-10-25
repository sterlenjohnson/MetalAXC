#!/usr/bin/env python3
"""Who makes the heat during a Dory run: the GPU alone, or the CPU too?

Runs llama-completion on the 32k prompt for DURATION seconds and samples, once a second, the amdgpu junction and
power, the CPU package temperature (coretemp), and the CPU's busy fraction from /proc/stat (all 16 threads).
Dory is fully GPU-resident (-ngl 99), so the CPU should be idle; the junction rising while the CPU is idle and
cool proves the card is its own heat source.

  dory_heat_probe.py <loops> <duration_s>
"""
import glob, os, signal, subprocess, sys, time

loops = sys.argv[1] if len(sys.argv) > 1 else "2"
dur = int(sys.argv[2]) if len(sys.argv) > 2 else 120
home = os.path.expanduser("~")
BIN = f"{home}/llama.cpp/build-dory/bin/llama-completion"
M = f"{home}/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"
PF = f"{home}/lin_work/arena_ctx/prompts/p31000.txt"

def hw(name):
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if open(h + "/name").read().strip() == name:
            return h
amd, core = hw("amdgpu"), hw("coretemp")
def rd(p):
    try: return int(open(p).read())
    except Exception: return 0
def cpu_busy():
    f = open("/proc/stat").readline().split()[1:]
    v = list(map(int, f)); idle = v[3] + v[4]; return sum(v), idle
cpu_pkg = next(p for p in sorted(glob.glob(core + "/temp*_label")) if "Package" in open(p).read())
cpu_pkg = cpu_pkg.replace("_label", "_input")

env = dict(os.environ, GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM="1")
idx = subprocess.run(["bash", "-c", f"source {os.path.dirname(os.path.abspath(__file__))}/gpu_sysfs.sh; find_amd_gpu; amd_vulkan_index"],
                     capture_output=True, text=True).stdout.strip().splitlines()[-1]
env["GGML_VK_VISIBLE_DEVICES"] = idx
cmd = [BIN, "-m", M, "-ngl", "99", "-fa", "1", "-t", "4", "-b", "1024", "-ub", "1024", "-c", "34816", "-n", "8",
       "--temp", "0", "--override-kv", f"dory.num_loops=int:{loops},dory.recurrent_kv_cache_mode=str:last_loop",
       "-f", PF, "--no-display-prompt", "-no-cnv"]
t0 = time.time(); a = cpu_busy()
p = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("sec,gpu_jct_c,gpu_w,cpu_pkg_c,cpu_busy_pct")
rows = []
while time.time() - t0 < dur and p.poll() is None:
    time.sleep(1); b = cpu_busy()
    busy = 100.0 * (1 - (b[1] - a[1]) / max(1, b[0] - a[0])); a = b
    j = rd(amd + "/temp2_input") / 1000; w = rd(amd + "/power1_average") / 1e6; c = rd(cpu_pkg) / 1000
    rows.append((j, w, c, busy)); print(f"{time.time()-t0:.0f},{j:.0f},{w:.1f},{c:.0f},{busy:.1f}", flush=True)
if p.poll() is None:
    p.send_signal(signal.SIGTERM); time.sleep(2); p.kill()
r = rows[len(rows) // 3:]   # after the model is loaded
n = len(r) or 1
print(f"# steady state ({n} s): gpu {sum(x[1] for x in r)/n:.1f} W, junction {max(x[0] for x in r):.0f} C peak, "
      f"cpu package {sum(x[2] for x in r)/n:.0f} C mean, cpu busy {sum(x[3] for x in r)/n:.1f}% mean (of all 16 threads)")
