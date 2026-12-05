#!/usr/bin/env python3
"""Hardware telemetry for one inference process, no root needed.
python3 telemetry.py PID OUT.csv [HZ]   (exits when PID exits)

Per sample: CPU busy (all cores and the busiest core), the process's own CPU, GPU busy / memory-controller busy,
sclk / mclk / PCIe DPM state, junction / edge / HBM temperature, GPU power, VRAM and GTT in use, RAM used / page cache /
available, NVMe read and write MB/s, and the process's GPU engine time from /proc/PID/fdinfo (drm-engine-*: gfx =
compute, dma = SDMA copies = the PCIe uploads) as a busy fraction of the interval."""
import os, sys, time, glob, re, csv

PID = int(sys.argv[1]); OUT = sys.argv[2]; HZ = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
DEV = os.path.realpath('/sys/bus/pci/devices/0000:03:00.0')
HW = [h for h in glob.glob(DEV + '/hwmon/hwmon*')][0]
DISK = 'nvme0n1'
def rd(p, d=''):
    try: return open(p).read()
    except Exception: return d
def ri(p):
    try: return int(rd(p).strip())
    except Exception: return 0
def cur(p):
    for l in rd(p).splitlines():
        if l.rstrip().endswith('*'): return l.split(':', 1)[1].replace('*', '').strip()
    return ''
def cpu_times():
    out = {}
    for l in rd('/proc/stat').splitlines():
        if l.startswith('cpu'):
            f = l.split(); v = list(map(int, f[1:9])); idle = v[3] + v[4]
            out[f[0]] = (sum(v), idle)
    return out
def proc_cpu():
    f = rd(f'/proc/{PID}/stat').rsplit(')', 1)[-1].split()
    return (int(f[11]) + int(f[12])) if len(f) > 12 else 0   # utime + stime, clock ticks
def mem():
    m = {}
    for l in rd('/proc/meminfo').splitlines():
        k, v = l.split(':'); m[k] = int(v.split()[0]) // 1024
    return m
def disk():
    for l in rd('/proc/diskstats').splitlines():
        f = l.split()
        if len(f) > 9 and f[2] == DISK: return int(f[5]), int(f[9])   # sectors read, written
    return 0, 0
def engines():
    """sum of drm-engine-* ns over the process's DRM fds (one client may appear on several fds: dedupe by drm-client-id)"""
    seen, tot = set(), {}
    for fd in glob.glob(f'/proc/{PID}/fdinfo/*'):
        t = rd(fd)
        if 'drm-driver' not in t: continue
        cid = re.search(r'drm-client-id:\s*(\d+)', t)
        if cid:
            if cid.group(1) in seen: continue
            seen.add(cid.group(1))
        for k, v in re.findall(r'drm-engine-([a-z0-9_]+):\s*(\d+) ns', t):
            tot[k] = tot.get(k, 0) + int(v)
    return tot
TICK = os.sysconf('SC_CLK_TCK')
F = ['t', 'cpu_all', 'cpu_max_core', 'proc_cpu_cores', 'gpu_busy', 'gpu_mem_busy', 'sclk', 'mclk', 'pcie', 'jct_c', 'edge_c', 'mem_c', 'gpu_w',
     'vram_mib', 'gtt_mib', 'ram_used_mib', 'ram_cache_mib', 'ram_avail_mib', 'ssd_rd_mbs', 'ssd_wr_mbs', 'eng_gfx', 'eng_compute', 'eng_dma', 'state']
w = csv.writer(open(OUT, 'w', newline='')); w.writerow(F)
c0, p0, d0, e0, t0 = cpu_times(), proc_cpu(), disk(), engines(), time.time(); start = t0
while os.path.exists(f'/proc/{PID}'):
    time.sleep(1 / HZ)
    c1, p1, d1, e1, t1 = cpu_times(), proc_cpu(), disk(), engines(), time.time(); dt = t1 - t0
    def busy(k): tot = c1[k][0] - c0[k][0]; return 100 * (1 - (c1[k][1] - c0[k][1]) / tot) if tot > 0 else 0
    cores = [busy(k) for k in c1 if k != 'cpu']
    m = mem()
    eng = {k: min(100.0, (e1.get(k, 0) - e0.get(k, 0)) / (dt * 1e9) * 100) for k in ('gfx', 'compute', 'dma')}
    st = rd(f'/proc/{PID}/status'); state = re.search(r'State:\s*(\w)', st); state = state.group(1) if state else '?'
    w.writerow([round(t1, 2), round(busy('cpu'), 1), round(max(cores), 1), round((p1 - p0) / TICK / dt, 2), ri(DEV + '/gpu_busy_percent'),
                ri(DEV + '/mem_busy_percent'), cur(DEV + '/pp_dpm_sclk'), cur(DEV + '/pp_dpm_mclk'), cur(DEV + '/pp_dpm_pcie'),
                ri(HW + '/temp2_input') // 1000, ri(HW + '/temp1_input') // 1000, ri(HW + '/temp3_input') // 1000, round(ri(HW + '/power1_average') / 1e6, 1),
                ri(DEV + '/mem_info_vram_used') >> 20, ri(DEV + '/mem_info_gtt_used') >> 20, m['MemTotal'] - m['MemAvailable'], m.get('Cached', 0), m['MemAvailable'],
                round((d1[0] - d0[0]) * 512 / dt / 1e6, 1), round((d1[1] - d0[1]) * 512 / dt / 1e6, 1),
                round(eng['gfx'], 1), round(eng['compute'], 1), round(eng['dma'], 1), state])
    c0, p0, d0, e0, t0 = c1, p1, d1, e1, t1
