#!/usr/bin/env python3
"""Hardware-counter roofline of one GPU workload on gfx1151: live clock and power, per-kernel time, counters, ISA.

  roofline_probe.py sample OUT.csv [--period-ms 10] [--device DIR] -- CMD...
  roofline_probe.py rails TELEMETRY.csv [--windows LOG] [--json OUT]
  roofline_probe.py isa OBJECT --kernel REGEX [--kernel REGEX ...] [--llvm DIR] [--json OUT]
  roofline_probe.py report --windows LOG --telemetry CSV --trace DIR [--counters DIR ...] [--isa JSON] [--rows N] [--json OUT]

`sample` runs CMD and reads the current GPU clock (pp_dpm_sclk), the package power and the edge temperature.
`isa` disassembles the gfx1151 code of a binary and audits the innermost loops of the named kernels.
`report` joins the parts. The workload prints one line for each repeat:
  WINDOW rep=0 len=16384 ms=5597.5 mono=START:END boot=START:END      (nanoseconds)
Telemetry uses CLOCK_MONOTONIC. rocprofv3 uses CLOCK_BOOTTIME, so the trace is cut with the boot window.

Take the wall time and the clock from a run without rocprofv3. rocprofv3 --pmc runs the kernels one at a time and adds
idle time, so its counters give ratios, bytes and the clock inside a kernel, not the time of the workload.

Peak rates: a WMMA of 16x16x16 has 8,192 FLOP and holds a SIMD for 32 cycles, thus 20,480 FLOP for each clock on 80 SIMDs.
Two operands in one VGPR bank (first register modulo 4) add 2 cycles (llvm/llvm-project issue 204254).
"""
import argparse
import collections
import csv
import dataclasses
import json
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

FLOP_PER_CLOCK = 20480
SIMDS = 80
WGPS = 20
WMMA_CYCLES = 32
BANK_CYCLES = 2
DRAM_GBS = 245.5  # docs/CALIBRATION.md, best cold read
DEVICE = "/sys/class/drm/card1/device"

# Sensor values of one instant: time (ns), clock now (MHz), package power (W), edge temperature (C), then gpu_metrics:
# mean GPU clock (MHz), GPU and CPU core power (W), fabric clock (MHz), DRAM reads and writes (MB/s, 16 bits), the
# milliseconds that each power limiter was active (sustained, fast, slow) or the GPU thermal limiter, and the extended
# gpu_metrics_v3_0 power rails (socket, APU, IPU, dGPU, derived APU SoC/uncore residual) plus SoC and memory clocks.
Sample = collections.namedtuple(
    "Sample",
    "t sclk ppt temp gfxclk gfx_w cores_w fclk dram_r dram_w spl fppt sppt thm_gfx "
    "socket_w apu_w ipu_w dgpu_w soc_w socclk uclk",
    defaults=(None,) * 17,
)
METRICS_SIZE = 264  # struct gpu_metrics_v3_0 in the kernel header kgd_pp_interface.h, natural alignment
Window = collections.namedtuple("Window", "rep len ms mono boot")
Dispatch = collections.namedtuple("Dispatch", "name grid wg start end id", defaults=(None,))


@dataclasses.dataclass
class Stage:
    dispatch: Dispatch
    kernel: str
    stage: str
    bucket: str
    flop: int = 0


# --- live clock and power ---------------------------------------------------------------------------------------------

def parse_dpm(text):
    m = re.search(r"(\d+)\s*Mhz\s*\*", text, re.I)
    return int(m[1]) if m else None


def parse_metrics(raw):
    """Parse struct gpu_metrics_v3_0 (Linux kgd_pp_interface.h, 264 bytes, natural alignment).

    Verified offsets on gfx1151 (SMU v14.0.0):
      94: average_dram_reads (u16), 96: average_dram_writes (u16)
      112: average_socket_power (u32, mW), 116: average_ipu_power (u16, mW), 118: pad (u16)
      120: average_apu_power (u32, mW), 124: average_gfx_power (u32, mW),
      128: average_dgpu_power (u32, mW), 132: average_all_core_power (u32, mW)
      174: average_gfxclk_frequency (u16), 176: average_socclk_frequency (u16),
      182: average_fclk_frequency (u16), 186: average_uclk_frequency (u16)
      232: throttle_residency_spl, fppt, sppt, thm_core, thm_gfx (5 x u32)
    gpu_metrics_v3_0 has no dedicated average_soc_power register (unlike v2_x); soc_w derives the APU SoC/uncore
    residual (VDDCR_SOC: MALL, Infinity Fabric, LPDDR5X PHY, and I/O) as apu_w - (gfx_w + cores_w + ipu_w) when
    average_apu_power > 0.
    """
    if len(raw) < METRICS_SIZE or struct.unpack_from("<HB", raw, 0) != (METRICS_SIZE, 3):
        return {}
    dram_r, dram_w = struct.unpack_from("<2H", raw, 94)
    socket_mw, ipu_mw = struct.unpack_from("<IH", raw, 112)
    apu_mw, gfx_mw, dgpu_mw, cores_mw = struct.unpack_from("<4I", raw, 120)
    gfxclk, socclk = struct.unpack_from("<2H", raw, 174)
    fclk, = struct.unpack_from("<H", raw, 182)
    uclk, = struct.unpack_from("<H", raw, 186)
    spl, fppt, sppt, _, thm_gfx = struct.unpack_from("<5I", raw, 232)
    socket_w = socket_mw / 1e3
    ipu_w = ipu_mw / 1e3
    apu_w = apu_mw / 1e3
    gfx_w = gfx_mw / 1e3
    dgpu_w = dgpu_mw / 1e3
    cores_w = cores_mw / 1e3
    soc_w = apu_w - (gfx_w + cores_w + ipu_w) if apu_mw > 0 else None
    return dict(
        gfxclk=gfxclk, gfx_w=gfx_w, cores_w=cores_w, fclk=fclk, dram_r=dram_r, dram_w=dram_w,
        spl=spl, fppt=fppt, sppt=sppt, thm_gfx=thm_gfx,
        socket_w=socket_w, apu_w=apu_w, ipu_w=ipu_w, dgpu_w=dgpu_w, soc_w=soc_w,
        socclk=socclk, uclk=uclk,
    )


def read_int(path):
    try:
        return int(Path(path).read_text())
    except (OSError, ValueError):
        return None


def sampler(device, period_s, stop, out):
    hwmon = next(iter(sorted(Path(device, "hwmon").glob("hwmon*"))), None)
    due = time.monotonic()
    while not stop.is_set():
        t = time.monotonic_ns()
        try:
            sclk = parse_dpm(Path(device, "pp_dpm_sclk").read_text())
        except OSError:
            sclk = None
        try:
            metrics = parse_metrics(Path(device, "gpu_metrics").read_bytes())
        except OSError:
            metrics = {}
        ppt, temp = (read_int(hwmon / "power1_input"), read_int(hwmon / "temp1_input")) if hwmon else (None, None)
        out.append(Sample(t, sclk, None if ppt is None else ppt / 1e6, None if temp is None else temp / 1e3, **metrics))
        due = max(due + period_s, time.monotonic())
        stop.wait(max(0.0, due - time.monotonic()))


def sample_command(out, command, period_ms, device):
    samples, stop = [], threading.Event()
    thread = threading.Thread(target=sampler, args=(device, period_ms / 1e3, stop, samples), daemon=True)
    thread.start()
    try:
        rc = subprocess.run(command).returncode
    finally:
        stop.set()
        thread.join()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(Sample._fields)
        w.writerows(samples)
    return rc


def load_samples(path):
    num = lambda s: float(s) if s not in ("", "None") else None
    with open(path) as f:
        return [Sample(int(r.pop("t")), **{k: num(v) for k, v in r.items()}) for r in csv.DictReader(f)]


def unaccounted_power_w(sample):
    """Package power not explained by the individual rails of one Sample.

    When derived soc_w is present, this measures sensor skew between total package power (PPT or socket_w) and the
    summed rails (gfx_w + soc_w + cores_w + ipu_w + dgpu_w). When soc_w is absent (legacy telemetry CSVs), it measures
    total non-GFX, non-core package power.
    """
    pkg = sample.ppt if sample.ppt is not None else sample.socket_w
    if pkg is None or sample.gfx_w is None or sample.cores_w is None:
        return None
    known = sample.gfx_w + sample.cores_w + (sample.ipu_w or 0.0) + (sample.dgpu_w or 0.0)
    if sample.soc_w is not None:
        known += sample.soc_w
    return pkg - known


def summarize(samples, start, end):
    inside = [s for s in samples if start <= s.t <= end]
    out = {"n": len(inside)}
    for key in ("spl", "fppt", "sppt", "thm_gfx"):  # running counters: the change inside the window
        v = [getattr(s, key) for s in inside if getattr(s, key) is not None]
        if v:
            out[key] = v[-1] - v[0]
    for key in ("sclk", "ppt", "temp", "gfxclk", "gfx_w", "cores_w", "fclk", "dram_r", "dram_w",
                "socket_w", "apu_w", "ipu_w", "dgpu_w", "soc_w", "socclk", "uclk"):
        v = [getattr(s, key) for s in inside if getattr(s, key) is not None]
        if v:
            out |= {f"{key}_min": min(v), f"{key}_median": statistics.median(v), f"{key}_max": max(v),
                    f"{key}_mean": statistics.fmean(v)}
    unacc = [u for s in inside if (u := unaccounted_power_w(s)) is not None]
    if unacc:
        out |= {"unaccounted_w_min": min(unacc), "unaccounted_w_median": statistics.median(unacc),
                "unaccounted_w_max": max(unacc), "unaccounted_w_mean": statistics.fmean(unacc)}
    return out


def clock_loss_ms(wall_ms, clocks, reference):
    """Time that the same cycles would save at the reference clock, if all of the time scaled with the clock."""
    return wall_ms * statistics.fmean(max(0.0, 1 - c / reference) for c in clocks)


def parse_windows(text):
    pair = lambda s: tuple(int(x) for x in s.split(":"))
    return [Window(int(m[1]), int(m[2]), float(m[3]), pair(m[4]), pair(m[5])) for m in
            re.finditer(r"WINDOW rep=(\d+) len=(\d+) ms=([\d.]+) mono=(\d+:\d+) boot=(\d+:\d+)", text)]


# --- kernel names and stages ------------------------------------------------------------------------------------------

def short_name(name):
    head = re.split(r"[<(]", name.replace("(anonymous namespace)::", ""), maxsplit=1)[0]
    return re.split(r"::|\s", head.strip())[-1]


def template_args(name):
    m = re.search(r"<(.*?)>\s*\(", name) or re.search(r"<(.*)>", name)
    return [a.strip() for a in m[1].split(",")] if m else []


# Kernels with one caller in a prompt pass: name -> (stage, bucket).
SINGLE = {
    "ScanWholeHead512": ("gdp_scan", "scan"),
    "ScanUnits": ("gdp_scan", "scan"),
    "LogitPanelBf16": ("gdp_logits", "tile"),
    "PackedW1": ("moe_w1", "experts"),
    "PackedW2Bf16Kernel": ("moe_w2", "experts"),
    "ExpertFirstKernel": ("moe_w1", "experts"),
    "SparseSecondKernel": ("moe_w2", "experts"),
    "RouteRows": ("moe_route", "experts"),
    "PrefillMixNormPanelKernel": ("moe_mix", "experts"),
    "GroupInput": ("moe_group", "experts"),
    "ExpandHuffmanTile": ("expand_huffman", "expand"),
    "ExpandMx8Tile": ("expand_mx8", "expand"),
}
# Families by a part of the name.
FAMILIES = [
    (re.compile(r"^Wide|^residual$|NarrowPanel|Embed"), "wide", "wide"),
    (re.compile(r"Attention|Attend|^mqa$|Merge|Index|Select|Score|Gather|TopK|Dsa|Append|Rope", re.I), "dsa_attend", "attend"),
    (re.compile(r"Route|Tiles|Ordinal|Group|Count|Expert", re.I), "moe_route", "experts"),
    (re.compile(r"HuffmanGemv"), "expand_huffman", "expand"),
    (re.compile(r"Pack|^pack"), "pack", "pack"),
    (re.compile(r"Norm"), "norm", "norm"),
]
# TileProduct: output columns -> (stage, inputs K). 3,072 columns depend on the producer of the input.
BY_COLUMNS = {18432: ("gdp_in", 3072), 4608: ("dsa_qkv", 3072), 128: ("dsa_ik", 3072), 512: ("gate_or_iq", 3072),
              768: ("moe_down", 3072), 12288: ("dense_w1", 3072), 4096: ("shared_w1", 3072)}
BY_PRODUCER = {"gdp_scan": ("gdp_out", 1536), "moe_mix": ("moe_up", 768), "dense_w1": ("dense_w2", 12288),
               "shared_w1": ("shared_w2", 4096), "dsa_qkv": ("dsa_out", 4096)}
FIXED_FLOP = {  # for each row: 10 routes of 768 x 4096, and the 96 logits of the GDP scan
    "moe_w1": 2 * 10 * 768 * 4096, "moe_w2": 2 * 10 * 768 * 4096, "gdp_logits": 2 * 96 * 3072,
}
# One launch for the pairs of tiles and one for the single tiles share the rows of a layer. Each gets half of the FLOP,
# so the total of the stage is right.
LAUNCHES = {"ExpertFirstKernel": 2, "SparseSecondKernel": 2}


def product_rows(name):
    """Rows of one TileProduct workgroup. native_tile::TileProduct has 256, and its first argument is the output kind."""
    if "256" in name or "native_tile::TileProduct" in name:
        return 256
    return int(template_args(name)[0])


def classify(dispatches, rows):
    """Name the stage of each dispatch, in launch order. Padding rows of the experts do not count as useful FLOP."""
    out, producer = [], None
    for d in dispatches:
        kernel = short_name(d.name)
        if kernel.startswith("TileProduct"):
            columns = d.grid // d.wg * product_rows(d.name) // rows * 128
            stage, k = BY_COLUMNS.get(columns, (None, 0))
            if columns == 3072:
                stage, k = BY_PRODUCER.get(producer, ("tile_3072", 0))
            if stage == "gate_or_iq":
                stage = "dsa_iq" if template_args(d.name)[1] == "true" else "moe_gate"
            out.append(Stage(d, kernel, stage or f"tile_{columns}", "tile", 2 * rows * columns * k))
        elif kernel in SINGLE:
            stage, bucket = SINGLE[kernel]
            out.append(Stage(d, kernel, stage, bucket, FIXED_FLOP.get(stage, 0) * rows // LAUNCHES.get(kernel, 1)))
        else:
            stage, bucket = next(((s, b) for p, s, b in FAMILIES if p.search(kernel)), (kernel, "other"))
            out.append(Stage(d, kernel, stage, bucket))
        if out[-1].stage in BY_PRODUCER:
            producer = out[-1].stage
    return out


def peak_tflops(mhz):
    return FLOP_PER_CLOCK * mhz * 1e6 / 1e12


def wmma_efficiency(ms, tflop, mhz):
    return tflop / (ms / 1e3) / peak_tflops(mhz) if ms else 0.0


def cycle_efficiency(flop, busy_cycles):
    """Share of the WMMA peak for each cycle of a busy WGP. It does not depend on the clock of the run."""
    return flop / (FLOP_PER_CLOCK / WGPS * busy_cycles) if busy_cycles else None


def busy_ns(spans):
    total, last = 0, None
    for a, b in sorted(spans):
        if last is None or a > last:
            total += b - a
            last = b
        elif b > last:
            total += b - last
            last = b
    return total


# --- rocprofv3 output -------------------------------------------------------------------------------------------------

def load_trace(folder):
    out = []
    for path in sorted(Path(folder).rglob("*kernel_trace.csv")):
        with open(path) as f:
            for r in csv.DictReader(f):
                size = lambda p: int(r[p + "_X"]) * int(r[p + "_Y"]) * int(r[p + "_Z"])
                out.append(Dispatch(r["Kernel_Name"], size("Grid_Size"), size("Workgroup_Size"), int(r["Start_Timestamp"]),
                                    int(r["End_Timestamp"]), int(r["Dispatch_Id"])))
    return sorted(out, key=lambda d: d.start)


def sum_counters(rows):
    """One value for each dispatch and counter: the sum over the shader engines and the cache instances."""
    out = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in rows:
        out[int(r["Dispatch_Id"])][r["Counter_Name"]] += float(r["Counter_Value"])
    return {k: dict(v) for k, v in out.items()}


def load_counters(folder):
    """(dispatches in launch order, counters by dispatch id) of one rocprofv3 --pmc run."""
    rows, seen = [], {}
    for path in sorted(Path(folder).rglob("*counter_collection.csv")):
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append(r)
                i = int(r["Dispatch_Id"])
                if i not in seen:
                    seen[i] = Dispatch(r["Kernel_Name"], int(r["Grid_Size"]), int(r["Workgroup_Size"]),
                                       int(r["Start_Timestamp"]), int(r["End_Timestamp"]), i)
    return sorted(seen.values(), key=lambda d: d.start), sum_counters(rows)


def clock_mhz(counters, duration_ns):
    """Clock inside a kernel. SQ_BUSY_CYCLES counts one for each busy WGP, so an idle WGP lowers this value too.
    GRBM_GUI_ACTIVE has no use here: on gfx1151 it is the same small number for each dispatch."""
    busy = counters.get("SQ_BUSY_CYCLES")
    return busy / WGPS / duration_ns * 1e3 if busy and duration_ns else None


# --- ISA audit --------------------------------------------------------------------------------------------------------

LINE = re.compile(r"^\s+(\S+)\s*(.*?)\s*// ([0-9A-Fa-f]+):")
TARGET = re.compile(r"<[^>]*?(?:\+0x([0-9a-f]+))?>\s*$")
OPERAND = re.compile(r"v\[(\d+):\d+\]")
Instr = collections.namedtuple("Instr", "addr op args target")


def parse_disassembly(text):
    kernels, name, base = {}, None, 0
    for line in text.splitlines():
        head = re.match(r"^([0-9a-f]+) <(.+)>:$", line)
        if head:
            name, base = head[2], int(head[1], 16)
            kernels[name] = []
            continue
        m = LINE.match(line)
        if not m or name is None:
            continue
        target = None
        if m[1].startswith(("s_cbranch", "s_branch")):
            t = TARGET.search(line)
            target = base + int(t[1] or "0", 16) if t else None
        kernels[name].append(Instr(int(m[3], 16), m[1], m[2], target))
    return kernels


def loops(instructions):
    """The innermost loops: a backward branch with no other backward branch inside it."""
    index = {x.addr: i for i, x in enumerate(instructions)}
    spans = sorted({(index[x.target], i) for i, x in enumerate(instructions)
                    if x.target is not None and x.target <= x.addr and x.target in index})
    inner = [(a, b) for a, b in spans if not any((c, d) != (a, b) and a <= c and d <= b for c, d in spans)]
    return [instructions[a:b + 1] for a, b in inner]


def bank_conflict(args):
    banks = [int(v) % 4 for v in OPERAND.findall(args)[:3]]  # destination (= accumulator), A, B
    return len(set(banks)) < len(banks)


def audit(body):
    count, ops = collections.Counter(), collections.Counter()
    for x in body:
        op = x.op
        ops[op] += 1
        if "wmma" in op:
            count["wmma"] += 1
            count["wmma_bank_conflict"] += bank_conflict(x.args)
        elif op.startswith("v_dual"):
            count["dual"] += 1
        elif op.startswith("v_"):
            count["valu"] += 1
            count["perm"] += op.startswith("v_perm_b32")
            count["dpp"] += "dpp" in op or op.startswith("v_permlane")
        elif op.startswith("ds_"):
            count["lds_store" if "store" in op else "lds_load"] += 1
        elif op.startswith(("buffer_", "global_", "flat_", "scratch_")):
            count["mem_store" if "store" in op else "mem_load"] += 1
        elif op == "s_barrier":
            count["barrier"] += 1
        elif op.startswith("s_waitcnt") or op.startswith("s_wait_"):
            count["waitcnt"] += 1
        elif op == "s_delay_alu":
            count["delay"] += 1
        else:
            count["salu"] += 1
    keys = ("wmma", "wmma_bank_conflict", "valu", "dual", "perm", "dpp", "lds_load", "lds_store", "mem_load", "mem_store",
            "barrier", "waitcnt", "delay", "salu")
    return {k: int(count[k]) for k in keys} | {"instructions": len(body), "ops": dict(ops.most_common(24))}


def issue_model(a):
    """Vector issue cycles of one loop pass of one wave. A SIMD issues one vector instruction at a time, so this bounds the
    WMMA rate from above for any number of waves. Stalls come on top."""
    wmma = WMMA_CYCLES * a["wmma"]
    cycles = wmma + BANK_CYCLES * a["wmma_bank_conflict"] + a["valu"] + a["dual"]
    return {"cycles": cycles, "wmma_share": wmma / cycles if cycles else 0.0}


def disassemble(binary, llvm):
    llvm = Path(llvm)
    with tempfile.TemporaryDirectory() as tmp:
        fat, code = Path(tmp, "fat"), Path(tmp, "code")
        subprocess.run([llvm / "llvm-objcopy", f"--dump-section=.hip_fatbin={fat}", binary, "/dev/null"], check=True)
        subprocess.run([llvm / "clang-offload-bundler", "--type=o", "--unbundle", f"--input={fat}", f"--output={code}",
                        "--targets=hipv4-amdgcn-amd-amdhsa--gfx1151"], check=True)
        return subprocess.run([llvm / "llvm-objdump", "-d", "--mcpu=gfx1151", code], check=True, capture_output=True,
                              text=True).stdout


def audit_binary(binary, patterns, llvm):
    out = {}
    for name, body in parse_disassembly(disassemble(binary, llvm)).items():
        if not any(re.search(p, name) for p in patterns):
            continue
        found = [audit(b) for b in loops(body)]
        out[name] = [a | issue_model(a) for a in found if a["instructions"] >= 40]
    return out


# --- report -----------------------------------------------------------------------------------------------------------

def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def cut(dispatches, window):
    return [d for d in dispatches if window.boot[0] <= d.start <= window.boot[1]]


def stage_times(stages):
    out = collections.OrderedDict()
    for s in stages:
        e = out.setdefault((s.bucket, s.stage), {"n": 0, "ns": 0, "flop": 0})
        e["n"] += 1
        e["ns"] += s.dispatch.end - s.dispatch.start
        e["flop"] += s.flop
    return out


def merge_counters(folders, window_rows):
    """Sum of each counter for each stage. Each folder is one run with its own WINDOW line in run.log."""
    total = collections.defaultdict(lambda: collections.defaultdict(float))
    runs = collections.Counter()  # A counter can be in more than one run.
    for folder in folders:
        windows = parse_windows(Path(folder, "run.log").read_text())
        dispatches, counters = load_counters(folder)
        runs.update({k for c in counters.values() for k in c})
        for s in classify(cut(dispatches, windows[-1]), window_rows):
            c = counters[s.dispatch.id]
            ns = s.dispatch.end - s.dispatch.start
            for k, v in c.items():
                total[s.stage][k] += v
                total[s.stage]["ns:" + k] += ns
    for stage in total.values():
        stage |= {"runs:" + k: n for k, n in runs.items() if k in stage}
    return {k: dict(v) for k, v in total.items()}


def format_rails_table(window_summaries):
    """Render a Markdown table of gpu_metrics_v3_0 power rails and fabric/memory clocks for summarized windows."""
    def show(s, k, p=1):
        val = s.get(k)
        if val is None:
            return "-"
        if abs(val) < 0.5 * 10 ** -p:
            val = 0.0
        return f"{val:.{p}f}"
    rows = []
    for s in window_summaries:
        clocks = " / ".join(show(s, k + "_mean", 0) for k in ("fclk", "uclk", "socclk"))
        rows.append([
            s.get("rep", "-"),
            s.get("len", "-"),
            show(s, "ppt_mean"),
            show(s, "socket_w_mean"),
            show(s, "apu_w_mean"),
            show(s, "gfx_w_mean"),
            show(s, "soc_w_mean"),
            show(s, "cores_w_mean", 2),
            show(s, "ipu_w_mean", 2),
            show(s, "unaccounted_w_mean", 2),
            clocks,
        ])
    return table(
        ["repeat", "tokens", "PPT mean (W)", "socket mean (W)", "APU mean (W)", "GFX mean (W)",
         "SoC/uncore derived (W)", "cores mean (W)", "IPU mean (W)", "unaccounted (W)",
         "fclk / uclk / socclk (MHz)"],
        rows,
    )


def report_rails(args):
    """Summarize gpu_metrics_v3_0 power rails from a sampled CSV, over WINDOW spans or the full capture."""
    samples = load_samples(args.telemetry)
    if args.windows:
        windows = parse_windows(Path(args.windows).read_text())
        entries = []
        for w in windows:
            s = summarize(samples, *w.mono)
            s |= {"rep": w.rep, "len": w.len, "ms": w.ms}
            entries.append(s)
    else:
        start = samples[0].t if samples else 0
        end = samples[-1].t if samples else 0
        s = summarize(samples, start, end)
        s |= {"rep": 0, "len": "-"}
        entries = [s]
    lines = ["## Power rails (gpu_metrics_v3_0)", "", format_rails_table(entries)]
    print("\n".join(lines))
    if args.json:
        Path(args.json).write_text(json.dumps({"windows": entries}, indent=1))
    return 0


def report(args):
    windows = parse_windows(Path(args.windows).read_text())
    samples = load_samples(args.telemetry)
    last = windows[-1].len
    lines, data = ["## Clock and power", ""], {"windows": [], "stages": {}}
    for w in windows:
        s = summarize(samples, *w.mono)
        clocks = [x.sclk for x in samples if w.mono[0] <= x.t <= w.mono[1] and x.sclk]
        s |= {"rep": w.rep, "len": w.len, "ms": w.ms, "loss_ms": clock_loss_ms(w.ms, clocks, args.reference) if clocks else None}
        data["windows"].append(s)
    show = lambda s, k, p=0: f"{s[k]:.{p}f}" if s.get(k) is not None else "-"
    lines.append(table(["repeat", "tokens", "ms", "tok/s", "samples", "sclk min / median / mean / max (MHz)",
                        "PPT min / median / max (W)", "edge max (C)", f"ms below {args.reference} MHz"],
                       [[s["rep"], s["len"], show(s, "ms", 1), f"{s['len'] * 1e3 / s['ms']:.0f}", s["n"],
                         " / ".join(show(s, "sclk_" + k) for k in ("min", "median", "mean", "max")),
                         " / ".join(show(s, "ppt_" + k) for k in ("min", "median", "max")), show(s, "temp_max"),
                         show(s, "loss_ms", 1)] for s in data["windows"]]))
    if any(any(s.get(k) is not None for k in ("socket_w_mean", "gfx_w_mean", "soc_w_mean", "cores_w_mean"))
           for s in data["windows"]):
        lines += ["", "## Power rails (gpu_metrics_v3_0)", "", format_rails_table(data["windows"])]
    trace_windows = [w for w in parse_windows(Path(args.trace, "run.log").read_text()) if w.len == last]
    trace = cut(load_trace(args.trace), trace_windows[-1])
    stages = classify(trace, args.rows)
    times = stage_times(stages)
    busy = busy_ns([(d.start, d.end) for d in trace])
    counters = merge_counters(args.counters, args.rows)
    clock = statistics.fmean(s["sclk_mean"] for s in data["windows"] if s["len"] == last and "sclk_mean" in s)
    data |= {"trace_ms": trace_windows[-1].ms, "busy_ms": busy / 1e6, "clock_mhz": clock}
    rows = []
    for (bucket, stage), e in sorted(times.items(), key=lambda x: -x[1]["ns"]):
        ms, c = e["ns"] / 1e6, counters.get(stage, {})
        f = clock_mhz(c, c.get("ns:SQ_BUSY_CYCLES", 0)) if c else None
        read = sum(c.get(f"GL2C_EA_RDREQ_{b}B_sum", 0) * b for b in (32, 64, 96, 128)) / 1e9
        wide = c.get("GL2C_EA_WRREQ_64B_sum", 0)
        write = ((c.get("GL2C_MC_WRREQ_sum", 0) - wide) * 32 + wide * 64) / 1e9
        entry = {"bucket": bucket, "n": e["n"], "ms": ms, "tflop": e["flop"] / 1e12, "kernel_mhz": f, "read_gb": read,
                 "write_gb": write, "counters": {k: v for k, v in c.items() if ":" not in k}}
        exact = cycle_efficiency(e["flop"], c["SQ_BUSY_CYCLES"] / c["runs:SQ_BUSY_CYCLES"]) if c.get("SQ_BUSY_CYCLES") else None
        entry["wmma_eff"] = exact if exact is not None else wmma_efficiency(ms, entry["tflop"], clock)
        entry["dram_eff"] = (read + write) / (ms / 1e3) / DRAM_GBS if ms else 0
        data["stages"][stage] = entry
        rows.append([stage, bucket, e["n"], f"{ms:.1f}", f"{entry['tflop']:.2f}",
                     f"{entry['tflop'] / (ms / 1e3):.1f}" if e["flop"] else "-",
                     f"{100 * entry['wmma_eff']:.1f}" if e["flop"] else "-", f"{f:.0f}" if f else "-",
                     f"{read:.1f} / {write:.1f}", f"{100 * entry['dram_eff']:.0f}" if read + write else "-"])
    lines += ["", f"## Stages of one {last}-token pass (kernel trace: {trace_windows[-1].ms:.1f} ms wall, "
              f"{busy / 1e6:.1f} ms with a kernel on the GPU)", "",
              table(["stage", "bucket", "launches", "ms", "TFLOP", "TFLOP/s", "% of WMMA peak at the live clock",
                     "clock in the kernel (MHz)", "GB read / written", "% of 245.5 GB/s"], rows)]
    if args.isa:
        audits = json.loads(Path(args.isa).read_text())
        lines += ["", "## Hot loops (static, one pass of one wave)", "",
                  table(["kernel", "WMMA (bank conflicts)", "other vector (dual)", "v_perm", "LDS load / store",
                         "memory load / store", "barriers", "issue cycles", "WMMA share %"],
                        [[name[:70], f"{a['wmma']} ({a['wmma_bank_conflict']})", f"{a['valu'] + a['dual']} ({a['dual']})",
                          a["perm"], f"{a['lds_load']} / {a['lds_store']}", f"{a['mem_load']} / {a['mem_store']}",
                          a["barrier"], a["cycles"], f"{100 * a['wmma_share']:.1f}"]
                         for name, found in audits.items() for a in found if a["wmma"]])]
    print("\n".join(lines))
    if args.json:
        Path(args.json).write_text(json.dumps(data, indent=1))
    return 0


def main(argv):
    command = []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sample")
    s.add_argument("out")
    s.add_argument("--period-ms", type=float, default=10)
    s.add_argument("--device", default=DEVICE)
    s = sub.add_parser("isa")
    s.add_argument("binary")
    s.add_argument("--kernel", action="append", required=True)
    s.add_argument("--llvm", default="/opt/rocm/llvm/bin")
    s.add_argument("--json")
    s = sub.add_parser("report")
    s.add_argument("--windows", required=True)
    s.add_argument("--telemetry", required=True)
    s.add_argument("--trace", required=True)
    s.add_argument("--counters", nargs="*", default=[])
    s.add_argument("--isa")
    s.add_argument("--rows", type=int, default=8192)
    s.add_argument("--reference", type=int, default=2900)
    s.add_argument("--json")
    s = sub.add_parser("rails")
    s.add_argument("telemetry")
    s.add_argument("--windows")
    s.add_argument("--json")
    args = p.parse_args(argv)
    if args.mode == "sample":
        if not command:
            p.error("sample needs -- CMD")
        return sample_command(args.out, command, args.period_ms, args.device)
    if args.mode == "isa":
        text = json.dumps(audit_binary(args.binary, args.kernel, args.llvm), indent=1)
        Path(args.json).write_text(text) if args.json else print(text)
        return 0
    if args.mode == "rails":
        return report_rails(args)
    return report(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
