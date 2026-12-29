"""The doctor checks of the memory: the machine class, the free host memory, the GTT limit and the GPU memory in use."""
from pathlib import Path

from . import hostcheck, machine, packs
from .doctor_base import GTT_PARAMS, _cards, _gb, _int, _meminfo, _read, _server_alive, _vram_total
from .doctor_fixes import cma_fix, kernel_fix, max_map_count_fix
from .doctor_storage import hy4flash_pack
from .measured import SERVER_FLAGS
from .memfit import memory_advice

GPU_BUSY_BYTES = 8 * 1024 ** 3        # more than this in use: another program holds the GPU memory
MEM_MIN_KB = machine.FULL_MIN_KB      # 120 GiB: the guide expects "total 120 or more" in free -g
# Issue 18: Ubuntu 26.04 (kernel 7.0) starts with Kexec HandOver (KHO) on, which keeps 7 to 13 GiB of memory as CMA.
CMA_WARN_KB = 1024 * 1024    # 1 GiB
# The warnings that setup and start print with their fix text.
MEMORY_WARNINGS = ("memory", "memory-available", "memory-cma", "gpu-free")


def _layout_text(s):
    """"2 sessions of 262,144 tokens" (and the short sessions of a layout)."""
    if s.streams is None or s.ctx is None:
        return "sessions and a context that the server fits to the free memory"
    long_count = s.streams - getattr(s, "short_streams", 0)
    text = f"{long_count} session{'s' if long_count != 1 else ''} of {s.ctx:,} tokens"
    if getattr(s, "short_streams", 0):
        text += f" and {s.short_streams} of {s.short_ctx:,}"
    return text


def _hy4flash_memory(pack, total, add):
    # PlanArena default: 1 x 1M, BF16 KV, 4096 prefill rows, vision, screen and 6 GiB reserve.
    root, cfg = pack
    quant = cfg.get("quantization_config")
    bits = quant.get("bits") if isinstance(quant, dict) else None
    text = 81_284_273_648 if bits == 4.07 else 81_909_880_304
    embedded = (root / "mtp.safetensors").is_file()
    draft = 506_159_694 if embedded else 1_704_230_480
    kind = "EXL3" if embedded else "external BF16"
    # The fixed bytes include the slot, rollback, overflow, page staging and segment tables.
    fixed = 18_302_720 + 2 * 983_040 + 49_344
    gib = 1 << 30
    resident = text + draft + 422_755_464 + 15 * gib + fixed
    screen = 104_398_848 + 32 * 180_416  # Q2 weights plus HeadScreenScratchBytes for 32 rows.
    uma = resident + 2_261_991_168 + screen + ((256 + 96) << 20) + 6 * gib
    detail = f"1 × 1M reference with vision and {kind} draft: 0 B GPU Engram, 256 MiB host cache; {uma/gib:.3f} GiB UMA."
    if total is None:
        add("memory", "Hy4.1 UMA", "warn", detail + " MemTotal is unavailable.")
        return
    room = total * 1024 - uma
    detail += f" System headroom: {room/gib:.3f} GiB after the 6 GiB reserve."
    if room < 0:
        add("memory", "Hy4.1 UMA", "warn", detail, "Reduce --ctx or use a smaller KV pool.")
    else:
        add("memory", "Hy4.1 UMA", "pass", detail)


def _memory_check(host, s, add, total, fit):
    """The memory class of this machine, and the model against it."""
    if pack := hy4flash_pack(s):
        return _hy4flash_memory(pack, total, add)
    flashnext = s.flashnext
    if total is None:
        # machine.fit(None) is the 128 GB class, so this test comes first (review M1). Stage 1 keeps the fail level
        # (stage 2, the start-time fit, decides it later); the fix adds the advice of memfit.
        need = "The 4.05 pack with 4 long sessions needs a 128 GB machine. " if flashnext else \
            "Crucible reads MemTotal in /proc/meminfo to know which models fit. "
        add("memory", "System memory 120 GiB or more" if flashnext else "System memory 56 GiB or more", "fail",
            "this machine has unknown", need + memory_advice(host), ("start",))
        return
    gib = f"{total / 1024 / 1024:.0f} GiB"
    if s.entry is None:
        title = "System memory 56 GiB or more"
        if fit.supported:
            add("memory", title, "pass", f"{gib}, a {fit.name} machine. ./crucible models lists the models that fit")
        else:
            add("memory", title, "fail", f"this machine has {gib}", machine.refusal(total), ("start",))
        return
    low = {64: machine.LOW_MIN_KB, 96: machine.MID_MIN_KB, 128: MEM_MIN_KB}[s.entry.min_ram_gb]
    if flashnext:
        low = MEM_MIN_KB if total >= MEM_MIN_KB else machine.MID_MIN_KB   # the titles of the pack setup
    title = f"System memory {low // machine.KIB_PER_GIB} GiB or more"
    if packs.fits(s.entry, fit):
        if not flashnext:
            add("memory", title, "pass", f"{gib}, a {fit.name} machine: {s.model} with {_layout_text(s)}."
                + machine.uma_advice(_vram_total(host) if fit is not machine.FULL else None))
        elif fit is machine.FULL:
            add("memory", title, "pass", gib)
        else:
            add("memory", title, "pass", f"{gib}, a {fit.name} machine: the {s.pack} pack with {_layout_text(s)}. "
                + machine.START_FIT_NOTE + machine.uma_advice(_vram_total(host)))
        return
    if not fit.supported:
        fix = machine.refusal(total)
    elif flashnext and fit.packs:
        fix = (f"The {s.pack} pack needs a {s.entry.min_ram_gb} GB machine. On a {fit.name} machine, use the 3.05 pack: "
               "./crucible setup --pack 3.05")
    else:
        fix = (f"{s.model} needs a {s.entry.min_ram_gb} GB machine. On a {fit.name} machine, use another model: "
               f"./crucible setup --model {packs.default_model(fit)} (./crucible models lists the models that fit). "
               + machine.UMA_FIX)
    add("memory", title, "fail", f"this machine has {gib}", fix, ("start",))


def _host_memory_check(host, s, add, distro):
    """The CMA memory, the memory map limit and the available host memory."""
    available = _meminfo(host, "MemAvailable")
    # Free CMA pages are in MemAvailable, but GPU memory (GTT) cannot use them; the engine's guards subtract them too
    # (engine/runtime/batch_admission.h HostMemoryFromMeminfo, issue 18).
    cma_free = _meminfo(host, "CmaFree") or 0
    if available is not None:
        available = max(available - cma_free, 0)
    if cma_free > CMA_WARN_KB:
        add("memory-cma", "Host memory that GPU memory cannot use (CMA)", "warn",
            f"{cma_free / 1024 / 1024:.1f} GiB of free memory is CMA (CmaFree in /proc/meminfo)", cma_fix(distro))
    maps = _int(Path(host.proc) / "sys/vm/max_map_count")
    if maps is None:
        add("max-map-count", "Kernel memory map limit (vm.max_map_count)", "skip", "not available on this host")
    elif maps >= hostcheck.MIN_MAX_MAP_COUNT:
        add("max-map-count", "Kernel memory map limit (vm.max_map_count)", "pass", f"{maps:,}")
    else:
        add("max-map-count", "Kernel memory map limit (vm.max_map_count)", "fail",
            f"{maps:,}; shard memory maps and GPU buffers need at least {hostcheck.MIN_MAX_MAP_COUNT:,}",
            max_map_count_fix(distro), ("start",))
    reserve_kb = int(SERVER_FLAGS["--host-reserve-mib"]) * 1024
    if available is not None and available < reserve_kb and _server_alive(host, s):
        # The Crucible server itself holds that memory: no warning about it.
        add("memory-available", "Available host memory", "pass",
            f"{available / 1024 / 1024:.1f} GiB; most of the rest is in use by the Crucible server")
    elif available is None or available < reserve_kb:
        got = "unknown" if available is None else f"{available / 1024 / 1024:.1f} GiB"
        add("memory-available", "Available host memory", "warn", f"{got}; the host reserve is {reserve_kb / 1024 / 1024:.0f} GiB",
            memory_advice(host))
    else:
        add("memory-available", "Available host memory", "pass", f"{available / 1024 / 1024:.1f} GiB")


def _gtt_check(host, add, total, distro):
    """The GPU memory limit (GTT): the rule of hostcheck.gtt_verdict, with no pack (the memory line checks the pack).
    Returns the verdict."""
    cmdline = _read(Path(host.proc) / "cmdline") or ""
    has_pages_limit = "ttm.pages_limit" in cmdline or "amdttm.pages_limit" in cmdline
    gtt = hostcheck.gtt_verdict([_int(c / "mem_info_gtt_total") for c in _cards(host)], total,
                                params_on_cmdline="amdgpu.gttsize" in cmdline and has_pages_limit)
    if gtt.code == "no-gtt":
        add("gtt", "GPU memory limit (GTT)", gtt.status, gtt.reason,
            "Check that the amdgpu driver is loaded (lsmod | grep amdgpu) and that this is a Strix Halo machine.\n"
            + kernel_fix(GTT_PARAMS, distro), ("start",))
    elif gtt.status == "pass":
        add("gtt", "GPU memory limit (GTT)", "pass", gtt.reason)
    else:
        add("gtt", "GPU memory limit (GTT)", gtt.status, gtt.reason, kernel_fix(gtt.params, distro), ("start",))
    return gtt


def _gpu_free_check(host, add, live):
    """The GPU memory in use. LIVE: the Crucible server runs and holds it."""
    used = [(_int(c / "mem_info_gtt_used") or 0) for c in _cards(host)]
    if live:
        add("gpu-free", "GPU memory is free", "pass", "in use by the Crucible server (started by this tool, or the service)")
    elif used and max(used) > GPU_BUSY_BYTES:
        add("gpu-free", "GPU memory is free", "fail", f"{_gb(max(used))} of GPU memory is in use",
            "The GPU memory is held by another program (for example another inference server). Stop it first. "
            "Crucible does not start while it runs. " + memory_advice(host), ("start",))
    else:
        add("gpu-free", "GPU memory is free", "pass", f"{_gb(max(used or [0]))} in use")
