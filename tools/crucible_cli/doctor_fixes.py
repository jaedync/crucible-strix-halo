"""The fix texts of the doctor checks, for each Linux distribution. A fix is a text for the user to apply."""
from . import hostcheck, rocm
from .doctor_base import GTT_PARAMS

ROCM_FIX = (
    f"Install the current ROCm ({rocm.RECOMMENDED}+ tested): the HIP runtime, the HIP compiler (hipcc) and rocminfo. "
    f"To build the engine from source, use ROCm {rocm.RECOMMENDED}+ (see docs/QUICKSTART.md).\n"
    "Arch Linux: sudo pacman -Syu --needed base-devel git python hip-runtime-amd rocm-llvm rocminfo\n"
    "Ubuntu or Debian: follow AMD's install page for your release (https://rocm.docs.amd.com), then: sudo apt install build-essential git\n"
    "Fedora: follow AMD's install page (https://rocm.docs.amd.com), then: sudo dnf install make gcc-c++ git\n"
    "This tool does not install system packages. You run these lines yourself."
)


def boot_loader_lines(grub_update="sudo grub-mkconfig -o /boot/grub/grub.cfg"):
    """Where the kernel command line is, for each boot loader. GRUB_UPDATE is the command that writes the GRUB menu again."""
    return (
        "  - systemd-boot with entry files: the options line of your entry in /boot/loader/entries/\n"
        f"  - GRUB: GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then: {grub_update}\n"
        "  - a unified kernel image: usually /etc/kernel/cmdline, then build the image again (for example: sudo mkinitcpio -P)\n"
        "  - another boot loader: see its documentation\n"
    )


def kernel_fix(params, distro=None):
    """The fix text of the GTT check for the two kernel parameters PARAMS of this machine."""
    if distro is None or distro.id == "linux":
        return (
            f"Add these two parameters to the kernel command line, then restart: {params}\n"
            "Keep every parameter that is already there (see: cat /proc/cmdline) and do not add one twice. "
            "Where the line is depends on how your system starts:\n"
            + boot_loader_lines() +
            "Keep a working boot entry until the new one starts. A wrong command line can stop the machine from starting.\n"
            "./crucible setup shows the exact change for this machine. It applies the change with sudo only after you type yes, "
            "makes a backup first, and never restarts the machine."
        )
    parts = params.split()
    dkms_note = ("On AMD DKMS kernels, use amdttm.pages_limit instead of ttm.pages_limit if ttm.pages_limit has no effect.\n")
    if distro.immutable:
        args = " ".join(f"--append-if-missing={t}" for t in parts)
        return (
            f"Add these two parameters to the kernel command line, then restart: {params}\n"
            f"On {distro.name} (immutable OSTree), use rpm-ostree kargs instead of editing /etc/default/grub:\n"
            f"  sudo rpm-ostree kargs {args}\n"
            "  systemctl reboot\n"
            + dkms_note +
            "This tool never restarts the machine."
        )
    if distro.id == "fedora":
        how = (
            f'On Fedora, run:\n  sudo grubby --update-kernel=ALL --args="{params}"\n'
            "Or add them to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then run:\n"
            "  sudo grub2-mkconfig -o /boot/grub2/grub.cfg\n"
        )
    elif distro.id in ("ubuntu", "debian"):
        how = (
            f"On {distro.name}, add them to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then run:\n"
            "  sudo update-grub\n"
        )
    else:  # arch
        how = (
            "On Arch Linux, add them to your boot loader:\n"
            + boot_loader_lines("sudo grub-mkconfig -o /boot/grub/grub.cfg")
        )
    return (
        f"Add these two parameters to the kernel command line, then restart: {params}\n"
        + how + dkms_note +
        "Keep every parameter that is already there (see: cat /proc/cmdline) and do not add one twice.\n"
        "./crucible setup shows the exact change for this machine. It applies the change with sudo only after you type yes, "
        "makes a backup first, and never restarts the machine."
    )


KERNEL_FIX = kernel_fix(GTT_PARAMS)
CMA_FIX = (
    "Only movable memory can use CMA memory. GPU memory and the conversation cache cannot use it. With the server "
    "option --fit auto (the default), Crucible starts a smaller layout. With --fit off, the start stops. On Ubuntu 26.04 the kernel keeps "
    "this memory for Kexec HandOver (KHO), which a normal system does not need. To make the memory usable, add kho=off "
    "to the kernel command line, then restart. Where the line is depends on how your system starts:\n"
    + boot_loader_lines("sudo update-grub") +
    "Keep every parameter that is already there. After the restart, grep CmaFree /proc/meminfo shows 0 kB. "
    "If it does not, look for a cma= parameter in /proc/cmdline: it also keeps CMA memory.")


def cma_fix(distro=None):
    """Distro-specific fix text for high CmaFree memory (kho=off)."""
    if distro is None or distro.id == "linux":
        return CMA_FIX
    head = (
        "Only movable memory can use CMA memory. GPU memory and the conversation cache cannot use it. With --fit auto "
        "(the default), Crucible starts a smaller layout. With --fit off, the start stops. Add kho=off to the kernel "
        "command line, then restart.\n"
    )
    if distro.immutable:
        how = "  sudo rpm-ostree kargs --append-if-missing=kho=off\n  systemctl reboot\n"
    elif distro.id == "fedora":
        how = '  sudo grubby --update-kernel=ALL --args="kho=off"\n'
    elif distro.id in ("ubuntu", "debian"):
        how = "Add kho=off to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then run:\n  sudo update-grub\n"
    else:
        how = boot_loader_lines("sudo grub-mkconfig -o /boot/grub/grub.cfg")
    tail = (
        "Keep every parameter that is already there. After the restart, grep CmaFree /proc/meminfo shows 0 kB. "
        "If it does not, look for a cma= parameter in /proc/cmdline: it also keeps CMA memory."
    )
    return head + how + tail


def python_fix(distro=None):
    """Distro-specific fix text when Python is older than 3.12."""
    uv_line = (
        "Or let uv install Python 3.12 without root:\n"
        "  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
        "  uv python install 3.12 && uv run --python 3.12 ./crucible setup"
    )
    base = "Install Python 3.12 or newer, then run the command with it: python3.12 ./crucible setup"
    if distro is None or distro.id == "linux":
        return base + "\n" + uv_line
    if distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), let uv manage Python 3.12 without layering host packages:\n"
            "  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
            "  uv python install 3.12 && uv run --python 3.12 ./crucible setup\n"
            "Or run with an installed Python 3.12 binary: python3.12 ./crucible setup"
        )
    if distro.id == "arch":
        cmd = "On Arch Linux: sudo pacman -Syu python"
    elif distro.id == "fedora":
        cmd = "On Fedora: sudo dnf install python3.12"
    else:
        cmd = f"On {distro.name}: install Python 3.12 (with python3-venv) or use uv below."
    return f"{base}\n{cmd}\n{uv_line}"


def rocm_runtime_fix(rt, rel, distro=None, offer_private=True):
    """Clear steering to the pinned private ROCm runtime in .crucible/rocm-runtime."""
    private_cmd = (
        f"Recommended: use Crucible's pinned private ROCm {rocm.RECOMMENDED} runtime "
        "(isolated in .crucible/rocm-runtime, no root, no distro ROCm package changes):\n"
        "  ./crucible setup --private-runtime yes"
    )
    if rt.state == "none":
        if not offer_private:
            return ROCM_FIX
        return private_cmd + "\nOr use a system ROCm runtime:\n" + ROCM_FIX
    why = (
        f"System ROCm {rt.version} is not a tested version (requires ROCm {rocm.RECOMMENDED}+). "
        f"Upgrade to ROCm {rocm.RECOMMENDED}+ or use the private runtime without replacing your distro ROCm packages."
        if rt.state == "other"
        else f"System HIP libraries have an unknown ROCm version (requires ROCm {rocm.RECOMMENDED}+). "
             "Do not replace your distro ROCm packages."
    )
    return f"{why}\n{private_cmd}" if offer_private else why


def gpu_access_fix(groups, distro=None):
    """Distro-specific fix text when the user cannot open /dev/kfd or /dev/dri/renderD*."""
    missing = [g for g in ("render", "video") if g not in groups]
    need = " and ".join(missing) if missing else "render and video"
    base = (
        f'Add your user to the groups {need}, then log out and log in again: sudo usermod -aG render,video "$USER" '
        "(run it yourself; this tool does not use sudo). If /dev/kfd is missing, the amdgpu driver or ROCm is not complete."
    )
    if distro is not None and distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), make sure render and video exist in /etc/group first, then add your user:\n"
            "  grep -E '^(render|video):' /usr/lib/group | sudo tee -a /etc/group\n"
            '  sudo usermod -aG render,video "$USER"\n'
            "Then log out and log in again (or reboot). This tool does not use sudo."
        )
    return base


def max_map_count_fix(distro=None):
    """Copy-pasteable sysctl drop-in fix for low vm.max_map_count."""
    note = (
        f"On {distro.name} (immutable OSTree), /etc/sysctl.d persists across rpm-ostree updates.\n"
        if distro is not None and distro.immutable else ""
    )
    return (
        "Sharded checkpoints and GPU buffers create many memory maps (mmap). Raise vm.max_map_count:\n"
        f'  echo "vm.max_map_count={hostcheck.RECOMMENDED_MAX_MAP_COUNT}" | sudo tee /etc/sysctl.d/99-crucible.conf\n'
        "  sudo sysctl --system\n"
        + note +
        "Run these commands yourself; this tool does not use sudo."
    )


def build_tools_fix(distro=None):
    """Distro-specific build tool install guidance."""
    if distro is None or distro.id == "linux":
        return (
            "Install the build tools: Arch: sudo pacman -S --needed base-devel cmake git. "
            "Ubuntu or Debian: sudo apt install build-essential cmake git. Fedora: sudo dnf install make gcc-c++ cmake git."
        )
    if distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), install a prebuilt release binary with install.sh instead of "
            "layering host compilers, or build inside a distrobox container."
        )
    if distro.id == "arch":
        return "On Arch Linux: sudo pacman -S --needed base-devel cmake git"
    if distro.id in ("ubuntu", "debian"):
        return f"On {distro.name}: sudo apt install build-essential cmake git"
    return "On Fedora: sudo dnf install make gcc-c++ cmake git"
