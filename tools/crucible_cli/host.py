"""The machine and its services, behind one object so that tests can replace every part of it."""
import errno
import grp
import os
import re
import shutil
import socket
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping


@dataclass
class Result:
    rc: int
    out: str = ""


def _disk_free(path):
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def _local_mount(proc, device):
    """Match the kernel device number, not a mount name or a prefix of the proposed path."""
    with (proc / "self/mountinfo").open(errors="surrogateescape") as mounts:
        for line in mounts:
            fields = line.split()
            if len(fields) >= 10 and fields[2] == device:
                return (fields[-4] == "-" and fields[-3] in ("ext4", "xfs", "btrfs", "f2fs")
                        and fields[-2].startswith("/dev/"))
    return False


def _fs_usage(path):
    """Total, used, and available bytes of the mounted filesystem at PATH, or None on OSError."""
    try:
        st = os.statvfs(path)
    except OSError:
        return None
    total = int(st.f_blocks) * int(st.f_frsize)
    free = int(st.f_bfree) * int(st.f_frsize)
    avail = int(st.f_bavail) * int(st.f_frsize)
    return {"total": total, "used": max(total - free, 0), "avail": avail}


def _bind_error(addr, port):
    """The errno of a test bind to (addr, port), or 0 when it binds. The address family follows the address (IPv6 binds
    need AF_INET6). SO_REUSEADDR, as the server sets it: after a crash the server side of its connections stays in
    TIME_WAIT for 60 s, and that must not count as "in use" (it made a restart wait 60 s)."""
    family = socket.AF_INET6 if ":" in str(addr) else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((addr, port))
    except OSError as error:
        return error.errno or -1
    return 0


def _port_free(addr, port):
    """True when a server can listen on the port. False also when the address is not on this machine: the server
    cannot bind it either."""
    return _bind_error(addr, port) == 0


def _port_in_use(addr, port):
    """True only when the address is on this machine and a socket holds the port. A saved address that this machine
    no longer owns (EADDRNOTAVAIL) is not in use here: a probe to it would reach another machine."""
    return _bind_error(addr, port) == errno.EADDRINUSE


def _groups():
    names = []
    for gid in os.getgroups():
        try:
            names.append(grp.getgrgid(gid).gr_name)
        except KeyError:
            pass
    return names


def _ask(question, default=""):
    suffix = f" [{default}]" if default else ""
    answer = input(f"{question}{suffix}: ").strip()
    return answer or default


def _tty_prompt(path="/dev/tty"):
    """A prompt that reads the terminal device, for a run where stdin is a pipe (curl | bash). None when there is no terminal."""
    try:
        os.close(os.open(path, os.O_RDWR | os.O_NOCTTY))
    except OSError:
        return None

    def ask(question, default=""):
        suffix = f" [{default}]" if default else ""
        rfd = os.open(path, os.O_RDWR | os.O_NOCTTY)
        try:
            wfd = os.dup(rfd)
        except BaseException:
            os.close(rfd)
            raise
        try:
            tty_in = os.fdopen(rfd, "r", encoding="utf-8", errors="replace")
        except BaseException:
            for fd in (rfd, wfd):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        with tty_in:
            try:
                tty_out = os.fdopen(wfd, "w", encoding="utf-8")
            except BaseException:
                try:
                    os.close(wfd)
                except OSError:
                    pass
                raise
            with tty_out:
                tty_out.write(f"{question}{suffix}: ")
                tty_out.flush()
                answer = tty_in.readline().strip()
        return answer or default
    return ask


@dataclass
class Host:
    uid: int = field(default_factory=os.geteuid)
    proc: Path = Path("/proc")
    sysfs: Path = Path("/sys")
    dev: Path = Path("/dev")
    rocm: Path = Path("/opt/rocm")
    etc: Path = Path("/etc")
    run_dir: Path = Path("/run")
    boot_dirs: tuple = (Path("/boot"), Path("/efi"), Path("/boot/efi"))  # where boot loader files may be (kernelparams reads them)
    home: Path = field(default_factory=Path.home)
    env: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    py_version: tuple = tuple(sys.version_info[:3])
    python_exe: str = sys.executable
    platform: str = sys.platform
    which: Callable[[str], Any] = shutil.which
    disk_free: Callable[[Path], int] = _disk_free
    path_stat: Callable[[Path], os.stat_result] = os.stat
    fs_usage: Callable[[Path], Any] = None  # _fs_usage (set in real()); fake hosts keep None unless provided
    port_free: Callable[[str, int], bool] = _port_free
    disk_measure: Callable[[Path, int], Any] = None  # diskmeasure.measure (set in real()); tests give a fake
    nvme_read_measure: Callable[[Any], Any] = None  # doctor.measure_nvme_read_rate (set in real()); fake hosts keep None
    port_in_use: Callable[[str, int], bool] = _port_in_use
    groups: Callable[[], list] = _groups
    can_access: Callable[[Path, int], bool] = os.access
    runner: Any = None
    http: Any = None
    prompt: Callable[[str, str], str] = _ask
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    out: Callable[[str], None] = print
    is_tty: bool = False
    tty_prompt: Any = None  # asks on /dev/tty when stdin is a pipe; None when the run has no terminal at all

    def is_local_ssd(self, folder):
        """Recommend a disk cache only on a known local, non-rotating drive. Never create the folder to check it."""
        if self.platform != "linux":
            return False
        try:
            while True:
                try:
                    st = self.path_stat(folder)
                    break
                except FileNotFoundError:
                    if folder == folder.parent or folder.is_symlink():
                        return False
                    folder = folder.parent
            device = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
            if not stat.S_ISDIR(st.st_mode) or not _local_mount(self.proc, device):
                return False
            drive = (self.sysfs / "dev/block" / device).resolve(strict=True)
            if (drive / "partition").is_file():
                drive = drive.parent  # partitions share the queue of the whole disk
            # Virtual and network devices can also report rotational=0. Require a physical PCIe NVMe or SATA path.
            parts = drive.relative_to(self.sysfs / "devices").parts
            if not parts or not parts[0].startswith("pci"):
                return False
            nvme = re.fullmatch(r"nvme\d+n\d+", drive.name) and drive.parent.parent.name == "nvme"
            sata = re.fullmatch(r"sd[a-z]+", drive.name) and any(re.fullmatch(r"ata\d+", p) for p in parts)
            block = self.sysfs / "block" / drive.name
            if not (nvme or sata) or not block.samefile(drive):
                return False
            return (block / "queue/rotational").read_bytes().strip() == b"0"
        except (OSError, ValueError, RuntimeError):  # unavailable mount or sysfs data, including broken links
            return False

    @classmethod
    def real(cls):
        from .http import Http
        from .runner import Runner
        is_tty = sys.stdin.isatty() and sys.stdout.isatty()
        from .diskmeasure import measure
        from .doctor import measure_nvme_read_rate
        return cls(runner=Runner(), http=Http(), is_tty=is_tty, tty_prompt=None if is_tty else _tty_prompt(),
                   disk_measure=measure, nvme_read_measure=measure_nvme_read_rate, fs_usage=_fs_usage)
