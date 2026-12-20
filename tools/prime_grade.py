"""Deterministic final-answer checks. Only code tasks execute, inside a Linux sandbox."""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def answer(text, kind):
    text = text.strip()
    token = "[0-9]{1,3}" if kind == "math" else "[a-dA-D]"
    value = rf"(?P<value>{token})"
    if kind == "mcq":
        value = rf"(?P<paren>\()?{value}(?(paren)\))"
    label = r"(?i:(?<![\w-])(?:final[ \t]+)?answer[ \t]*:)"
    lead = r"(?:^|\n)[ \t]*+(?:(?i:therefore|thus|hence|so)[,.]?[ \t]++)?"
    box = r"\\boxed\s*\{"
    # A bare answer must stand alone. Worked solutions need a single final marker.
    if len(re.findall(box, text)) > 1 or len(re.findall(label, text)) > 1:
        return None
    if re.search(box, text):
        value = rf"{box}\s*{value}\s*\}}"
        prefix = lead + rf"(?:{label}|(?i:(?:the )?(?:final )?answer is))?[ \t]*+"
        delimiters = [("$", "$"), ("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("", "")]
        for left, right in delimiters:
            gap = r"\s*+" if left else r"[ \t]*+"
            pattern = prefix + re.escape(left) + gap + value + r"\.?\s*+" + re.escape(right) + r"\.?\Z"
            if match := re.search(pattern, text):
                break
        if match and re.search(label, text[: match.start()]):
            return None
    elif re.search(label, text):
        match = re.search(lead + rf"{label}\s*{value}\.?\s*\Z", text)
    else:
        match = re.fullmatch(rf"{value}\.?", text.strip())
    if not match:
        return None
    result = match["value"]
    return result.zfill(3) if kind == "math" else result.upper()


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def same(a, b):
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if type(b) is float:
        return type(a) in (int, float) and a == b
    return type(a) is type(b) and a == b


def matches(name, args, expected):
    if name not in expected or not isinstance(args, dict):
        return False
    choices = expected[name]
    # BFCL uses an empty string in the key for *omission*, not a literal argument.
    return args.keys() <= choices.keys() and all(
        any(same(args[k], v) for v in options if v != "") if k in args else "" in options
        for k, options in choices.items()
    )


def parallel(calls, gold):
    if not isinstance(calls, list) or not gold or len(calls) != len(gold):
        return False
    # Track all feasible assignments. A greedy match can consume the only
    # valid slot for a later call. The reviewed panel has at most four calls.
    remaining = {frozenset(range(len(gold)))}
    for call in calls:
        try:
            if call["type"] != "function":
                return False
            fn = call["function"]
            args = json.loads(fn["arguments"], object_pairs_hook=unique)
            remaining = {
                slots - {i} for slots in remaining for i in slots if matches(fn["name"], args, gold[i])
            }
        except (KeyError, TypeError, ValueError, RecursionError):
            return False
    return bool(remaining)


# Trusted bootstrap inside the namespace. No host process runs the submitted
# source. Fail closed before the ready marker if any limit or filter fails.
LAUNCHER = r"""
import ctypes as c
import os, random, resource, sys
from resource import setrlimit

setrlimit(resource.RLIMIT_CPU,(2,2))
setrlimit(resource.RLIMIT_AS,(512<<20,512<<20))
setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
setrlimit(resource.RLIMIT_CORE,(0,0))
setrlimit(resource.RLIMIT_NOFILE,(32,32))
random.seed(0)
lib=c.CDLL('libseccomp.so.2')
lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0))  # SCMP_ACT_KILL_THREAD; no thread creation allowed
if not ctx:
    raise RuntimeError('seccomp_init')
for name in '''read write close fstat newfstatat statx lseek pread64 fcntl ioctl
    openat access readlink readlinkat getdents64 getcwd mmap munmap mremap mprotect
    madvise brk rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack futex
    getpid gettid getuid geteuid getgid getegid uname sysinfo sched_getaffinity
    clock_gettime clock_nanosleep nanosleep gettimeofday getrusage getrandom
    prlimit64 exit exit_group'''.split():
    nr=lib.seccomp_syscall_resolve_name(name.encode())
    if nr >= 0 and lib.seccomp_rule_add(ctx,0x7fff0000,nr,0):
        raise RuntimeError(name)
if lib.seccomp_load(ctx):
    raise RuntimeError('seccomp_load')
os.write(2,b'READY\n')
os.close(2)
source=sys.argv.pop()
sys.argv=['solution.py']
exec(compile(source,'solution.py','exec'),{'__name__':'__main__','__file__':'solution.py'})
"""


def case(source, stdin, expected, timeout=4):
    # Read-only runtime, empty root, no home, proc, devices or host environment.
    # The filter additionally forbids networking, subprocesses and further exec.
    runtime = Path(sys.base_prefix)
    python = (runtime / "bin" / "python3").resolve()
    command = [
        "bwrap",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--setenv",
        "PYTHONHASHSEED",
        "0",
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib",
        "/lib64",
    ]
    if runtime != Path("/usr"):
        command.extend(["--ro-bind", str(runtime / "lib"), str(runtime / "lib")])
    command.extend(
        [
            "--ro-bind",
            str(python),
            str(python),
            "--remount-ro",
            "/",
            str(python),
            "-BPSs",
            "-c",
            LAUNCHER,
            source,
        ]
    )
    with tempfile.TemporaryFile() as output:
        try:
            proc = subprocess.run(
                command,
                input=(stdin.rstrip("\r\n") + "\n").encode(),
                stdout=output,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        if not proc.stderr.startswith(b"READY\n"):
            raise RuntimeError("Sandbox setup failed. Check bubblewrap, user namespaces and libseccomp.")
        output.seek(0)
        return proc.returncode == 0 and output.read().strip() == expected.strip().encode()


def verify(task, receipt):
    kind, gold = task["kind"], task["gold"]
    calls = receipt.get("tool_calls")
    if kind == "tool":
        return receipt["finish_reason"] == "tool_calls" and parallel(calls, gold)
    if receipt["finish_reason"] != "stop" or calls:
        return False
    text = receipt["content"] or ""
    if kind in ("math", "mcq"):
        return answer(text, kind) == gold
    if kind != "code":
        raise ValueError(f"Unknown task kind: {kind}")
    blocks = re.findall(r"^```([^\r\n]*)\r?\n(.*?)^```[ \t]*\r?$", text, re.MULTILINE | re.DOTALL)
    if len(blocks) != 1 or not re.fullmatch(r"(?:python3?|py)?[ \t]*", blocks[0][0], re.IGNORECASE):
        return False
    code = blocks[0][1]
    if "\0" in code or len(code.encode()) > 96 * 1024:
        return False
    return all(case(code, t["input"], t["output"]) for t in gold)
