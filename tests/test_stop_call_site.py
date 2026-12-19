"""The group-signal path of a tier engine at its call site (engine/serve/batched_serve.h BatchedServeLoop and
TryBatchedServeCommand, review stop-fit L4).

tests/state_stop_test.cpp runs the pieces in real processes: KeepRunningOnTerm keeps the engine alive on SIGINT and
SIGTERM, and a ServeLineReader then ends an open input after the stop wait, so the flush runs. The server tests use the
fake engine (server/tests/test_stop_signals.py). The call site is GPU code that no CPU test can build, so this test
checks that the CLI uses those pieces in the order that the C++ test runs them:
1. the rule goes on only with the disk tier and in the CLI (an in-process host owns its signals), before the ready
   event (a group signal after "ready" does not kill it);
2. the command loop reads a ServeLineReader (the reader that asks the stop hook), not std::cin;
3. after the loop, the flush runs with kStateFlushSeconds (BatchedServeLoop::Finish), and no return comes between the
   loop end and the flush.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine/serve/batched_serve.h"
LOOP_SOURCE = ROOT / "engine/serve/batch_serve_loop.h"


def batched_serve_body(text):
    """The loop class and the CLI wrapper."""
    start = text.index("class BatchedServeLoop {")
    end = text.index("\n}\n", text.index("inline std::optional<int> TryBatchedServeCommand(", start))
    return text[start:end]


def run_lines_body(text):
    start = text.index("bool RunServeLines(")
    return text[start:text.index("\n}\n", start)]


def stop_path_faults(body, run_lines):
    """The faults of the stop path (an empty list when it is correct)."""
    faults = []
    disk = re.search(
        r"const bool disk = \(cache && cache->DiskOn\(\)\) \|\|\s*"
        r"\(engine\.PagedKvController\(\) && engine\.PagedKvController\(\)->SpillStore\(\) != nullptr\);",
        body,
    )
    rule = re.search(r"^\s*if \(disk && cli\) KeepRunningOnTerm\(\);$", body, re.M)
    ready = body.find("out_.Line(crucible::BatchReadyLine(ready));")
    cli = re.search(r"BatchedServeLoop::Start\(argv\[2\], args, out, true, loop\)", body)
    reader = re.search(r"crucible::ServeLineReader reader\(0, ", body)
    loop = re.search(r"^\s*if \(!crucible::RunServeLines\(reader, \*loop\)\) return 1;$", body, re.M)
    finish = re.search(r"^\s*loop->Finish\(\);$", body, re.M)
    flush = re.search(r"^\s*if \(cache_\) cache_->FlushToDisk\(kStateFlushSeconds, ", body, re.M)
    if body.count("KeepRunningOnTerm()") != 1: faults.append("KeepRunningOnTerm is not called once")
    if not (disk and rule): faults.append("the rule is not on with the disk tier and the CLI only")
    if not cli: faults.append("the CLI does not start the loop with its process rules")
    if ready < 0: faults.append("no ready event")
    if rule and disk and not disk.end() <= rule.start(): faults.append("the rule comes before the disk test")
    if rule and ready >= 0 and not rule.end() < ready: faults.append("the rule comes after the ready event")
    if not reader: faults.append("the loop does not read a ServeLineReader")
    if "std::cin" in body or "std::cin" in run_lines: faults.append("the loop reads std::cin")
    if "while (reader.Next(line, oversized))" not in run_lines:
        faults.append("the command loop does not read the ServeLineReader")
    if not loop: faults.append("the CLI does not run the command loop")
    if not flush: faults.append("no flush with kStateFlushSeconds")
    if not finish: faults.append("the CLI does not finish the loop")
    if loop and finish:
        # Only comments may come between the end of the command loop and the flush.
        between = [line.strip() for line in body[loop.end():finish.start()].splitlines()]
        if any(line and not line.startswith("//") for line in between):
            faults.append("a statement comes between the command loop and the flush")
        if not loop.start() < finish.start(): faults.append("the flush comes before the command loop")
    return faults


def test_the_call_site_runs_the_stop_path_of_the_cpu_test():
    assert stop_path_faults(batched_serve_body(SOURCE.read_text()), run_lines_body(LOOP_SOURCE.read_text())) == []


def test_the_check_finds_each_fault():
    body = batched_serve_body(SOURCE.read_text())
    run_lines = run_lines_body(LOOP_SOURCE.read_text())
    rule = "  if (disk && cli) KeepRunningOnTerm();\n"
    finish = "    loop->Finish();\n"
    ready = "  out_.Line(crucible::BatchReadyLine(ready));\n"
    assert rule in body and finish in body and ready in body
    mutants = {
        "no rule": (body.replace(rule, ""), run_lines),
        "rule after the ready event": (body.replace(rule, "").replace(ready, ready + rule), run_lines),
        "rule without the disk tier": (body.replace(rule, "  if (cli) KeepRunningOnTerm();\n"), run_lines),
        "CLI without its process rules": (body.replace("Start(argv[2], args, out, true, loop)",
                                                       "Start(argv[2], args, out, false, loop)"), run_lines),
        "return before the flush": (body.replace(finish, "    return 0;\n" + finish), run_lines),
        "std::cin loop": (body, run_lines.replace("while (reader.Next(line, oversized))",
                                                  "while (std::getline(std::cin, line))")),
    }
    for name, (mutant, lines) in mutants.items():
        assert (mutant, lines) != (body, run_lines) and stop_path_faults(mutant, lines), name
