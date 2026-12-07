"""Keeps a bounded sample of the recorded calls (see record_metrics_mirror.py): one call of each counter function and
four of each other function per test (forty for the files that test metrics.py directly)."""

import json, collections, sys
SIDE = ("test_backend_paths", "test_serve_regressions", "test_batch_backend", "test_state_disk", "test_batch_scheduler",
        "test_backend.py", "test_server_hardening", "test_tool_pass", "test_client_error_log", "test_session_replay",
        "test_sched_l2", "test_hy4_format", "test_structured")
DIRECT = ("test_turn_log", "test_turn_fields", "test_turn_stats", "test_draft_stats", "test_prefix_marks")
counters = {"note_token", "count_token", "count_pass", "add_chunk", "client_request_id"}
keep, n = [], collections.Counter()
for line in open(sys.argv[1]):
    d = json.loads(line)
    lim = 1 if d["fn"] in counters else 4
    if any(x in d["test"] for x in SIDE): lim = 1
    if any(x in d["test"] for x in DIRECT) and d["fn"] not in counters and len(line) < 1500: lim = 40
    if len(line) > 4000: continue
    k = (d["test"], d["fn"])
    if n[k] >= lim: continue
    n[k] += 1
    d["test"] = d["test"].replace("server/tests/", "")
    keep.append(json.dumps(d, separators=(",", ":")))
open(sys.argv[2], "w").write("\n".join(keep) + "\n")
print(len(keep), sum(len(x) for x in keep))
c = collections.Counter(json.loads(x)["test"].split("::")[0] for x in keep)
print(c)
print(len(set(json.loads(x)["test"] for x in keep)))

