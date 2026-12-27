"""CPU-only protocol fixture. It has no tokenizer or device state."""
import hashlib
import json
import os
import struct
import sys
import time

# FAKE_ADMISSION_REFUSED=1: a refusal before the ready event, with the real protocol and exit status.
if os.environ.get("FAKE_ADMISSION_REFUSED") == "1":
    print(json.dumps({"event": "admission_refused", "error": "batch memory does not fit: fake layout"}), flush=True)
    sys.exit(4)

# FAKE_PREFILL_ROWS selects the reported chunk size; prompts shorter than it finish in one command.
rows = int(os.environ.get("FAKE_PREFILL_ROWS", "4096"))
# FAKE_SLOT_CONTEXTS selects slot classes; opens use the engine's smallest-fitting-free-slot rule.
contexts = [int(value) for value in os.environ.get("FAKE_SLOT_CONTEXTS", "128,128").split(",")]
# FAKE_STATE_DISK=1: the disk tier (engine/runtime/state_disk.h). FAKE_DISK_FILE holds the prompts that a stopping engine
# wrote; a stage command reads the longest one that a new prompt extends (FAKE_STAGE_READS polls), and the open
# restores it. End of input writes every finished prompt, after FAKE_FLUSH_DELAY seconds.
state_disk = os.environ.get("FAKE_STATE_DISK") == "1"
# A tier engine keeps running after SIGTERM and SIGINT until its flush ends (engine/serve/state_stop.h KeepRunningOnTerm).
if os.environ.get("FAKE_IGNORE_TERM") == "1":
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
disk_file = os.environ.get("FAKE_DISK_FILE")
# FAKE_PID_FILE: the engine writes its process ID there (a test watches or stops the engine itself).
if os.environ.get("FAKE_PID_FILE"):
    with open(os.environ["FAKE_PID_FILE"], "w") as pid_file: pid_file.write(str(os.getpid()))
ready = dict(event="ready", context=contexts[0], streams=len(contexts), prefill_rows=rows, slot_contexts=contexts,
             protocol="batch-v1", prefill_interleave=True, cache_tail=True, model=dict(arch="qwen4_exp", vocab=248320, eos=248044, layers=48, hidden=2560))
if state_disk: ready["state_disk"] = True
# FAKE_APPEND=1: the engine holds a request at pause_at and takes op append. FAKE_APPEND=refuse refuses each append that
# has a request (the request stays held).
append_mode = os.environ.get("FAKE_APPEND", "")
if append_mode: ready["append"] = True
# FAKE_FORK=1: an open with fork_from copies a request that just ended its prompt, so its prefill runs no row.
# FAKE_FORK=cold takes the field and opens an ordinary request.
fork_mode = os.environ.get("FAKE_FORK", "")
if fork_mode: ready["fork"] = True
if os.environ.get("FAKE_QWEN4_PRO") == "1":
    ready["model"].update(arch="qwen4_moe", layers=40, hidden=2048)
    ready.update(fork_route_jitter=True, confidence=1, think_moe_top_k_max=32, output_sampling=1, tool_sampling=1, constraint=1)
# FAKE_FIT=STEP (cache, streams or context): the engine's start-time memory fit changed the layout (memory stage 2,
# engine/serve/batched_serve.h BatchFitJson). The requested values come from the arguments; FAKE_SLOT_CONTEXTS is the
# fitted layout and FAKE_FIT_CACHE_MIB the fitted cache budget. FAKE_FIT_REQUESTED=JSON replaces the requested object.
# FAKE_ARGV_LOG=FILE: the engine writes its arguments there (the server's engine command line).
if os.environ.get("FAKE_ARGV_LOG"):
    with open(os.environ["FAKE_ARGV_LOG"], "w") as argv_log: json.dump(sys.argv[1:], argv_log)
if os.environ.get("FAKE_FIT"):
    def argument(name, default):
        return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    requested = dict(streams=argument("--streams", 1), context=argument("--ctx", 32768),
                     cache_mib=argument("--conversation-cache-mib", 0))
    if os.environ.get("FAKE_FIT_REQUESTED"): requested = json.loads(os.environ["FAKE_FIT_REQUESTED"])
    ready["fit"] = dict(step=os.environ["FAKE_FIT"], requested=requested,
                        cache_mib=int(os.environ.get("FAKE_FIT_CACHE_MIB", requested["cache_mib"])),
                        free_bytes=70 << 30, need_bytes=80 << 30)
# FAKE_ABLATE_REQUEST=1: the engine was started in request mode (CRUCIBLE_ABLATE_MODE=request).
if os.environ.get("FAKE_ABLATE_REQUEST") == "1": ready["ablate_request"] = 1
if os.environ.get("FAKE_OUTPUT_SAMPLING") == "1": ready["output_sampling"] = 1
line_limit = int(os.environ.get("FAKE_LINE_LIMIT", "0"))
# As engine/serve/serve_line.h: the engine reports its line limit. FAKE_NO_LINE_BYTES=1 copies an older engine.
if line_limit and os.environ.get("FAKE_NO_LINE_BYTES") != "1": ready["line_bytes"] = line_limit
# FAKE_PING=1: the engine takes op ping (ready names "ping": true) and answers it with one batch_end. FAKE_PING_REPLY=wrong
# answers with a boundary of another op (the server must treat it as a protocol error).
ping = os.environ.get("FAKE_PING") == "1"
if ping: ready["ping"] = True
# FAKE_LOAD_SECONDS: the engine loads this long before it sends the ready event (a cold model load).
time.sleep(float(os.environ.get("FAKE_LOAD_SECONDS", "0")))
print(json.dumps(ready), flush=True)
# FAKE_EXIT_AFTER_READY=S: the engine exits with code 1 S seconds after the ready event (a crash loop).
if os.environ.get("FAKE_EXIT_AFTER_READY"):
    time.sleep(float(os.environ["FAKE_EXIT_AFTER_READY"]))
    sys.exit(1)
# FAKE_COMMAND_SECONDS: each command takes this long (a long prefill chunk); a ping and a stage command do not.
command_seconds = float(os.environ.get("FAKE_COMMAND_SECONDS", "0"))
# FAKE_STAGE_FULL=1: the state disk is full: a stage reply names reason "full" (nothing is read) and the flush at the end
# of input writes nothing. Needs FAKE_STATE_DISK=1.
stage_full = os.environ.get("FAKE_STAGE_FULL") == "1"
read_gate = os.environ.get("FAKE_READ_UNTIL_FILE")
disk = json.load(open(disk_file)) if state_disk and disk_file and os.path.exists(disk_file) else []
stage_polls = {}
pending_opens = {}
staged = {}
finished_prompts = []
active = {}
prompts = {}
log = os.environ.get("FAKE_OPEN_LOG")
generation = 0
cache = set()
cache_enabled = os.environ.get("FAKE_CACHE") == "1"
# FAKE_CHECKPOINTS=1: each slot keeps its last prompt's end state (engine/runtime/slot_checkpoints.h). An open takes a free slot
# whose end state its prompt repeats, and resumes there; any later open on that slot replaces the state.
checkpoints = os.environ.get("FAKE_CHECKPOINTS") == "1"
# FAKE_END_RESUME=1 (re-send fix A): a prompt equal to a slot's end state resumes the whole prompt;
# its prefill command runs no row and publishes the first token.
end_resume = os.environ.get("FAKE_END_RESUME") == "1"
ends = {}
command_log = os.environ.get("FAKE_COMMAND_LOG")
# FAKE_TIERS=1: saved points for the TTFT tail and start
# tests. A prompt whose prefill ends saves three points on its slot: End (the prompt), Pre
# (the prompt less its last token) and the block (its first cache_prefix_tokens IDs). A close in prefill keeps no point
# (as engine/serve/batch_session.h Close for a cold prefill). An open takes the free slot whose last End the prompt extends, else the slot opened least
# recently, and resumes at the longest point that the prompt repeats (one row or more is left to prefill). An open that
# leaves the slot's last End is a handover: the points of that slot go to the host. End of input writes every point to
# FAKE_TIER_FILE, and a start reads them. Switches: FAKE_LOSE_HANDOVER=1 drops the slot's points at a handover,
# FAKE_LOSE_RESTART=1 writes no point at the end, FAKE_TAIL_ONLY=1 ignores a point that a later point extends.
# With FAKE_STATE_DISK=1 too, a point read at the start is on the disk: an open uses it only after a stage command reads
# it, and a read takes FAKE_READ_DELAY_S seconds from its first stage command (a slow read: order L15).
tiers = os.environ.get("FAKE_TIERS") == "1"
tier_file = os.environ.get("FAKE_TIER_FILE")
lose_handover = os.environ.get("FAKE_LOSE_HANDOVER") == "1"
tier_reads = tiers and state_disk
read_delay = float(os.environ.get("FAKE_READ_DELAY_S", "0"))
read_started = {}  # prompt key -> monotonic time of its first stage command
lose_restart = os.environ.get("FAKE_LOSE_RESTART") == "1"
tail_only = os.environ.get("FAKE_TAIL_ONLY") == "1"
points = {}       # IDs tuple -> dict(loc=slot index, "host" or "disk", below=True when a later point extends it)
last_end = {}     # slot -> the End point of its last finished prompt
last_open = {}    # slot -> the open serial of its last open


def save_point(ids, loc):
    if not ids: return
    for other, record in points.items():
        if len(other) < len(ids) and ids[:len(other)] == other: record["below"] = True
    record = points.get(ids)
    if record is None:
        points[ids] = dict(loc=loc, below=any(len(other) > len(ids) and other[:len(ids)] == ids for other in points))
    elif isinstance(record["loc"], int):
        record["loc"] = loc  # a host or disk copy stays where it is


def tier_stage(ids):
    """(state, tokens) of a stage command in FAKE_TIERS mode: the longest disk point that the prompt extends."""
    key = tuple(ids)
    best = max((len(point) for point, record in points.items()
                if record["loc"] == "disk" and len(point) < len(key) and key[:len(point)] == point), default=0)
    if not best: return "none", 0
    started = read_started.setdefault(key, time.monotonic())
    if time.monotonic() - started < read_delay: return "reading", best
    staged[key] = best
    return "ready", best


def prompt_end(state):
    """FAKE_TIERS: the prompt's prefill ended; its points are saved on its slot."""
    ids = tuple(state["request"]["ids"])
    prefix = state["request"].get("cache_prefix_tokens", 0)
    for point in (ids[:prefix] if prefix else (), ids[:-1], ids): save_point(point, state["slot"])
    last_end[state["slot"]] = ids


def tier_open(ids, free):
    """(slot, cached tokens, slot resume) of an open in FAKE_TIERS mode."""
    key = tuple(ids)
    extends = lambda point: len(point) < len(key) and key[:len(point)] == point
    own = [slot for slot in free if slot in last_end and extends(last_end[slot])]
    slot = own[0] if own else min(free, key=lambda index: (last_open.get(index, -1), index))
    if not own and slot in last_end:
        for point in [point for point, record in points.items() if record["loc"] == slot]:
            if lose_handover: del points[point]
            else: points[point]["loc"] = "host"
        del last_end[slot]
    cached = max((len(point) for point, record in points.items() if extends(point) and not (tail_only and record["below"])
                  and not (tier_reads and record["loc"] == "disk")), default=0)
    return slot, cached, bool(own)


if tiers and tier_file and os.path.exists(tier_file):
    for saved in json.load(open(tier_file)): save_point(tuple(saved), "disk")
rejection_mode = os.environ.get("FAKE_REJECTION_MODE", "safe")
error_op = os.environ.get("FAKE_ERROR_OP", "open")
pixel_log = os.environ.get("FAKE_PIXEL_LOG")
SLICES_PER_IMAGE = 3

def pixels_ok(image):
    """As the engine: the file holds height * width * 3 bytes whose digest matches."""
    try:
        with open(image["path"], "rb") as file: data = file.read()
    except OSError:
        return False
    shape = struct.pack("<II", image["height"], image["width"])
    return hashlib.sha256(shape + data).hexdigest() == image["digest"]


def log_pixels(ok):
    if pixel_log:
        with open(pixel_log, "a") as file: file.write(("ok" if ok else "bad") + "\n")


# FAKE_LIVE_DRAFTS=1: as engine/serve/batch_session.h BatchStepDraftFields, the first token event of a speculative
# step carries the request's cumulative counters. A spec_step proposes 3 and accepts 2; a verify_step proposes 2 and
# accepts 1.
live_drafts = os.environ.get("FAKE_LIVE_DRAFTS") == "1"


def step_counts(state, proposed, accepted):
    counts = state.setdefault("live", [0, 0, 0])
    counts[0] += proposed; counts[1] += accepted; counts[2] += 1
    return dict(zip(("draft_proposed", "draft_accepted", "spec_steps"), counts)) if live_drafts else {}


# FAKE_DEAD_END=T: a request whose prompt ends on token T has no legal token once FAKE_DEAD_END_AFTER (default 1) of
# its tokens are out, in a command of kind FAKE_DEAD_END_OP (step, verify_step, spec_step, prefill or part, the
# decode pass of an interleaved prefill; default any). As engine/serve/batch_session.h EndDeadEnd: one recoverable
# error event in place of the next token, no done event, and the slot is free; the peers of the command go on.
DEAD_END = "constraint_dead_end: the grammar has no legal token"
dead_token = int(os.environ.get("FAKE_DEAD_END", "-1"))
dead_after = int(os.environ.get("FAKE_DEAD_END_AFTER", "1"))
dead_op = os.environ.get("FAKE_DEAD_END_OP", "")
# FAKE_DEAD_END_MODE sends the dead end outside the protocol: "output-after" (a token of the request after its error),
# "generation" (a stale slot generation).
dead_mode = os.environ.get("FAKE_DEAD_END_MODE", "")


def dead_end(id, state, where):
    """The events of a request that reached its dead end (FAKE_DEAD_END) in a command of kind `where`, else None."""
    if state["request"]["ids"][-1] != dead_token or state["count"] < dead_after or dead_op not in ("", where):
        return None
    del active[id]
    generation = state["generation"] + (dead_mode == "generation")
    failed = [dict(event="error", request_id=id, slot_generation=generation, error=DEAD_END, recoverable=True)]
    if dead_mode == "output-after":
        failed.append(dict(event="token", request_id=id, slot_generation=state["generation"], id=state["token"] + 1))
    return failed


def end_events(id, state):
    """The events that end the passes of a request after a token: done at max_tokens, held at pause_at."""
    if state["count"] == state["request"]["max_tokens"]:
        del active[id]
        return [done_event(id, state)]
    if state["count"] == state["request"].get("pause_at"):
        state["held"] = True
        return [dict(event="held", request_id=id, slot_generation=state["generation"])]
    return []


def append_tokens(command):
    """Op append: lift the pause, or continue the slot with a longer token list."""
    id = command["request_id"]
    state = active[id]
    assert state.pop("held"), "append of a request that is not held"
    if "request" not in command:
        del state["request"]["pause_at"]
        return []
    if append_mode == "refuse":
        state["held"] = True
        return [dict(event="error", request_id=id, slot_generation=state["generation"], recoverable=True,
                     error="kv_pool_busy: unified KV pool active pages full")]
    request = command["request"]
    ids = state["request"]["ids"] + state["output"]
    assert len(request["ids"]) > len(ids) and request["ids"][:len(ids)] == ids, "append does not extend the slot"
    prompts[id] = request["ids"]
    state.update(request=request, token=request["ids"][-1], count=0, cursor=len(ids) - 1, cached=len(ids) - 1, output=[])
    return [dict(event="opened", request_id=id, slot_generation=state["generation"], slot_context=contexts[state["slot"]],
                 cached_tokens=len(ids) - 1)]


# FAKE_LOOP=HEAD:PERIOD: after HEAD tokens, each request writes the same PERIOD token IDs again and again.
loop_head, loop_period = (int(part) for part in os.environ.get("FAKE_LOOP", "0:0").split(":"))


def next_token(id, state):
    assert not state.get("held"), "a pass of a held request"
    state["token"] += 1
    in_loop = state["count"] - loop_head
    if loop_period and in_loop >= loop_period and in_loop % loop_period == 0:
        state["token"] -= loop_period
    state["count"] += 1
    state["output"].append(state["token"])
    event = dict(event="token", request_id=id, slot_generation=state["generation"], id=state["token"])
    if state["request"].get("crucible_confidence"):
        event["tok_conf"] = state["request"]["think_moe_top_k"] / 2
    return event


def done_event(id, state):
    if state_disk: finished_prompts.append(list(state["request"]["ids"]))
    event = dict(event="done", request_id=id, slot_generation=state["generation"],
                 prompt_tokens=len(state["request"]["ids"]), completion_tokens=state["count"],
                 finish_reason="length", prefill_seconds=0, decode_seconds=0)
    if os.environ.get("FAKE_DRAFT_STATS") == "1" and state["request"]["spec"] > 0 and state["request"]["max_tokens"] > 1:
        # As engine/serve/batch_session.h BatchDraftFields: a speculative request's counters, fixed numbers here.
        event.update(draft_proposed=40, draft_accepted=22, spec_steps=11, draft_passes=14, draft_ms=21.5,
                     draft_pos_proposed=[11, 9, 7, 5, 4, 2, 2], draft_pos_tested=[11, 9, 6, 4, 2, 1, 0],
                     draft_pos_accepted=[9, 6, 4, 2, 1, 0, 0], draft_len_hist=[0, 2, 2, 2, 1, 2, 0, 2])
        if state["request"].get("draft_detail") == 1:  # per-token counters, equal to the position arrays above: 71 is missed for 99
            event.update(draft_tally=[[70, 1, 11, 9], [71, 2, 9, 6], [72, 3, 6, 4], [73, 4, 4, 2], [74, 5, 2, 1], [75, 6, 1, 0]], draft_miss=[[71, 2, 99, 2]], draft_detail_cut=0,
                         draft_lookup_rounds=0)
    if live_drafts and "live" in state:
        # The done event's three counters equal the last step's (one counter set in the engine).
        event.update(zip(("draft_proposed", "draft_accepted", "spec_steps"), state["live"]))
    if tiers:
        event.update(cached_tokens=state["cached"], prefill_tokens=len(state["request"]["ids"]) - state["cached"])
        if state.get("slot_resume"): event["slot_resume"] = True
    if cache_enabled:
        # This fixture checks metadata transport, not device snapshot exactness.
        event.update(cached_tokens=state["cached"], cache_class="shared")
        if state["request"].get("cache_control") != "bypass": cache.add(state["cache_key"])
    return event


for line in sys.stdin:
    if '"pd_' in line and json.loads(line).get("op") in ("pd_reserve", "pd_cancel"):
        op = json.loads(line)["op"]
        if op == "pd_reserve":
            print(json.dumps(dict(event="pd_capacity", accepted=True)), flush=True)
        print(json.dumps(dict(event="batch_end", op=op)), flush=True)
        continue
    if ping and json.loads(line).get("op") == "ping":
        if command_log:
            with open(command_log, "a") as file: file.write(json.dumps(dict(op="ping")) + "\n")
        wrong = os.environ.get("FAKE_PING_REPLY") == "wrong"
        print(json.dumps(dict(event="batch_end", op="step" if wrong else "ping")), flush=True)
        continue
    if state_disk and json.loads(line).get("op") == "stage":
        if command_log:
            # The request itself as well: a stage reads a state for this key.
            request = json.loads(line)["request"]
            with open(command_log, "a") as file: file.write(json.dumps(dict(op="stage", n=len(request["ids"]),
                                                                           request=request)) + "\n")
        ids = json.loads(line)["request"]["ids"]
        if tiers:
            state, tokens = tier_stage(ids)
            print(json.dumps(dict(event="staged", state=state, tokens=tokens)), flush=True)
            print(json.dumps(dict(event="batch_end", op="stage")), flush=True)
            continue
        best = max((saved for saved in disk if len(saved) < len(ids) and ids[:len(saved)] == saved), key=len, default=None)
        key = tuple(ids)
        stage_polls[key] = stage_polls.get(key, 0) + 1
        if stage_full: best = None
        state = "none" if best is None else "reading" if stage_polls[key] <= int(os.environ.get("FAKE_STAGE_READS", "2")) else "ready"
        # FAKE_READ_UNTIL_FILE=PATH: a read stays "reading" until PATH exists (the test ends the read at its time).
        if state == "ready" and read_gate and not os.path.exists(read_gate): state = "reading"
        if state == "ready": staged[key] = len(best)
        # The ledger words of the engine (start plan B1a): the best disk state and what the read waits for.
        reply = dict(event="staged", state=state, tokens=len(best) if best else 0, best=len(best) if best else 0,
                     wait="reader" if state == "reading" else "none")
        if stage_full: reply["reason"] = "full"
        print(json.dumps(reply), flush=True)
        print(json.dumps(dict(event="batch_end", op="stage")), flush=True)
        continue
    if line_limit and len(line) - 1 > line_limit:
        # As engine/serve/batched_serve.h: the op is unknown, so the error is not recoverable.
        print(json.dumps(dict(event="error", error="request exceeds the serve JSON-line limit", recoverable=False)), flush=True)
        print(json.dumps(dict(event="batch_end", op="")), flush=True)
        continue
    command = json.loads(line)
    if command_log:
        with open(command_log, "a") as file: file.write(json.dumps(command) + "\n")
    time.sleep(float(os.environ.get("FAKE_DELAY", "0")) + command_seconds)
    op = command["op"]
    events = []
    cursor = None
    sliced = False  # an encoder slice names no prompt cursor, as the engine
    selected = command.get("request_ids", [command.get("request_id")])
    rejected = int(os.environ.get("FAKE_REJECT_TOKEN", "-1"))
    has_rejected = command["request"]["ids"][-1] == rejected if op == "open" else any(
        id in active and active[id]["request"]["ids"][-1] == rejected for id in selected)
    # FAKE_PENDING_TOKEN: an open whose prompt ends on this token is refused as constraint_pending (the grammar is
    # still compiling, engine/runtime/constraint_vocab.h ServeConstraintFactory) FAKE_PENDING_OPENS times, then opens.
    if op == "open" and command["request"]["ids"][-1] == int(os.environ.get("FAKE_PENDING_TOKEN", "-1")):
        key = tuple(command["request"]["ids"])
        pending_opens[key] = pending_opens.get(key, 0) + 1
        if pending_opens[key] <= int(os.environ.get("FAKE_PENDING_OPENS", "3")):
            print(json.dumps(dict(event="error", error="constraint_pending: the grammar is not compiled yet",
                                  recoverable=True)), flush=True)
            print(json.dumps(dict(event="batch_end", op=op)), flush=True)
            continue
    if op == error_op and has_rejected:
        error = dict(event="error", error=os.environ.get("FAKE_REJECT_TEXT", "fixture request rejected"))
        if rejection_mode != "missing-field":
            error["recoverable"] = False if rejection_mode == "unsafe" else 1 if rejection_mode == "integer-field" else True
        if rejection_mode == "opened-first":
            print(json.dumps(dict(event="opened", request_id=command["request_id"], slot_generation=1, slot_context=contexts[0])), flush=True)
        print(json.dumps(error), flush=True)
        if rejection_mode == "duplicate-error": print(json.dumps(error), flush=True)
        if rejection_mode == "missing-boundary": sys.exit(0)
        print(json.dumps(dict(event="batch_end", op="step" if rejection_mode == "wrong-boundary" else op)), flush=True)
        continue
    image_mode = os.environ.get("FAKE_IMAGE_ERROR_MODE", "")
    changed_id = command.get("request_id")
    changes = (changed_id in active and
               active[changed_id]["request"]["ids"][-1] == int(os.environ.get("FAKE_CHANGE_TOKEN", "-1")))
    if op == "spec_step" and image_mode == "op" and changes:
        # Out of protocol: a request error in a command other than prefill.
        state = active.pop(changed_id)
        print(json.dumps(dict(event="error", request_id=changed_id, slot_generation=state["generation"],
                              error="an image file does not match its digest", recoverable=True)), flush=True)
        print(json.dumps(dict(event="batch_end", op=op)), flush=True)
        continue
    # An End resume (FAKE_END_RESUME): the prefill command runs no row and names no cursor, as the engine.
    whole = op == "prefill" and command.get("request_id") in active and \
        active[command["request_id"]]["cursor"] == len(active[command["request_id"]]["request"]["ids"])
    # The engine runs no decode pass in a command that runs an encoder slice.
    slicing = op == "prefill" and changed_id in active and active[changed_id].get("slices")
    if op == "prefill" and command.get("request_ids") and not slicing:
        # Interleaved prefill: passes after layers 1..46 where (layer + 1 + every // 2) % every == 0, for a chunk
        # above 8 rows.
        state = active[command["request_id"]]
        chunk = min(rows, len(state["request"]["ids"]) - state["cursor"]) if rows else 8
        every = command["every"]
        passes = sum(1 for layer in range(1, 47) if (layer + 1 + every // 2) % every == 0) if chunk > 8 else 0
        live = list(command["request_ids"])
        for _ in range(passes):
            if not live: break
            part = []
            for id in list(live):
                decoder = active[id]
                if failed := dead_end(id, decoder, "part"):
                    part.extend(failed)
                    live.remove(id)
                    continue
                part.append(next_token(id, decoder))
                if ended := end_events(id, decoder):
                    part.extend(ended)
                    live.remove(id)
            for event in part: print(json.dumps(event), flush=True)
            if os.environ.get("FAKE_PART_MODE") != "missing-boundary":
                print(json.dumps(dict(event="batch_part", op="verify_step")), flush=True)
    if op == "open":
        generation += 1
        request = command["request"]
        prefix = request.get("cache_prefix_tokens", 0)
        key = tuple(request["ids"][:prefix])
        cached = prefix if cache_enabled and prefix and key in cache and request.get("cache_control") == "auto" else 0
        need = len(request["ids"]) + request["max_tokens"] - 1
        used = [state["slot"] for state in active.values()]
        free = [slot for slot, size in enumerate(contexts) if slot not in used and size >= need]
        if not free:
            print(json.dumps(dict(event="error", error="no free sequence slot holds this request")), flush=True)
            print(json.dumps(dict(event="batch_end", op=op)), flush=True)
            continue
        repeats = lambda index: index in ends and (len(ends[index]) <= len(request["ids"]) if end_resume else
                                                   len(ends[index]) < len(request["ids"])) and \
            request["ids"][:len(ends[index])] == ends[index]
        slot = min(free, key=lambda index: (contexts[index], not (checkpoints and repeats(index)), index))
        resumed = False
        if tiers:
            slot, cached, resumed = tier_open(request["ids"], free)
            last_open[slot] = generation
        if checkpoints:
            cached = len(ends[slot]) if repeats(slot) else 0
            ends[slot] = list(request["ids"])
        if state_disk: cached = max(cached, staged.pop(tuple(request["ids"]), 0))
        if "fork_from" in command or "fork_children" in command:
            assert fork_mode, "a fork field for an engine that has no fork"
        if "fork_from" in command:
            donor = active[command["fork_from"]]
            assert donor["count"] == 1 and donor["request"]["ids"] == request["ids"], "the donor left its prompt end"
            if fork_mode == "1": cached = len(request["ids"])
        if log:
            with open(log, "a") as file: file.write(f"{command['request_id']} {contexts[slot]}\n")
        prompts[command["request_id"]] = request["ids"]
        images = request.get("images", [])
        active[command["request_id"]] = dict(request=request, token=request["ids"][-1], count=0, generation=generation, output=[],
                                             cursor=cached, slot=slot, cached=cached, cache_key=key,
                                             slices=SLICES_PER_IMAGE * len(images), slot_resume=resumed)
        opened = dict(event="opened", request_id=command["request_id"], slot_generation=generation,
                      slot_context=contexts[slot], cached_tokens=cached)
        if "fork_from" in command and fork_mode == "1": opened["forked"] = True
        if images: opened["vision_slices"] = SLICES_PER_IMAGE * len(images)
        events.append(opened)
    elif op == "append":
        events.extend(append_tokens(command))
    elif op == "spec_step":
        # A fixed window of three tokens, cut at max_tokens, stands in for draft and verify.
        id = command["request_id"]
        state = active[id]
        counts = step_counts(state, 3, 2)
        for _ in range(3):
            if failed := dead_end(id, state, op):
                events.extend(failed)
                break
            events.append(next_token(id, state) | counts)
            counts = {}
            if ended := end_events(id, state):
                events.extend(ended)
                break
    elif op == "close":
        del active[command["request_id"]]
    elif op == "prefill" and active[command["request_id"]]["slices"]:
        # One encoder slice; the first slice of each image reads its file, as the engine does.
        state = active[command["request_id"]]
        images = state["request"]["images"]
        done = SLICES_PER_IMAGE * len(images) - state["slices"]
        image = images[done // SLICES_PER_IMAGE]
        if done % SLICES_PER_IMAGE == 0 and state["request"]["ids"][-1] == int(os.environ.get("FAKE_CHANGE_TOKEN", "-1")):
            with open(image["path"], "ab") as file: file.write(b"x")  # the file changes after the open
        ok = pixels_ok(image) if done % SLICES_PER_IMAGE == 0 else True
        if done % SLICES_PER_IMAGE == 0: log_pixels(ok)
        if not ok:
            # As the engine: the request ends with its own error before any device work; the session continues.
            # FAKE_IMAGE_ERROR_MODE sends it outside that contract: another request ID or generation, or after
            # (or inside) a decode pass of the command's decoders.
            error = dict(event="error", request_id=command["request_id"] + 1000 * (image_mode == "id"),
                         slot_generation=state["generation"] + (image_mode == "generation"),
                         error="an image file is not a regular file of height * width * 3 bytes", recoverable=True)
            if image_mode in ("part-before", "part-inside") and command.get("request_ids"):
                for id in command["request_ids"]:
                    decoder = active[id]
                    decoder["token"] += 1
                    decoder["count"] += 1
                    print(json.dumps(dict(event="token", request_id=id, slot_generation=decoder["generation"],
                                          id=decoder["token"])), flush=True)
                if image_mode == "part-inside": print(json.dumps(error), flush=True)
                print(json.dumps(dict(event="batch_part", op="verify_step")), flush=True)
                if image_mode == "part-before": print(json.dumps(error), flush=True)
            else:
                events.append(error)
            del active[command["request_id"]]
        else:
            state["slices"] -= 1
        sliced = True
    elif op == "prefill" and rows and active[command["request_id"]]["cursor"] + rows < len(active[command["request_id"]]["request"]["ids"]):
        active[command["request_id"]]["cursor"] += rows
        cursor = active[command["request_id"]]["cursor"]
    else:
        ids = command["request_ids"] if op in ("step", "verify_step") else [command["request_id"]]
        if tiers and op == "prefill": prompt_end(active[command["request_id"]])
        for id in ids:
            state = active[id]
            # A verify step stands in for one accepted draft: speculative requests publish two tokens.
            speculative = op == "verify_step" and state["request"]["spec"] > 0 and state["request"]["max_tokens"] > 1
            counts = step_counts(state, 2, 1) if speculative else {}
            for _ in range(2 if speculative else 1):
                if failed := dead_end(id, state, op):
                    events.extend(failed)
                    break
                events.append(next_token(id, state) | counts)
                counts = {}
                if ended := end_events(id, state):
                    events.extend(ended)
                    break
    for event in events: print(json.dumps(event), flush=True)
    boundary = dict(event="batch_end", op=op)
    # The engine names its prompt cursor after each prefill chunk (the final chunk ends the prompt).
    if op == "prefill" and os.environ.get("FAKE_NO_CURSOR") != "1" and not sliced and not whole:
        boundary["cursor"] = cursor if cursor is not None else len(prompts[command["request_id"]])
    print(json.dumps(boundary), flush=True)
    # FAKE_SETTLE_ERROR=1: the prompt end after a first token fails (engine/serve/batched_serve.h): one error
    # event after the boundary, then the engine stops.
    if os.environ.get("FAKE_SETTLE_ERROR") == "1" and op == "prefill" and any(e["event"] == "token" for e in events):
        print(json.dumps(dict(event="error", error="prompt end failed: fixture", recoverable=False)), flush=True)
        sys.exit(1)
if tiers and tier_file and not lose_restart:
    with open(tier_file, "w") as file: json.dump([list(point) for point in points], file)
if state_disk and disk_file:
    time.sleep(float(os.environ.get("FAKE_FLUSH_DELAY", "0")))
    if stage_full:
        print("fake engine: state flush refused: full", file=sys.stderr, flush=True)
    else:
        with open(disk_file, "w") as file: json.dump(disk + finished_prompts, file)
