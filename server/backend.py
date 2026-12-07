"""One resident engine, one FIFO worker, and bounded client event queues."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from . import ablation, metrics, rope, structured
from .engine_messages import ENGINE_REJECTED, ProtocolError, AdmissionRefused
from . import hy4_format
from .api import LEGACY_MODEL, PENALTY_FIELDS, ApiError, ModelInfo, STOP_IDS
from .hosts import ALLOWED_HOSTS_ENV
from .request_id import CLIENT_REQUEST_ID_HEADER_ENV
from .sd_notify import ENV_NAMES as SERVICE_ENV_NAMES
from .pixel_files import PixelStore


# Sentinel distinguishing an omitted think_end_id (use model family default) from an explicit None (no think-end token).
UNSET_THINK_END = object()


def engine_penalties(request):
    """The penalty fields of an engine job: only the values that are not neutral, so the
    payload of a neutral request keeps its old bytes. A continuation job adds the client's prompt length."""
    fields = {name: getattr(request, name, neutral) for name, neutral in PENALTY_FIELDS.items()}
    fields = {name: value for name, value in fields.items() if value != PENALTY_FIELDS[name]}
    out = getattr(request, "output_sampling", None)
    has_penalty = bool(fields) or (out is not None and out.penalized())
    if has_penalty and getattr(request, "penalty_prompt", None) is not None:
        fields["penalty_prompt"] = request.penalty_prompt
    return fields

@dataclass
class Job:
    payload: dict
    events: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=32))
    cancelled: threading.Event = field(default_factory=threading.Event)
    turn: dict = field(default_factory=metrics.new_turn)
    # A think-cap continuation (http.py close_thinking) names the job whose end state it resumes; that job names it.
    after: object = None
    successor: object = None
    pixels: object = None  # PixelFiles of an image request; removed when the engine has finished with the job
    # The generated-token count at which the server closes this job's think block (think_budget.think_cap), or None.
    think_cap: object = None
    # The serial worker sends think_cap as the engine's max_tokens (it cannot cancel a job); http.py then resumes the
    # turn on a second job when the model closed its own think block first. None: the engine has the request's max.
    bounded_at: object = None
    markers: tuple = metrics.MARKERS  # the model family's token-class IDs (metrics.count_token)

# A turn that waited longer than this for the device worker counts as queued.
QUEUED_SECONDS = 0.01
# The host's memory (the test machine: 128 GiB). The engine's startup admission checks the real fit against free memory.
MAX_CONVERSATION_CACHE_MIB = 131072
# The line limit of an engine that does not report one (an older engine). A longer command line is an error
# before the engine knows its op, so the batch engine cannot recover it (RA-2): the server refuses such a request before
# it reaches the engine. A newer engine reports its limit in the ready event ("line_bytes": engine/serve/serve_line.h
# ServeLineBytes, which follows the context), and the server uses that value: the engine is the one source.
ENGINE_LINE_BYTES = 2 * 1024 * 1024
# The range that the server accepts for a reported limit (a 1 GiB line is far above any context).
ENGINE_LINE_BYTES_RANGE = (1024, 1 << 30)
# RA-6: the serial worker waits this long for a full client queue to drain, then stops that client's output, so a
# client that stops reading cannot hold the engine for the others (the batch backend has output_timeout).
OUTPUT_TIMEOUT_SECONDS = 30
# Room for the batch wrapper {"op":"open","request_id":<20 digits>,"request":...} and the newline, and for the stage
# wrapper {"op":"stage","request":...,"position":4096,"read":0,"job":<20 digits>} (about 80 bytes).
LINE_WRAPPER_BYTES = 128
# Prompt lookup (engine draft_policy.h): copy up to LOOKUP_DEPTH history tokens after a suffix match of at least
# LOOKUP_MIN tokens. The serve default since train 16: +90% decode on verbatim copy, about 1% elsewhere
# Verification commits only target tokens, so outputs do not change.
LOOKUP_DEPTH, LOOKUP_MIN = 7, 8

# RA-15: the only CRUCIBLE_* engine switches that serve passes on. Each one changes how the engine computes (a kernel
# or layout A/B, a profile's PLE table or ablation file) or prints numbers only (timings, draft counts, kill-check
# counts). An allow-list fails closed: a capture, dump, analysis or file switch, and any switch added later, stays off under serve until someone classifies it
# (tests/test_switch_lists.py checks this set).
ENGINE_KEEP_SWITCHES = frozenset({
    "CRUCIBLE_ABLATE", "CRUCIBLE_ABLATE_MODE", "CRUCIBLE_COMPACT_STATE",
    "CRUCIBLE_DECODE_RING", "CRUCIBLE_DRAFT_CHAIN", "CRUCIBLE_DRAFT_HEAD", "CRUCIBLE_EXACT", "CRUCIBLE_EXACT_RESUME", "CRUCIBLE_TWIN", "CRUCIBLE_UMA_OVERLAP",
    "CRUCIBLE_FUSE", "CRUCIBLE_GDN_STATE_BF16", "CRUCIBLE_GDN_VERIFY", "CRUCIBLE_HC_MIX_HI", "CRUCIBLE_HC_WMMA",
    "CRUCIBLE_LAZY_SHADOW", "CRUCIBLE_LOOKAHEAD", "CRUCIBLE_LOOKAHEAD_MIB", "CRUCIBLE_LOOP_ADAPTER",
    "CRUCIBLE_MOE_B128", "CRUCIBLE_MTP_SIDECAR", "CRUCIBLE_PACKED_ROWS",
    "CRUCIBLE_PERSISTENT_GDN",
    "CRUCIBLE_PF_EXACT_SPLIT", "CRUCIBLE_PF_GDN_EAGER",
    "CRUCIBLE_PF_GDN_MICRO", "CRUCIBLE_PF_HC_FUSED", "CRUCIBLE_PF_LAUNCH_ROWS",
    "CRUCIBLE_PF_PAD_H", "CRUCIBLE_PF_PRUNE", "CRUCIBLE_PF_QSA_ROWS",
    "CRUCIBLE_PF_TILES",
    "CRUCIBLE_PLE_BF16", "CRUCIBLE_PLE_FETCH", "CRUCIBLE_PLE_HOST", "CRUCIBLE_PLE_TRACE", "CRUCIBLE_PROFILE", "CRUCIBLE_ROPE_MODE",
    "CRUCIBLE_SERVE_PROFILE", "CRUCIBLE_SPEC_SPAN", "CRUCIBLE_SPEC_STATS", "CRUCIBLE_STATE_CACHE",
    "CRUCIBLE_STATIC_CACHE", "CRUCIBLE_TUNE_ROWS",
    "CRUCIBLE_VERIFY_QSA_CHECK", "CRUCIBLE_WARMUP",
})

# Read by the server itself, never by the engine (server/update_check.py). Not a switch, so no removal note, and the
# engine environment drops it (the state-disk identity hashes every CRUCIBLE_* name the engine sees).
SERVER_ONLY_VARIABLES = frozenset({"CRUCIBLE_NO_UPDATE_CHECK", CLIENT_REQUEST_ID_HEADER_ENV})


def _with_private_runtime(environ, repo_root=None):
    """Prepend the install's private ROCm runtime (.crucible/rocm-runtime/lib) to LD_LIBRARY_PATH when present."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    lib = root / ".crucible" / "rocm-runtime" / "lib"
    try:
        has_hip = lib.is_dir() and any(p.name.startswith("libamdhip64.so") for p in lib.iterdir())
    except OSError:
        has_hip = False
    if not has_hip:
        return dict(environ)
    env = dict(environ)
    lib_str = os.fspath(lib)
    existing = env.get("LD_LIBRARY_PATH", "")
    parts = [p for p in existing.split(":") if p]
    if lib_str not in parts:
        env["LD_LIBRARY_PATH"] = f"{lib_str}:{existing}" if existing else lib_str
    return env


def engine_environment(environ, checkpoint=None):
    """The engine's environment with only the allowed CRUCIBLE_* switches (RA-15), and the removed names to report.

    For a Hy4-flash checkpoint it adds hy4_format.ALLOCATOR_ENV where the environment has no value (an explicit value
    stays); any other checkpoint gets no new variable.

    The environment always loses CRUCIBLE_ALLOWED_HOSTS and the SERVER_ONLY_VARIABLES, but the list does not name
    them: a server setting is not an ignored engine switch. The caller must pass the environment to the engine even when the list is empty, because
    the state-disk identity hashes every CRUCIBLE_* name the engine sees."""
    removed = sorted(name for name in environ if name.startswith("CRUCIBLE_") and name not in ENGINE_KEEP_SWITCHES)
    # A server setting, not an engine switch: the engine never sees it, and the startup line does not report it.
    removed_here = [name for name in removed if name != ALLOWED_HOSTS_ENV and name not in SERVER_ONLY_VARIABLES]
    # The engine must not notify systemd: the service names (sd_notify.py) never reach it, and no note is made for them.
    kept = {name: value for name, value in environ.items() if name not in removed and name not in SERVICE_ENV_NAMES}
    if checkpoint is not None and hy4_format.is_hy4(checkpoint):
        for name, value in hy4_format.ALLOCATOR_ENV.items():
            kept.setdefault(name, value)
    return kept, removed_here


def family_stop_ids(checkpoint):
    """The stop IDs of the checkpoint's model family: Hy4-flash (hy4_format.STOP_IDS) or the Qwen default."""
    return hy4_format.STOP_IDS if hy4_format.is_hy4(checkpoint) else STOP_IDS


def family_markers(checkpoint):
    """The token-class marker IDs (metrics.count_token) of the checkpoint's model family."""
    return hy4_format.MARKER_IDS if hy4_format.is_hy4(checkpoint) else metrics.MARKERS


class EngineBackend:
    # Client event queue size per job; a batch worker that decodes inside prefill chunks raises it.
    event_capacity = 32
    # Batch mode with serve --draft-stats: speculative requests ask the engine for per-token draft counters.
    draft_detail = False
    # Seconds that close() waits after the end of input before it stops the engine with a signal. The batch worker
    # sets it when the engine writes its states to disk at the end of input (engine/runtime/state_disk.h).
    flush_seconds = 0
    # The engine's model (vocabulary, EOS, size) from its ready event.
    model = LEGACY_MODEL
    # Prompt lookup depth for speculative requests; __init__ sets it (the server's --lookup). The library default
    # equals the serve default, so bench, soak and gate tools that build a backend measure what production runs.
    lookup = LOOKUP_DEPTH
    # The longest engine command line: the ready event's "line_bytes", or None (an older engine), which reads
    # ENGINE_LINE_BYTES at each submit. Image pixels go in private files, so one limit serves every engine.
    engine_line_bytes = None
    engine_id = None  # set in __init__; None in tests that build the worker without it
    # True: the engine was started in request mode and serves both modes in one process (ablation.READY_FIELD).
    ablate_request = False
    # The batch worker times the prefill chunks that hold a decoder back (crucible_turn stall_s); the serial worker does not.
    counts_stall = False
    # The serial protocol has no cancel: a first job that ran past the think cap decoded up to max_tokens for nothing
    # while its continuation waited (Discord, "thinking ignores max tokens"). The batch worker pauses a job at its cap.
    bounds_think_cap = True
    # The watchdog (sd_notify.py) reads these. last_event_at: monotonic time of the last engine line. awaiting: the worker
    # waits for an engine event (a command is in flight). ping_op: the engine takes op ping (ready event "ping": true).
    last_event_at = 0.0
    awaiting = False
    awaiting_since = 0.0
    ping_op = False
    measure_gaps = False  # set when the engine is ready; the load time is not a busy gap
    largest_busy_gap = 0.0

    def __init__(self, executable, checkpoint, context=32768, conversation_cache_mib=0, prefill=None, *,
                 engine_options=(), lookup=LOOKUP_DEPTH):
        self.context = context
        self.stop_ids = family_stop_ids(checkpoint)
        self.markers = family_markers(checkpoint)
        self.engine_id = metrics.file_id(executable)  # a number-like name for crucible_turn, read once
        self.lookup = self.check_lookup(lookup)
        self.trace = metrics.Trace()
        self.closed = threading.Event()
        self.ownership_lock = threading.Lock()
        self.close_lock = threading.Lock()
        self.owned_jobs = {}
        self.jobs = queue.Queue(maxsize=64)
        self.engine_events = queue.Queue(maxsize=128)
        self.fatal = None
        self.last_event_at = time.monotonic()
        self.pixels = PixelStore()
        arguments = [str(executable), "serve", str(checkpoint), "--ctx", str(context)]
        if conversation_cache_mib:
            arguments += ["--conversation-cache-mib", str(conversation_cache_mib)]
        if prefill is not None:
            arguments += ["--prefill", str(prefill)]
        arguments += list(engine_options)
        environment, removed = engine_environment(os.environ, checkpoint)
        environment = _with_private_runtime(environment)
        if removed:
            # The names only: a value can be a path that names a user.
            print("crucible: serve ignores " + ", ".join(removed) + " (not on the serve allow-list of engine switches)",
                  file=sys.stderr, flush=True)
        self.process = subprocess.Popen(arguments,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8", bufsize=1,
                                        env=environment)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            ready = self._next()
            self._validate_ready(ready)
        except BaseException:
            self.close()
            raise
        self.measure_gaps = True
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def session_counts(self):
        """(busy sessions, sessions) for the service status line. The serial worker serves one request at a time."""
        return (1 if self.owned_jobs else 0), 1

    def _note_event(self, now):
        """One engine line arrived. While the worker waits for the engine, the silence since the last line (or since the
        wait began) is a busy gap. A new largest one of 1 s or more is logged: the fault test reads the last such line."""
        if self.measure_gaps and self.awaiting:
            gap = now - max(self.last_event_at, self.awaiting_since)
            if gap >= 1.0 and round(gap, 1) > round(self.largest_busy_gap, 1):
                self.largest_busy_gap = gap
                print(f"watchdog: largest busy engine gap {gap:.1f} s", file=sys.stderr, flush=True)
        self.last_event_at = now

    @staticmethod
    def check_lookup(depth):
        if type(depth) is not int or not 0 <= depth <= LOOKUP_DEPTH:
            raise ValueError(f"Prompt lookup depth must be an integer in [0,{LOOKUP_DEPTH}].")
        return depth

    def _validate_ready(self, ready):
        if isinstance(ready, dict) and ready.get("event") == "admission_refused" and isinstance(ready.get("error"), str):
            raise AdmissionRefused(ready["error"])
        if not isinstance(ready, dict) or ready.get("event") != "ready" or ready.get("context") != self.context:
            raise ProtocolError("The engine did not return a valid ready event.")
        # Engines before the replay-tail guard reject the field, so it is sent only when the engine names it.
        self.cache_tail = ready.get("cache_tail") is True
        # the engine's line limit follows its context; an engine without the field keeps ENGINE_LINE_BYTES.
        if "line_bytes" in ready:
            low, high = ENGINE_LINE_BYTES_RANGE
            value = ready["line_bytes"]
            if type(value) is not int or not low <= value <= high:
                raise ProtocolError("The engine did not return a valid line limit.")
            self.engine_line_bytes = value
        # Per-request ablation: an engine without the request mode refuses "ablate", so the server never sends it there
        # (validate_request refuses an ablated request first).
        self.ablate_request = ready.get(ablation.READY_FIELD) == 1
        # Structured output: only an engine that names the field takes the constraint keys.
        self.constraint_ready = ready.get("constraint") == 1
        # Phase-dependent output sampling (issue #17): only sent when the engine advertises support.
        self.output_sampling_ready = ready.get("output_sampling") == 1
        if "model" in ready:
            self.model = self._ready_model(ready["model"], getattr(self, "stop_ids", STOP_IDS))

    @staticmethod
    def _ready_model(fields, stop_ids=STOP_IDS):
        names = ("arch", "vocab", "eos", "layers", "hidden")
        if not isinstance(fields, dict) or set(fields) != set(names):
            raise ProtocolError("The engine did not return valid model fields.")
        model = ModelInfo(**fields)
        sizes = (model.vocab, model.layers, model.hidden)
        # The server stops on the family's stop IDs, so the engine's EOS must be one of them.
        if (type(model.arch) is not str or any(type(size) is not int or size < 1 for size in sizes) or
                type(model.eos) is not int or not 0 <= model.eos < model.vocab or model.eos not in stop_ids):
            raise ProtocolError("The engine did not return valid model fields.")
        return model

    def _read(self):
        try:
            for line in self.process.stdout:
                self._note_event(time.monotonic())
                if len(line) > 65536:
                    raise ProtocolError("The engine returned an oversized protocol event.")
                event = json.loads(line)
                while not self.closed.is_set():
                    try:
                        self.engine_events.put(event, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception:
            self.fatal = "The engine returned an invalid protocol event. Check its stderr log."
        finally:
            if not self.closed.is_set():
                self.fatal = self.fatal or "The engine stopped. Check its stderr log."

    def _next(self):
        self.awaiting_since = time.monotonic()
        self.awaiting = True
        try:
            for _ in range(3000):
                try:
                    return self.engine_events.get(timeout=0.1)
                except queue.Empty:
                    if self.fatal or self.closed.is_set():
                        raise ProtocolError(self.fatal or "The engine was stopped.")
            raise ProtocolError("The engine did not respond within 300 seconds.")
        finally:
            self.awaiting = False

    def continue_job(self, job, ids, request, **options):
        """Cancel `job` and continue its request on a new job that resumes from `job`'s own end state.

        The new job is queued and linked before the cancel, so the worker never sees the cancel without it. The batch
        worker keeps the slot for it; the serial worker runs jobs in order.
        """
        follow = self.submit(ids, request, after=job, **options)
        job.cancelled.set()
        return follow

    def submit(self, ids, request, cache_prefix_tokens=0, shared_prefix_tokens=0, log_turn=True, image_offsets=(),
               after=None, think_cap=None, client_request_id=None, constraint_from=None, prefix_marks=None,
               think_end_id=UNSET_THINK_END):
        """prefix_marks: the prefix_* fields of the turn line (server/prefix_marks.py); never sent to the engine.
        log_turn=False leaves the crucible_turn line to the caller (one line for a request that uses two jobs).
        constraint_from: where the output starts in ids, for a continuation of a constrained request.
        client_request_id: the gateway's id for the request (metrics.client_request_id), for the job's log lines."""
        counts = dict(prompt_tokens=len(ids), max_tokens=request.max_tokens, context=self.context)
        if not ids:
            raise ApiError("The prompt and requested output must fit the configured context.", "max_tokens",
                           code="context_length", counts=counts)
        if len(ids) + request.max_tokens - 1 > self.context:
            # Clients such as Pi detect "exceeds the context window" and compact their history.
            raise ApiError(f"The prompt ({len(ids)} tokens) plus max_tokens ({request.max_tokens}) exceeds the context "
                           f"window of {self.context} tokens.", "max_tokens", code="context_length", counts=counts)
        policy = dict(draft_q=request.draft_q, draft_head=request.draft_head, mtp_prefix=request.mtp_prefix)
        if request.draft_adapt is not None:
            policy = policy | dict(draft_adapt=request.draft_adapt)
        if self.lookup and request.spec and request.max_tokens > 1:
            # Sent only to speculative requests, so plain payloads and the off switch keep the old bytes.
            policy = policy | dict(lookup=self.lookup, lookup_min=LOOKUP_MIN)
        if shared_prefix_tokens:
            # Sent only when known, so engines without the G7 field see the same payload as before.
            policy = policy | dict(shared_prefix_tokens=shared_prefix_tokens)
        if self.draft_detail and request.spec and request.max_tokens > 1:
            policy = policy | dict(draft_detail=1)  # sent only with the flag, so the default payload stays as before
        if getattr(request, "rope_mode", None):
            # Y2: the server's mode of the request, the same for each of its jobs (a server with no auto word sends none).
            policy = policy | dict(rope=request.rope_mode)
        if getattr(request, "ablate", False):
            # The ablated mode is a key of its own: open, stage and the serial line all carry this payload, so the
            # engine's slot, checkpoint, frontier and disk matches never cross modes. A stock request sends nothing.
            policy = policy | ablation.engine_fields()
        if getattr(request, "enable_thinking", False) and getattr(self, "cache_tail", False):
            # Clients often send back the answer without the reasoning, and a closed think block continues on a
            # second job. The tail of such a turn must not replace the session's resume point
            # It changes only what the cache keeps, never an output.
            policy = policy | dict(cache_tail="guard")
        pixels = None
        if request.images:
            # Sent only with images, so text-only payloads stay byte-identical.
            from .vision import engine_images
            pixels = self.pixels.write(request.images)
            policy = policy | dict(images=engine_images(request.images, image_offsets, pixels.paths))
        out_sampling = getattr(request, "output_sampling", None)
        if out_sampling is not None:
            # Sent only when output_sampling is set, so single-phase payloads stay byte-identical.
            if not getattr(self, "output_sampling_ready", False):
                raise ApiError("This engine does not support output_sampling.", "output_sampling",
                               code="output_sampling_unsupported")
            in_thinking = getattr(request, "in_thinking", None)
            if in_thinking is None:
                in_thinking = (after is None and getattr(request, "kind", None) == "chat" and
                               getattr(request, "enable_thinking", False) is True)
            resolved_think_end = self.markers[0] if think_end_id is UNSET_THINK_END else think_end_id
            if in_thinking and resolved_think_end is None:
                raise ApiError("This model has no think-end token for output_sampling.", "output_sampling")
            policy = policy | dict(output_sampling=out_sampling.engine_dict(),
                                   in_thinking=1 if in_thinking else 0)
            if resolved_think_end is not None:
                policy = policy | dict(think_end_id=resolved_think_end)
        scoring = dict(top_logprobs=request.top_logprobs) if getattr(request, "top_logprobs", 0) else {}
        penalties = engine_penalties(request)
        constraint = structured.engine_constraint(request) if getattr(request, "constraint", None) else None
        if constraint is not None:
            # Sent only with a constraint, so the payload of every other request stays byte-identical.
            if not getattr(self, "constraint_ready", False):
                raise ApiError("This engine has no structured output.", "response_format", code="constraint_unsupported")
            scoring = scoring | dict(constraint=constraint)
            if constraint_from is not None:
                scoring = scoring | dict(constraint_from=constraint_from)
        bounded = self.bounds_think_cap and think_cap is not None and 0 < think_cap < request.max_tokens
        try:
            job = Job(dict(ids=list(ids), max_tokens=think_cap if bounded else request.max_tokens, spec=request.spec,
                           stop_ids=list(getattr(self, "stop_ids", STOP_IDS)),
                           temperature=request.temperature, top_k=request.top_k, top_p=request.top_p,
                           min_p=request.min_p, seed=request.seed, cache_control=request.cache_control,
                           cache_prefix_tokens=cache_prefix_tokens) | policy | scoring | penalties,
                      events=queue.Queue(maxsize=self.event_capacity), pixels=pixels)
            if len(json.dumps(job.payload, separators=(",", ":"))) + LINE_WRAPPER_BYTES > (self.engine_line_bytes or ENGINE_LINE_BYTES):
                raise ApiError("The request is too large for the engine. Send a shorter prompt.", status=413,
                               code="line_too_large")
            job.turn["enabled"] = request.crucible_metrics
            job.turn["log"] = log_turn
            job.turn["engine_id"] = self.engine_id
            # crucible_turn numbers (metrics.load_fields): the asked max_tokens and whether the request samples.
            if type(request.max_tokens) is int: job.turn["max_tokens"] = request.max_tokens
            job.turn["sampled"] = int((bool(request.temperature) and request.temperature > 0) or
                                      (out_sampling is not None and out_sampling.temperature > 0))
            if metrics.client_request_id(client_request_id): job.turn["client_request_id"] = client_request_id
            # crucible_decode lines: only a request that speculates writes them (metrics.decode_line).
            job.turn["speculative"] = bool(request.spec) and request.max_tokens > 1
            if self.counts_stall: job.turn["stall_s"] = 0.0
            # Start plan B1a: the block length that the server gave (the turn line's shared_prefix_tokens).
            job.turn["shared_prefix_tokens"] = int(shared_prefix_tokens or 0)
            if prefix_marks: job.turn["prefix_marks"] = dict(prefix_marks)
            # Token classes (crucible_turn): a continuation resumes after the closed think block.
            job.turn["think_open"] = after is None and getattr(request, "kind", None) == "chat" and \
                getattr(request, "enable_thinking", False) is True
            job.think_cap = think_cap
            job.markers = getattr(self, "markers", metrics.MARKERS)
            job.bounded_at = think_cap if bounded else None
            if getattr(request, "rope_mode", None):  # the plain_reply counter of a long profile (rope.RopeCounters)
                job.turn["rope_mode"] = request.rope_mode
            clamped_from = getattr(request, "rope_clamped_from", 0)
            if clamped_from and after is None:  # one clamp line for each request (not for its continuation), at done
                job.turn["rope_clamp"] = [len(ids), clamped_from, request.max_tokens]
            if clamped_from and not bounded:
                job.turn["rope_cap"] = request.max_tokens  # the plain limit: a reply that reaches it is a cut
            if after is not None:
                job.after, after.successor = after, job
            with self.ownership_lock:
                if self.closed.is_set() or self.fatal:
                    raise ApiError("The engine is not available. Check its stderr log.", status=503)
                try:
                    self.jobs.put_nowait(job)
                except queue.Full:
                    raise ApiError("The request queue is full. Try again later.", status=503) from None
                self.owned_jobs[id(job)] = job
        except BaseException:
            # A request that never reaches the worker removes its pixel files here.
            if pixels is not None: pixels.remove()
            raise
        return job

    def _forget_job(self, job):
        """The engine has finished with this job (or never saw it): its pixel files go now."""
        with self.ownership_lock:
            self.owned_jobs.pop(id(job), None)
        if job.pixels is not None: job.pixels.remove()

    def _try_deliver(self, job, event):
        # Publication and shutdown share one lock, so no token can follow a shutdown error.
        with self.ownership_lock:
            if not self.closed.is_set() and not job.cancelled.is_set():
                try:
                    job.events.put_nowait(event)
                except queue.Full:
                    return False
            if event.get("event") in ("done", "error"):
                self.owned_jobs.pop(id(job), None)
            return True

    def _deliver(self, job, event):
        deadline = time.monotonic() + OUTPUT_TIMEOUT_SECONDS
        while not self._try_deliver(job, event):
            if time.monotonic() >= deadline:
                self._stop_output(job)
                return
            self.closed.wait(0.1)

    def _stop_output(self, job):
        """End a stalled client's output with a terminal error; the worker then drains the engine without it."""
        with self.ownership_lock:
            job.cancelled.set()
            # Drop the unread output too: the client gets the error, never a reply with a gap.
            while True:
                try: job.events.get_nowait()
                except queue.Empty: break
            job.events.put_nowait(dict(event="error", error="The output consumer timed out. Retry the request."))
            self.owned_jobs.pop(id(job), None)

    def _work(self):
        while not self.closed.is_set():
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if job.cancelled.is_set():
                self._forget_job(job)
                continue
            try:
                if self.fatal:
                    raise ProtocolError(self.fatal)
                job.turn["t_admit"] = job.turn["t_first_gpu"] = metrics.now()
                job.turn["queued"] = job.turn["t_admit"] - job.turn["t_submit"] > QUEUED_SECONDS
                self.process.stdin.write(json.dumps(job.payload, separators=(",", ":")) + "\n")
                self.process.stdin.flush()
                while True:
                    event = self._next()
                    if not isinstance(event, dict) or event.get("event") not in ("token", "done", "error"):
                        raise ProtocolError("The engine returned an unexpected event.")
                    if event["event"] == "error":
                        # RA-13: the engine text names internal limits; it goes to the server log only.
                        metrics.emit(metrics.engine_error_line(job.turn.get("request_id"), "generate",
                                                               event.get("error"), True))
                        event = dict(event="error", error=ENGINE_REJECTED)
                    self._deliver(job, self._stamp(job, event))
                    if event["event"] != "token":
                        break
            except Exception as error:
                metrics.emit(metrics.worker_error_line(error))
                self.fatal = "The engine request failed. Restart the test server and check its stderr log."
                self._deliver(job, dict(event="error", error=self.fatal))
            finally:
                self._forget_job(job)

    @staticmethod
    def _stamp(job, event):
        """Track server timestamps for every turn and log one line when it ends.
        Responses carry the timestamps only when the request opts in (crucible_metrics)."""
        t = metrics.now()
        enabled = job.turn["enabled"]
        if event.get("event") == "token":
            if job.turn["t_first_token"] is None: job.turn["t_first_token"] = t
            if type(event.get("id")) is int: metrics.count_token(job.turn, event["id"], getattr(job, "markers", metrics.MARKERS))
            metrics.note_token(job.turn, event)
            return dict(event, crucible_t=t) if enabled else event
        if event.get("event") == "done":
            job.turn["t_done"] = t
            if "draft_tally" in event: job.turn["draft_event"] = event  # for the per-token day file (draft_stats.py)
            summary = metrics.finalize(job.turn, event)
            if job.turn.get("log", True):
                metrics.emit_turn(metrics.turn_line(summary, event, metrics.draft_fields((job.turn, event)),
                                                    metrics.load_fields((job.turn,))), job.turn)
            for line in rope.COUNTERS.done_lines(job.turn, event) or ():  # Y2 counters; none in a plain process
                metrics.emit(line)
            return dict(event, crucible_metrics=summary) if enabled else event
        return event

    def close(self):
        with self.ownership_lock:
            self.closed.set()
            for job in self.owned_jobs.values():
                error = dict(event="error", error=self.fatal or "The engine was stopped. Retry the request.")
                while True:
                    try:
                        job.events.put_nowait(error)
                        break
                    except queue.Full:
                        # A full consumer queue must not prevent its terminal shutdown event.
                        try: job.events.get_nowait()
                        except queue.Empty: pass
                job.cancelled.set()
            self.owned_jobs.clear()
            while True:
                try: self.jobs.get_nowait()
                except queue.Empty: break
        with self.close_lock:
            if self.process.poll() is None and self.flush_seconds:
                try:
                    self.process.stdin.close()
                    self.process.wait(timeout=self.flush_seconds)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            if self.process.poll() is None and self.flush_seconds:
                # A tier engine keeps running after SIGTERM (it would flush again): it overran its flush time.
                self.process.kill()
                try: self.process.wait(timeout=10)
                except subprocess.TimeoutExpired: pass
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
            if self.process.stdin:
                self._close_stdin()
            if self.process.stdout:
                self.process.stdout.close()
            # The engine has exited, so no request reads a pixel file any more.
            if getattr(self, "pixels", None) is not None:
                self.pixels.close()
        for thread in (getattr(self, "worker", None), getattr(self, "reader", None)):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=10)

    def _close_stdin(self):
        """Close stdin after the engine exited. A command written after the exit met the closed pipe and stays in
        the buffer; the close flushes it again. That BrokenPipeError is logged once with the exit code (a closed
        file closes again without a flush). Any other error, or a pipe error from a live engine, still raises."""
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            code = self.process.poll()
            if code is None: raise
            metrics.emit(metrics.engine_exit_line(code))
