import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
from server.api import ApiError, validate_request
from server.batch_backend import BatchedEngineBackend

FAKE = Path(__file__).parent / "fake_batch_engine.py"

class BatchBackendTest(unittest.TestCase):
    def setUp(self):
        popen = subprocess.Popen
        with patch("server.backend.subprocess.Popen", side_effect=lambda *args, **kwargs: popen([sys.executable, str(FAKE)], **kwargs)):
            self.backend = BatchedEngineBackend("unused", "unused", context=128, streams=2, output_timeout=.3)
        self.request = validate_request(dict(prompt="x", max_tokens=8, spec=0), "completion", "crucible")

    def tearDown(self):
        self.backend.close()
        self.assertIsNotNone(self.backend.process.poll())

    def collect(self, job):
        ids = []
        while True:
            event = job.events.get(timeout=5)
            self.assertNotEqual(event["event"], "error", event)
            if event["event"] == "done":
                self.done_context = event.get("slot_context")
                self.assertEqual(event["completion_tokens"], len(ids)); return ids
            ids.append(event["id"])

    def test_concurrent_requests_preserve_identity(self):
        jobs = [self.backend.submit([id], self.request) for id in (1,9,1)]
        self.assertEqual(self.collect(jobs[0]), list(range(2,10)))
        self.assertEqual(self.collect(jobs[1]), list(range(10,18)))
        self.assertEqual(self.collect(jobs[2]), list(range(2,10)))

    def test_opened_event_reports_the_restored_tokens(self):
        """A closed think turn cancels its first job before done; its restore count comes from the opened event."""
        job = self.backend.submit([1], self.request)
        self.collect(job)
        self.assertEqual(job.turn.get("opened_cached"), 0)

    def test_slow_output_does_not_block_peer(self):
        long = validate_request(dict(prompt="x", max_tokens=80, spec=0), "completion", "crucible")
        slow = self.backend.submit([1], long)
        deadline = time.monotonic() + 3
        while slow.events.qsize() < 30 and time.monotonic() < deadline: time.sleep(.005)
        self.assertEqual(slow.events.qsize(), 30)
        peer = self.backend.submit([9], self.request)
        self.assertEqual(self.collect(peer), list(range(10,18)))
        self.assertFalse(self.backend.fatal)
        slow.cancelled.set()

    def test_cancelled_peer_and_recycled_slot(self):
        cancelled = self.backend.submit([1], self.request)
        cancelled.events.get(timeout=5); cancelled.cancelled.set()
        peer = self.backend.submit([9], self.request)
        self.assertEqual(self.collect(peer), list(range(10,18)))
        self.assertEqual(self.collect(self.backend.submit([1], self.request)), list(range(2,10)))

    def test_a_cancelled_prefill_counts_its_rows(self):
        """Start plan B1a: a turn cancelled in prefill names the prompt rows that it computed and nobody uses
        (cancel_prefill_tokens: its rows past the restored state). A cancel after the first token names none."""
        from server.backend import Job
        from server.batch_backend import LiveRequest
        backend = object.__new__(BatchedEngineBackend)
        commands = []
        backend._command = lambda payload, *args: commands.append(payload)
        backend.free_contexts, backend.kept, backend.state_disk = [], None, False
        backend.ownership_lock, backend.owned_jobs = __import__("threading").Lock(), {}
        in_prefill, decoding = Job(dict(ids=list(range(9000)), max_tokens=4)), Job(dict(ids=[1, 2], max_tokens=4))
        in_prefill.turn["opened_cached"] = 4096
        backend.active = {1: LiveRequest(in_prefill, prefilled=8192, slot_context=128),
                          2: LiveRequest(decoding, ready=True, prefilled=2, slot_context=128)}
        in_prefill.cancelled.set(), decoding.cancelled.set()
        self.assertTrue(backend._cancelled())
        self.assertEqual(in_prefill.turn["cancel_prefill_tokens"], 4096)
        self.assertNotIn("cancel_prefill_tokens", decoding.turn)
        self.assertEqual([command["op"] for command in commands], ["close", "close"])
        from server import metrics
        self.assertEqual(metrics.load_fields([in_prefill.turn])["cancel_prefill_tokens"], 4096)

    def test_ready_and_timeout_types_are_strict(self):
        backend = object.__new__(BatchedEngineBackend)
        backend.context = 1; backend.streams = 1
        for context, streams in ((True, 1), (1, True)):
            with self.assertRaises(RuntimeError):
                backend._validate_ready(dict(event="ready", context=context, streams=streams, protocol="batch-v1"))
        for timeout in (True, "1", None):
            with self.assertRaises(ValueError):
                BatchedEngineBackend("unused", "unused", output_timeout=timeout)

    def test_prefill_option_is_forwarded_including_zero(self):
        from types import SimpleNamespace
        for rows in (0, 1024, 4096):
            with patch('server.batch_backend.EngineBackend.__init__') as initialize:
                BatchedEngineBackend('unused', 'unused', streams=2, prefill=rows)
            options = initialize.call_args.kwargs['engine_options']
            self.assertIn('--prefill', options)
            self.assertEqual(options[options.index('--prefill') + 1], str(rows))
        for rows in (True, -1, 4097, '1024'):
            with self.assertRaises(ValueError): BatchedEngineBackend('unused', 'unused', prefill=rows)

    def test_ready_prefill_is_required_and_strict(self):
        backend = object.__new__(BatchedEngineBackend)
        backend.context = 128; backend.streams = 2; backend.requested_prefill = None
        backend.expected_contexts = [128, 128]
        ready = dict(event='ready', context=128, streams=2, protocol='batch-v1', slot_contexts=[128, 128])
        for rows in (None, True, -1, 4097, '1024'):
            with self.assertRaises(RuntimeError): backend._validate_ready({**ready, 'prefill_rows': rows})
        backend._validate_ready({**ready, 'prefill_rows': 0})
        self.assertEqual(backend.prefill_rows, 0)
        backend.requested_prefill = 1024
        with self.assertRaises(RuntimeError): backend._validate_ready({**ready, 'prefill_rows': 4096})
        backend.requested_prefill = None
        for contexts in (None, [128], [128, 16], [128, 128, 128]):
            with self.assertRaises(RuntimeError):
                backend._validate_ready({**ready, 'prefill_rows': 0, 'slot_contexts': contexts})
        self.assertEqual(backend.free_contexts, [128, 128])

    def test_slot_classes_are_forwarded_and_validated(self):
        with patch('server.batch_backend.EngineBackend.__init__') as initialize:
            backend = BatchedEngineBackend('unused', 'unused', 128, streams=3, short_streams=2, short_ctx=16)
        options = initialize.call_args.kwargs['engine_options']
        self.assertEqual(options[options.index('--short-streams'):][:4], ('--short-streams', '2', '--short-ctx', '16'))
        self.assertEqual(backend.expected_contexts, [128, 16, 16])
        with patch('server.batch_backend.EngineBackend.__init__') as initialize:
            BatchedEngineBackend('unused', 'unused', 128, streams=3)
        self.assertNotIn('--short-streams', initialize.call_args.kwargs['engine_options'])
        for short, size in ((3, 16), (-1, 16), (1, 0), (1, 128), (0, 16), (True, 16), (1, True)):
            with self.assertRaises(ValueError):
                BatchedEngineBackend('unused', 'unused', 128, streams=3, short_streams=short, short_ctx=size)

    def test_slot_classes_against_the_engine_protocol(self):
        import os, tempfile
        popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "opens"
            with patch.dict(os.environ, FAKE_SLOT_CONTEXTS="128,16,16", FAKE_OPEN_LOG=str(log)), \
                    patch("server.backend.subprocess.Popen",
                          side_effect=lambda *args, **kwargs: popen([sys.executable, str(FAKE)], **kwargs)):
                backend = BatchedEngineBackend("unused", "unused", context=128, streams=3, output_timeout=.3,
                                               short_streams=2, short_ctx=16)
            try:
                long = validate_request(dict(prompt="x", max_tokens=40, spec=0), "completion", "crucible")
                jobs = [backend.submit([1], long), backend.submit([9], self.request), backend.submit([1], long)]
                self.assertEqual(self.collect(jobs[0]), list(range(2, 42)))
                self.assertEqual(self.collect(jobs[1]), list(range(10, 18)))
                self.assertEqual(self.collect(jobs[2]), list(range(2, 42)))
                self.assertEqual(self.done_context, 128)
                self.assertFalse(backend.fatal)
                self.assertEqual(sorted(backend.free_contexts), [16, 16, 128])
            finally:
                backend.close()
            self.assertEqual([line.split()[1] for line in log.read_text().split("\n") if line], ["128", "16", "128"])

    def test_admission_takes_the_smallest_fitting_slot_without_head_of_line_blocking(self):
        import threading
        from collections import deque
        from server.backend import Job
        backend = object.__new__(BatchedEngineBackend)
        backend.jobs, backend.waiting, backend.active = queue.Queue(), deque(), {}
        backend.free_contexts, backend.next_id = [128, 16, 16], 1
        backend.pending_tokens, backend.admission_lock = 0, threading.Lock()
        backend.ownership_lock, backend.owned_jobs = threading.Lock(), {}
        opened = []
        backend._command = lambda payload, rows=None: opened.append(payload["request"]["max_tokens"])
        def job(max_tokens):
            backend.pending_tokens += 1
            backend.jobs.put(Job(dict(ids=[1], max_tokens=max_tokens)))
        for count in (10, 40, 60, 16, 17): job(count)
        while backend._admit(): pass
        # 10 and 16 take the short slots, 40 takes the full slot; 60 and 17 wait for a slot that holds them.
        self.assertEqual(opened, [10, 40, 16])
        self.assertEqual(sorted(entry.slot_context for entry in backend.active.values()), [16, 16, 128])
        self.assertEqual([entry.payload["max_tokens"] for entry in backend.waiting], [60, 17])
        backend._release(3)  # a short slot frees: 60 still waits, and nothing else fits it
        self.assertFalse(backend._admit())
        backend._release(2)  # the full slot frees: the earlier 60 takes it before 17
        self.assertTrue(backend._admit()); self.assertEqual(opened[-1], 60)
        self.assertFalse(backend._admit())
        backend.waiting[0].cancelled.set()
        self.assertTrue(backend._admit()); self.assertEqual(len(backend.waiting), 0)
        self.assertEqual(backend.pending_tokens, 0)
        self.assertEqual(sorted(backend.free_contexts), [16])

    def reading_backend(self):
        """A state-disk backend with one free slot; every stage reply is "reading" (the read never ends here)."""
        import threading
        from collections import deque
        from server import batch_backend
        backend = object.__new__(BatchedEngineBackend)
        backend.state_disk, backend.staging, backend.kept, backend.queued_polls = True, {}, {}, {}
        backend.jobs, backend.waiting, backend.active, backend.free_contexts = queue.Queue(), deque(), {}, [40000]
        backend.pending_tokens, backend.admission_lock = 0, threading.Lock()
        backend.ownership_lock, backend.owned_jobs = threading.Lock(), {}
        backend._stage = lambda payload, *args: batch_backend.StageReply("reading")
        opened = []
        backend._open = lambda job, slot_context: opened.append(job) or True
        return backend, opened

    def long_job(self, backend, **fields):
        from server.backend import Job
        from server.batch_backend import STAGE_MIN_TOKENS
        job = Job(dict(ids=[1] * STAGE_MIN_TOKENS, cache_control="auto", max_tokens=8), **fields)
        backend.pending_tokens += len(job.payload["ids"])
        backend.jobs.put(job)
        return job

    def test_cancelled_turns_leave_the_queue_while_the_head_reads(self):
        """The head turn holds the free slot and waits for its disk read (up to _read_bound, 60 to 180 s).
        The cancelled turns behind it must leave the queue and give back their tokens now; before the fix they held
        pending_tokens until the head opened, and submit refused new work with 503."""
        backend, opened = self.reading_backend()
        head = self.long_job(backend)
        for _ in range(4): self.long_job(backend).cancelled.set()
        for _ in range(3): backend._admit()
        self.assertFalse(backend._admit())  # the head still waits for its read
        self.assertEqual(backend.pending_tokens, len(head.payload["ids"]))
        self.assertEqual([job is head for job in backend.waiting], [True])
        self.assertEqual(opened, [])
        self.assertEqual(set(backend.staging), {id(head)})

    def test_a_cancelled_kept_successor_gives_back_its_tokens_once(self):
        """A cancelled continuation of a kept slot frees the slot and leaves the queue; its tokens go back once."""
        import time
        from server.backend import Job
        backend, opened = self.reading_backend()
        head = self.long_job(backend)
        first = Job(dict(ids=[1], max_tokens=8))
        follow = first.successor = self.long_job(backend, after=first)
        backend.kept = {id(first): (first, 4096, time.monotonic())}
        follow.cancelled.set()
        for _ in range(5): backend._admit()
        self.assertEqual(backend.pending_tokens, len(head.payload["ids"]))
        self.assertEqual([job is head for job in backend.waiting], [True])
        self.assertEqual((backend.kept, opened), ({}, []))
        self.assertEqual(sorted(backend.free_contexts), [4096, 40000])

    def test_unsupported_speculation_is_rejected_before_enqueue(self):
        for extra in (dict(draft_adapt=1), dict(draft_q=0), dict(draft_head="full")):
            request = validate_request(dict(prompt="x", spec=7, **extra), "completion", "crucible")
            with self.assertRaises(ApiError): self.backend.submit([1], request)
        self.assertEqual(self.backend.pending_tokens, 0)

    def test_full_mtp_window_speculates_for_clients(self):
        # mtp_prefix 0 keeps the MTP rows in the cache snapshots. At an equal
        # restore point the window changes only the drafts, not the IDs, so clients may send 0 (train 17 refused it).
        self.assertFalse(hasattr(self.backend, "full_mtp_window"))
        spec = validate_request(dict(prompt="x", max_tokens=8, spec=7, mtp_prefix=0), "completion", "crucible")
        job = self.backend.submit([1], spec)
        self.assertEqual(job.payload["mtp_prefix"], 0)
        self.assertEqual(self.collect(job), list(range(2, 10)))
        self.assertFalse(self.backend.fatal)

    def test_speculative_steps_publish_windows(self):
        spec = validate_request(dict(prompt="x", max_tokens=8, spec=7), "completion", "crucible")
        jobs = [self.backend.submit([1], spec), self.backend.submit([9], self.request)]
        self.assertEqual(jobs[0].payload["draft_adapt"], 0)
        self.assertEqual(self.collect(jobs[0]), list(range(2, 10)))
        self.assertEqual(self.collect(jobs[1]), list(range(10, 18)))
        sampled = validate_request(dict(prompt="x", max_tokens=5, spec=7, temperature=.6, seed=3), "completion", "crucible")
        self.assertEqual(self.collect(self.backend.submit([20], sampled)), list(range(21, 26)))
        self.assertFalse(self.backend.fatal)
        ops = [entry["op"] for entry in self.backend.trace.since(0)]
        self.assertIn("spec_step", ops)
        # A one-token request never speculates, as in serial generation.
        one = validate_request(dict(prompt="x", max_tokens=1, spec=7, temperature=.5), "completion", "crucible")
        self.assertEqual(self.collect(self.backend.submit([4], one)), [5])

    def test_speculative_requests_join_the_packed_pass_under_load(self):
        self.backend.pack_enter, self.backend.packed_op = 2, "step"
        spec = validate_request(dict(prompt="x", max_tokens=8, spec=7), "completion", "crucible")
        jobs = [self.backend.submit([1], spec), self.backend.submit([9], self.request)]
        self.assertEqual(self.collect(jobs[0]), list(range(2, 10)))
        self.assertEqual(self.collect(jobs[1]), list(range(10, 18)))
        entries = self.backend.trace.since(0)
        packed = [entry for entry in entries if entry["op"] == "step" and len(entry["request_ids"]) == 2]
        self.assertTrue(packed)
        # Once packed, the mode holds until one decoder remains.
        first = entries.index(packed[0])
        both = [entry for entry in entries[first:] if entry["op"] in ("step", "spec_step")]
        self.assertTrue(all(entry["op"] == "step" for entry in both[:3]))
        self.assertFalse(self.backend.fatal)

    def test_packed_verify_publishes_windows(self):
        self.assertEqual((self.backend.pack_enter, self.backend.packed_op), (2, "verify_step"))  # the defaults
        spec = validate_request(dict(prompt="x", max_tokens=9, spec=7), "completion", "crucible")
        jobs = [self.backend.submit([1], spec), self.backend.submit([20], self.request)]
        self.assertEqual(self.collect(jobs[0]), list(range(2, 11)))
        self.assertEqual(self.collect(jobs[1]), list(range(21, 29)))
        ops = [entry for entry in self.backend.trace.since(0) if entry["op"] == "verify_step"]
        self.assertTrue(any(len(entry["request_ids"]) == 2 for entry in ops))
        self.assertFalse(self.backend.fatal)

    def test_packed_op_switch(self):
        with self.assertRaises(ValueError):
            BatchedEngineBackend("unused", "unused", context=128, streams=2, packed_op="bogus")

    def test_spec_window_contract(self):
        from types import SimpleNamespace
        backend = object.__new__(BatchedEngineBackend)
        job = SimpleNamespace(payload=dict(max_tokens=4, stop_ids=[99], ids=[1]))
        backend.active = {1: SimpleNamespace(job=job, count=1, generation=5)}
        token = lambda id: dict(event="token", request_id=1, slot_generation=5, id=id)
        tokens = {}
        for id in (2, 3, 4): backend._validate_event(token(id), "spec_step", {1}, tokens)
        with self.assertRaises(RuntimeError): backend._validate_event(token(5), "spec_step", {1}, tokens)  # past max
        tokens = {}
        backend._validate_event(token(99), "spec_step", {1}, tokens)
        with self.assertRaises(RuntimeError): backend._validate_event(token(3), "spec_step", {1}, tokens)  # after stop
        tokens = {}
        backend._validate_event(token(2), "step", {1}, tokens)
        with self.assertRaises(RuntimeError): backend._validate_event(token(3), "step", {1}, tokens)

    def test_token_budget_rejects_before_queue(self):
        self.backend.pending_token_limit = 2
        with self.assertRaises(ApiError): self.backend.submit([1,2,3], self.request)
        self.assertEqual(self.backend.pending_tokens, 0)

    def test_terminal_contract_rejects_invalid_or_missing_done(self):
        from io import StringIO
        from types import SimpleNamespace
        from server.batch_backend import LiveRequest
        from server.backend import Job
        for max_tokens, stops, done in (
            (8, [99], dict(finish_reason="length", prompt_tokens=1, completion_tokens=1)),
            (8, [99], dict(finish_reason="stop", prompt_tokens=1, completion_tokens=1)),
            (1, [], dict(finish_reason="length", prompt_tokens=True, completion_tokens=1)),
            (1, [], dict(finish_reason="length", prompt_tokens=1, completion_tokens=True)),
            (1, [], None), (8, [2], None),
            (8, [2], dict(finish_reason="length", prompt_tokens=1, completion_tokens=1))):
            with self.subTest(max_tokens=max_tokens, stops=stops, done=done):
                backend = object.__new__(BatchedEngineBackend)
                backend.active = {900: LiveRequest(Job(dict(ids=[1], max_tokens=max_tokens, stop_ids=stops)), generation=2)}
                backend.process = SimpleNamespace(stdin=StringIO())
                events = [dict(event="token", request_id=900, slot_generation=2, id=2)]
                if done is not None: events.append(dict(event="done", request_id=900, slot_generation=2, **done))
                events.append(dict(event="batch_end", op="step"))
                source = iter(events); backend._next = lambda: next(source)
                delivered = []; backend._deliver = lambda job, event: delivered.append(event)
                with self.assertRaises(RuntimeError): backend._command(dict(op="step", request_ids=[900]))
                self.assertEqual(delivered, [])
                self.assertEqual(backend.active[900].count, 0)

    def test_stale_generation_is_fatal(self):
        from server.batch_backend import LiveRequest
        from server.backend import Job
        entry = LiveRequest(Job(dict(ids=[1], max_tokens=8)), generation=2)
        backend = object.__new__(BatchedEngineBackend)
        backend.active = {900: entry}
        with self.assertRaises(RuntimeError):
            backend._validate_event(dict(event="token", request_id=900, slot_generation=1, id=2), "step", {900}, set())

if __name__ == "__main__": unittest.main()


class InterleaveBackendTest(unittest.TestCase):
    """Decode passes inside a prompt chunk: each pass publishes before the chunk ends."""

    def start(self, **env):
        popen = subprocess.Popen
        self.log = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "commands.jsonl"
        with patch.dict(os.environ, dict(FAKE_PREFILL_ROWS="16", FAKE_COMMAND_LOG=str(self.log), **env)), \
                patch("server.backend.subprocess.Popen",
                      side_effect=lambda *args, **kwargs: popen([sys.executable, str(FAKE)], **kwargs)):
            # 16-row chunks: interleave_min_rows=0 keeps their passes (the served default skips chunks below 300).
            backend = BatchedEngineBackend("unused", "unused", context=128, streams=2, output_timeout=.3,
                                           prefill_interleave=8, interleave_min_rows=0)
        self.addCleanup(backend.close)
        return backend

    def collect(self, job):
        ids = []
        while True:
            event = job.events.get(timeout=5)
            if event["event"] == "error": return ids + ["error"]
            if event["event"] == "done": return ids
            ids.append(event["id"])

    def run_pair(self, backend, decode_tokens):
        decode = validate_request(dict(prompt="x", max_tokens=decode_tokens, spec=0), "completion", "crucible")
        prompt = validate_request(dict(prompt="x", max_tokens=2, spec=0), "completion", "crucible")
        decoder = backend.submit([1], decode)
        first = decoder.events.get(timeout=5)
        self.assertEqual(first["id"], 2)
        long = backend.submit(list(range(40)), prompt)
        return [2] + self.collect(decoder), self.collect(long)

    def test_passes_publish_inside_the_chunk(self):
        backend = self.start()
        self.assertEqual(backend.event_capacity, 32 + 9 * 6)
        decoded, prompted = self.run_pair(backend, 30)
        self.assertEqual(decoded, list(range(2, 32)))
        self.assertEqual(prompted, [40, 41])
        self.assertFalse(backend.fatal)
        commands = [json.loads(line) for line in self.log.read_text().splitlines()]
        interleaved = [c for c in commands if c["op"] == "prefill" and "request_ids" in c]
        self.assertTrue(interleaved)
        self.assertTrue(all(c["every"] == 8 and c["request_ids"] == [1] for c in interleaved))
        parts = [e for e in backend.trace.since(0) if e["op"] == "verify_step"]
        self.assertGreaterEqual(len(parts), 5)

    def test_a_decoder_that_finishes_in_a_pass_is_released(self):
        backend = self.start()
        decoded, prompted = self.run_pair(backend, 3)
        self.assertEqual(decoded, [2, 3, 4])
        self.assertEqual(prompted, [40, 41])
        self.assertFalse(backend.fatal)
        self.assertEqual(backend.active, {})

    def test_a_pass_without_its_boundary_is_fatal(self):
        backend = self.start(FAKE_PART_MODE="missing-boundary")
        decoded, _ = self.run_pair(backend, 30)
        self.assertEqual(decoded[-1], "error")
        self.assertTrue(backend.fatal)

    def test_interleave_range(self):
        for bad in (-1, 48, 1.5):
            with self.assertRaises(ValueError):
                BatchedEngineBackend("unused", "unused", context=128, streams=2, prefill_interleave=bad)

    def test_interleave_decoders_uses_model_layer_count(self):
        from types import SimpleNamespace
        from server.backend import Job
        from server.batch_backend import LiveRequest
        # With every=8, 40 layers runs 5 passes (45 events) while 48 layers or None fallback runs 6 passes (54 events).
        for model, expected in ((SimpleNamespace(layers=40), [2]), (SimpleNamespace(layers=48), []), (None, [])):
            backend = object.__new__(BatchedEngineBackend)
            backend.prefill_interleave, backend.interleave_min_rows, backend.spec_span = 8, 0, 8
            backend.output_timeout, backend.model = 1.0, model
            job = Job(dict(ids=[1], max_tokens=16, spec=0))
            job.events = queue.Queue(maxsize=50)
            for _ in range(5): job.events.put_nowait(dict(event="token", id=1))  # 45 free slots
            backend.active = {1: LiveRequest(Job(dict(ids=[1] * 40, max_tokens=2, spec=0)), ready=False),
                              2: LiveRequest(job, ready=True)}
            self.assertEqual(backend._interleave_decoders(1, 40), expected)


class ShortStreamsKeptLeaseTest(unittest.TestCase):
    """Kept continuation leases must match the engine's smallest-fitting-free-slot rule across mixed slot classes."""

    def start(self, contexts="128,16,16", streams=3, short_streams=2, short_ctx=16):
        popen = subprocess.Popen
        env = {"FAKE_SLOT_CONTEXTS": contexts, "FAKE_CHECKPOINTS": "1", "FAKE_DELAY": ".002"}
        with patch.dict(os.environ, env), patch(
            "server.backend.subprocess.Popen",
            side_effect=lambda *args, **kwargs: popen([sys.executable, str(FAKE)], **kwargs),
        ):
            backend = BatchedEngineBackend(
                "unused", "unused", context=128, streams=streams, output_timeout=5,
                short_streams=short_streams, short_ctx=short_ctx,
            )
        self.addCleanup(backend.close)
        return backend

    def test_full_slot_continuation_fitting_free_short_slot_uses_engine_class(self):
        backend = self.start()
        req = lambda n: validate_request(dict(prompt="x", max_tokens=n, spec=0), "completion", "crucible")
        first = backend.submit([1, 2, 3, 4], req(40))
        self.assertEqual(first.events.get(timeout=5)["event"], "token")
        cont = backend.continue_job(first, [1, 2, 3, 4, 5, 6], req(4))
        events = []
        while not events or events[-1]["event"] not in ("done", "error"):
            events.append(cont.events.get(timeout=5))
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(events[-1]["slot_context"], 16)
        self.assertIsNone(backend.fatal)

    def test_regular_short_job_does_not_steal_kept_short_slot_while_full_slot_free(self):
        from collections import deque
        from server.backend import Job
        backend = object.__new__(BatchedEngineBackend)
        backend.free_contexts = [128]
        first_short = Job(dict(ids=[1, 2], max_tokens=4, spec=0))
        follow_short = Job(dict(ids=[1, 2, 3], max_tokens=4, spec=0), after=first_short)
        first_short.successor = follow_short
        backend.kept = {id(first_short): (first_short, 16, time.monotonic())}
        regular_short = Job(dict(ids=[1, 2], max_tokens=4, spec=0))
        self.assertIsNone(backend._slot_for(regular_short.payload))
        regular_long = Job(dict(ids=[1] * 20, max_tokens=4, spec=0))
        self.assertEqual(backend._slot_for(regular_long.payload), 128)
        backend.waiting = deque([regular_short])
        backend.jobs = queue.Queue()
        backend.active = {}
        backend.state_disk = False
        backend.compile_waits = None
        self.assertFalse(backend._admit())

    def test_kept_full_successor_stealing_smaller_kept_slot_preserves_multiset(self):
        import threading
        from collections import deque
        from server.backend import Job
        backend = object.__new__(BatchedEngineBackend)
        backend.free_contexts = []
        first_full = Job(dict(ids=[1] * 20, max_tokens=30, spec=0))
        follow_full = Job(dict(ids=[1, 2, 3], max_tokens=4, spec=0), after=first_full)
        first_full.successor = follow_full
        first_short = Job(dict(ids=[1, 2], max_tokens=4, spec=0))
        follow_short = Job(dict(ids=[1, 2, 3], max_tokens=4, spec=0), after=first_short)
        first_short.successor = follow_short
        now = time.monotonic()
        backend.kept = {
            id(first_full): (first_full, 128, now),
            id(first_short): (first_short, 16, now),
        }
        backend.waiting = deque([follow_full])
        backend.admission_lock = threading.Lock()
        backend.pending_tokens = len(follow_full.payload["ids"])
        opened = []
        def fake_open(job, slot_context):
            backend.free_contexts.remove(slot_context)
            opened.append((job, slot_context))
            return True
        backend._open = fake_open
        self.assertTrue(backend._admit_successor())
        self.assertEqual(opened, [(follow_full, 16)])
        self.assertEqual(backend.free_contexts, [])
        self.assertEqual([ctx for _, ctx, _ in backend.kept.values()], [128])

    def test_randomized_kept_and_admit_matches_engine_free_slot_oracle(self):
        import random, threading
        from collections import deque
        from server.backend import Job
        from server.batch_backend import LiveRequest
        rng = random.Random(20261206)
        expected = [128, 64, 16, 16]
        for trial in range(40):
            backend = object.__new__(BatchedEngineBackend)
            backend.expected_contexts = list(expected)
            backend.free_contexts = list(expected)
            backend.kept = {}
            backend.active = {}
            backend.waiting = deque()
            backend.jobs = queue.Queue()
            backend.admission_lock = threading.Lock()
            backend.pending_tokens = 0
            backend.state_disk = False
            backend.compile_waits = None
            backend.next_id = 1
            engine_free = list(expected)
            engine_active = {}

            def engine_open(job, slot_context):
                need = len(job.payload["ids"]) + job.payload["max_tokens"] - 1
                fit = [c for c in engine_free if c >= need]
                self.assertTrue(fit, f"trial {trial}: engine has no fitting slot for need={need}")
                chosen = min(fit)
                self.assertEqual(slot_context, chosen, f"trial {trial}: lease mismatch {slot_context} != {chosen}")
                engine_free.remove(chosen)
                backend.free_contexts.remove(slot_context)
                rid = backend.next_id
                backend.next_id += 1
                engine_active[rid] = chosen
                backend.active[rid] = LiveRequest(job, admitted_at=time.monotonic(), slot_context=slot_context)
                return True

            backend._open = engine_open
            pending_continuations = []

            for _ in range(30):
                op = rng.choice(("submit", "admit", "cancel_continue", "queue_cont", "release"))
                if op == "submit" and len(backend.waiting) < 6:
                    n_ids = rng.choice((4, 8, 20, 50, 80))
                    max_t = rng.choice((4, 8, 20, 40))
                    job = Job(dict(ids=[1] * n_ids, max_tokens=max_t, spec=0))
                    backend.waiting.append(job)
                    backend.pending_tokens += n_ids
                elif op == "cancel_continue" and backend.active:
                    rid = rng.choice(list(backend.active))
                    entry = backend.active.pop(rid)
                    engine_free.append(engine_active.pop(rid))
                    n_ids = rng.choice((4, 6, 10, 20, 50))
                    max_t = rng.choice((2, 4, 8, 20))
                    follow = Job(dict(ids=[1] * n_ids, max_tokens=max_t, spec=0), after=entry.job)
                    entry.job.successor = follow
                    backend.kept[id(entry.job)] = (entry.job, entry.slot_context, time.monotonic())
                    pending_continuations.append(follow)
                elif op == "queue_cont" and pending_continuations:
                    follow = pending_continuations.pop(0)
                    backend.waiting.append(follow)
                    backend.pending_tokens += len(follow.payload["ids"])
                elif op == "release" and backend.active:
                    rid = rng.choice(list(backend.active))
                    entry = backend.active.pop(rid)
                    engine_free.append(engine_active.pop(rid))
                    backend.free_contexts.append(entry.slot_context)
                else:
                    backend._admit()
                all_tracked = (
                    list(backend.free_contexts)
                    + [ctx for _, ctx, _ in backend.kept.values()]
                    + [e.slot_context for e in backend.active.values()]
                )
                self.assertEqual(sorted(all_tracked), sorted(expected))
                self.assertEqual(
                    sorted(list(backend.free_contexts) + [ctx for _, ctx, _ in backend.kept.values()]),
                    sorted(engine_free),
                )
