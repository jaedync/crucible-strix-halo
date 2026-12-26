"""Frozen text and token offsets from the public 2026-12-25 speed runs."""
import hashlib
import subprocess
from pathlib import Path

# Resolve historical Git blobs, not files from the candidate under test.
BLOBS = (
    "25969c9a8520e93428e94d08b64ad1f728122d38",  # engine/runtime/conversation_cache.h
    "e954f32b8187f6f3e2e46ad541a8609d40009a07",  # engine/exl3/decode_gemv_ring_tu.hip
    "190a12fe7c38e55aca2a141304fcf25da78bbd0b",  # docs/BUILD.md
    "117fbb97a6d1b43b573e27d04efbc3bfe3c1183a",  # rust/crucible-server/src/sched/slot_lru.rs
    "17c8fc459984fd107f13cb9d6caaeadbbf2798b9",  # engine/runtime/batch_admission.h
    "5a1703ac1caf4c674e5c42cf2abfbaa9497aa275",  # rust/crucible-server/src/handler.rs
    "20f5476c59800f69785fce3e18c1ab095a5c3d60",  # rust/crucible-server/src/api.rs
    "e011a54fefc3b955945db85d7d3302a5c6dd9d95",  # docs/FLASHNEXT_FORWARD.md
    "4c0958dbf84e8b29a22a59ad8ec9d0a5c68f7854",  # docs/SERVER.md
    "9b91669c58f09f9c0417e2ffc1087184c2b573b0",  # docs/UNIFIED_KV_POOL.md
    "ada4cccbe0449c131a1f6e1a01fd8a30874ce5d8",  # rust/crucible-server/src/cli/native_tokenizer.rs
    "3ef97569f194e2f89713a1d1443d5099a456019e",  # rust/crucible-server/src/response.rs
    "c7fd9220bf06c57895f9b0632d6fba456c985757",  # rust/crucible-server/src/responses_api.rs
)
SHA256 = "163dada8bf7d5422d7e2f498f6265624ba0f63882169fd67be087c3cfb8a4baf"
SIZES = {"4k": 14999, "16k": 60762, "32k": 125941, "128k": 503591}
PROMPTS_8 = [
    ("prose", "Write a detailed 900-word narrative about restoring an abandoned seaside observatory. Begin the narrative immediately."),
    ("code", "Write a complete Python program for a persistent command-line task manager. Include tests. Use a long code block."),
    ("math", "Find all integer solutions of x^2 - 7y^2 = 2 with 0 < x < 5000. Prove that your method finds every solution, step by step."),
    ("rust", "Write a complete Rust implementation of an adaptive token-bucket rate limiter with per-key sharding, monotonic clock handling, burst smoothing, and unit tests."),
    ("cpp", "You are a systems performance engineer. Write a complete, self-contained C++20 lock-free SPSC ring buffer with cache-line padding, acquire-release memory ordering, and batch push/pop."),
    ("merkle", "Write a detailed technical design and Python implementation of an incremental Merkle tree and content-addressed chunk store for a distributed build cache."),
    ("hip", "Explain how AMD RDNA3 wave32 execution, scalar vs vector registers, LDS bank conflicts, and memory coalescing interact in a tiled GEMV kernel, and write a clean HIP kernel example."),
    ("raft", "Write a complete Go implementation of a simplified Raft log replication state machine with term tracking, AppendEntries consistency checks, commit index advancement, and unit tests."),
]

MULTITURN_QUESTIONS = [
    "Review the newly added code segment above. Identify the three highest-risk state transitions and explain the exact failure mode for each.",
    "Building on your previous review, propose a concrete refactor plan with invariants and unit test cases covering boundary conditions.",
]

GREEDY = {"temperature": 0.0}
VENDOR_SAMPLED = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}


def load(path=None):
    if path:
        data = path.read_bytes()
    else:
        try:
            data = b"\n".join(subprocess.check_output(["git", "cat-file", "blob", oid],
                               cwd=Path(__file__).parent, stderr=subprocess.PIPE) for oid in BLOBS)
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            bundled = Path(__file__).with_name("corpus.txt")
            if not bundled.is_file():
                raise ValueError("Use a full clone or supply the exported text with --corpus") from exc
            data = bundled.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Wrong corpus digest")
    return data.decode("utf-8")


def copy_prompt(text):
    snippet = "\n".join(text.splitlines()[:85])
    return ("Reproduce the following C++ code block verbatim, character for character, "
            "with no commentary, no explanation, and no markdown fences:\n\n" + snippet)


if __name__ == "__main__":
    import sys
    sys.stdout.buffer.write(load().encode())
