"""Run a temporary server (loopback by default). The caller must hold the shared GPU lock."""
import argparse
import ipaddress
import os
import socket
import socketserver
from http.server import ThreadingHTTPServer as StdlibServer
from pathlib import Path
import signal
import sys
import time
from . import lenient, memory_fit, metrics, update_check
from .engine_messages import AdmissionRefused
from .api_key import (EXIT_BAD_KEY_FILE, KeyFileError, KeyGate, bind_error, container_open_bind, is_loopback,
                      load_digest)
from .api import MAX_COUNT, MAX_MTP_WINDOW, MTP_WINDOW, MAX_ALL, ApiError, ServerDefaults
from .backend import EngineBackend, LOOKUP_DEPTH, MAX_CONVERSATION_CACHE_MIB
from .batch_scheduler import INTERLEAVE_MIN_ROWS
from .hosts import ALLOWED_HOSTS_ENV, HostError, resolve_allowed_hosts
from .http import Service, handler_for
from .rope import ROPE_ENV, ROPE_NATIVE_POSITIONS, YARN_REPLY_RESERVE, context_error, implied_word, reserve_word, state_dir_error
from .sd_notify import Notifier, Watchdog
from .request_id import CLIENT_REQUEST_ID_HEADER_ENV, HeaderNameError, resolve_client_request_id_header
from .think_budget import MIN_THINKING_DEFAULT
from .tokenization import ModelTokenizer
from .version import server_label, server_version, startup_line

# serve --draft-blocks: the engine's file limit (draft_policy.h kDraftBlocksFileMax).
DRAFT_BLOCKS_FILE_MAX = 64 * 1024
# serve --systemd: the engine may be silent this long before the watchdog stops the feed to systemd (--watchdog-stall-seconds).
WATCHDOG_STALL_DEFAULT = 50
EXIT_ENGINE_STOPPED = 3  # the engine stopped or failed: the unit's Restart=on-failure starts the server again
# The defaults of a start with no flags: the values of ./crucible start (tools/crucible_cli/measured.py
# SERVER_FLAGS; tests/test_service_config.py keeps the two in step). 262,144 is the native RoPE context of Flash-Next
# (measured.PLAIN_CTX) and is below the 1M native context of Qwen4: the default never turns YaRN on. On a machine with
# less free memory the batched engine's memory fit starts a smaller cache, then (with one slot) a lower --ctx.
CTX_DEFAULT = 262144
CONVERSATION_CACHE_MIB_DEFAULT = 9700   # the batched server only: --serial has no memory fit, and --dflash refuses a cache
HOST_RESERVE_MIB_DEFAULT = 11264        # sent with the default cache only; an explicit cache keeps the engine's 8192


class ThreadingHTTPServer(StdlibServer):
    """The stdlib server without socket.getfqdn(): HTTPServer.server_bind asks the resolver for a name that nothing
    here uses, and a slow or absent DNS would delay the bind. Tests patch this name, so main() keeps using it."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), self.server_address[1]
        self.http_alive_at = time.monotonic()  # the watchdog starts before the first service_actions call


    # serve_forever calls this each 0.5 s: the watchdog (sd_notify.py) reads it to see that the HTTP loop runs.
    http_alive_at = 0.0

    def service_actions(self):
        self.http_alive_at = time.monotonic()


class Ipv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6

    def server_bind(self):
        # Linux defaults to 0 but other hosts differ: set it, so "::" accepts IPv4 clients on every host.
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def listen_address(text):
    """--host: an IPv4 or IPv6 literal. A host name is refused, so the address never comes from a lookup."""
    try:
        if "%" in text:
            raise ValueError("scope id")
        return ipaddress.ip_address(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not an IPv4 or IPv6 address literal (host names and scope ids are not accepted)") from None


def bind_server(host, port, handler):
    """The HTTP server bound to host:port. The IPv6 class sets address_family, which the IPv4 class does not."""
    address = ipaddress.ip_address(host)
    if address.version == 6:
        return Ipv6Server((str(address), port), handler)
    return ThreadingHTTPServer((str(address), port), handler)


def listen_url(host, port):
    return f"http://{f'[{host}]' if host.version == 6 else host}:{port}/v1"


def conversation_cache_notice(conversation_cache_mib):
    """One line for stderr when the conversation cache is off (--conversation-cache-mib 0, or --serial, where the default
    is 0), else None. A client that sends follow-up turns of a long conversation then prefills the whole conversation again
    on every turn. The batched server, ./crucible start and the Docker run line of docs/DOCKER.md use the value named here
    (tools/crucible_cli/measured.py; a test pins both)."""
    if conversation_cache_mib:
        return None
    return ("NOTICE: the conversation cache is off (--conversation-cache-mib 0): every follow-up turn prefills the whole "
            f"conversation again. Use --conversation-cache-mib {CONVERSATION_CACHE_MIB_DEFAULT} --host-reserve-mib "
            f"{HOST_RESERVE_MIB_DEFAULT}, the default of the batched server and ./crucible start.")


def ngram_notice(environ):
    """Warn before model loading when the table uses the engine's default GPU placement."""
    if environ.get("CRUCIBLE_PLE_HOST") == "1":
        return None
    return ("WARNING: the n-gram table uses GPU memory because CRUCIBLE_PLE_HOST is not 1. "
            "This can leave too little memory for the model and its sessions. "
            "Set CRUCIBLE_PLE_HOST=1 before you start the server to keep the table on the host.")


def hy4_start(args, parser):
    """The family switch at start (config.json model_type: hy4_format.is_hy4, qwen4_format.is_qwen4). A Flash-Next
    checkpoint gets build/engine/crucible. A Qwen4-35B-A3B checkpoint gets build/engine/crucible-qwen4 with default
    model name qwen4-35b-a3b and 1M native context. This release has no engine for a Hy4-flash checkpoint."""
    from . import hy4_format, qwen4_format
    build = Path(__file__).resolve().parents[1] / "build/engine"
    args.native_positions = ROPE_NATIVE_POSITIONS
    args.qwen4 = False
    if hy4_format.is_hy4(args.checkpoint):
        parser.error(f"{args.checkpoint} is a Hy4-flash checkpoint: this release has no engine for it")
    if qwen4_format.is_qwen4_dense(args.checkpoint):
        try:
            info = qwen4_format.qwen4_dense_config(args.checkpoint)
        except ValueError as exc:
            parser.error(str(exc))
        if args.dflash is not None:
            parser.error("--dflash is only supported for Qwen4-35B-A3B checkpoints")
        if args.engine is None: args.engine = build / qwen4_format.ENGINE_NAME
        if not args.model_name: args.model_name = qwen4_format.DENSE_MODEL_NAME
        args.native_positions = info["max_position_embeddings"]
        args.qwen4 = True
        return
    if qwen4_format.is_qwen4_moe(args.checkpoint):
        if args.engine is None: args.engine = build / qwen4_format.ENGINE_NAME
        if not args.model_name: args.model_name = qwen4_format.MODEL_NAME
        args.native_positions = qwen4_format.MAX_POSITION_EMBEDDINGS
        args.qwen4 = True
        return
    if args.dflash is not None:
        parser.error("--dflash is only supported for Qwen4-35B-A3B checkpoints")
    if args.engine is None: args.engine = build / "crucible"


def main():
    parser = argparse.ArgumentParser(description="Temporary local Crucible server (default 127.0.0.1:8790)")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--version", action="version", version=f"crucible {server_version()}")
    parser.add_argument("--no-update-check", action="store_true",
                        help="Do not ask GitHub for a newer release at start. CRUCIBLE_NO_UPDATE_CHECK=1 does the same. "
                             "The check is a notice only: it never updates anything.")
    # Default: build/engine/crucible.
    parser.add_argument("--engine", type=Path, default=None)
    parser.add_argument("--ctx", type=int, default=None,
                        help=f"Context tokens of each slot (default {CTX_DEFAULT}, the highest context without YaRN). "
                             "Above the native RoPE context (262144 for "
                             "Flash-Next, 1048576 for Qwen4), YaRN is on. When the layout "
                             "does not fit the free memory, the memory fit (--fit) can start a lower --ctx.")
    parser.add_argument("--model-id", default="crucible")
    # A second public model name (for example qwen3.8-flash-next). Its -abliterated form also selects the ablated mode:
    # clients that know the model by that name select the mode that way.
    parser.add_argument("--model-name", default="")
    parser.add_argument("--host", type=listen_address, default="127.0.0.1", metavar="ADDRESS",
                        help="Bind address: an IPv4 or IPv6 literal (default 127.0.0.1). An address that is not "
                             "private needs --api-key-file, including 0.0.0.0, :: and IPv4-mapped addresses. "
                             "A private LAN address starts without a key, with a warning. "
                             "Use --allowed-host and a firewall too.")
    parser.add_argument("--api-key-file", type=Path, default=None, metavar="PATH",
                        help="An absolute path of a file that holds the API key (one key of 32 to 256 characters). "
                             "Every request but GET /health then needs it: Authorization: Bearer KEY or x-api-key: KEY. "
                             "The file must be a regular file of the server user with mode 0600 (exit 78 otherwise). "
                             "The key is read once at start: to change it, replace the file and restart. "
                             "./crucible setup --bind ADDRESS makes the file.")
    parser.add_argument("--port", type=int, default=8790, help="Port (default 8790).")
    parser.add_argument("--streams", type=int, choices=range(1, 9), default=None,
                        help="Batch slots (default 1). The batched stack serves every request, including speculation.")
    parser.add_argument("--fit", choices=("auto", "off"), default=None,
                        help="Memory fit at start of the batched server (default auto): when the layout does not fit the free memory, the "
                             "engine starts with a smaller conversation cache, then fewer --streams at the same --ctx, "
                             "then (with one slot) a lower --ctx, and prints one line that says why. Tokens do not "
                             "change. off: a layout that does not fit stops the start (exit 4). Not with --serial.")
    parser.add_argument("--serial", action="store_true",
                        help="Serve with the serial worker: one request at a time, in a FIFO queue. It accepts draft_head "
                             "full, draft_adapt 1 and draft_q 0. Not with --streams.")
    parser.add_argument("--conversation-cache-mib", type=int, default=None, metavar="MiB",
                        help=f"Host memory for the saved states of conversations (default {CONVERSATION_CACHE_MIB_DEFAULT} "
                             f"with --host-reserve-mib {HOST_RESERVE_MIB_DEFAULT}, as ./crucible start; 0 with --serial). "
                             "0 turns it off: every follow-up turn then prefills the "
                             "whole conversation again. The memory fit can start a smaller cache.")
    parser.add_argument("--prefill", type=int, default=None)
    parser.add_argument("--host-reserve-mib", type=int, default=None, metavar="1024..131072",
                        help="Free host memory (MemAvailable less free CMA pages (CmaFree)) that each conversation "
                             f"cache save keeps (default {HOST_RESERVE_MIB_DEFAULT} with the default cache; 8192, the "
                             "engine's, with an explicit --conversation-cache-mib). On a unified-memory host the GPU "
                             "uses the same memory.")
    parser.add_argument("--admission-reserve-mib", type=int, default=None, metavar="1024..1048576",
                        help="Free memory (the smaller of host MemAvailable less free CMA pages (CmaFree) and device "
                             "free) kept at each start (default 9216 MiB: 8 GiB OS, 512 MiB plans, 512 MiB host "
                             "part). Batched server only. A low value leaves less memory for the OS; on a "
                             "unified-memory host the GPU uses the same memory. Cache saves keep --host-reserve-mib "
                             "separately.")
    parser.add_argument("--short-streams", type=int, default=0, help="Batch slots that hold only --short-ctx tokens.")
    parser.add_argument("--short-ctx", type=int, default=0)
    parser.add_argument("--packed-op", choices=("verify_step", "step"), default=None,
                        help="Batch decode with several sessions: packed verification (default verify_step) or the "
                             "G6c packed step.")
    # Default 10: 3 decoders at 32K keep a longest token gap of 0.66 s (3.0 s off) while
    # a new 32K prompt prefills; that prompt's TTFT grows about 11 percent.
    parser.add_argument("--prefill-interleave", type=int, default=None, metavar="LAYERS",
                        help="Batch mode (default 10): decoders run one pass after every LAYERS layers of another "
                             "request's prompt chunk (0 = off). Lower values cut the longest token gap and slow the prompt.")
    parser.add_argument("--interleave-min-rows", type=int, default=None, metavar="ROWS",
                        help="Batch mode: a prompt chunk with fewer rows runs without decode passes; it ends within the "
                             f"decode gap (default {INTERLEAVE_MIN_ROWS}; 0 = passes in every bulk chunk).")
    parser.add_argument("--session-replay", type=int, choices=(0, 1), default=None,
                        help="Session replay (default 1 with a conversation cache): a later turn resumes from the "
                             "previous turn's decode-time state when its prompt repeats the generated tokens. "
                             "Use 0 for the fresh-request path (exact reproduction of a request alone).")
    parser.add_argument("--extend-tool-tails", type=int, choices=(0, 1), default=None,
                        help="Session replay (default 1 with it): after a turn with tool calls, prefill the reply as "
                             "the next request renders it while the client runs its tools, so that request resumes "
                             "from the end of the reply. 0 turns it off.")
    parser.add_argument("--slot-resume", type=int, choices=(0, 1), default=None,
                        help="Batch serve with session replay (default 1): a turn that repeats the state still on "
                             "its slot resumes there with no host restore. 0 always restores from the host cache; "
                             "outputs are the same.")
    parser.add_argument("--slot-checkpoints", type=int, choices=(0, 1), default=None,
                        help="Batch serve with session replay (default 1): keep resume points on each slot at a "
                             "turn's start, last chunk boundary and prompt end, so a turn that leaves the previous "
                             "output prefills only the rest. 0 turns them off.")
    parser.add_argument("--cache-probation", type=int, choices=(0, 1), default=None,
                        help="Batch serve with a conversation cache (default 1): a state that no later request used "
                             "(for example a one-time summary request) leaves the cache first and never takes the "
                             "place of a live session's state. Outputs are the same; 0 turns it off.")
    parser.add_argument("--cache-idle-minutes", type=int, default=None, metavar="1..10080",
                        help="Batch serve with a conversation cache (default 30): a session state that no request "
                             "used for this many minutes may leave the host cache (to --state-dir when set).")
    parser.add_argument("--state-dir", type=Path, default=None, metavar="DIR",
                        help="Batch serve with session replay: write conversation states that the host cache evicts, "
                             "and the states at a stop, to this directory (mode 0700; any folder that only you can change, "
                             "also on another disk, but not a system folder), "
                             "so a later turn or a restarted server continues without a full prefill. Off by default. "
                             "DIR must be a folder of its own: a file of anything else in it stops the engine start. "
                             "Example: ~/.cache/crucible/states")
    parser.add_argument("--state-disk-gib", type=int, default=None, metavar="1..65536",
                        help="Largest size of the files in --state-dir (default 64 GiB).")
    parser.add_argument("--state-disk-write-gib-per-day", type=int, default=None, metavar="0..65536",
                        help="SSD wear guard: GiB that --state-dir may write in one local day, across restarts "
                             "(default 300). Above it, spills and stop flushes are refused; 0 only reads.")
    parser.add_argument("--state-disk-write-delay-ms", type=int, default=None, metavar="0..60000",
                        help="Tests only: each state write waits this long first (the same-second restore proof). "
                             "Its states go to their own folder. Default 0.")
    parser.add_argument("--client-request-id-header", default=None, metavar="NAME",
                        help=f"Name of the request header in which a gateway sends its id for the request. A valid value "
                             f"(1 to 64 characters of letters, digits and _ . : -) goes to the log lines as client_request_id; "
                             f"it is never part of a reply. It replaces {CLIENT_REQUEST_ID_HEADER_ENV}. "
                             "Default: X-Client-Request-Id.")
    parser.add_argument("--allowed-host", action="append", default=[], metavar="HOST[:PORT]",
                        help=f"Strict mode: refuse (HTTP 403) every request whose Host header is not listed. Repeat the "
                             f"flag or use commas; HOST without a port matches any port; the match ignores case. It "
                             f"replaces {ALLOWED_HOSTS_ENV} (same format). Default: any Host is accepted, which a "
                             "reverse proxy needs; strict mode is the defence against DNS rebinding, so use it where a "
                             "browser can reach the server, for example --allowed-host 127.0.0.1,localhost,[::1].")
    parser.add_argument("--lenient-fields", choices=("on", "off"), default=None,
                        help="on: ignore an allow-list of request fields that cannot change the tokens (user, metadata, "
                             "neutral sampling values, docs/OPENAI_CLIENTS.md); every other unknown field is still "
                             "refused. off: strict mode, every unknown field is refused. Default on, or "
                             "CRUCIBLE_LENIENT_FIELDS (0 turns it off).")
    parser.add_argument("--clamp-max-tokens", action=argparse.BooleanOptionalAction, default=True,
                        help="Lower max_tokens to the context room instead of rejecting the request (default on, as "
                             "./crucible start). --no-clamp-max-tokens refuses such a request with HTTP 400.")
    parser.add_argument("--yarn-reply-reserve", type=int, default=None, metavar=f"1..{MAX_COUNT}",
                        help=f"YaRN servers only (--ctx above 262144 or CRUCIBLE_ROPE_MODE=auto:F): a request is plain "
                             f"when its prompt plus min(max_tokens, N) - 1 fits 262144 positions, else YaRN. The server "
                             f"lowers the max_tokens of a plain request to that limit; a reply that reaches it ends with "
                             f"finish_reason length, and the next request runs YaRN (default {YARN_REPLY_RESERVE}).")
    parser.add_argument("--temperature", type=float, default=None, metavar="0..2",
                        help="Server default temperature for requests that send none (default 0, greedy). A request "
                             "with logprobs and no temperature stays at 0. A request field always wins.")
    parser.add_argument("--top-k", type=int, default=None, metavar="0..248320",
                        help="Server default top_k for requests that send none (default 0, off).")
    parser.add_argument("--top-p", type=float, default=None, metavar="0..1",
                        help="Server default top_p for requests that send none (default 1, off).")
    parser.add_argument("--min-p", type=float, default=None, metavar="0..1",
                        help="Server default min_p for requests that send none (default 0, off).")
    parser.add_argument("--presence-penalty", type=float, default=None, metavar="-2..2",
                        help="Server default presence_penalty for requests that send none (default 0, off; a Qwen4 "
                             "non-thinking request gets 1.5, the vendor value). A scoring request keeps 0.")
    parser.add_argument("--output-sampling-preset", choices=("none", "vendor-non-thinking"), default="none",
                        help="Default output_sampling applied after </think> for thinking chat requests that send no "
                             "output_sampling (default none: single-phase sampling; vendor-non-thinking: Qwen4 "
                             "non-thinking values).")
    # Default max, so a client that sends no count is not cut at 128 tokens. ./crucible start runs this server, so
    # it gets the same default. The library default (api.ServerDefaults, 128) stays for direct callers of validate_request.
    parser.add_argument("--default-max-tokens", default=MAX_ALL, metavar=f"1..{MAX_COUNT}|max",
                        help="Output tokens for a request that sends no max_tokens or max_completion_tokens (default "
                             "max: all the context room after its prompt). A request count is not changed.")
    parser.add_argument("--max-body-mib", type=int, default=None, metavar="N",
                        help="Largest request body: 1..64 MiB, or 1..1024 MiB with --vision (default 256). The default "
                             "holds 16 bytes for each --ctx token, at least 1 MiB: 1 at 32768, 4 at 262144, 8 at 524288. "
                             "./crucible passes --max-body-mib 16.")
    parser.add_argument("--vision", action="store_true",
                        help="Load the vision tower and accept image_url parts (base64 data: URLs).")
    parser.add_argument("--vision-max-pixels", type=int, default=None,
                        help="Downscale larger images to this pixel count (default 2560*1440, as Halogen).")
    parser.add_argument("--vision-max-images", type=int, default=None, metavar="N",
                        help="Most images in one request (default and limit 256).")
    parser.add_argument("--vision-max-image-mib", type=int, default=None, metavar="N",
                        help="Largest encoded image in MiB (default 16).")
    parser.add_argument("--thinking-answer-room", default="auto", metavar="auto|N",
                        help="Tokens of max_tokens kept for the answer of a thinking request. auto is Halogen's "
                             "max(1024, 15%% of max_tokens); 0 lets thinking use all of max_tokens.")
    parser.add_argument("--min-thinking-tokens", type=int, default=MIN_THINKING_DEFAULT, metavar="N",
                        help="A thinking request with no explicit thinking budget is served with thinking off when "
                             "the answer room leaves fewer than N tokens before the close (default "
                             f"{MIN_THINKING_DEFAULT}; 0 = never). Below it the forced close sentence is a large part "
                             "of the thinking.")
    parser.add_argument("--max-thinking-tokens", type=int, default=None, metavar="N",
                        help="Server default thinking budget. A request's own budget wins.")
    parser.add_argument("--stream-tool-calls", choices=("on", "off"), default="on",
                        help="Stream tool-call ids, names and string arguments as they are written (default on).")
    parser.add_argument("--end-of-turn-guard", choices=("on", "off"), default="on",
                        help="An end-of-turn token (<|im_end|> or <|endoftext|>) that the model writes inside its "
                             "reasoning (16 a reply) or inside an open tool call (4 a reply) is kept as text and "
                             "generation goes on, as in Halogen. A model that quotes a chat template then does not "
                             "end its reply there. Chat requests only (default on; off: the token ends the reply, "
                             "as before).")
    parser.add_argument("--max-requests-per-client", type=int, default=0, choices=range(0, 65), metavar="0..64",
                        help="Open completion requests per client address (0, the default: no limit). "
                             "All loopback clients share one address.")
    parser.add_argument("--log-engine-errors", action="store_true",
                        help="Also log the raw text of engine errors that are not known engine messages. Off by default: "
                             "such a text could quote request content, so use it only to debug with your own data.")
    # RA-8: content is client data. A tool result that quotes a chat template must not forge a turn or a tool call.
    parser.add_argument("--content-special-tokens", choices=("text", "parse"), default="text",
                        help="Special-token strings such as <|im_end|> or <tool_call> in message content, tool results, "
                             "tool arguments and tool definitions: text (default) encodes them as plain text; parse "
                             "makes them control tokens, as before. Only the chat template writes control tokens with "
                             "text. Prompts with no such string get the same IDs in both modes.")
    parser.add_argument("--lookup", type=int, default=LOOKUP_DEPTH, choices=range(0, LOOKUP_DEPTH + 1),
                        metavar=f"0..{LOOKUP_DEPTH}",
                        help=f"Prompt lookup depth for speculative requests (default {LOOKUP_DEPTH}; 0 turns it off). "
                             "It copies earlier prompt or output tokens as drafts; outputs do not change.")
    parser.add_argument("--mtp-window", type=int, default=MTP_WINDOW, metavar=f"0..{MAX_MTP_WINDOW}",
                        help=f"MTP warm-up rows (mtp_prefix) for requests that set none (default {MTP_WINDOW}; 0 "
                             "warms the whole prompt). It changes only the drafts at an equal restore point.")
    parser.add_argument("--draft-capture", type=Path, default=None, metavar="DIR",
                        help="Batch mode, default off: write draft vocabulary data of finished turns to DIR "
                             "(absolute, made 0700). Never text, request IDs or times finer than the day.")
    parser.add_argument("--draft-capture-mode", choices=("counts", "tokens"), default="counts",
                        help="counts (default): block counts of generated tokens per day and turn class, numbers "
                             "only; it never writes a token ID. tokens: a token ID spool for the machine-only "
                             "training pipeline; only this exact value turns it on, and it needs the user's "
                             "explicit approval.")
    parser.add_argument("--draft-capture-max-gib", type=int, default=None, metavar="1..1024",
                        help="tokens mode: the spool size limit over all days (default 8).")
    parser.add_argument("--draft-blocks", type=Path, default=None, metavar="FILE",
                        help="Batch mode: the draft head's 128-token vocabulary blocks (sorted unique IDs, comma-"
                             "separated; default the built-in 64K head). It changes only the drafts, never an "
                             "output.")
    parser.add_argument("--dflash", type=Path, default=None, metavar="DIR",
                        help="Qwen4-35B-A3B serial mode (--serial): directory of a DFlash2 parallel drafter "
                             "checkpoint. Lossless verification keeps exact target outputs.")
    parser.add_argument("--draft-stats", action="store_true",
                        help="Batch mode, default off (needs --draft-capture in counts mode): also write "
                             "counts of draft tokens by position, turn class and rejected target token to "
                             "DIR/draft-stats-DAY.json. Counts of single token IDs only; the engine merges each "
                             "request before it reports.")
    parser.add_argument("--default-thinking", choices=("on", "off"), default=None,
                        help="Thinking for chat requests that set no thinking field (default on for a Qwen4 checkpoint, "
                             "effort high, as the Qwen card; off for the other models). The checkpoint template, other engines, "
                             "and Halogen use on; off keeps older clients and benchmarks unchanged.")
    parser.add_argument("--systemd", action="store_true",
                        help="Run as a systemd Type=notify service (the unit that ./crucible service install writes sets "
                             "it): tell systemd when the engine is loaded and the port listens, feed the watchdog while "
                             "the engine makes progress, and exit with code 3 when the engine stops. Needs NOTIFY_SOCKET.")
    parser.add_argument("--watchdog-stall-seconds", type=int, default=None, metavar="10..600",
                        help=f"With --systemd: stop feeding the systemd watchdog when the engine sent no line for this long "
                             f"(default {WATCHDOG_STALL_DEFAULT}). A hung engine is found within this time plus WatchdogSec.")
    args = parser.parse_args()
    hy4_start(args, parser)
    # Qwen4: thinking on by default (the Qwen card; template effort high, qwen4_format.template_effort).
    default_thinking = (args.default_thinking or ("on" if args.qwen4 else "off")) == "on"
    # The three service names leave the environment here, so that no later child process inherits them.
    notifier = Notifier.from_environ(os.environ)
    if not args.systemd:
        notifier = Notifier()  # without the flag nothing changes: the server sends nothing, whatever the environment holds
    elif not notifier.enabled:
        parser.error("--systemd needs NOTIFY_SOCKET (run it from a systemd Type=notify unit)" +
                     (f": {notifier.refused}" if notifier.refused else ""))
    if args.watchdog_stall_seconds is not None and not args.systemd:
        parser.error("--watchdog-stall-seconds needs --systemd")
    if args.watchdog_stall_seconds is None: args.watchdog_stall_seconds = WATCHDOG_STALL_DEFAULT
    if not 10 <= args.watchdog_stall_seconds <= 600:
        parser.error("--watchdog-stall-seconds must be in [10,600]")
    if args.serial and args.fit is not None:
        parser.error("--fit applies to the batched server only; remove it with --serial")
    if args.serial and args.streams is not None:
        parser.error("--serial runs one request at a time; do not use it with --streams")
    if not args.serial and args.streams is None:
        args.streams = 1  # the batched stack is the default; --streams 1 equals the old serial output.
    # Public an earlier change: a start with no flags gets the context and cache of ./crucible start. A Hy4-flash checkpoint (hy4 is
    # not None) keeps 32,768 and no cache. The cache default needs the memory fit of the batched server, so --serial keeps 0.
    if args.ctx is None:
        args.ctx = CTX_DEFAULT
    if args.conversation_cache_mib is None:
        args.conversation_cache_mib = 0
        if not args.serial:
            args.conversation_cache_mib = CONVERSATION_CACHE_MIB_DEFAULT
            if args.host_reserve_mib is None:
                args.host_reserve_mib = HOST_RESERVE_MIB_DEFAULT
    # These options exist only in the batched stack: None means "not given", so that --serial can refuse them.
    batch_only = {"--slot-resume": args.slot_resume, "--slot-checkpoints": args.slot_checkpoints,
                  "--packed-op": args.packed_op, "--prefill-interleave": args.prefill_interleave,
                  "--interleave-min-rows": args.interleave_min_rows,
                  "--draft-capture": args.draft_capture, "--draft-blocks": args.draft_blocks,
                  "--admission-reserve-mib": args.admission_reserve_mib}
    for flag, value in batch_only.items():
        if args.serial and value is not None:
            parser.error(f"{flag} needs the batched stack; do not use it with --serial")
    if args.serial and args.output_sampling_preset != "none":
        parser.error("--output-sampling-preset needs the batched stack; do not use it with --serial")
    if args.packed_op is None: args.packed_op = "verify_step"
    if args.prefill_interleave is None: args.prefill_interleave = 10
    if args.interleave_min_rows is None: args.interleave_min_rows = INTERLEAVE_MIN_ROWS
    room = args.thinking_answer_room
    if room != "auto" and not (room.isdecimal() and int(room) <= 262144):
        parser.error("--thinking-answer-room must be auto or a token count in [0,262144]")
    try:
        sampling = {name: getattr(args, name) for name in ("temperature", "top_k", "top_p", "min_p", "presence_penalty")
                    if getattr(args, name) is not None}
        count = args.default_max_tokens
        if count != MAX_ALL and not count.isdecimal():
            parser.error(f"--default-max-tokens must be a count in [1,{MAX_COUNT}] or {MAX_ALL}")
        count = count if count == MAX_ALL else int(count)
        non_thinking = None
        if getattr(args, "qwen4", False):
            # Apply the Qwen model card defaults for the request's thinking mode, under any serve flags.
            from .qwen4_format import VENDOR_NON_THINKING, VENDOR_THINKING
            non_thinking = ServerDefaults.checked(**(VENDOR_NON_THINKING | sampling), max_tokens=count)
            sampling = VENDOR_THINKING | sampling
        defaults = ServerDefaults.checked(**sampling, max_tokens=count, non_thinking=non_thinking,
                                          output_sampling_preset=args.output_sampling_preset)
    except ApiError as error:
        parser.error(f"{error} (server default)")
    if not 0 <= args.mtp_window <= MAX_MTP_WINDOW:
        parser.error(f"--mtp-window must be in [0,{MAX_MTP_WINDOW}]")
    if args.draft_capture is not None and not args.draft_capture.is_absolute():
        parser.error("--draft-capture must be an absolute directory path")
    if args.draft_stats and (args.draft_capture is None or args.draft_capture_mode != "counts" or args.serial):
        parser.error("--draft-stats needs --draft-capture in counts mode and the batch server")
    if args.draft_capture is None and (args.draft_capture_mode != "counts" or args.draft_capture_max_gib is not None):
        parser.error("--draft-capture-mode and --draft-capture-max-gib need --draft-capture")
    if args.draft_capture_max_gib is not None and (args.draft_capture_mode != "tokens" or
                                                   not 1 <= args.draft_capture_max_gib <= 1024):
        parser.error("--draft-capture-max-gib needs --draft-capture-mode tokens and a value in [1,1024]")
    if args.draft_blocks is not None:
        if not args.draft_blocks.is_absolute() or not args.draft_blocks.is_file():
            parser.error("--draft-blocks must be an absolute path of an existing file")
        # The engine reads at most 64 KiB (kDraftBlocksFileMax); the full 1940-block selection is about 10 KB.
        if not 0 < args.draft_blocks.stat().st_size <= DRAFT_BLOCKS_FILE_MAX:
            parser.error(f"--draft-blocks must be a file of 1 to {DRAFT_BLOCKS_FILE_MAX} bytes")
    if args.dflash is not None:
        args.dflash = args.dflash.expanduser()
        if not args.serial:
            parser.error("--dflash requires --serial (batched mode does not support DFlash2 yet)")
        if args.conversation_cache_mib or args.session_replay:
            parser.error("--dflash does not support --conversation-cache-mib or --session-replay yet")
        if not args.dflash.is_dir():
            parser.error("--dflash must be an existing directory")
    if not 0 <= args.min_thinking_tokens <= 262144:
        parser.error("--min-thinking-tokens must be in [0,262144]")
    if args.max_thinking_tokens is not None and not 1 <= args.max_thinking_tokens <= 262144:
        parser.error("--max-thinking-tokens must be in [1,262144]")
    # Y2: above native_positions the engine needs a YaRN word (server/rope.py); at or below it every request stays plain.
    native_positions = getattr(args, "native_positions", ROPE_NATIVE_POSITIONS)
    if error := context_error(args.ctx, os.environ, native_positions=native_positions):
        parser.error(error)
    rope_reserve = rope_word = None
    if reserve_word(word := os.environ.get(ROPE_ENV) or implied_word(args.ctx, os.environ, native_positions=native_positions)):
        rope_reserve = YARN_REPLY_RESERVE if args.yarn_reply_reserve is None else args.yarn_reply_reserve
        rope_word = word
    if args.yarn_reply_reserve is not None and (rope_reserve is None or not 1 <= rope_reserve <= MAX_COUNT):
        parser.error(f"--yarn-reply-reserve needs a count in [1,{MAX_COUNT}] and a YaRN context (--ctx above 262144 "
                     f"or {ROPE_ENV}=auto:2 or auto:4)")
    if (not 0 <= args.conversation_cache_mib <= MAX_CONVERSATION_CACHE_MIB or
            (args.prefill is not None and not 0 <= args.prefill <= 4096)):
        parser.error(f"The cache must fit 0..{MAX_CONVERSATION_CACHE_MIB} MiB. Prefill rows must fit 0..4096.")
    if (args.short_streams or args.short_ctx) and (args.serial or not 0 < args.short_streams < args.streams or
                                              not 0 < args.short_ctx < args.ctx):
        parser.error("--short-streams needs 1..streams-1 slots (not with --serial) and --short-ctx below --ctx")
    if args.host_reserve_mib is not None and (not args.conversation_cache_mib or
                                              not 1024 <= args.host_reserve_mib <= MAX_CONVERSATION_CACHE_MIB):
        parser.error(f"--host-reserve-mib needs --conversation-cache-mib and a value in [1024,{MAX_CONVERSATION_CACHE_MIB}]")
    if args.admission_reserve_mib is not None and not 1024 <= args.admission_reserve_mib <= 1048576:
        parser.error("--admission-reserve-mib must be in [1024,1048576] MiB")
    if args.session_replay and not args.conversation_cache_mib:
        parser.error("--session-replay needs --conversation-cache-mib")
    # Design decision (Oct 4): replay is the default whenever a conversation cache exists.
    if args.session_replay is None:
        args.session_replay = 1 if args.conversation_cache_mib else 0
    if args.extend_tool_tails and not args.session_replay:
        parser.error("--extend-tool-tails needs session replay (a conversation cache)")
    if args.extend_tool_tails is None:
        args.extend_tool_tails = args.session_replay
    if args.state_dir is not None:
        if args.serial or not args.session_replay:
            parser.error("--state-dir needs session replay (a conversation cache) and not --serial")
        if error := state_dir_error(os.environ, args.ctx, native_positions=native_positions):
            parser.error(error)
        args.state_dir = args.state_dir.expanduser().absolute()
    if args.cache_idle_minutes is not None and (args.serial or not args.conversation_cache_mib or
                                                not 1 <= args.cache_idle_minutes <= 10080):
        parser.error("--cache-idle-minutes needs --conversation-cache-mib, a value in [1,10080], and not --serial")
    if args.cache_probation is not None and (args.serial or not args.conversation_cache_mib):
        parser.error("--cache-probation needs --conversation-cache-mib and not --serial")
    if args.state_disk_write_gib_per_day is not None and (args.state_dir is None or
                                                          not 0 <= args.state_disk_write_gib_per_day <= 65536):
        parser.error("--state-disk-write-gib-per-day needs --state-dir and a value in [0,65536]")
    if args.state_disk_write_delay_ms is not None and (args.state_dir is None or
                                                       not 0 <= args.state_disk_write_delay_ms <= 60000):
        parser.error("--state-disk-write-delay-ms needs --state-dir and a value in [0,60000]")
    if args.state_disk_gib is not None and (args.state_dir is None or not 1 <= args.state_disk_gib <= 65536):
        parser.error("--state-disk-gib needs --state-dir and a value in [1,65536]")
    if args.vision_max_pixels is not None and (not args.vision or not 65536 <= args.vision_max_pixels <= 4194304):
        parser.error("--vision-max-pixels needs --vision and a value in [65536,4194304]")
    for flag, value, high in (("--vision-max-images", args.vision_max_images, 256),
                              ("--vision-max-image-mib", args.vision_max_image_mib, 64)):
        if value is not None and (not args.vision or not 1 <= value <= high):
            parser.error(f"{flag} needs --vision and a value in [1,{high}]")
    vision = None
    if args.vision:
        from . import vision as vision_module
        from .hy4_format import is_hy4
        from .vision import HY4_VISION, QWEN_VISION, MAX_IMAGES, MAX_IMAGE_BYTES, tower_fault
        if fault := tower_fault(args.checkpoint):
            parser.error("--vision: " + fault)
        family = HY4_VISION if is_hy4(args.checkpoint) else QWEN_VISION
        # The image tokens of one request must fit the context (review F2: no aggregate pixel cap otherwise).
        vision = vision_module.VisionSettings(
            max_image_tokens=args.ctx, max_pixels=args.vision_max_pixels or family.max_pixels, family=family,
            max_images=args.vision_max_images or MAX_IMAGES,
            max_image_bytes=args.vision_max_image_mib << 20 if args.vision_max_image_mib else MAX_IMAGE_BYTES)
    from .vision import VISION_BODY_MIB, VISION_BODY_MIB_MAX
    from .http import context_body_mib
    body_high = VISION_BODY_MIB_MAX if args.vision else 64
    if args.max_body_mib is not None and not 1 <= args.max_body_mib <= body_high:
        parser.error(f"--max-body-mib must be in [1,{body_high}]" + ("" if args.vision else " without --vision"))
    if args.max_body_mib is None:
        # the default body holds a text prompt that fills --ctx, so a 524,288-token YaRN server does not refuse
        # a long prompt with 413 before it reaches the tokenizer. The default context (262144) keeps 4 MiB.
        args.max_body_mib = min(body_high, max(VISION_BODY_MIB if args.vision else 1, context_body_mib(args.ctx)))
    engine_options = ("--vision", "1") if args.vision else ()
    # Sent only when set, so the default engine command stays as before; the engine prints its reserve at startup.
    if args.host_reserve_mib is not None:
        engine_options += ("--host-reserve-mib", str(args.host_reserve_mib))
    if args.admission_reserve_mib is not None:
        engine_options += ("--admission-reserve-mib", str(args.admission_reserve_mib))
    if args.draft_blocks is not None:
        engine_options += ("--draft-blocks", str(args.draft_blocks))
    if args.dflash is not None:
        engine_options += ("--dflash", str(args.dflash))
    try:
        allowed_hosts = resolve_allowed_hosts(args.allowed_host, os.environ)
    except HostError as error:
        parser.error(str(error))
    try:
        request_id_header = resolve_client_request_id_header(args.client_request_id_header, os.environ)
    except HeaderNameError as error:
        parser.error(str(error))
    try:
        lenient_fields = lenient.resolve(args.lenient_fields, os.environ)
    except ValueError as error:
        parser.error(str(error))
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be in [1024,65535]")
    if not args.model_id or len(args.model_id) > 200:
        parser.error("--model-id must contain 1 to 200 characters")
    if len(args.model_name) > 200:
        parser.error("--model-name must contain at most 200 characters")
    if args.api_key_file is not None:
        args.api_key_file = args.api_key_file.expanduser()
        if not args.api_key_file.is_absolute():
            parser.error("--api-key-file must be an absolute path")
    open_in_container = container_open_bind(args.host, os.environ)
    if refusal := bind_error(args.host, args.api_key_file is not None, os.environ):
        parser.error(refusal)
    if args.api_key_file is None and allowed_hosts is None and not open_in_container:
        # An unkeyed server must not accept a DNS-rebinding Host, including on hand starts.
        # The Docker image on 0.0.0.0 or :: keeps no default list, as in v0.37.2: docs/DOCKER.md warns.
        names = ["localhost", "127.0.0.1", "[::1]"]
        if not args.host.is_unspecified:
            names.append(f"[{args.host}]" if args.host.version == 6 else str(args.host))
        allowed_hosts = resolve_allowed_hosts(list(dict.fromkeys(names)), {})
    api_gate = None
    if args.api_key_file is not None:
        try:
            api_gate = KeyGate(load_digest(args.api_key_file))
        except KeyFileError as error:
            print(f"server error: {error}", file=sys.stderr, flush=True)
            return EXIT_BAD_KEY_FILE
    metrics.LOG_ENGINE_TEXT = args.log_engine_errors
    # --ctx above 262,144 alone turns YaRN on (one binary, a start option). The engine reads the word;
    # at or below 262,144 the server sets nothing, so the engine starts as today.
    if word := implied_word(args.ctx, os.environ, native_positions=native_positions):
        os.environ[ROPE_ENV] = word
        print(f"rope: --ctx {args.ctx} starts the engine with {ROPE_ENV}={word} (plain at or below {native_positions} positions, "
              "YaRN above)", file=sys.stderr, flush=True)
    def stop(_signal, _frame):
        # REPORT C an earlier change: the first SIGTERM or SIGINT starts the stop; later ones are ignored, so a second Ctrl-C or kill
        # cannot end the server while the engine still saves its states and holds its memory.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt
    old_handlers = signal.signal(signal.SIGTERM, stop), signal.signal(signal.SIGINT, stop)
    backend = None
    server = None
    capture = None
    watchdog = None
    exit_code = 0
    if args.draft_capture is not None:
        from .draft_capture import DraftCapture
        try:
            capture = DraftCapture(args.draft_capture, mode=args.draft_capture_mode,
                                   max_bytes=(args.draft_capture_max_gib or 8) << 30,
                                   draft_stats=args.draft_stats)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"draft capture: {error}", file=sys.stderr, flush=True)
            return 2
        print(f"draft capture: {capture.mode} mode" + (", per-token draft stats on" if args.draft_stats else ""),
              file=sys.stderr, flush=True)
    # --dflash refuses a conversation cache: the notice would name a flag that it cannot use.
    if args.dflash is None and (notice := conversation_cache_notice(args.conversation_cache_mib)):
        print(notice, file=sys.stderr, flush=True)
    if notice := ngram_notice(os.environ):
        print(notice, file=sys.stderr, flush=True)
    notifier.send("STATUS=loading the model")
    if args.systemd and notifier.watchdog_seconds and args.watchdog_stall_seconds + notifier.watchdog_seconds > 90:
        print(f"WARNING: stall {args.watchdog_stall_seconds} s + WatchdogSec {notifier.watchdog_seconds:g} s is more than "
              "90 s: a hung engine is found later than the target.", file=sys.stderr, flush=True)
    try:
        tokenizer = ModelTokenizer(args.checkpoint, content_special_tokens=args.content_special_tokens)
        if args.serial:
            backend = EngineBackend(args.engine, args.checkpoint, args.ctx,
                                    args.conversation_cache_mib, args.prefill,
                                    engine_options=(("--session-replay", "1") if args.session_replay else ()) +
                                                   engine_options, lookup=args.lookup)
        else:
            from .batch_backend import BatchedEngineBackend
            backend = BatchedEngineBackend(args.engine, args.checkpoint, args.ctx, streams=args.streams, prefill=args.prefill,
                                           conversation_cache_mib=args.conversation_cache_mib,
                                           short_streams=args.short_streams, short_ctx=args.short_ctx,
                                           packed_op=args.packed_op, session_replay=bool(args.session_replay),
                                           slot_resume=args.slot_resume, slot_checkpoints=args.slot_checkpoints,
                                           prefill_interleave=args.prefill_interleave,
                                           interleave_min_rows=args.interleave_min_rows,
                                           state_dir=None if args.state_dir is None else str(args.state_dir),
                                           state_disk_gib=args.state_disk_gib, cache_probation=args.cache_probation,
                                           state_write_gib_per_day=args.state_disk_write_gib_per_day,
                                           state_write_delay_ms=args.state_disk_write_delay_ms,
                                           cache_idle_minutes=args.cache_idle_minutes,
                                           engine_options=engine_options,
                                           lookup=args.lookup, mtp_window=args.mtp_window, fit=args.fit or "auto")
            backend.draft_detail = args.draft_stats
            # A ping must fit well inside the stall time (the default 50 s gives the design's 10 s).
            if args.systemd: backend.ping_idle_seconds = min(10.0, args.watchdog_stall_seconds / 5)
        if defaults.output_sampling_preset != "none" and not getattr(backend, "output_sampling_ready", False):
            print("server error: --output-sampling-preset requires an engine with output_sampling support",
                  file=sys.stderr, flush=True)
            return 2
        server = bind_server(args.host, args.port, handler_for(
            Service(backend, tokenizer, args.model_id, model_name=args.model_name,
                    clamp_max_tokens=args.clamp_max_tokens,
                    default_thinking=default_thinking, max_body_mib=args.max_body_mib,
                    thinking_answer_room=None if room == "auto" else int(room),
                    max_thinking_tokens=args.max_thinking_tokens, min_thinking_tokens=args.min_thinking_tokens,
                    stream_tool_calls=args.stream_tool_calls == "on", end_of_turn_guard=args.end_of_turn_guard == "on",
                    max_requests_per_client=args.max_requests_per_client, vision=vision,
                    default_mtp_prefix=args.mtp_window, capture=capture, allowed_hosts=allowed_hosts,
                    defaults=defaults, client_request_id_header=request_id_header, rope_reserve=rope_reserve,
                    rope_word=rope_word, api_key=api_gate, lenient_fields=lenient_fields,
                    extend_tool_tails=bool(args.extend_tool_tails))))
        server.daemon_threads = True
        print(startup_line(), file=sys.stderr, flush=True)
        if fit := memory_fit.backend_fit(backend):
            holders = memory_fit.memory_holders_now(exclude={os.getpid(), backend.process.pid})
            print(memory_fit.fit_line(fit, holders), file=sys.stderr, flush=True)
        if sessions := memory_fit.sessions_line(backend):
            print(sessions, file=sys.stderr, flush=True)
        # The switch changes prompt IDs, so the startup line records it with the address.
        print(f"Crucible is ready at {listen_url(args.host, args.port)} (content special tokens: "
              f"{args.content_special_tokens})", file=sys.stderr, flush=True)
        if lenient_fields:
            print("Lenient request fields: on (an allow-list of fields is ignored; see docs/OPENAI_CLIENTS.md).",
                  file=sys.stderr, flush=True)
        if api_gate is not None:
            print(f"API key required for every request but GET /health (key file {args.api_key_file}).",
                  file=sys.stderr, flush=True)
        if open_in_container and api_gate is None:
            print(f"WARNING: no API key, and {args.host} listens on every address of the container. A published port on "
                  "all addresses is an open server: publish only to 127.0.0.1 (-p 127.0.0.1:8790:8790), or use "
                  "--api-key-file.", file=sys.stderr, flush=True)
        elif api_gate is None and not is_loopback(args.host):
            address = f"[{args.host}]" if args.host.version == 6 else str(args.host)
            print(f"WARNING: no API key on {address}:{args.port}. Every device that can reach this server can send prompts "
                  "and fill its sessions. Add a key with: ./crucible setup --api-key", file=sys.stderr, flush=True)
        elif not is_loopback(args.host):
            print(f"WARNING: listening on {args.host}, which is not loopback. Every machine that can reach this "
                  "address can send requests, and the API key is its only protection. Use --allowed-host (strict "
                  "Host mode), a firewall and TLS (a reverse proxy).", file=sys.stderr, flush=True)
        if allowed_hosts:
            print("Host check: only " + ", ".join(host + (":" + port if port else "") for host, port in allowed_hosts),
                  file=sys.stderr, flush=True)
        else:
            print("Host check: off (any Host)", file=sys.stderr, flush=True)
        if defaults.describe():
            print("Request defaults: " + defaults.describe(), file=sys.stderr, flush=True)
        update_check.start(server_version(), label=server_label(), disabled=args.no_update_check)
        watchdog = Watchdog(notifier, backend, server, stall_seconds=args.watchdog_stall_seconds)
        if args.systemd:
            notifier.send("READY=1\nSTATUS=ready")
        watchdog.start()
        server.serve_forever()
        if watchdog is not None and watchdog.fatal_exit:
            exit_code = EXIT_ENGINE_STOPPED
            notifier.send("STOPPING=1")
    except KeyboardInterrupt:
        notifier.send("STOPPING=1\nSTATUS=stopping: saving conversation states (85 s at most)")
    except AdmissionRefused as error:
        print(f"server error: {error}", file=sys.stderr, flush=True)
        return 4
    except Exception as error:
        print(f"server error: {error}", file=sys.stderr)
        return 1
    finally:
        if watchdog is not None:
            watchdog.stop()
        if server is not None:
            server.server_close()
        # The capture writes its last sums before the engine stops, and the engine stops even if that fails.
        try:
            if capture is not None:
                capture.close()
        finally:
            if backend is not None:
                backend.close()
                notifier.close()
        # The engine has exited: a caller in the same process (a test) gets its own handlers back.
        signal.signal(signal.SIGTERM, old_handlers[0])
        signal.signal(signal.SIGINT, old_handlers[1])
    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
