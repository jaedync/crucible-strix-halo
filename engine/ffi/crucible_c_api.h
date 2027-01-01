/* Crucible engine C ABI: the smallest opaque-handle interface over BatchSession<Engine>.
 *
 * Rules:
 * - Every entry point returns int32_t: CRUCIBLE_OK (0) or a negative crucible_status_t. No C++ exception crosses it.
 * - After a negative return, crucible_last_error() copies a UTF-8 message of that failure (per thread).
 * - The thread that called crucible_engine_load owns the engine and its sessions. A call from another thread
 *   returns CRUCIBLE_E_WRONG_THREAD; the HIP device state belongs to that thread. Free the engine before the owner
 *   thread ends: no other thread can free it.
 * - Every struct starts with uint32_t struct_size. The caller sets it to sizeof of its copy of the struct. A size
 *   below the version 1 layout or above the size this library knows returns CRUCIBLE_E_ABI (fail closed). The
 *   structs have no tail padding. The library writes only struct_size bytes of an output struct.
 * - Events reach the callback synchronously, on the calling thread, during the call. Pointers inside an event are
 *   valid only during the callback. The callback must not call into this ABI (CRUCIBLE_E_REENTRANT, including
 *   crucible_engine_load, crucible_serve_start, and the get_info functions). The callback must not throw or unwind: if
 *   a C++ callback throws, the library still delivers every event of the call and then returns CRUCIBLE_E_UNKNOWN.
 * - An engine load has at most one session in ABI version 1 (the engine configures its serve slots once); a
 *   second crucible_session_create returns CRUCIBLE_E_BUSY. Free the session before its engine
 *   (crucible_engine_free returns CRUCIBLE_E_BUSY otherwise). After CRUCIBLE_E_POISONED, free both and load again.
 * - Process limits of the real engine (not of the CPU fake):
 *   - One loaded engine per process: the engine keeps device globals per process. A second crucible_engine_load
 *     returns CRUCIBLE_E_BUSY until the first engine is freed.
 *   - A HIP runtime error (HIP_OK) inside a call returns CRUCIBLE_E_DEVICE and poisons the session and its engine;
 *     an invalid CRUCIBLE_* environment switch returns CRUCIBLE_E_CONFIG; a checkpoint that does not load returns
 *     CRUCIBLE_E_ENGINE. The message also goes to stderr. A HIP error inside a free, or in a destructor during a
 *     call, is printed and counted; the call or free completes, returns CRUCIBLE_E_DEVICE and poisons the engine.
 *   - A load that fails part way can keep device memory that it allocated (the static weight arena and the stage
 *     buffers of the loader have no owner that frees them on an error). A later load in the same process can then
 *     run out of device memory: after a failed load, prefer a new process.
 *   - Other internal checks of the engine (std::exit and std::abort on an invariant or a context overflow, and HIP
 *     errors on engine threads other than the caller's) still end the process.
 *   - crucible_engine_load and crucible_serve_start apply HIP environment defaults (HSA_USERPTR_FOR_PAGED_MEM,
 *     HSA_SVM_FOR_PAGED_MEM, HSA_USE_SVM and GPU_PINNED_MIN_XFER_SIZE). Explicit values stay.
 *     Only a single-threaded process can call setenv here.
 *     In a multi-threaded process, pre-set all four variables before starting threads or the call fails closed
 *     (errno = EPERM). The engine also reads CRUCIBLE_* variables during load and crucible_session_create; do not
 *     mutate the environment concurrently.
 */
#ifndef CRUCIBLE_C_API_H
#define CRUCIBLE_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CRUCIBLE_ABI_VERSION 1u

typedef enum crucible_status {
  CRUCIBLE_OK = 0,
  CRUCIBLE_E_INVALID_ARGUMENT = -1, /* a bad pointer, value or request; the session stays usable */
  CRUCIBLE_E_ABI = -2,              /* a struct_size that this library does not take */
  CRUCIBLE_E_WRONG_THREAD = -3,     /* the caller is not the thread that loaded the engine */
  CRUCIBLE_E_REENTRANT = -4,        /* a call from inside an event callback */
  CRUCIBLE_E_BUSY = -5,             /* the engine still has a session, or the process already has an engine */
  CRUCIBLE_E_REFUSED = -6,          /* the request was refused before any device work; the session stays usable */
  CRUCIBLE_E_POISONED = -7,         /* an earlier device failure: the session state is uncertain; free it */
  CRUCIBLE_E_OUT_OF_MEMORY = -8,
  CRUCIBLE_E_ENGINE = -9,           /* the engine failed (file or model error); see crucible_last_error */
  CRUCIBLE_E_UNKNOWN = -10,         /* an exception of an unknown type */
  CRUCIBLE_E_DEVICE = -11,          /* a HIP runtime failure: the session and its engine are poisoned; free both */
  CRUCIBLE_E_CONFIG = -12           /* an invalid CRUCIBLE_* environment switch (or switch and setting combination) */
} crucible_status_t;

typedef struct crucible_engine crucible_engine_t;
typedef struct crucible_session crucible_session_t;

/* Engine load settings. prefill_rows: -1 automatic (GEMM prefill), 0 small rows, else 1..4096. */
typedef struct crucible_load_cfg {
  uint32_t struct_size;
  const char* checkpoint; /* UTF-8 path of the model folder */
  int32_t context;        /* tokens per slot, 1..1048576 */
  int32_t prefill_rows;
  int32_t mtp_window;     /* positions of the MTP cache window; -1: the engine default. Each request uses it. */
  int32_t reserved;       /* must be 0 */
} crucible_load_cfg_t;

typedef struct crucible_engine_info {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t vocab;
  int32_t context;
  int32_t prefill_rows;
  int32_t eos;
  int32_t layers;
  int32_t hidden;
  int32_t is_fake; /* 1: the CPU fake library */
} crucible_engine_info_t;

/* Session settings. cache_mib must be 0 in ABI version 1 (no conversation cache yet). */
typedef struct crucible_session_cfg {
  uint32_t struct_size;
  int32_t slots;      /* 1..8 */
  int32_t cache_mib;
  int32_t fit;        /* 1: fit slots and context to the free memory (as serve) */
} crucible_session_cfg_t;

typedef struct crucible_session_info {
  uint32_t struct_size;
  int32_t slots;      /* after the fit */
  int32_t context;    /* after the fit */
  int32_t pass_rows;
} crucible_session_info_t;

#define CRUCIBLE_STOP_DEFAULT 0 /* the engine's stop IDs (EOS and the end-of-turn ID) */
#define CRUCIBLE_STOP_LIST 1    /* exactly stop_ids[0..n_stop_ids) (may be empty) */

typedef struct crucible_open_req {
  uint32_t struct_size;
  const int32_t* ids;
  size_t n_ids;
  int32_t max_tokens;
  int32_t spec;       /* draft depth 0..7; 0: plain decode */
  int32_t stop_mode;  /* CRUCIBLE_STOP_DEFAULT or CRUCIBLE_STOP_LIST */
  const int32_t* stop_ids;
  size_t n_stop_ids;
  /* Sampling. The neutral (off) values: temperature 0 (greedy), top_k 0, top_p 1, min_p 0, presence_penalty 0,
   * frequency_penalty 0, repetition_penalty 1. A zero-filled struct is thus not neutral: set top_p and
   * repetition_penalty to 1 (repetition_penalty 0 is refused). */
  double temperature;
  int32_t top_k;
  double top_p;
  double min_p;
  uint64_t seed;
  double presence_penalty;
  double frequency_penalty;
  double repetition_penalty;
} crucible_open_req_t;

typedef enum crucible_event_kind {
  CRUCIBLE_EVENT_OPENED = 1,
  CRUCIBLE_EVENT_TOKEN = 2,
  CRUCIBLE_EVENT_DONE = 3,
  CRUCIBLE_EVENT_ERROR = 4,    /* only this request ended (its slot is free; also used for KV-pool preemption pauses); message is set */
  CRUCIBLE_EVENT_PART_END = 5  /* interleaved prefill: the end of one verify pass's events */
} crucible_event_kind_t;

typedef struct crucible_event {
  uint32_t struct_size;
  int32_t kind;
  uint64_t request_id;
  uint64_t slot_generation;
  int32_t token;            /* TOKEN events */
  int32_t stopped;          /* DONE: 1 stop ID, 0 length */
  uint64_t prompt_tokens;
  uint64_t completion_tokens;
  uint64_t cached_tokens;
  int32_t slot_context;     /* OPENED and DONE */
  double prefill_seconds;
  double decode_seconds;
  int32_t has_draft;        /* DONE of a speculative request: the three counters below */
  int64_t draft_proposed;
  int64_t draft_accepted;
  int64_t draft_steps;
  const char* message;      /* ERROR events; else NULL */
} crucible_event_t;

typedef void crucible_event_fn(const crucible_event_t* event, void* user_data);
typedef crucible_event_fn* crucible_event_cb;

uint32_t crucible_abi_version(void);

/* Copies the message of this thread's last failed call into buf (NUL-terminated, cut at a UTF-8 boundary when
 * cap is too small). Returns the full message length in bytes without the NUL. buf may be NULL when cap is 0. */
size_t crucible_last_error(char* buf, size_t cap);

int32_t crucible_engine_load(const crucible_load_cfg_t* cfg, crucible_engine_t** out);
int32_t crucible_engine_get_info(const crucible_engine_t* engine, crucible_engine_info_t* out);
int32_t crucible_engine_free(crucible_engine_t* engine); /* NULL: no-op */

/* Copies logit rows [first_row, first_row + rows) of the last forward pass (rows * vocab floats). */
int32_t crucible_engine_copy_logits(crucible_engine_t* engine, int32_t first_row, int32_t rows, float* dst,
                                    size_t dst_len);

/* Sets up the serve slots (memory admission, MTP caches, plan warm-up). Once per engine load. */
int32_t crucible_session_create(crucible_engine_t* engine, const crucible_session_cfg_t* cfg,
                                crucible_session_t** out);
int32_t crucible_session_get_info(const crucible_session_t* session, crucible_session_info_t* out);
int32_t crucible_session_free(crucible_session_t* session); /* NULL: no-op */

/* request_id must be positive and not active. */
int32_t crucible_session_open(crucible_session_t* session, uint64_t request_id, const crucible_open_req_t* req,
                              crucible_event_cb cb, void* user_data);
/* One prefill chunk. With n_decoders > 0, set `every` to 1..47. By default, the engine runs a verify pass
 * every `every` layers. NemoChonk Nano runs one verify pass before each chunk for any valid `every` value.
 * A PART_END event ends each pass. */
int32_t crucible_session_prefill(crucible_session_t* session, uint64_t request_id, const uint64_t* decoders,
                                 size_t n_decoders, int32_t every, crucible_event_cb cb, void* user_data);
/* Multi-slot short-prefill batch over 1..16 unique active prefilling requests (falls back per-request when ineligible). */
int32_t crucible_session_prefill_batch(crucible_session_t* session, const uint64_t* request_ids, size_t n,
                                       crucible_event_cb cb, void* user_data);
/* One batched plain decode step over 1..8 unique active requests. */
int32_t crucible_session_step(crucible_session_t* session, const uint64_t* request_ids, size_t n,
                              crucible_event_cb cb, void* user_data);
/* One packed speculative verify pass over 1..8 unique active requests. */
int32_t crucible_session_verify_step(crucible_session_t* session, const uint64_t* request_ids, size_t n,
                                     crucible_event_cb cb, void* user_data);
/* One single-request draft-and-verify step. */
int32_t crucible_session_spec_step(crucible_session_t* session, uint64_t request_id, crucible_event_cb cb,
                                   void* user_data);
/* Runs the deferred end of a published prompt now (every other call runs it first). */
int32_t crucible_session_settle(crucible_session_t* session);
/* Frees the request's slot. A request that is not active (done, failed, closed or unknown): no-op, CRUCIBLE_OK. */
int32_t crucible_session_close(crucible_session_t* session, uint64_t request_id);

/* Serve line (Pillar 2 M2): the batch-v1 loop of "crucible serve CKPT --streams N ..." (engine/serve/batched_serve.h)
 * inside the host process. It is an addition to ABI version 1; the functions above do not change.
 * - crucible_serve_start is the start of that process up to its ready event. crucible_serve_command is one line of
 *   its stdin. crucible_serve_stop is the end of its stdin (the state disk flush) and its exit.
 * - Lines: the sink gets each line that the CLI writes to stdout, in the same order, without the newline. The text is
 *   UTF-8 JSON and has a NUL after it; the pointer is valid only during the callback. The stderr text is the CLI's.
 * - Threads: the thread that calls crucible_serve_start owns the handle. A call from another thread returns
 *   CRUCIBLE_E_WRONG_THREAD. Stop the handle before the owner thread ends.
 * - The sink runs synchronously on the owner thread during start, command and stop. A serve-line call on the same
 *   handle, crucible_serve_start, or crucible_engine_load from inside the sink returns CRUCIBLE_E_REENTRANT. The sink
 *   must not throw or unwind: if a C++ sink throws, the library still delivers every line of the call, then returns
 *   CRUCIBLE_E_UNKNOWN, and the loop goes on. A shutdown command ends the loop also when it returns this status.
 * - Exit status: crucible_serve_start (on a failure) and crucible_serve_stop give the exit status that the CLI process
 *   would have had: 0, 1 (a poisoned session, or a device or load failure), 2 (a bad option, switch or start error),
 *   4 (admission refused: the sink got the admission_refused line, and the status is CRUCIBLE_E_REFUSED).
 * - After a command returns CRUCIBLE_E_POISONED, CRUCIBLE_E_DEVICE, CRUCIBLE_E_CONFIG or CRUCIBLE_E_ENGINE, the loop
 *   has ended (the CLI would have exited): each later command returns CRUCIBLE_E_POISONED. Stop the handle; stop does
 *   not flush the states of an ended loop, as the CLI does not.
 * - A shutdown command that succeeds returns CRUCIBLE_OK (CRUCIBLE_E_UNKNOWN when the sink threw) and also ends the
 *   loop: each later command returns CRUCIBLE_E_POISONED, and the stop flushes the states, as the CLI does at the end
 *   of its input.
 * - The real engine: one engine per process. crucible_serve_start returns CRUCIBLE_E_BUSY while a crucible_engine_t
 *   or another serve handle exists. The CLI's SIGTERM rule of the state disk (KeepRunningOnTerm) does not apply: the
 *   host owns its signals and calls crucible_serve_stop to flush.
 * - The CPU fake library (tests only) relays the loop to a child process: crucible_serve_start has /bin/sh run the
 *   shell command in the variable FAKE_SERVE_COMMAND with the arguments serve CKPT ARGS..., for example
 *   FAKE_SERVE_COMMAND="python3 tests/fake_batch_engine.py". The child gets the environment of the host. Without
 *   the variable the child exits 2 (CRUCIBLE_E_CONFIG). */
typedef struct crucible_serve crucible_serve_t;

typedef struct crucible_serve_cfg {
  uint32_t struct_size;
  const char* checkpoint;  /* UTF-8 path of the model folder (CKPT of the CLI) */
  const char* const* args; /* the CLI arguments after "serve CKPT"; they must hold "--streams" */
  size_t n_args;
} crucible_serve_cfg_t;

typedef void crucible_line_fn(const char* line, size_t length, void* user_data);
typedef crucible_line_fn* crucible_line_cb;

/* Starts the loop. CRUCIBLE_OK: the sink got the ready line, *out is the handle and *exit_status is 0. Else *out is
 * NULL and *exit_status (when not NULL) is the CLI's exit status. sink and user_data stay in use until the stop. */
int32_t crucible_serve_start(const crucible_serve_cfg_t* cfg, crucible_line_cb sink, void* user_data,
                             crucible_serve_t** out, int32_t* exit_status);
/* One command line of length bytes (no newline in it). CRUCIBLE_OK: the sink got the command's lines up to and
 * including its batch_end line. */
int32_t crucible_serve_command(crucible_serve_t* serve, const char* line, size_t length);
/* Ends the input: a running loop writes its states to the disk. Then frees the handle in every case except
 * CRUCIBLE_E_WRONG_THREAD and CRUCIBLE_E_REENTRANT (then *exit_status does not change). *exit_status (when not NULL)
 * gets the CLI's exit status. Returns CRUCIBLE_OK when it is 0, else the status of the failure that ended the loop.
 * Two failures have exit status 0: CRUCIBLE_E_POISONED when a command ended the loop without its batch_end line (an
 * early end, not a shutdown), and CRUCIBLE_E_UNKNOWN when the sink threw during the stop. NULL: no-op, exit status 0. */
int32_t crucible_serve_stop(crucible_serve_t* serve, int32_t* exit_status);

#ifdef __cplusplus
}
#endif

#endif /* CRUCIBLE_C_API_H */
