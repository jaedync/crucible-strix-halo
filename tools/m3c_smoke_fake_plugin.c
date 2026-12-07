/* Minimal pure-C in-process crucible_plugin_v1 fake engine for M3c zero-Python multi-distro smoke tests.
 *
 * Links ONLY libc (zero libstdc++, zero HIP, zero Python, zero child process). Implements the exact batch-v1
 * serve-line protocol (ready, ping, open, prefill, step/verify_step, close, batch_end) so clean minimal distro
 * containers verify dlopen plugin loading, /health, /v1/models, /v1/chat/completions (non-stream + SSE), and
 * clean SIGTERM shutdown with zero Python installed.
 */
#include "engine/ffi/crucible_plugin_v1.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct crucible_serve {
  crucible_line_cb sink;
  void* user_data;
  int ctx;
  int generation;
  int active_req;
  int active_gen;
  int active_prompt_len;
  int active_steps;
};

static void emit_line(struct crucible_serve* s, const char* json) {
  if (s && s->sink && json) {
    s->sink(json, strlen(json), s->user_data);
  }
}

static int parse_int_field(const char* line, const char* key, int fallback) {
  const char* p = strstr(line, key);
  if (!p) return fallback;
  p += strlen(key);
  while (*p == ' ' || *p == ':' || *p == '\t') p++;
  return atoi(p);
}

static int count_ids_array(const char* line) {
  const char* p = strstr(line, "\"ids\"");
  if (!p) return 1;
  p = strchr(p, '[');
  if (!p) return 1;
  const char* end = strchr(p, ']');
  if (!end || end <= p + 1) return 1;
  int commas = 0;
  for (const char* q = p + 1; q < end; ++q) {
    if (*q == ',') commas++;
  }
  return commas + 1;
}

static uint32_t smoke_c_abi_version(void) { return CRUCIBLE_ABI_VERSION; }
static size_t smoke_last_error(char* buf, size_t cap) {
  if (buf && cap > 0) buf[0] = '\0';
  return 0;
}

static int32_t smoke_serve_start(
    const crucible_serve_cfg_t* cfg,
    crucible_line_cb sink,
    void* user_data,
    crucible_serve_t** out,
    int32_t* exit_status) {
  if (out) *out = NULL;
  if (exit_status) *exit_status = 2;
  if (!cfg || !sink || !out) return CRUCIBLE_E_INVALID_ARGUMENT;
  if (cfg->struct_size != sizeof(crucible_serve_cfg_t)) return CRUCIBLE_E_ABI;
  if (cfg->n_args > 0 && !cfg->args) return CRUCIBLE_E_INVALID_ARGUMENT;

  struct crucible_serve* s = (struct crucible_serve*)calloc(1, sizeof(*s));
  if (!s) {
    if (exit_status) *exit_status = 1;
    return CRUCIBLE_E_OUT_OF_MEMORY;
  }
  s->sink = sink;
  s->user_data = user_data;
  s->ctx = 256;

  for (size_t i = 0; i < cfg->n_args; ++i) {
    if (!cfg->args[i]) {
      free(s);
      return CRUCIBLE_E_INVALID_ARGUMENT;
    }
    if (strcmp(cfg->args[i], "--ctx") == 0 && i + 1 < cfg->n_args) {
      if (!cfg->args[i + 1]) {
        free(s);
        return CRUCIBLE_E_INVALID_ARGUMENT;
      }
      s->ctx = atoi(cfg->args[++i]);
    }
  }
  if (s->ctx < 32) s->ctx = 256;
  if (exit_status) *exit_status = 0;

  char buf[512];
  snprintf(buf, sizeof(buf),
           "{\"event\": \"ready\", \"context\": %d, \"streams\": 1, \"prefill_rows\": 4096, "
           "\"slot_contexts\": [%d], \"protocol\": \"batch-v1\", \"cache_tail\": true, \"ping\": true, "
           "\"model\": {\"arch\": \"qwen4_exp\", \"vocab\": 248320, \"eos\": 248044, \"layers\": 48, \"hidden\": 2560}}",
           s->ctx, s->ctx);
  emit_line(s, buf);
  *out = s;
  return CRUCIBLE_OK;
}

static int32_t smoke_serve_command(crucible_serve_t* serve, const char* line, size_t len) {
  if (!serve || !line || len == 0 || len == SIZE_MAX) return CRUCIBLE_E_INVALID_ARGUMENT;
  char* copy = (char*)malloc(len + 1);
  if (!copy) return CRUCIBLE_E_OUT_OF_MEMORY;
  memcpy(copy, line, len);
  copy[len] = '\0';

  char buf[512];
  if (strstr(copy, "\"op\":\"ping\"") || strstr(copy, "\"op\": \"ping\"")) {
    emit_line(serve, "{\"event\": \"batch_end\", \"op\": \"ping\"}");
  } else if (strstr(copy, "\"op\":\"open\"") || strstr(copy, "\"op\": \"open\"")) {
    int req = parse_int_field(copy, "\"request_id\"", 1);
    serve->generation += 1;
    serve->active_req = req;
    serve->active_gen = serve->generation;
    serve->active_prompt_len = count_ids_array(copy);
    serve->active_steps = 0;
    snprintf(buf, sizeof(buf),
             "{\"event\": \"opened\", \"request_id\": %d, \"slot_generation\": %d, "
             "\"slot_context\": %d, \"cached_tokens\": 0}",
             req, serve->active_gen, serve->ctx);
    emit_line(serve, buf);
    emit_line(serve, "{\"event\": \"batch_end\", \"op\": \"open\"}");
  } else if (strstr(copy, "\"op\":\"prefill\"") || strstr(copy, "\"op\": \"prefill\"")) {
    /* Token 80 = 'o' in the synthetic ByteLevel ASCII vocab. */
    serve->active_steps = 1;
    snprintf(buf, sizeof(buf),
             "{\"event\": \"token\", \"request_id\": %d, \"slot_generation\": %d, \"id\": 80}",
             serve->active_req, serve->active_gen);
    emit_line(serve, buf);
    snprintf(buf, sizeof(buf), "{\"event\": \"batch_end\", \"op\": \"prefill\", \"cursor\": %d}",
             serve->active_prompt_len);
    emit_line(serve, buf);
  } else if (strstr(copy, "\"op\":\"step\"") || strstr(copy, "\"op\": \"step\"") ||
             strstr(copy, "\"op\":\"verify_step\"") || strstr(copy, "\"op\": \"verify_step\"")) {
    const char* op_name = strstr(copy, "verify_step") ? "verify_step" : "step";
    if (serve->active_req > 0) {
      serve->active_steps += 1;
      if (serve->active_steps == 2) {
        /* Token 76 = 'k' in the synthetic ByteLevel ASCII vocab. */
        snprintf(buf, sizeof(buf),
                 "{\"event\": \"token\", \"request_id\": %d, \"slot_generation\": %d, \"id\": 76}",
                 serve->active_req, serve->active_gen);
        emit_line(serve, buf);
      } else {
        /* Token 248046 = <|im_end|> stop token. */
        snprintf(buf, sizeof(buf),
                 "{\"event\": \"token\", \"request_id\": %d, \"slot_generation\": %d, \"id\": 248046}",
                 serve->active_req, serve->active_gen);
        emit_line(serve, buf);
        snprintf(buf, sizeof(buf),
                 "{\"event\": \"done\", \"request_id\": %d, \"slot_generation\": %d, "
                 "\"prompt_tokens\": %d, \"completion_tokens\": %d, \"finish_reason\": \"stop\", "
                 "\"prefill_seconds\": 0, \"decode_seconds\": 0}",
                 serve->active_req, serve->active_gen, serve->active_prompt_len, serve->active_steps);
        emit_line(serve, buf);
        serve->active_req = 0;
      }
    }
    snprintf(buf, sizeof(buf), "{\"event\": \"batch_end\", \"op\": \"%s\"}", op_name);
    emit_line(serve, buf);
  } else if (strstr(copy, "\"op\":\"close\"") || strstr(copy, "\"op\": \"close\"")) {
    serve->active_req = 0;
    emit_line(serve, "{\"event\": \"batch_end\", \"op\": \"close\"}");
  }
  free(copy);
  return CRUCIBLE_OK;
}

static int32_t smoke_serve_stop(crucible_serve_t* serve, int32_t* exit_status) {
  if (exit_status) *exit_status = 0;
  free(serve);
  return CRUCIBLE_OK;
}

static int32_t smoke_unimpl_load(const crucible_load_cfg_t* a, crucible_engine_t** b) {
  (void)a; (void)b; return CRUCIBLE_E_INVALID_ARGUMENT;
}
static int32_t smoke_unimpl_einfo(const crucible_engine_t* a, crucible_engine_info_t* b) {
  (void)a; (void)b; return CRUCIBLE_E_INVALID_ARGUMENT;
}
static int32_t smoke_unimpl_efree(crucible_engine_t* a) { (void)a; return CRUCIBLE_OK; }
static int32_t smoke_unimpl_screate(crucible_engine_t* a, const crucible_session_cfg_t* b, crucible_session_t** c) {
  (void)a; (void)b; (void)c; return CRUCIBLE_E_INVALID_ARGUMENT;
}
static int32_t smoke_unimpl_sinfo(const crucible_session_t* a, crucible_session_info_t* b) {
  (void)a; (void)b; return CRUCIBLE_E_INVALID_ARGUMENT;
}
static int32_t smoke_unimpl_sfree(crucible_session_t* a) { (void)a; return CRUCIBLE_OK; }

CRUCIBLE_PLUGIN_EXPORT int32_t crucible_plugin_v1(crucible_plugin_v1_t* out) {
  if (!out) return CRUCIBLE_E_INVALID_ARGUMENT;
  if (out->struct_size != sizeof(crucible_plugin_v1_t)) return CRUCIBLE_E_ABI;
  out->abi_version = CRUCIBLE_PLUGIN_ABI_VERSION;
  out->family_name = "qwen4";
  out->build_info = "crucible-smoke-fake-c";
  out->c_abi_version = smoke_c_abi_version;
  out->last_error = smoke_last_error;
  out->serve_start = smoke_serve_start;
  out->serve_command = smoke_serve_command;
  out->serve_stop = smoke_serve_stop;
  out->engine_load = smoke_unimpl_load;
  out->engine_get_info = smoke_unimpl_einfo;
  out->engine_free = smoke_unimpl_efree;
  out->session_create = smoke_unimpl_screate;
  out->session_get_info = smoke_unimpl_sinfo;
  out->session_free = smoke_unimpl_sfree;
  return CRUCIBLE_OK;
}
