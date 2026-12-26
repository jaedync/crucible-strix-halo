// BatchSession: the checks of an open or append, before any state changes.
#pragma once
#include "batch_session.h"

namespace crucible {
template <class E>
void BatchSession<E>::ValidateOpen(uint64_t id, const ServeRequest& request) const {
  RequireHealthy();
  if (id == 0 || active_.contains(id)) throw std::invalid_argument("request ID must be unique and positive");
  if (active_.size() >= size_t(slots_)) throw std::invalid_argument("all sequence slots are in use");
  ValidateRequest(request);
}

template <class E>
void BatchSession<E>::ValidateRequest(const ServeRequest& request) const {
  if (request.think_moe_start > int64_t(request.ids.size()))
    throw RecoverableOpenError("think_moe_start exceeds prompt length");
  if (request.crucible_confidence) {
    bool supported = false;
    if constexpr (requires { engine_.ServeConfidenceReady(); }) supported = engine_.ServeConfidenceReady();
    if (!supported || request.spec || !ForksOn())
      throw RecoverableOpenError("confidence needs a non-speculative paged Qwen4 worker");
  }
  if (request.pause_at < 0 || (request.pause_at && request.pause_at >= request.max_tokens))
    throw RecoverableOpenError("pause_at must be positive and below max_tokens");
  // An append goes on from decode-written rows, and exact mode promises the bits of a cold prefill (ready.append).
  if (request.pause_at && NumericsExact()) throw RecoverableOpenError("pause_at needs the default numerics");
  // Y2: the mode and the state tenant agree (ParseServeRequest derives one from the other), so a restore that
  // matches the tenant always matches the mode.
  if (!rope_setting_.Forced() && RopeTenantMode(request.tenant) != request.rope)
    throw RecoverableOpenError("the request's RoPE mode does not match its state tenant");
  // Y2: an engine without per-stream RoPE modes serves plain requests only.
  if constexpr (!requires { engine_.SetStreamRope(0, RopeMode::Plain); })
    if (request.rope != RopeMode::Plain) throw RecoverableOpenError("this engine serves no YaRN requests");
  AddonSet addons;
  try {
    addons = RequestAddons(request);
  } catch (const std::invalid_argument& error) {
    throw RecoverableOpenError(error.what());
  }
  if (!addons.IsStock()) {
    const StateTenant expected_plain = DeriveAddonTenant(request.base_tenant, addons);
    const StateTenant expected_tenant =
        rope_setting_.Forced() ? expected_plain : RopeTenant(expected_plain, request.rope);
    if (request.tenant != expected_tenant)
      throw RecoverableOpenError("the request's addons do not match its state tenant");
    if constexpr (requires { engine_.SupportsAddons(addons); }) {
      if (!engine_.SupportsAddons(addons))
        throw RecoverableOpenError("this engine does not support the requested addons");
    }
    if constexpr (requires { engine_.SetStreamAddons(0, addons); }) {
      // Engine accepts first-class AddonSet binding.
    } else {
      if (addons.HasAblate()) {
        if constexpr (!requires { engine_.SetStreamAblate(0, true); })
          throw RecoverableOpenError("this engine serves no ablated requests");
        if (!addons.ablate_id().empty())
          throw RecoverableOpenError("this engine serves no named ablate_id addons");
      }
      if (addons.HasLoop()) {
        if constexpr (!requires { engine_.SetStreamLoop(0, 0); })
          throw RecoverableOpenError("this engine serves no looped requests");
        if (!addons.loop_id().empty())
          throw RecoverableOpenError("this engine serves no named loop_id addons");
      }
      if (!addons.lora_ids().empty() || addons.HasSteer())
        throw RecoverableOpenError("this engine serves no LoRA or steering addons");
    }
  }
  if (addons.IsLoopedRecurrent()) {
    int loop_ctx = 0;
    if constexpr (requires { engine_.LoopContext(); }) loop_ctx = engine_.LoopContext();
    if (loop_ctx > 0 && !RequestFitsContext(request.ids.size(), request.max_tokens, loop_ctx))
      throw RecoverableOpenError("looped prompt and max_tokens exceed the configured loop_ctx limit");
  }
  if (request.spec > 0 && request.max_tokens > 1) {
    const std::string error = spec_.check ? spec_.check(request) : "this batch worker has no speculative decoder";
    if (!error.empty()) throw RecoverableOpenError(error);
  }
  if (!ValidTokenIds(request.ids, kVocab) || !ValidTokenIds(request.stop_ids, kVocab) ||
      !RequestFitsContext(request.ids.size(), request.max_tokens, engine_.Context()) ||
      !request.sampling.Error(kVocab).empty() ||
      !request.Error(kVocab, 32).empty() || request.think_moe_end > int64_t(request.ids.size()) ||
      (request.HasSampling() && request.top_logprobs))
    throw RecoverableOpenError("invalid batch request sampling, token IDs, or context bounds");
  if (!request.images.empty()) {
    bool vision = false;
    if constexpr (requires { engine_.HasVision(); }) vision = engine_.HasVision();
    if (!vision) throw RecoverableOpenError("this engine runs without the vision tower; start serve with --vision 1");
    // The pixel files must exist before the open changes state; a slice reads one and checks its digest.
    for (const auto& image : request.images) {
      try { CheckImageFile(image); }
      catch (const std::runtime_error& error) { throw RecoverableOpenError(error.what()); }
    }
  }
}

// The held rows belong to the new request only when it repeats every token and every setting that shaped a row.
template <class E>
void BatchSession<E>::CheckAppend(const Request& old, const ServeRequest& request) {
  const auto& ids = request.ids;
  const size_t prompt = old.options.ids.size();
  if (ids.size() <= prompt + old.output.size() || !std::equal(old.options.ids.begin(), old.options.ids.end(), ids.begin()) ||
      !std::equal(old.output.begin(), old.output.end(), ids.begin() + std::ptrdiff_t(prompt)))
    throw RecoverableOpenError("append must extend the tokens of the held request");
  // The tenant of a routed request names its phases (PhaseTenant), and the close of the thought changes them. The
  // route check below covers those, so the tenants of the two lines must match before that step.
  const bool routed = request.think_moe_top_k != 0, same_tenant = request.tenant == old.options.tenant;
  if (request.wire_tenant != old.options.wire_tenant || (!routed && !same_tenant) ||
      request.rope != old.options.rope || !request.pd_ticket.empty() ||
      request.cache_control != old.options.cache_control || RequestAddons(request) != RequestAddons(old.options) ||
      !SameImages(request.images, old.options.images))
    throw RecoverableOpenError("append cannot change the tenant, mode, addons, images or cache use of the held request");
  // The new request must name the expert route that each live row ran with. In the thinking phase, all of them had the
  // route of the thought. Later, only the same phases describe them, and a request that still thinks does not.
  const size_t live = prompt + old.output.size() - 1;
  const bool same_routes = old.phase == sampling::Phase::Thinking
                               ? request.in_thinking || request.think_moe_end >= int64_t(live)
                               : same_tenant && !request.in_thinking;
  if (request.think_moe_start != old.options.think_moe_start ||
      request.think_moe_top_k != old.options.think_moe_top_k ||
      request.think_moe_alpha_norm != old.options.think_moe_alpha_norm || (routed && !same_routes))
    throw RecoverableOpenError("append cannot change the experts of the held request's rows");
}

// The open's grammar: compiled (or cached), then the output so far (constraint_from) replayed through it.
template <class E>
std::shared_ptr<Constraint> BatchSession<E>::OpenConstraint(const ServeRequest& request) const {
  if (!request.constraint) return nullptr;
  if (!constraint_factory_) throw RecoverableOpenError("constraint_unsupported: this engine has no structured output");
  if (request.top_logprobs) throw RecoverableOpenError("constraint_scoring: a constrained request has no top_logprobs");
  std::shared_ptr<Constraint> grammar;
  try {
    grammar = constraint_factory_(*request.constraint);
  } catch (const ConstraintError& error) {
    throw RecoverableOpenError(error.what());
  }
  if (!grammar) throw RecoverableOpenError("constraint_unsupported: this engine has no structured output");
  if (std::find(request.stop_ids.begin(), request.stop_ids.end(), grammar->StopToken()) == request.stop_ids.end() ||
      !grammar->ExcludeOtherStops(request.stop_ids))
    throw RecoverableOpenError("constraint_stop: a constrained request must stop on the grammar's stop token");
  const int from = request.constraint_from < 0 ? int(request.ids.size()) : request.constraint_from;
  if (size_t(from) > request.ids.size()) throw RecoverableOpenError("constraint_from: the output start is past the prompt");
  for (size_t i = size_t(from); i < request.ids.size(); ++i)
    if (!grammar->Accept(request.ids[i]))
      throw RecoverableOpenError("constraint_replay: the output so far breaks the constraint");
  // Review H1: an output so far that ends on the stop token leaves no legal token for the first sample.
  if (grammar->Terminated()) throw RecoverableOpenError("constraint_replay: the output so far is complete");
  return grammar;
}
}  // namespace crucible
