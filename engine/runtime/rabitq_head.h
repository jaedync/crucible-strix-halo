// SPDX-License-Identifier: Apache-2.0
// Included inside Engine. The saved input lets a rejected packet use the
// same native projection as an ordinary single-row decode.
  rabitq::Exl3Head RabitqHead() const {
    const auto& h = m_.head;
    return {h.tiles, h.suh, h.svh, h.I, h.O, h.K};
  }

  bool ScoreRabitq(const Plans& P) {
    if (!rabitq_request || !rabitq_request->plan.enabled || !rq_ || rabitq::UseBaseline()) return false;
    const auto h = RabitqHead();
    LaunchHeadScreenLinIn(x_, h.su, xh_, h.dim, 1);
#ifdef RABITQ_BENCH
    if (rabitq::bench::mode == rabitq::bench::Mode::Calibrate) rabitq::bench::Record(*rq_, h.dim, xh_);
#endif
    if (!rq_->ready || !rabitq::UseIndex()) return false;
    lookahead_.Stop();
    rabitq::ScoreExl3(*rq_, h, xh_, rabitq_request->plan, rabitq::Auditing());
#ifdef RABITQ_BENCH
    rabitq::bench::Observe(rq_->result);
    if (rabitq::Auditing()) return false;
#endif
    if (rq_->result.bad) return false;
    HIP_OK(hipMemcpyAsync(head_screen_ws_.x_saved, x_, kHidden * sizeof(float), hipMemcpyDeviceToDevice));
    head_screen_ws_.active_rows = 1;
    head_screen_ws_.active_top_b = 0;
    head_screen_ws_.active = true;
    head_screen_plan_ = &P;
    rabitq_request->packet = &rq_->result;
    return true;
  }

  void InitRabitqHead(const char* path) {
    if (confidence_) return;
    try {
      rq_ = std::make_unique<rabitq::Index>();
#ifdef RABITQ_BENCH
      if (rabitq::bench::mode == rabitq::bench::Mode::Calibrate) { rq_->key = RabitqHead().Key(); return; }
#endif
      rabitq::BuildExl3(*rq_, RabitqHead(), path);
      head_screen_ws_.Init(m_.head.I, m_.head.O);
    } catch (const std::exception& e) {
      rq_.reset();
      std::fprintf(stderr, "RaBitQ: full head (%s)\n", e.what());
    }
  }
