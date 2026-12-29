use super::*;

#[test]
fn dct3_session_groups_prefixes_across_distinct_engine_leases() {
    use crate::traits::Job;
    let first = job(&format!(r#"{{"ids":{}}}"#, range_ids(65)));
    let second = job(&format!(r#"{{"ids":{}}}"#, range_ids(128)));
    first.set_session_key(10);
    second.set_session_key(20);
    assert_ne!(first.capture_session(), 0);
    assert_eq!(first.capture_session(), second.capture_session());
    assert_ne!(first.capture_session(), job(r#"{"ids":[123]}"#).capture_session());
    assert_eq!(job("{}").capture_session(), 0);
}

#[test]
fn dspark_tally_checks_solo_and_packed_rounds_against_done() {
    for detail in [false, true] {
        let mut s = scripted();
        {
            let mut cfg = s.batch.shared.config_mut();
            cfg.model.arch = "deepseek_v41".into();
            cfg.model.vocab = 129_280;
            cfg.draft_detail = detail;
        }
        let a = job(r#"{"ids":[1],"max_tokens":5,"spec":4,"stop_ids":[]}"#);
        let b = job(r#"{"ids":[2],"max_tokens":5,"spec":4,"stop_ids":[99]}"#);
        for (id, j) in [(1, &a), (2, &b)] {
            let mut entry = live(j.clone());
            entry.generation = 1;
            entry.ready = true;
            entry.count = 1; // prefill seed
            j.events.put_nowait(token(id, 1, 10)).unwrap();
            s.batch.active.insert(id, entry);
        }
        s.link.push([token(1, 1, 12000), token(1, 1, 33), batch_end("spec_step")]);
        s.batch.command(d(r#"{"op":"spec_step","request_id":1}"#), None).unwrap();
        // A: one accepted draft then one correction in each round. B: EOS itself matched.
        s.link.push([
            token(1, 1, 12000), token(1, 1, 35),
            v(r#"{"event":"done","request_id":1,"slot_generation":1,"prompt_tokens":1,"completion_tokens":5,"finish_reason":"length","spec_steps":2,"draft_proposed":4,"draft_accepted":2}"#),
            token(2, 1, 12001), token(2, 1, 99),
            v(r#"{"event":"done","request_id":2,"slot_generation":1,"prompt_tokens":1,"completion_tokens":3,"finish_reason":"stop","spec_steps":1,"draft_proposed":3,"draft_accepted":2}"#),
            batch_end("verify_step"),
        ]);
        s.batch.command(d(r#"{"op":"verify_step","request_ids":[1,2]}"#), None).unwrap();
        for (job, positions, rows) in
            [(&a, "[2,0,0,0,0,0,0]", "[[12000,1,2]]"), (&b, "[1,1,0,0,0,0,0]", "[[99,2,1],[12001,1,1]]")]
        {
            let (_, done) = collect_done(job);
            assert!(same(done.get("draft_pos_accepted"), positions), "{done:?}");
            assert!(done.get("draft_pos_proposed").is_none());
            assert!(done.get("draft_accepted_tally").is_none());
            let jobs: [crate::traits::JobRef; 1] = [job.clone()];
            let timing = crate::timings::draft_counters(&jobs, done.as_dict().unwrap(), 5).unwrap();
            assert_eq!(int_of(timing.get("draft_n_accepted")), Some(2));
            assert_eq!(int_of(timing.get("draft_rounds")), int_of(done.get("spec_steps")));
            assert_eq!(int_of(timing.get("draft_n")), int_of(done.get("draft_proposed")));
            let captured = job.turn_get("draft_event");
            assert_eq!(captured.is_some(), detail);
            if detail {
                assert!(same(captured.as_ref().unwrap().get("draft_accepted_tally"), rows));
            }
        }
        let totals = s.batch.shared.prom.snapshot();
        assert_eq!((totals.draft_proposed, totals.draft_accepted), (7, 4));
        let lines = s.sink.lines().join("\n");
        assert!(lines.contains("draft_pos_accepted"));
        assert!(!lines.contains("tally") && !lines.contains("12000") && !lines.contains("12001"));
    }
}
