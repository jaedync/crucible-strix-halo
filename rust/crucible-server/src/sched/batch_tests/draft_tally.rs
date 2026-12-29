use super::*;
use crate::traits::Job;

#[test]
fn r1_dct3_unknown_session_is_not_a_lease_or_prefix_hash() {
    let first = job(&format!(r#"{{"ids":{}}}"#, range_ids(65)));
    let second = job(&format!(r#"{{"ids":{}}}"#, range_ids(128)));
    first.set_session_key(10);
    second.set_session_key(20);
    assert_eq!(Batch::job_session_key(&first), Batch::job_session_key(&second));
    assert_eq!((first.capture_session(), second.capture_session()), (0, 0));
    assert_eq!(job(r#"{"ids":[123]}"#).capture_session(), 0);
    assert_eq!(job("{}").capture_session(), 0);
}

#[test]
fn r1_dct3_python_dedup_preserves_split_and_short_turn_ownership() {
    // Only synthetic public fixtures enter Python. No private spool is reclassified.
    let session =
        |ids: &[i64]| job_with(crate::dict! {"ids" => crate::pyval::ints(ids)}, 1).capture_session().to_string();
    let shared = (0..128).map(|i| {
        let ids: Vec<i64> = (0..64).chain([1000 + i]).collect();
        session(&ids)
    });
    let result = std::process::Command::new(python())
        .current_dir(repo())
        .args([
            "-B",
            "-c",
            r#"
from sys import argv
from dataclasses import replace
from tools.spec_train.dct import Trace
from tools.spec_train.dedup import split, deduplicate

first, follow, *sessions = map(int, argv[1:])
rows = [Trace((*range(64), 1000+i), [2000], session=s, public=True) for i, s in enumerate(sessions)]
expected = split([replace(row, session=0) for row in rows])
actual = split(rows)
short = [Trace([1, 2], [3], session=first, public=True),
         Trace([1, 2, 3, 4], [5], session=follow, public=True)]
merged = deduplicate(short)
print('train/held', list(map(len, actual)), 'expected', list(map(len, expected)), 'short turns', len(merged))
assert all(expected)
assert [[r.prompt for r in group] for group in actual] == [[r.prompt for r in group] for group in expected]
assert len(merged) == 1 and merged[0].mask == bytes([0, 0, 1, 0, 1])
"#,
        ])
        .args([session(&[1, 2]), session(&[1, 2, 3, 4])])
        .args(shared)
        .status()
        .unwrap();
    assert!(result.success());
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
