//! A HIP failure and a bad CRUCIBLE_* switch return a status through the safe wrappers; the test process goes on.
//! Its own test binary: it sets environment variables, which the other tests (threads of one process) must not see.
#![cfg(all(feature = "static-fake", not(feature = "engine")))]
use crucible_ffi::{Engine, LoadConfig, OpenRequest, SessionConfig, Status};

#[test]
fn hip_failure_and_bad_switch_return_a_status() {
    // A bad switch fails the load with Config; the same load works after the switch is unset.
    std::env::set_var("CRUCIBLE_COMPACT_STATE", "maybe");
    let Err(error) = Engine::load(&LoadConfig::new("fake", 4096)) else { panic!("a bad switch must fail the load") };
    std::env::remove_var("CRUCIBLE_COMPACT_STATE");
    assert_eq!(error.status, Status::Config, "{error}");
    assert!(error.message.contains("CRUCIBLE_COMPACT_STATE"), "{error}");

    // A HIP failure in a step: Device, then Poisoned.
    {
        let engine = Engine::load(&LoadConfig::new("fake:hip_fail_op=2", 4096)).expect("load");
        let mut session = engine.session(&SessionConfig::new(1)).expect("session");
        session.open(1, &OpenRequest::greedy(vec![1, 2, 3], 4)).expect("open");
        session.prefill(1).expect("prefill");
        let error = session.step(&[1]).expect_err("the step must fail");
        assert_eq!(error.status, Status::Device, "{error}");
        assert!(error.message.contains("HIP error"), "{error}");
        assert_eq!(session.step(&[1]).err().map(|e| e.status), Some(Status::Poisoned));
    }

    // A HIP failure at load: Device, and the process can load again.
    let Err(error) = Engine::load(&LoadConfig::new("fake:hip_fail_load", 4096)) else { panic!("the load must fail") };
    assert_eq!(error.status, Status::Device, "{error}");
    let engine = Engine::load(&LoadConfig::new("fake", 4096)).expect("a new load works");
    assert!(engine.info().expect("info").is_fake);
}
