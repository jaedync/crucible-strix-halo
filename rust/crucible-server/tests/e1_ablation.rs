//! E1 mirror tests of server/ablation.py (rust/crucible-server/src/ablation.rs). The validate_request tests of
//! server/tests/test_ablation.py (SelectionTests) are in e1_api.rs.
use crucible_server::ablation::{self, ablated_names};

const SERVED: &str = "crucible";
const ALIAS: &str = "qwen3.8-flash-next";

/// server/tests/test_ablation.py::SelectionTests::test_the_names_hold_the_served_id_and_the_model_name
#[test]
fn ablation_the_names_hold_the_served_id_and_the_model_name() {
    assert_eq!(ablated_names(SERVED, ALIAS), [format!("{SERVED}-abliterated"), format!("{ALIAS}-abliterated")]);
    // No --model-name, or a model name equal to the served id: one name only.
    assert_eq!(ablated_names(SERVED, ""), [format!("{SERVED}-abliterated")]);
    assert_eq!(ablated_names(SERVED, SERVED), [format!("{SERVED}-abliterated")]);
}

/// server/ablation.py constants that the Python tests read (REQUEST_FIELD, ENGINE_FIELD, READY_FIELD, NO_REQUEST_MODE).
#[test]
fn ablation_constants_are_the_python_values() {
    assert_eq!(ablation::ABLATED_SUFFIX, "-abliterated");
    assert_eq!(ablation::REQUEST_FIELD, "crucible_ablate");
    assert_eq!(ablation::ENGINE_FIELD, "ablate");
    assert_eq!(ablation::READY_FIELD, "ablate_request");
    assert_eq!(
        ablation::NO_REQUEST_MODE,
        "The ablated mode needs an engine that serves ablated requests on demand (CRUCIBLE_ABLATE_MODE=request). This engine serves the stock model only."
    );
}
