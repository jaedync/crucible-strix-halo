//! The contract of the server command line: every Action of parser() in order, and the --help text at 100 columns.
//!
//! The golden files hold what users and scripts see. A dropped, moved or changed option fails here. After an intended
//! change of an option, write the files again and read the diff:
//! `UPDATE_CLI_OPTIONS_GOLDEN=1 cargo test -p crucible-server --test cli_options_contract`
use crucible_server::cli::argparse::{Action, Conv, Parser};
use crucible_server::cli::options::parser;
use std::fmt::Write;
use std::path::Path;

/// Inputs that tell the type functions apart (int, float, path, address, write limit, non-negative int).
const PROBES: [&str; 12] =
    ["7", "-7", "-0", "1_000", "65537", "1.5", "nan", "unlimited", "a//b/./", "::1", "fe80::1%lo", ""];

fn contract_parser() -> Parser {
    parser("crucible", "0.56.0", 100)
}

fn converter_text(action: &Action) -> String {
    let Some(convert) = action.convert else { return "None".into() };
    let results = PROBES.map(|probe| match convert(probe) {
        Ok(value) => format!("{probe:?} => {value:?}"),
        Err(Conv::Type(name)) => format!("{probe:?} => invalid {name}"),
        Err(Conv::Message(text)) => format!("{probe:?} => error {text:?}"),
    });
    format!("[{}]", results.join(", "))
}

fn describe(actions: &[Action]) -> String {
    let mut out = String::new();
    for (index, action) in actions.iter().enumerate() {
        // No "..": a new Action field must join the contract.
        let Action {
            option_strings,
            dest,
            kind,
            convert: _,
            choices,
            default,
            default_is_str,
            metavar,
            help,
            required,
        } = action;
        writeln!(out, "[{index}] {dest}").unwrap();
        writeln!(out, "  options: {option_strings:?}").unwrap();
        writeln!(out, "  kind: {kind:?}, required: {required}").unwrap();
        writeln!(out, "  default: {default:?}, default_is_str: {default_is_str}").unwrap();
        writeln!(out, "  metavar: {metavar:?}, choices: {choices:?}").unwrap();
        writeln!(out, "  convert: {}", converter_text(action)).unwrap();
        writeln!(out, "  help: {help:?}").unwrap();
    }
    out
}

fn assert_golden(name: &str, actual: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    if std::env::var_os("UPDATE_CLI_OPTIONS_GOLDEN").is_some() {
        std::fs::write(&path, actual).unwrap();
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    for (line, (want, got)) in expected.lines().zip(actual.lines()).enumerate() {
        assert_eq!(got, want, "{name} line {}", line + 1);
    }
    assert_eq!(actual, expected, "{name}: the texts have different lengths");
}

#[test]
fn every_action_keeps_its_definition_and_order() {
    assert_golden("cli_options_actions.txt", &describe(&contract_parser().actions));
}

#[test]
fn the_help_text_is_unchanged() {
    assert_golden("cli_options_help.txt", &contract_parser().format_help());
}
