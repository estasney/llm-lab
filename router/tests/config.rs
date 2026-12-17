use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn refusal_of(test_name: &str, set_options: impl FnOnce(&mut Command), backends: &str) -> String {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{test_name}.json"));
    std::fs::write(&path, backends).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_llm-lab-router"));
    command.arg(&path).stderr(Stdio::piped());
    set_options(&mut command);
    let mut router = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while router.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            router.kill().unwrap();
            panic!("the router accepted the configuration");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = router.wait_with_output().unwrap();
    assert!(!output.status.success());
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn router_refuses_a_backend_file_without_models() {
    let refusal = refusal_of("without_models", |_| {}, "{}");

    assert!(refusal.contains("`models` holds no model"), "{refusal}");
}

#[test]
fn router_refuses_more_startup_models_than_the_largest_number_of_loaded_models() {
    let refusal = refusal_of(
        "startup_models",
        |_| {},
        r#"{"models": {"a": {"load_on_startup": true}, "b": {"load_on_startup": true}}}"#,
    );

    assert!(
        refusal.contains(
            "2 models have `load_on_startup`, but the largest number of loaded models is 1"
        ),
        "{refusal}"
    );
}

#[test]
fn router_refuses_an_empty_command() {
    let refusal = refusal_of(
        "empty_command",
        |_| {},
        r#"{"command": [], "models": {"a": {}}}"#,
    );

    assert!(refusal.contains("`command` is empty"), "{refusal}");
}

#[test]
fn router_refuses_an_unknown_key_in_the_backend_file() {
    let refusal = refusal_of(
        "unknown_key",
        |_| {},
        r#"{"models": {"a": {}}, "model_max": 2}"#,
    );

    assert!(refusal.contains("unknown field `model_max`"), "{refusal}");
}

#[test]
fn router_refuses_backend_ports_above_the_port_range() {
    let refusal = refusal_of(
        "port_range",
        |router| {
            router.args(["--backend-port-base", "65535"]);
        },
        r#"{"models": {"a": {}, "b": {}}}"#,
    );

    assert!(
        refusal.contains("the backend port base 65535 leaves no port for each of the 2 models"),
        "{refusal}"
    );
}

#[test]
fn router_reads_an_option_from_its_environment_variable() {
    let refusal = refusal_of(
        "environment_option",
        |router| {
            router.env("LLM_LAB_ROUTER_BACKEND_PORT_BASE", "65535");
        },
        r#"{"models": {"a": {}, "b": {}}}"#,
    );

    assert!(
        refusal.contains("the backend port base 65535 leaves no port for each of the 2 models"),
        "{refusal}"
    );
}
