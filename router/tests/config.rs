use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn refusal_of(set_options: impl FnOnce(&mut Command)) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_llm-lab-router"));
    command
        .env_remove("LLM_LAB_ROUTER_BACKENDS")
        .stderr(Stdio::piped());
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
fn router_refuses_to_start_without_backends() {
    let refusal = refusal_of(|_| {});

    assert!(refusal.contains("--backends"), "{refusal}");
}

#[test]
fn router_refuses_empty_backends_from_the_environment_variable() {
    let refusal = refusal_of(|router| {
        router.env("LLM_LAB_ROUTER_BACKENDS", "");
    });

    assert!(refusal.contains("--backends"), "{refusal}");
}

#[test]
fn router_reads_the_backends_from_the_environment_variable() {
    let refusal = refusal_of(|router| {
        router.env("LLM_LAB_ROUTER_BACKENDS", "{}");
    });

    assert!(refusal.contains("`models` holds no model"), "{refusal}");
}

#[test]
fn router_refuses_backends_without_models() {
    let refusal = refusal_of(|router| {
        router.args(["--backends", "{}"]);
    });

    assert!(refusal.contains("`models` holds no model"), "{refusal}");
}

#[test]
fn router_refuses_more_startup_models_than_the_largest_number_of_loaded_models() {
    let refusal = refusal_of(|router| {
        router.args([
            "--backends",
            r#"{"models": {"a": {"load_on_startup": true}, "b": {"load_on_startup": true}}}"#,
        ]);
    });

    assert!(
        refusal.contains(
            "2 models have `load_on_startup`, but the largest number of loaded models is 1"
        ),
        "{refusal}"
    );
}

#[test]
fn router_refuses_an_empty_command() {
    let refusal = refusal_of(|router| {
        router.args(["--backends", r#"{"command": [], "models": {"a": {}}}"#]);
    });

    assert!(refusal.contains("`command` is empty"), "{refusal}");
}

#[test]
fn router_refuses_an_unknown_key_in_the_backends() {
    let refusal = refusal_of(|router| {
        router.args(["--backends", r#"{"models": {"a": {}}, "model_max": 2}"#]);
    });

    assert!(refusal.contains("unknown field `model_max`"), "{refusal}");
}

#[test]
fn router_reads_an_option_from_its_environment_variable() {
    let refusal = refusal_of(|router| {
        router
            .args(["--backends", r#"{"models": {"a": {}}}"#])
            .env("LLM_LAB_ROUTER_MODELS_MAX", "0");
    });

    assert!(refusal.contains("--models-max"), "{refusal}");
}
