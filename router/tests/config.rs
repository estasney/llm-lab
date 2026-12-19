use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn refusal_of(options: &[&str], set_environment: impl FnOnce(&mut Command)) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_llm-lab-router"));
    command.args(options).stderr(Stdio::piped());
    set_environment(&mut command);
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
fn router_refuses_a_command_line_without_models() {
    let refusal = refusal_of(&[], |_| {});

    assert!(refusal.contains("--model <NAME=SOURCE>"), "{refusal}");
}

#[test]
fn router_refuses_a_model_without_a_source() {
    let refusal = refusal_of(&["--model", "a"], |_| {});

    assert!(
        refusal.contains("the value must have the form NAME=SOURCE"),
        "{refusal}"
    );
}

#[test]
fn router_refuses_two_models_with_one_name() {
    let refusal = refusal_of(&["--model", "a=x", "--model", "a=y"], |_| {});

    assert!(
        refusal.contains("more than one `--model` has the name `a`"),
        "{refusal}"
    );
}

#[test]
fn router_refuses_vllm_arguments_for_an_unknown_model() {
    let refusal = refusal_of(&["--model", "a=x", "--vllm-args", "b=--dtype auto"], |_| {});

    assert!(
        refusal.contains("`--vllm-args` names the unknown model `b`"),
        "{refusal}"
    );
}

#[test]
fn router_refuses_two_vllm_argument_strings_for_one_model() {
    let refusal = refusal_of(
        &[
            "--model",
            "a=x",
            "--vllm-args",
            "a=--dtype auto",
            "--vllm-args",
            "a=--seed 1",
        ],
        |_| {},
    );

    assert!(
        refusal.contains("more than one `--vllm-args` names the model `a`"),
        "{refusal}"
    );
}

#[test]
fn router_refuses_vllm_arguments_that_do_not_split() {
    let refusal = refusal_of(
        &["--model", "a=x", "--vllm-args", "a=--chat-template 'open"],
        |_| {},
    );

    assert!(refusal.contains("cannot split the arguments"), "{refusal}");
}

#[test]
fn router_refuses_a_startup_load_of_an_unknown_model() {
    let refusal = refusal_of(&["--model", "a=x", "--load-on-startup", "b"], |_| {});

    assert!(
        refusal.contains("`--load-on-startup` names the unknown model `b`"),
        "{refusal}"
    );
}

#[test]
fn router_refuses_more_startup_models_than_the_largest_number_of_loaded_models() {
    let refusal = refusal_of(
        &[
            "--model",
            "a=x",
            "--model",
            "b=y",
            "--load-on-startup",
            "a",
            "--load-on-startup",
            "b",
        ],
        |_| {},
    );

    assert!(
        refusal.contains(
            "2 models have `--load-on-startup`, but the largest number of loaded models is 1"
        ),
        "{refusal}"
    );
}

#[test]
fn router_refuses_an_empty_backend_command() {
    let refusal = refusal_of(&["--model", "a=x", "--backend-command", ""], |_| {});

    assert!(refusal.contains("the command is empty"), "{refusal}");
}

#[test]
fn router_reads_an_option_from_its_environment_variable() {
    let refusal = refusal_of(&["--model", "a=x"], |router| {
        router.env("LLM_LAB_ROUTER_MODELS_MAX", "0");
    });

    assert!(refusal.contains("--models-max"), "{refusal}");
}
