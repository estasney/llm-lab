//! Each test runs the router binary with the stub backend of `examples/stub_backend.rs` in place of vLLM.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Arc;
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::StatusCode;
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use nix::errno::Errno;
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use serde_json::{Value, json};
use tokio::task::JoinSet;

static ROUTERS_STARTED: AtomicU16 = AtomicU16::new(0);

struct RouterProcess {
    process: Child,
    url: String,
    client: Client<HttpConnector, Full<Bytes>>,
}

impl RouterProcess {
    /// Starts a router with the given settings on ports of its own and waits until it answers.
    async fn start(settings: Value) -> Self {
        let number = ROUTERS_STARTED.fetch_add(1, Ordering::Relaxed);
        let listen_port = 21000 + 16 * number;
        let directory =
            PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("router-{listen_port}"));
        std::fs::create_dir_all(&directory).unwrap();
        let router_binary = Path::new(env!("CARGO_BIN_EXE_llm-lab-router"));
        let stub_binary = router_binary
            .parent()
            .unwrap()
            .join("examples/stub_backend");

        let mut config = settings;
        config["listen"] = json!(format!("127.0.0.1:{listen_port}"));
        config["backend_port_base"] = json!(listen_port + 1);
        config["command"] = json!([stub_binary]);
        config["log_dir"] = json!(directory);
        config["stop_timeout_seconds"] = json!(2);
        let config_path = directory.join("config.json");
        std::fs::write(&config_path, config.to_string()).unwrap();

        let router = Self {
            process: Command::new(router_binary)
                .arg(config_path)
                .spawn()
                .unwrap(),
            url: format!("http://127.0.0.1:{listen_port}"),
            client: Client::builder(TokioExecutor::new()).build_http(),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while router
            .client
            .get(format!("{}/health", router.url).parse().unwrap())
            .await
            .is_err()
        {
            assert!(Instant::now() < deadline, "the router did not start");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        router
    }

    async fn send(&self, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        let request = http::Request::builder()
            .method(method)
            .uri(format!("{}{path}", self.url))
            .header("content-type", "application/json")
            .body(Full::from(
                body.map_or_else(String::new, |body| body.to_string()),
            ))
            .unwrap();
        let response = self.client.request(request).await.unwrap();
        let status = response.status();
        let text = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&text).unwrap())
    }

    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) {
        self.send("POST", path, Some(body)).await
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        self.send("GET", path, None).await
    }

    async fn find_status(&self, model: &str) -> Value {
        let (_, models) = self.get("/models").await;
        models["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == model)
            .unwrap()["status"]
            .clone()
    }

    fn terminate(&mut self) {
        if self.process.try_wait().unwrap().is_none() {
            kill(Pid::from_raw(self.process.id() as i32), Signal::SIGTERM).unwrap();
            self.process.wait().unwrap();
        }
    }
}

impl Drop for RouterProcess {
    fn drop(&mut self) {
        self.terminate();
    }
}

fn is_process_gone(pid: &Value) -> bool {
    let pid = Pid::from_raw(pid.as_i64().unwrap() as i32);
    kill(pid, None) == Err(Errno::ESRCH)
}

#[tokio::test]
async fn request_starts_the_backend_of_its_model_and_reaches_it() {
    let router = RouterProcess::start(json!({"models_max": 2, "models": {"a": {}, "b": {}}})).await;

    let (status_a, answer_a) = router
        .post(
            "/v1/chat/completions",
            json!({"model": "a", "messages": []}),
        )
        .await;
    let (status_b, answer_b) = router.post("/v1/completions", json!({"model": "b"})).await;

    assert_eq!(status_a, StatusCode::OK);
    assert_eq!(answer_a["served_by"], "a");
    assert_eq!(answer_a["path"], "/v1/chat/completions");
    assert_eq!(answer_a["request"], json!({"model": "a", "messages": []}));
    assert_eq!(status_b, StatusCode::OK);
    assert_eq!(answer_b["served_by"], "b");
    assert_eq!(router.find_status("a").await["value"], "loaded");
    assert_eq!(router.find_status("b").await["value"], "loaded");
}

#[tokio::test]
async fn request_without_a_body_names_its_model_in_the_query() {
    let router = RouterProcess::start(json!({"models": {"a": {}}})).await;

    let (status, answer) = router.get("/metrics?model=a").await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "a");
    assert_eq!(answer["path"], "/metrics?model=a");
}

#[tokio::test]
async fn model_list_has_the_openai_shape_and_the_backend_command() {
    let router = RouterProcess::start(json!({"models": {"a": {"model": "org/a-source"}}})).await;

    let (status, models) = router.get("/v1/models").await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "a");
    assert_eq!(models["data"][0]["object"], "model");
    assert_eq!(models["data"][0]["status"]["value"], "unloaded");
    let args = models["data"][0]["status"]["args"].as_array().unwrap();
    assert_eq!(args[1], "org/a-source");
    assert_eq!(args[6..8], [json!("--served-model-name"), json!("a")]);
}

#[tokio::test]
async fn full_router_unloads_the_idle_model_that_was_used_least_recently() {
    let router =
        RouterProcess::start(json!({"models_max": 2, "models": {"a": {}, "b": {}, "c": {}}})).await;
    router.post("/v1/completions", json!({"model": "a"})).await;
    router.post("/v1/completions", json!({"model": "b"})).await;
    router.post("/v1/completions", json!({"model": "a"})).await;

    let (status, answer) = router.post("/v1/completions", json!({"model": "c"})).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "c");
    assert_eq!(router.find_status("a").await["value"], "loaded");
    assert_eq!(router.find_status("b").await["value"], "unloaded");
    assert_eq!(router.find_status("c").await["value"], "loaded");
}

#[tokio::test]
async fn model_with_a_request_in_flight_is_not_unloaded_for_another_model() {
    let router = RouterProcess::start(json!({"models": {"a": {}, "b": {}}})).await;
    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;

    let slow_request = async {
        let answer = router
            .post("/v1/completions", json!({"model": "a", "hold_ms": 1000}))
            .await;
        (answer, Instant::now())
    };
    let other_model_request = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let answer = router.post("/v1/completions", json!({"model": "b"})).await;
        (answer, Instant::now())
    };
    let ((slow_answer, slow_end), (other_answer, other_end)) =
        tokio::join!(slow_request, other_model_request);

    assert_eq!(slow_answer.0, StatusCode::OK);
    assert_eq!(slow_answer.1["served_by"], "a");
    assert_eq!(other_answer.0, StatusCode::OK);
    assert_eq!(other_answer.1["served_by"], "b");
    assert!(slow_end < other_end);
}

#[tokio::test]
async fn load_that_fails_gives_an_error_and_the_exit_code() {
    let router =
        RouterProcess::start(json!({"models": {"broken": {"args": ["--exit-code", "3"]}}})).await;

    let (status, answer) = router
        .post("/v1/completions", json!({"model": "broken"}))
        .await;

    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(answer["error"]["type"], "server_error");
    let model_status = router.find_status("broken").await;
    assert_eq!(model_status["value"], "unloaded");
    assert_eq!(model_status["failed"], true);
    assert_eq!(model_status["exit_code"], 3);
}

#[tokio::test]
async fn request_that_names_no_usable_model_gets_an_error() {
    let router = RouterProcess::start(json!({"models": {"a": {}}})).await;

    let (unknown_status, unknown) = router
        .post("/v1/completions", json!({"model": "other"}))
        .await;
    let (missing_status, missing) = router.post("/v1/completions", json!({"prompt": "x"})).await;
    let (not_loaded_status, not_loaded) = router
        .post("/v1/completions?autoload=false", json!({"model": "a"}))
        .await;

    assert_eq!(unknown_status, StatusCode::NOT_FOUND);
    assert_eq!(unknown["error"]["type"], "not_found_error");
    assert_eq!(missing_status, StatusCode::BAD_REQUEST);
    assert_eq!(missing["error"]["code"], 400);
    assert_eq!(not_loaded_status, StatusCode::CONFLICT);
    assert_eq!(not_loaded["error"]["type"], "invalid_request_error");
    assert_eq!(router.find_status("a").await["value"], "unloaded");
}

#[tokio::test]
async fn load_and_unload_commands_start_and_end_the_backend_process() {
    let router = RouterProcess::start(json!({"models": {"a": {}}})).await;

    let (load_status, load_answer) = router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;
    let status_after_load = router.find_status("a").await;
    let (_, answer) = router
        .post("/v1/completions?autoload=false", json!({"model": "a"}))
        .await;
    let (unload_status, unload_answer) = router
        .post("/models/unload?wait=true", json!({"model": "a"}))
        .await;

    assert_eq!(load_status, StatusCode::OK);
    assert_eq!(load_answer, json!({"success": true}));
    assert_eq!(status_after_load["value"], "loaded");
    assert_eq!(unload_status, StatusCode::OK);
    assert_eq!(unload_answer, json!({"success": true}));
    assert_eq!(router.find_status("a").await["value"], "unloaded");
    assert!(is_process_gone(&answer["pid"]));
}

#[tokio::test]
async fn unload_command_lets_the_request_in_flight_end() {
    let router = RouterProcess::start(json!({"models": {"a": {}}})).await;
    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;

    let slow_request = router.post("/v1/completions", json!({"model": "a", "hold_ms": 800}));
    let unload = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        router
            .post("/models/unload?wait=true", json!({"model": "a"}))
            .await
    };
    let ((slow_status, slow_answer), (unload_status, _)) = tokio::join!(slow_request, unload);

    assert_eq!(slow_status, StatusCode::OK);
    assert_eq!(slow_answer["served_by"], "a");
    assert_eq!(unload_status, StatusCode::OK);
    assert_eq!(router.find_status("a").await["value"], "unloaded");
}

#[tokio::test]
async fn model_with_load_on_startup_loads_without_a_request() {
    let router =
        RouterProcess::start(json!({"models": {"a": {"load_on_startup": true}, "b": {}}})).await;

    let (status, answer) = router
        .post("/v1/completions?autoload=false", json!({"model": "a"}))
        .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "a");
}

#[tokio::test]
async fn streamed_answer_arrives_chunk_by_chunk() {
    let router = RouterProcess::start(json!({"models": {"a": {}}})).await;
    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;
    let request = http::Request::post(format!("{}/v1/completions", router.url))
        .body(Full::from(
            json!({"model": "a", "stream": true}).to_string(),
        ))
        .unwrap();

    let mut body = router.client.request(request).await.unwrap().into_body();
    let mut arrivals = Vec::new();
    while let Some(frame) = body.frame().await {
        if frame.unwrap().is_data() {
            arrivals.push(Instant::now());
        }
    }

    // The stub sends a chunk each 300 ms. A router that held the body back would deliver the chunks together.
    assert_eq!(arrivals.len(), 3);
    assert!(arrivals[2] - arrivals[0] > Duration::from_millis(400));
}

#[tokio::test]
async fn ninety_six_parallel_requests_get_their_answers() {
    let router = Arc::new(RouterProcess::start(json!({"models": {"a": {}}})).await);

    let mut requests = JoinSet::new();
    for index in 0..96 {
        let router = Arc::clone(&router);
        requests.spawn(async move {
            router
                .post(
                    "/v1/completions",
                    json!({"model": "a", "hold_ms": 200, "index": index}),
                )
                .await
        });
    }
    let answers = requests.join_all().await;

    let mut answered: Vec<_> = answers
        .iter()
        .map(|(status, answer)| (*status, answer["request"]["index"].as_u64().unwrap()))
        .collect();
    answered.sort_by_key(|(_, index)| *index);
    assert_eq!(
        answered,
        (0..96)
            .map(|index| (StatusCode::OK, index))
            .collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn terminate_signal_ends_the_backend_processes() {
    let mut router = RouterProcess::start(json!({"models": {"a": {}}})).await;
    let (_, answer) = router.post("/v1/completions", json!({"model": "a"})).await;

    router.terminate();

    assert!(is_process_gone(&answer["pid"]));
}
