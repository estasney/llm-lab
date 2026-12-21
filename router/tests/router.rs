use std::collections::HashSet;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use bytes::Bytes;
use http::StatusCode;
use http_body::Frame;
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use nix::errno::Errno;
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use serde_json::{Value, json};
use tokio::net::UnixListener;
use tokio::sync::mpsc;
use tokio::task::JoinSet;

static ROUTERS_STARTED: AtomicU16 = AtomicU16::new(0);

/// The HTTP side of a backend. It runs in the test, and the router starts a `sleep` process as the backend process.
/// The test gets the socket of each load from the status of the model.
#[derive(Clone)]
struct FakeBackend {
    model: String,
    definition: String,
    ready: Arc<AtomicBool>,
}

async fn answer_health(State(backend): State<FakeBackend>) -> StatusCode {
    if backend.ready.load(Ordering::Relaxed) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn answer_request(State(backend): State<FakeBackend>, request: Request) -> Response {
    let path = request.uri().path_and_query().unwrap().to_string();
    let body = axum::body::to_bytes(request.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if let Some(hold_ms) = body["hold_ms"].as_u64() {
        tokio::time::sleep(Duration::from_millis(hold_ms)).await;
    }
    if body["stream"] == true {
        let (sender, receiver) = mpsc::channel(1);
        tokio::spawn(async move {
            for index in 0..3 {
                let chunk = Bytes::from(format!("data: {index}\n\n"));
                if sender.send(chunk).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        });
        return Body::new(ChunkBody { receiver }).into_response();
    }
    axum::Json(json!({
        "served_by": backend.model,
        "definition": backend.definition,
        "path": path,
        "request": body,
    }))
    .into_response()
}

struct ChunkBody {
    receiver: mpsc::Receiver<Bytes>,
}

impl http_body::Body for ChunkBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        self.receiver
            .poll_recv(context)
            .map(|chunk| chunk.map(|chunk| Ok(Frame::data(chunk))))
    }
}

async fn serve_each_backend_socket(
    client: Client<HttpConnector, Full<Bytes>>,
    models_url: String,
    ready: Arc<AtomicBool>,
) {
    let mut served_sockets = HashSet::new();
    // The request fails after the router has ended.
    while let Ok(response) = client.get(models_url.parse().unwrap()).await {
        let text = response.into_body().collect().await.unwrap().to_bytes();
        let models: Value = serde_json::from_slice(&text).unwrap();
        for entry in models["data"].as_array().unwrap() {
            if let Some(socket) = entry["status"]["socket"].as_str()
                && served_sockets.insert(socket.to_owned())
            {
                let listener = UnixListener::bind(socket).unwrap();
                let app = Router::new()
                    .route("/health", get(answer_health))
                    .fallback(answer_request)
                    .with_state(FakeBackend {
                        model: entry["id"].as_str().unwrap().to_owned(),
                        definition: entry["definition_id"].as_str().unwrap().to_owned(),
                        ready: Arc::clone(&ready),
                    });
                tokio::spawn(async move { axum::serve(listener, app).await });
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

struct RouterProcess {
    process: Child,
    url: String,
    client: Client<HttpConnector, Full<Bytes>>,
    backends_ready: Arc<AtomicBool>,
}

impl RouterProcess {
    async fn start(options: &[&str], models: &[&str]) -> Self {
        let number = ROUTERS_STARTED.fetch_add(1, Ordering::Relaxed);
        let listen_port = 21000 + number;
        let backends_ready = Arc::new(AtomicBool::new(true));

        let sleep_command: &[&str] = if options.contains(&"--backend-command") {
            &[]
        } else {
            &["--backend-command", "sh -c 'exec sleep 600' backend"]
        };
        let router = Self {
            process: Command::new(Path::new(env!("CARGO_BIN_EXE_llm-lab-router")))
                .args(["--listen", &format!("127.0.0.1:{listen_port}")])
                .args(["--stop-timeout-seconds", "2"])
                .args(sleep_command)
                .args(
                    models
                        .iter()
                        .flat_map(|name| ["--model".to_owned(), format!("{name}={name}")]),
                )
                .args(options)
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
            url: format!("http://127.0.0.1:{listen_port}"),
            client: Client::builder(TokioExecutor::new()).build_http(),
            backends_ready,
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
        tokio::spawn(serve_each_backend_socket(
            router.client.clone(),
            format!("{}/models", router.url),
            Arc::clone(&router.backends_ready),
        ));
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

    async fn find_entry(&self, key: &str, value: &Value) -> Value {
        let (_, models) = self.get("/models").await;
        models["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry[key] == *value)
            .unwrap()
            .clone()
    }

    async fn find_status(&self, model: &str) -> Value {
        self.find_entry("id", &json!(model)).await["status"].clone()
    }

    async fn find_definition_status(&self, definition_id: &Value) -> Value {
        self.find_entry("definition_id", definition_id).await["status"].clone()
    }

    async fn find_status_when(&self, model: &str, value: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let status = self.find_status(model).await;
            if status["value"] == value {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "the model is not {value}: {status}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn define(&self, definition: Value) -> Value {
        let (status, created) = self.post("/models", definition).await;
        assert_eq!(status, StatusCode::CREATED);
        created["definition_id"].clone()
    }

    async fn load_definition(&self, definition_id: &Value) -> (StatusCode, Value) {
        self.post(
            "/models/load?wait=true",
            json!({"definition_id": definition_id}),
        )
        .await
    }

    async fn unload_definition(&self, definition_id: &Value) -> (StatusCode, Value) {
        self.post(
            "/models/unload?wait=true",
            json!({"definition_id": definition_id}),
        )
        .await
    }

    async fn load(&self, model: &str) -> (StatusCode, Value) {
        let definition_id = self.find_entry("id", &json!(model)).await["definition_id"].clone();
        self.load_definition(&definition_id).await
    }

    async fn unload(&self, model: &str) -> (StatusCode, Value) {
        let definition_id = self.find_entry("id", &json!(model)).await["definition_id"].clone();
        self.unload_definition(&definition_id).await
    }

    fn backend_processes(&self) -> Vec<Pid> {
        // The kernel lists a child process with the thread that started it.
        std::fs::read_dir(format!("/proc/{}/task", self.process.id()))
            .unwrap()
            .flat_map(|thread| {
                std::fs::read_to_string(thread.unwrap().path().join("children"))
                    .unwrap()
                    .split_whitespace()
                    .map(|pid| Pid::from_raw(pid.parse().unwrap()))
                    .collect::<Vec<_>>()
            })
            .collect()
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

fn is_process_gone(pid: Pid) -> bool {
    kill(pid, None) == Err(Errno::ESRCH)
}

#[tokio::test]
async fn request_starts_the_backend_of_its_model_and_reaches_it() {
    let router = RouterProcess::start(&["--models-max", "2"], &["a", "b"]).await;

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
    let router = RouterProcess::start(&[], &["a"]).await;

    let (status, answer) = router.get("/metrics?model=a").await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "a");
    assert_eq!(answer["path"], "/metrics?model=a");
}

#[tokio::test]
async fn model_list_has_the_openai_shape() {
    let router = RouterProcess::start(&[], &["a"]).await;

    let (status, models) = router.get("/v1/models").await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "a");
    assert_eq!(models["data"][0]["object"], "model");
    assert_eq!(models["data"][0]["status"]["value"], "unloaded");
}

#[tokio::test]
async fn backend_command_holds_source_name_and_arguments_in_order() {
    let router = RouterProcess::start(
        &[
            "--backend-command",
            "backend-program serve",
            "--model",
            "big=org/big-model",
            "--vllm-args",
            "big=--dtype auto --chat-template 'a template'",
        ],
        &["small"],
    )
    .await;

    let big = router.find_status("big").await["args"].clone();
    let small = router.find_status("small").await["args"].clone();

    assert_eq!(
        big,
        json!([
            "backend-program",
            "serve",
            "org/big-model",
            "--served-model-name",
            "big",
            "--dtype",
            "auto",
            "--chat-template",
            "a template",
        ])
    );
    assert_eq!(
        small,
        json!([
            "backend-program",
            "serve",
            "small",
            "--served-model-name",
            "small"
        ])
    );
}

#[tokio::test]
async fn backend_process_gets_the_socket_that_the_status_shows() {
    let arguments_path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("backend-process-arguments");
    let write_arguments_then_sleep = r#"printf '%s\n' "$@" > "$0"; exec sleep 600"#;
    let backend_command = shell_words::join([
        "sh",
        "-c",
        write_arguments_then_sleep,
        arguments_path.to_str().unwrap(),
    ]);
    let router = RouterProcess::start(&["--backend-command", &backend_command], &["a"]).await;

    router.load("a").await;
    let socket = router.find_status("a").await["socket"].clone();
    router.unload("a").await;

    let arguments = std::fs::read_to_string(arguments_path).unwrap();
    let last_arguments: Vec<&str> = arguments.lines().rev().take(2).collect();
    assert_eq!(last_arguments, [socket.as_str().unwrap(), "--uds"]);
    assert_eq!(router.find_status("a").await.get("socket"), None);
}

#[tokio::test]
async fn full_router_unloads_the_idle_model_that_was_used_least_recently() {
    let router = RouterProcess::start(&["--models-max", "2"], &["a", "b", "c"]).await;
    router.post("/v1/completions", json!({"model": "a"})).await;
    router.post("/v1/completions", json!({"model": "b"})).await;
    router.post("/v1/completions", json!({"model": "a"})).await;

    let (status, answer) = router.post("/v1/completions", json!({"model": "c"})).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "c");
    assert_eq!(router.find_status("a").await["value"], "loaded");
    assert_eq!(router.find_status("b").await["value"], "unloaded");
    assert_eq!(
        router.find_status("b").await["last_stop"]["reason"],
        "evicted"
    );
    assert_eq!(router.find_status("c").await["value"], "loaded");
}

#[tokio::test]
async fn model_with_a_request_in_flight_is_not_unloaded_for_another_model() {
    let router = RouterProcess::start(&[], &["a", "b"]).await;
    router.load("a").await;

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
async fn load_in_progress_is_not_stopped_for_another_model() {
    let router = RouterProcess::start(&[], &["a", "b"]).await;
    router.backends_ready.store(false, Ordering::Relaxed);

    let request_a = router.post("/v1/completions", json!({"model": "a"}));
    let request_b = async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        router.post("/v1/completions", json!({"model": "b"})).await
    };
    let states_during_the_load = async {
        tokio::time::sleep(Duration::from_millis(700)).await;
        let state_a = router.find_status("a").await["value"].clone();
        let state_b = router.find_status("b").await["value"].clone();
        let process_count = router.backend_processes().len();
        router.backends_ready.store(true, Ordering::Relaxed);
        (state_a, state_b, process_count)
    };
    let ((status_a, answer_a), (status_b, answer_b), (state_a, state_b, process_count)) =
        tokio::join!(request_a, request_b, states_during_the_load);

    assert_eq!(state_a, "loading");
    assert_eq!(state_b, "unloaded");
    assert_eq!(process_count, 1);
    assert_eq!(status_a, StatusCode::OK);
    assert_eq!(answer_a["served_by"], "a");
    assert_eq!(status_b, StatusCode::OK);
    assert_eq!(answer_b["served_by"], "b");
}

#[tokio::test]
async fn backend_that_sends_nothing_for_the_stall_timeout_fails_its_definition() {
    let router = RouterProcess::start(&["--stall-timeout-seconds", "1"], &["a"]).await;
    router.load("a").await;
    let backend_processes = router.backend_processes();

    router
        .post("/v1/completions", json!({"model": "a", "hold_ms": 2500}))
        .await;
    let status = router.find_status("a").await;

    assert_eq!(status["value"], "failed");
    assert_eq!(status["last_stop"]["reason"], "stalled");
    assert_eq!(
        status["last_stop"]["message"],
        "the backend had requests and sent no answer data for 1 seconds"
    );
    assert_eq!(backend_processes.len(), 1);
    assert!(is_process_gone(backend_processes[0]));
}

#[tokio::test]
async fn backend_that_answers_other_requests_is_not_stopped_for_a_slow_request() {
    let router = RouterProcess::start(&["--stall-timeout-seconds", "1"], &["a"]).await;
    router.load("a").await;

    let slow_request = router.post("/v1/completions", json!({"model": "a", "hold_ms": 2000}));
    let quick_requests = async {
        for _ in 0..6 {
            tokio::time::sleep(Duration::from_millis(300)).await;
            router.post("/v1/completions", json!({"model": "a"})).await;
        }
    };
    let ((slow_status, slow_answer), ()) = tokio::join!(slow_request, quick_requests);

    assert_eq!(slow_status, StatusCode::OK);
    assert_eq!(slow_answer["served_by"], "a");
    assert_eq!(router.find_status("a").await["value"], "loaded");
}

#[tokio::test]
async fn backend_that_ends_before_it_is_ready_fails_its_load_and_not_the_router() {
    let router = RouterProcess::start(
        &["--backend-command", "sh -c 'sleep 0.5; exit 3'"],
        &["broken"],
    )
    .await;
    router.backends_ready.store(false, Ordering::Relaxed);

    let (load_status, load_answer) = router.load("broken").await;
    let status = router.find_status("broken").await;
    let (health_status, _) = router.get("/health").await;

    assert_eq!(load_status, StatusCode::BAD_GATEWAY);
    assert_eq!(load_answer["error"]["type"], "backend_failed");
    assert_eq!(status["value"], "failed");
    assert_eq!(status["last_stop"]["reason"], "exited");
    assert_eq!(
        status["last_stop"]["message"],
        "the backend ended: exit status: 3"
    );
    assert_eq!(health_status, StatusCode::OK);
}

#[tokio::test]
async fn backend_program_that_does_not_exist_fails_its_load() {
    let router = RouterProcess::start(&["--backend-command", "/no/such/program"], &["a"]).await;

    let (load_status, _) = router.load("a").await;
    let status = router.find_status("a").await;

    assert_eq!(load_status, StatusCode::BAD_GATEWAY);
    assert_eq!(status["value"], "failed");
    assert_eq!(status["last_stop"]["reason"], "did_not_start");
}

#[tokio::test]
async fn startup_model_that_does_not_load_fails_and_the_router_continues() {
    let router = RouterProcess::start(
        &[
            "--backend-command",
            "sh -c 'sleep 0.5; exit 3'",
            "--load-on-startup",
            "broken",
        ],
        &["broken"],
    )
    .await;
    router.backends_ready.store(false, Ordering::Relaxed);

    let status = router.find_status_when("broken", "failed").await;
    let (health_status, _) = router.get("/health").await;

    assert_eq!(status["last_stop"]["reason"], "exited");
    assert_eq!(health_status, StatusCode::OK);
}

#[tokio::test]
async fn backend_that_is_not_ready_in_the_load_timeout_fails_its_load() {
    let router = RouterProcess::start(&["--load-timeout-seconds", "1"], &["a"]).await;
    router.backends_ready.store(false, Ordering::Relaxed);

    let (load_status, load_answer) = router.load("a").await;
    let status = router.find_status("a").await;

    assert_eq!(load_status, StatusCode::BAD_GATEWAY);
    assert!(
        load_answer["error"]["message"]
            .as_str()
            .unwrap()
            .ends_with("the backend was not ready after 1 seconds"),
        "{load_answer}"
    );
    assert_eq!(status["value"], "failed");
    assert_eq!(status["last_stop"]["reason"], "load_timeout");
}

#[tokio::test]
async fn loaded_backend_that_ends_by_itself_fails_and_the_other_backends_continue() {
    let router = RouterProcess::start(&["--models-max", "2"], &["a", "b"]).await;
    router.load("a").await;
    let backend_processes_of_a = router.backend_processes();
    router.load("b").await;

    kill(backend_processes_of_a[0], Signal::SIGKILL).unwrap();
    let status_a = router.find_status_when("a", "failed").await;
    let (status_b, answer_b) = router
        .post("/v1/completions?autoload=false", json!({"model": "b"}))
        .await;

    assert_eq!(status_a["last_stop"]["reason"], "exited");
    assert_eq!(
        status_a["last_stop"]["message"],
        "the backend ended: signal: 9 (SIGKILL)"
    );
    assert_eq!(status_b, StatusCode::OK);
    assert_eq!(answer_b["served_by"], "b");
}

#[tokio::test]
async fn failed_definition_refuses_requests_until_a_load_command() {
    let marker = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("backend-failed-one-time");
    std::fs::write(&marker, "").unwrap();
    let fail_one_time = r#"if [ -e "$0" ]; then rm "$0"; exit 3; fi; exec sleep 600"#;
    let backend_command = shell_words::join(["sh", "-c", fail_one_time, marker.to_str().unwrap()]);
    let router = RouterProcess::start(&["--backend-command", &backend_command], &["a"]).await;
    router.backends_ready.store(false, Ordering::Relaxed);

    let (first_status, first_answer) = router.post("/v1/completions", json!({"model": "a"})).await;
    router.backends_ready.store(true, Ordering::Relaxed);
    let (refused_status, refused_answer) =
        router.post("/v1/completions", json!({"model": "a"})).await;
    let processes_after_refusal = router.backend_processes();
    let (load_status, _) = router.load("a").await;
    let (later_status, later_answer) = router.post("/v1/completions", json!({"model": "a"})).await;

    assert_eq!(first_status, StatusCode::BAD_GATEWAY);
    assert_eq!(first_answer["error"]["type"], "backend_failed");
    assert_eq!(refused_status, StatusCode::BAD_GATEWAY);
    assert_eq!(refused_answer["error"]["type"], "backend_failed");
    assert_eq!(processes_after_refusal, []);
    assert_eq!(load_status, StatusCode::OK);
    assert_eq!(later_status, StatusCode::OK);
    assert_eq!(later_answer["served_by"], "a");
    assert_eq!(
        router.find_status("a").await["last_stop"]["reason"],
        "exited"
    );
}

#[tokio::test]
async fn definition_from_the_api_serves_requests_of_its_name() {
    let router = RouterProcess::start(&[], &[]).await;

    let (create_status, created) = router
        .post(
            "/models",
            json!({"name": "a", "source": "org/a", "arguments": ["--dtype", "auto"]}),
        )
        .await;
    let (status, answer) = router.post("/v1/completions", json!({"model": "a"})).await;
    let entry = router.find_entry("id", &json!("a")).await;

    assert_eq!(create_status, StatusCode::CREATED);
    assert!(
        created["definition_id"]
            .as_str()
            .is_some_and(|id| id.len() == 8 && id.chars().all(|c| c.is_ascii_alphanumeric())),
        "{created}"
    );
    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "a");
    assert_eq!(answer["definition"], created["definition_id"]);
    assert_eq!(entry["definition_id"], created["definition_id"]);
    assert_eq!(
        entry["status"]["args"],
        json!([
            "sh",
            "-c",
            "exec sleep 600",
            "backend",
            "org/a",
            "--served-model-name",
            "a",
            "--dtype",
            "auto",
        ])
    );
}

#[tokio::test]
async fn command_of_a_definition_replaces_the_command_of_the_router() {
    let router = RouterProcess::start(&[], &[]).await;

    let definition_id = router
        .define(json!({"name": "a", "source": "org/a", "command": ["other-program", "run"]}))
        .await;

    assert_eq!(
        router.find_definition_status(&definition_id).await["args"],
        json!(["other-program", "run", "org/a", "--served-model-name", "a"])
    );
}

#[tokio::test]
async fn definition_without_a_name_a_source_or_a_program_is_refused() {
    let router = RouterProcess::start(&[], &[]).await;

    let (no_name, _) = router
        .post("/models", json!({"name": "", "source": "org/a"}))
        .await;
    let (no_source, _) = router
        .post("/models", json!({"name": "a", "source": ""}))
        .await;
    let (no_program, answer) = router
        .post(
            "/models",
            json!({"name": "a", "source": "org/a", "command": []}),
        )
        .await;
    let (_, models) = router.get("/models").await;

    assert_eq!(no_name, StatusCode::BAD_REQUEST);
    assert_eq!(no_source, StatusCode::BAD_REQUEST);
    assert_eq!(no_program, StatusCode::BAD_REQUEST);
    assert_eq!(answer["error"]["message"], "the command is empty");
    assert_eq!(models["data"], json!([]));
}

#[tokio::test]
async fn name_with_two_definitions_serves_the_one_that_a_load_command_names() {
    let router = RouterProcess::start(&[], &[]).await;
    let first = router.define(json!({"name": "a", "source": "x"})).await;
    let second = router.define(json!({"name": "a", "source": "y"})).await;

    let (ambiguous_status, ambiguous) = router.post("/v1/completions", json!({"model": "a"})).await;
    router.load_definition(&first).await;
    let (_, first_answer) = router.post("/v1/completions", json!({"model": "a"})).await;
    router.load_definition(&second).await;
    let (_, second_answer) = router.post("/v1/completions", json!({"model": "a"})).await;
    let first_status = router.find_definition_status(&first).await;
    let second_status = router.find_definition_status(&second).await;

    assert_eq!(ambiguous_status, StatusCode::CONFLICT);
    assert_eq!(ambiguous["error"]["type"], "invalid_request_error");
    assert_eq!(first_answer["definition"], first);
    assert_eq!(second_answer["definition"], second);
    assert_eq!(first_status["value"], "unloaded");
    assert_eq!(first_status["last_stop"]["reason"], "replaced");
    assert_eq!(second_status["value"], "loaded");
    assert_eq!(router.backend_processes().len(), 1);
}

#[tokio::test]
async fn request_in_flight_ends_before_another_definition_of_its_name_replaces_the_backend() {
    let router = RouterProcess::start(&["--models-max", "2"], &[]).await;
    let first = router.define(json!({"name": "a", "source": "x"})).await;
    let second = router.define(json!({"name": "a", "source": "y"})).await;
    router.load_definition(&first).await;

    let slow_request = router.post("/v1/completions", json!({"model": "a", "hold_ms": 800}));
    let replacement = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let load = router.load_definition(&second).await;
        let answer = router.post("/v1/completions", json!({"model": "a"})).await;
        (load, answer)
    };
    let ((slow_status, slow_answer), ((load_status, _), (_, later_answer))) =
        tokio::join!(slow_request, replacement);

    assert_eq!(slow_status, StatusCode::OK);
    assert_eq!(slow_answer["definition"], first);
    assert_eq!(load_status, StatusCode::OK);
    assert_eq!(later_answer["definition"], second);
}

#[tokio::test]
async fn delete_command_removes_only_an_unloaded_definition() {
    let router = RouterProcess::start(&[], &[]).await;
    let definition_id = router.define(json!({"name": "a", "source": "x"})).await;
    let path = format!("/models/{}", definition_id.as_str().unwrap());
    router.load_definition(&definition_id).await;

    let (loaded_status, loaded_answer) = router.send("DELETE", &path, None).await;
    router.unload_definition(&definition_id).await;
    let (unloaded_status, unloaded_answer) = router.send("DELETE", &path, None).await;
    let (_, models) = router.get("/models").await;
    let (removed_status, _) = router.send("DELETE", &path, None).await;
    let (unknown_status, _) = router
        .send("DELETE", "/models/not-an-identifier", None)
        .await;
    let (request_status, _) = router.post("/v1/completions", json!({"model": "a"})).await;

    assert_eq!(loaded_status, StatusCode::CONFLICT);
    assert_eq!(loaded_answer["error"]["type"], "invalid_request_error");
    assert_eq!(unloaded_status, StatusCode::OK);
    assert_eq!(unloaded_answer, json!({"success": true}));
    assert_eq!(models["data"], json!([]));
    assert_eq!(removed_status, StatusCode::NOT_FOUND);
    assert_eq!(unknown_status, StatusCode::NOT_FOUND);
    assert_eq!(request_status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn load_and_unload_commands_refuse_an_unknown_definition() {
    let router = RouterProcess::start(&[], &[]).await;
    let removed = router.define(json!({"name": "a", "source": "x"})).await;
    router
        .send(
            "DELETE",
            &format!("/models/{}", removed.as_str().unwrap()),
            None,
        )
        .await;

    let (load_with_wait, _) = router.load_definition(&removed).await;
    let (load_without_wait, _) = router
        .post("/models/load", json!({"definition_id": removed}))
        .await;
    let (unload, answer) = router.unload_definition(&removed).await;

    assert_eq!(load_with_wait, StatusCode::NOT_FOUND);
    assert_eq!(load_without_wait, StatusCode::NOT_FOUND);
    assert_eq!(unload, StatusCode::NOT_FOUND);
    assert_eq!(answer["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn request_that_names_no_usable_model_gets_an_error() {
    let router = RouterProcess::start(&[], &["a"]).await;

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
    let router = RouterProcess::start(&[], &["a"]).await;

    let (load_status, load_answer) = router.load("a").await;
    let status_after_load = router.find_status("a").await;
    let backend_processes = router.backend_processes();
    let (unload_status, unload_answer) = router.unload("a").await;

    assert_eq!(load_status, StatusCode::OK);
    assert_eq!(load_answer, json!({"success": true}));
    assert_eq!(status_after_load["value"], "loaded");
    assert_eq!(unload_status, StatusCode::OK);
    assert_eq!(unload_answer, json!({"success": true}));
    assert_eq!(router.find_status("a").await["value"], "unloaded");
    assert_eq!(
        router.find_status("a").await["last_stop"]["reason"],
        "unload_requested"
    );
    assert_eq!(backend_processes.len(), 1);
    assert!(is_process_gone(backend_processes[0]));
}

#[tokio::test]
async fn unload_command_lets_the_request_in_flight_end() {
    let router = RouterProcess::start(&[], &["a"]).await;
    router.load("a").await;

    let slow_request = router.post("/v1/completions", json!({"model": "a", "hold_ms": 800}));
    let unload = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        router.unload("a").await
    };
    let ((slow_status, slow_answer), (unload_status, _)) = tokio::join!(slow_request, unload);

    assert_eq!(slow_status, StatusCode::OK);
    assert_eq!(slow_answer["served_by"], "a");
    assert_eq!(unload_status, StatusCode::OK);
    assert_eq!(router.find_status("a").await["value"], "unloaded");
}

#[tokio::test]
async fn model_with_load_on_startup_loads_without_a_request() {
    let router = RouterProcess::start(&["--load-on-startup", "a"], &["a", "b"]).await;

    let (status, answer) = router
        .post("/v1/completions?autoload=false", json!({"model": "a"}))
        .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["served_by"], "a");
}

#[tokio::test]
async fn streamed_answer_arrives_chunk_by_chunk() {
    let router = RouterProcess::start(&[], &["a"]).await;
    router.load("a").await;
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

    // The backend sends a chunk each 300 ms. A router that held the body back would deliver the chunks together.
    assert_eq!(arrivals.len(), 3);
    assert!(arrivals[2] - arrivals[0] > Duration::from_millis(400));
}

#[tokio::test]
async fn ninety_six_parallel_requests_start_one_backend_and_get_their_answers() {
    let router = Arc::new(RouterProcess::start(&[], &["a"]).await);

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
    assert_eq!(router.backend_processes().len(), 1);
}

#[tokio::test]
async fn terminate_signal_ends_the_backend_processes() {
    let mut router = RouterProcess::start(&[], &["a"]).await;
    router.post("/v1/completions", json!({"model": "a"})).await;
    let backend_processes = router.backend_processes();

    router.terminate();

    assert_eq!(backend_processes.len(), 1);
    assert!(is_process_gone(backend_processes[0]));
}
