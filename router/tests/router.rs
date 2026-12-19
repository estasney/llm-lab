use std::collections::HashSet;
use std::convert::Infallible;
use std::io::Read;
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
    axum::Json(json!({"served_by": backend.model, "path": path, "request": body})).into_response()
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
                .stderr(Stdio::piped())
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

    async fn failure(&mut self) -> String {
        let deadline = Instant::now() + Duration::from_secs(10);
        let status = loop {
            if let Some(status) = self.process.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "the router did not end");
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert_eq!(status.code(), Some(1));
        let mut errors = String::new();
        self.process
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut errors)
            .unwrap();
        errors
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

    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;
    let socket = router.find_status("a").await["socket"].clone();
    router
        .post("/models/unload?wait=true", json!({"model": "a"}))
        .await;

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
    assert_eq!(router.find_status("c").await["value"], "loaded");
}

#[tokio::test]
async fn model_with_a_request_in_flight_is_not_unloaded_for_another_model() {
    let router = RouterProcess::start(&[], &["a", "b"]).await;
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
async fn backend_that_sends_nothing_for_the_stall_timeout_ends_the_router() {
    let mut router = RouterProcess::start(&["--stall-timeout-seconds", "1"], &["a"]).await;
    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;
    let backend_processes = router.backend_processes();

    let silent_request = router.client.request(
        http::Request::post(format!("{}/v1/completions", router.url))
            .header("content-type", "application/json")
            .body(Full::from(
                json!({"model": "a", "hold_ms": 2500}).to_string(),
            ))
            .unwrap(),
    );
    let (_, failure) = tokio::join!(silent_request, router.failure());

    assert!(
        failure.contains(
            "the backend of `a` failed: the backend had requests and sent no answer data for 1 seconds"
        ),
        "{failure}"
    );
    assert_eq!(backend_processes.len(), 1);
    assert!(is_process_gone(backend_processes[0]));
}

#[tokio::test]
async fn backend_that_answers_other_requests_is_not_stopped_for_a_slow_request() {
    let router = RouterProcess::start(&["--stall-timeout-seconds", "1"], &["a"]).await;
    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;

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
async fn backend_that_ends_before_it_is_ready_ends_the_router() {
    let mut router = RouterProcess::start(
        &["--backend-command", "sh -c 'sleep 0.5; exit 3'"],
        &["broken"],
    )
    .await;
    router.backends_ready.store(false, Ordering::Relaxed);

    router
        .post("/models/load", json!({"model": "broken"}))
        .await;
    let failure = router.failure().await;

    assert!(
        failure.contains("the backend of `broken` failed: the backend ended: exit status: 3"),
        "{failure}"
    );
}

#[tokio::test]
async fn startup_model_that_does_not_load_ends_the_router() {
    let mut router = RouterProcess::start(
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

    let failure = router.failure().await;

    assert!(
        failure.contains("the backend of `broken` failed: the backend ended: exit status: 3"),
        "{failure}"
    );
}

#[tokio::test]
async fn backend_that_is_not_ready_in_the_load_timeout_ends_the_router() {
    let mut router = RouterProcess::start(&["--load-timeout-seconds", "1"], &["a"]).await;
    router.backends_ready.store(false, Ordering::Relaxed);

    router.post("/models/load", json!({"model": "a"})).await;
    let failure = router.failure().await;

    assert!(
        failure.contains("the backend of `a` failed: the backend was not ready after 1 seconds"),
        "{failure}"
    );
}

#[tokio::test]
async fn loaded_backend_that_ends_by_itself_ends_the_router_and_the_other_backends() {
    let mut router = RouterProcess::start(&["--models-max", "2"], &["a", "b"]).await;
    router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;
    let backend_processes_of_a = router.backend_processes();
    router
        .post("/models/load?wait=true", json!({"model": "b"}))
        .await;
    let backend_processes = router.backend_processes();

    kill(backend_processes_of_a[0], Signal::SIGKILL).unwrap();
    let failure = router.failure().await;

    assert!(
        failure.contains("the backend of `a` failed: the backend ended: signal: 9 (SIGKILL)"),
        "{failure}"
    );
    assert_eq!(backend_processes.len(), 2);
    assert!(backend_processes.into_iter().all(is_process_gone));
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

    let (load_status, load_answer) = router
        .post("/models/load?wait=true", json!({"model": "a"}))
        .await;
    let status_after_load = router.find_status("a").await;
    let backend_processes = router.backend_processes();
    let (unload_status, unload_answer) = router
        .post("/models/unload?wait=true", json!({"model": "a"}))
        .await;

    assert_eq!(load_status, StatusCode::OK);
    assert_eq!(load_answer, json!({"success": true}));
    assert_eq!(status_after_load["value"], "loaded");
    assert_eq!(unload_status, StatusCode::OK);
    assert_eq!(unload_answer, json!({"success": true}));
    assert_eq!(router.find_status("a").await["value"], "unloaded");
    assert_eq!(backend_processes.len(), 1);
    assert!(is_process_gone(backend_processes[0]));
}

#[tokio::test]
async fn unload_command_lets_the_request_in_flight_end() {
    let router = RouterProcess::start(&[], &["a"]).await;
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
