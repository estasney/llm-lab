//! A stand-in for `vllm serve` that needs no GPU. It takes the arguments that the router adds to a backend command.
//!
//! To try the router with it, set `"command": ["cargo", "run", "--quiet", "--example", "stub_backend", "--"]`.
//!
//! - `GET /health` answers 200.
//! - Each other request gets a JSON answer with the model name, the process id, the path and the request body.
//! - A body field `hold_ms` delays the answer. A body field `stream` gives the answer as three delayed chunks.
//! - The argument `--exit-code <N>` ends the process with that code before it listens.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use http_body::Frame;
use serde_json::{Value, json};
use tokio::sync::mpsc;

#[tokio::main]
async fn main() -> Result<(), String> {
    let arguments: Vec<String> = std::env::args().collect();
    let find_value = |flag: &str| {
        arguments
            .iter()
            .position(|argument| argument == flag)
            .and_then(|position| arguments.get(position + 1))
    };
    if let Some(code) = find_value("--exit-code") {
        std::process::exit(code.parse().map_err(|_| "--exit-code needs a number")?);
    }
    let port: u16 = find_value("--port")
        .and_then(|port| port.parse().ok())
        .ok_or("--port needs a number")?;
    let name = find_value("--served-model-name")
        .ok_or("--served-model-name is missing")?
        .clone();

    let app = Router::new()
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .fallback(answer)
        .with_state(name);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|error| format!("cannot listen on port {port}: {error}"))?;
    axum::serve(listener, app)
        .await
        .map_err(|error| error.to_string())
}

async fn answer(State(name): State<String>, request: Request) -> Response {
    let path = request
        .uri()
        .path_and_query()
        .map_or_else(String::new, ToString::to_string);
    let Ok(body) = axum::body::to_bytes(request.into_body(), usize::MAX).await else {
        return http::StatusCode::BAD_REQUEST.into_response();
    };
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if let Some(hold_ms) = body["hold_ms"].as_u64() {
        tokio::time::sleep(Duration::from_millis(hold_ms)).await;
    }
    if body["stream"] == true {
        let (sender, receiver) = mpsc::channel(1);
        tokio::spawn(async move {
            for index in 0..3 {
                let chunk = format!("data: {{\"served_by\": \"{name}\", \"index\": {index}}}\n\n");
                if sender.send(Bytes::from(chunk)).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        });
        let headers = [(http::header::CONTENT_TYPE, "text/event-stream")];
        return (headers, Body::new(ChunkBody { receiver })).into_response();
    }
    Json(json!({
        "served_by": name,
        "pid": std::process::id(),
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
