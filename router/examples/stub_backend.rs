use std::convert::Infallible;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use clap::Parser;
use http_body::Frame;
use serde_json::{Value, json};
use tokio::sync::mpsc;

/// Stands in for `vllm serve` in the router tests
#[derive(Parser)]
struct Arguments {
    source: String,

    #[arg(long)]
    host: IpAddr,

    #[arg(long)]
    port: u16,

    #[arg(long)]
    served_model_name: String,

    /// End with this code and do not listen
    #[arg(long)]
    exit_code: Option<i32>,
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let arguments = Arguments::parse();
    if let Some(code) = arguments.exit_code {
        std::process::exit(code);
    }
    let address = (arguments.host, arguments.port);
    let app = Router::new()
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .fallback(answer)
        .with_state(Arc::new(arguments));
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .map_err(|error| format!("cannot listen on {address:?}: {error}"))?;
    axum::serve(listener, app)
        .await
        .map_err(|error| error.to_string())
}

async fn answer(State(arguments): State<Arc<Arguments>>, request: Request) -> Response {
    let name = arguments.served_model_name.clone();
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
        "source": arguments.source,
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
