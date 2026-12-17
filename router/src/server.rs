use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::{Body, to_bytes};
use axum::extract::{Query, Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use http::header::{
    CONNECTION, CONTENT_LENGTH, HOST, PROXY_AUTHENTICATE, PROXY_AUTHORIZATION, TE, TRAILER,
    TRANSFER_ENCODING, UPGRADE,
};
use http::uri::PathAndQuery;
use http::{HeaderMap, StatusCode};
use http_body::{Frame, SizeHint};
use http_body_util::Full;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::registry::{AcquireError, BackendClient, Lease, ModelState, Registry};

#[derive(Clone)]
pub struct App {
    pub registry: Arc<Registry>,
    pub client: BackendClient,
    pub autoload: bool,
    pub max_request_bytes: usize,
}

pub fn routes(app: App) -> Router {
    Router::new()
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .route("/models", get(list_models))
        .route("/v1/models", get(list_models))
        .route("/models/load", post(load_model))
        .route("/models/unload", post(unload_model))
        .fallback(forward)
        .with_state(app)
}

struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let error =
            json!({"message": self.message, "type": self.kind, "code": self.status.as_u16()});
        (self.status, Json(json!({"error": error}))).into_response()
    }
}

impl ApiError {
    fn invalid_request(message: String) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message,
        }
    }

    fn unknown_model(model: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: format!("the router has no model `{model}`"),
        }
    }

    fn from_acquire(model: &str, error: AcquireError) -> Self {
        match error {
            AcquireError::NotLoaded => Self {
                status: StatusCode::CONFLICT,
                kind: "invalid_request_error",
                message: format!("the model `{model}` is not loaded, and autoload is off"),
            },
            AcquireError::LoadFailed(failure) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                kind: "server_error",
                message: format!("the model `{model}` did not load: {}", failure.message),
            },
            AcquireError::Stopping => Self {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "unavailable_error",
                message: "the router stops".to_owned(),
            },
        }
    }
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    owned_by: &'static str,
    status: StatusEntry,
}

#[derive(Serialize)]
struct StatusEntry {
    value: &'static str,
    args: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    socket: Option<PathBuf>,
    #[serde(flatten)]
    failure: Option<FailureEntry>,
}

#[derive(Serialize)]
struct FailureEntry {
    failed: bool,
    exit_code: Option<i32>,
    message: String,
}

async fn list_models(State(app): State<App>) -> Json<Value> {
    let data: Vec<ModelEntry> = app
        .registry
        .report()
        .into_iter()
        .map(|report| {
            let (value, failure) = match report.state {
                ModelState::Unloaded { failure } => ("unloaded", failure),
                ModelState::Loading => ("loading", None),
                ModelState::Loaded => ("loaded", None),
                ModelState::Unloading => ("unloading", None),
            };
            ModelEntry {
                id: report.model.name.clone(),
                object: "model",
                owned_by: "llm-lab-router",
                status: StatusEntry {
                    value,
                    args: std::iter::once(&report.model.program)
                        .chain(&report.model.arguments)
                        .cloned()
                        .collect(),
                    socket: report.socket,
                    failure: failure.map(|failure| FailureEntry {
                        failed: true,
                        exit_code: failure.exit_code,
                        message: failure.message,
                    }),
                },
            }
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

#[derive(Deserialize)]
struct Target {
    model: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct WaitQuery {
    wait: bool,
}

async fn load_model(
    State(app): State<App>,
    Query(query): Query<WaitQuery>,
    Json(target): Json<Target>,
) -> Result<Json<Value>, ApiError> {
    let model = app
        .registry
        .find(&target.model)
        .ok_or_else(|| ApiError::unknown_model(&target.model))?;
    if query.wait {
        app.registry
            .acquire(model, true)
            .await
            .map_err(|error| ApiError::from_acquire(&target.model, error))?;
    } else {
        app.registry.start_load(model);
    }
    Ok(Json(json!({"success": true})))
}

async fn unload_model(
    State(app): State<App>,
    Query(query): Query<WaitQuery>,
    Json(target): Json<Target>,
) -> Result<Json<Value>, ApiError> {
    let model = app
        .registry
        .find(&target.model)
        .ok_or_else(|| ApiError::unknown_model(&target.model))?;
    app.registry.unload(model, query.wait).await;
    Ok(Json(json!({"success": true})))
}

#[derive(Deserialize)]
struct RouteQuery {
    model: Option<String>,
    autoload: Option<bool>,
}

#[derive(Deserialize)]
struct RouteBody {
    model: String,
}

async fn forward(State(app): State<App>, request: Request) -> Result<Response, ApiError> {
    let (parts, body) = request.into_parts();
    let body = to_bytes(body, app.max_request_bytes)
        .await
        .map_err(|error| {
            ApiError::invalid_request(format!("the request body was not read: {error}"))
        })?;
    let Query(query) = Query::<RouteQuery>::try_from_uri(&parts.uri)
        .map_err(|rejection| ApiError::invalid_request(rejection.body_text()))?;
    // The `model` field of a JSON body names the model. A request without it names the model in the query.
    let name = serde_json::from_slice::<RouteBody>(&body)
        .map(|body| body.model)
        .ok()
        .or(query.model)
        .ok_or_else(|| {
            ApiError::invalid_request("the model name is missing from the request".to_owned())
        })?;
    let model = app
        .registry
        .find(&name)
        .ok_or_else(|| ApiError::unknown_model(&name))?;
    let lease = app
        .registry
        .acquire(model, query.autoload.unwrap_or(app.autoload))
        .await
        .map_err(|error| ApiError::from_acquire(&name, error))?;

    let path = parts.uri.path_and_query().map_or("/", PathAndQuery::as_str);
    let mut headers = parts.headers;
    remove_connection_headers(&mut headers);
    headers.remove(HOST);
    headers.remove(CONTENT_LENGTH);
    let mut backend_request = http::Request::new(Full::new(body));
    *backend_request.method_mut() = parts.method;
    *backend_request.uri_mut() = hyperlocal::Uri::new(&lease.socket, path).into();
    *backend_request.headers_mut() = headers;

    let response = app
        .client
        .request(backend_request)
        .await
        .map_err(|error| ApiError {
            status: StatusCode::BAD_GATEWAY,
            kind: "server_error",
            message: format!("the backend of `{name}` did not answer: {error}"),
        })?;
    lease.record_progress();
    let (mut parts, body) = response.into_parts();
    remove_connection_headers(&mut parts.headers);
    Ok(Response::from_parts(
        parts,
        Body::new(LeasedBody {
            body,
            lease: Some(lease),
        }),
    ))
}

fn remove_connection_headers(headers: &mut HeaderMap) {
    for name in [
        CONNECTION,
        PROXY_AUTHENTICATE,
        PROXY_AUTHORIZATION,
        TE,
        TRAILER,
        TRANSFER_ENCODING,
        UPGRADE,
    ] {
        headers.remove(name);
    }
    headers.remove("keep-alive");
}

/// A response body that keeps the lease of its backend until the body ends or the client goes away.
struct LeasedBody<B> {
    body: B,
    lease: Option<Lease>,
}

impl<B: http_body::Body + Unpin> http_body::Body for LeasedBody<B> {
    type Data = B::Data;
    type Error = B::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(context);
        if let Poll::Ready(Some(Ok(_))) = &frame
            && let Some(lease) = &self.lease
        {
            lease.record_progress();
        }
        if matches!(frame, Poll::Ready(None)) {
            drop(self.lease.take());
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}
