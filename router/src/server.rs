use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::{Body, to_bytes};
use axum::extract::{Path, Query, Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use http::header::{
    CONNECTION, CONTENT_LENGTH, HOST, PROXY_AUTHENTICATE, PROXY_AUTHORIZATION, TE, TRAILER,
    TRANSFER_ENCODING, UPGRADE,
};
use http::uri::PathAndQuery;
use http::{HeaderMap, StatusCode};
use http_body::{Frame, SizeHint};
use http_body_util::Full;
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{BackendCommand, Definition};
use crate::registry::{
    AcquireError, BackendClient, DefinitionId, DefinitionState, FailureKind, Lease, Registry,
    RemoveError, StopReason, UnknownDefinition, UnloadCause,
};

#[derive(Clone)]
pub struct App {
    pub registry: Arc<Registry>,
    pub client: BackendClient,
    pub autoload: bool,
    pub max_request_bytes: usize,
    pub backend_command: BackendCommand,
}

pub fn routes(app: App) -> Router {
    Router::new()
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .route("/models", get(list_models).post(define_model))
        .route("/models/{definition_id}", delete(remove_model))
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

    fn conflict(message: String) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            kind: "invalid_request_error",
            message,
        }
    }

    fn unknown_definition(id: DefinitionId) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: format!("the router has no definition `{id}`"),
        }
    }

    fn from_acquire(target: &str, error: AcquireError) -> Self {
        match error {
            AcquireError::UnknownModel => Self {
                status: StatusCode::NOT_FOUND,
                kind: "not_found_error",
                message: format!("the router has no model `{target}`"),
            },
            AcquireError::UnknownDefinition => Self {
                status: StatusCode::NOT_FOUND,
                kind: "not_found_error",
                message: format!("the router has no definition `{target}`"),
            },
            AcquireError::Ambiguous(ids) => {
                let ids: Vec<String> = ids.iter().map(DefinitionId::to_string).collect();
                Self::conflict(format!(
                    "the model `{target}` has {} definitions, and none is loaded: load one of {}",
                    ids.len(),
                    ids.join(", ")
                ))
            }
            AcquireError::NotLoaded => Self::conflict(format!(
                "the model `{target}` is not loaded, and autoload is off"
            )),
            AcquireError::BackendFailed(message) => Self {
                status: StatusCode::BAD_GATEWAY,
                kind: "backend_failed",
                message: format!("the backend of `{target}` failed: {message}"),
            },
            AcquireError::LoadStopped(message) => {
                Self::conflict(format!("the load of `{target}` stopped: {message}"))
            }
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
    definition_id: DefinitionId,
    status: StatusEntry,
}

#[derive(Serialize)]
struct StatusEntry {
    value: &'static str,
    args: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    socket: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_stop: Option<StopEntry>,
}

#[derive(Serialize)]
struct StopEntry {
    reason: &'static str,
    message: String,
    time: Timestamp,
}

async fn list_models(State(app): State<App>) -> Json<Value> {
    let data: Vec<ModelEntry> = app
        .registry
        .report()
        .into_iter()
        .map(|report| {
            let value = match report.state {
                DefinitionState::Unloaded => "unloaded",
                DefinitionState::Loading => "loading",
                DefinitionState::Loaded => "loaded",
                DefinitionState::Unloading => "unloading",
                DefinitionState::Failed => "failed",
            };
            ModelEntry {
                id: report.definition.name.clone(),
                object: "model",
                owned_by: "llm-lab-router",
                definition_id: report.id,
                status: StatusEntry {
                    value,
                    args: std::iter::once(&report.definition.program)
                        .chain(&report.definition.arguments)
                        .cloned()
                        .collect(),
                    socket: report.socket,
                    last_stop: report.last_stop.map(|stop| StopEntry {
                        reason: match stop.reason {
                            StopReason::Unload(UnloadCause::Requested) => "unload_requested",
                            StopReason::Unload(UnloadCause::Evicted) => "evicted",
                            StopReason::Unload(UnloadCause::Replaced) => "replaced",
                            StopReason::Failure(FailureKind::DidNotStart) => "did_not_start",
                            StopReason::Failure(FailureKind::Exited) => "exited",
                            StopReason::Failure(FailureKind::LoadTimeout) => "load_timeout",
                            StopReason::Failure(FailureKind::Stalled) => "stalled",
                        },
                        message: stop.message,
                        time: stop.time,
                    }),
                },
            }
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

#[derive(Deserialize)]
struct NewDefinition {
    name: String,
    source: String,
    command: Option<Vec<String>>,
    #[serde(default)]
    arguments: Vec<String>,
}

async fn define_model(
    State(app): State<App>,
    Json(new): Json<NewDefinition>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    if new.name.is_empty() || new.source.is_empty() {
        return Err(ApiError::invalid_request(
            "the name and the source must not be empty".to_owned(),
        ));
    }
    let command = match new.command {
        Some(words) => BackendCommand::from_words(words).map_err(ApiError::invalid_request)?,
        None => app.backend_command,
    };
    let definition = Definition::new(new.name, new.source, &command, new.arguments);
    let id = app.registry.define(definition);
    Ok((StatusCode::CREATED, Json(json!({"definition_id": id}))))
}

async fn remove_model(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let id: DefinitionId = id.parse().map_err(|error| {
        ApiError::invalid_request(format!("`{id}` is not a definition identifier: {error}"))
    })?;
    match app.registry.remove(id) {
        Ok(()) => Ok(Json(json!({"success": true}))),
        Err(RemoveError::UnknownDefinition) => Err(ApiError::unknown_definition(id)),
        Err(RemoveError::NotUnloaded) => Err(ApiError::conflict(format!(
            "the definition `{id}` is not unloaded"
        ))),
    }
}

#[derive(Deserialize)]
struct Target {
    definition_id: DefinitionId,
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
    let id = target.definition_id;
    let started = if query.wait {
        app.registry.load(id).await
    } else {
        app.registry.start_load(id)
    };
    started.map_err(|error| ApiError::from_acquire(&id.to_string(), error))?;
    Ok(Json(json!({"success": true})))
}

async fn unload_model(
    State(app): State<App>,
    Query(query): Query<WaitQuery>,
    Json(target): Json<Target>,
) -> Result<Json<Value>, ApiError> {
    let id = target.definition_id;
    match app.registry.unload(id, query.wait).await {
        Ok(()) => Ok(Json(json!({"success": true}))),
        Err(UnknownDefinition) => Err(ApiError::unknown_definition(id)),
    }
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
    let lease = app
        .registry
        .acquire(&name, query.autoload.unwrap_or(app.autoload))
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
