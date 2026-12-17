mod config;
mod registry;
mod server;

use std::path::PathBuf;
use std::process::ExitCode;

use axum::serve::ListenerExt;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

use crate::config::Config;
use crate::registry::Registry;
use crate::server::App;

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("llm-lab-router: {message}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), String> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    let [config_path] = arguments.as_slice() else {
        return Err("usage: llm-lab-router <config.json>".to_owned());
    };
    let config = Config::read(&PathBuf::from(config_path))?;
    std::fs::create_dir_all(&config.log_dir)
        .map_err(|error| format!("cannot create {}: {error}", config.log_dir.display()))?;

    // Without TCP_NODELAY, the kernel holds back the small chunks of a streamed answer.
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    let client = Client::builder(TokioExecutor::new()).build(connector);
    let registry = Registry::new(&config, client.clone());

    let listener = TcpListener::bind(config.listen)
        .await
        .map_err(|error| format!("cannot listen on {}: {error}", config.listen))?
        .tap_io(|stream| {
            // The option is a latency improvement, and a connection works without it.
            let _ = stream.set_nodelay(true);
        });
    let mut terminate = signal(SignalKind::terminate())
        .map_err(|error| format!("cannot handle SIGTERM: {error}"))?;
    eprintln!("llm-lab-router: listens on {}", config.listen);

    for (name, preset) in &config.models {
        if preset.load_on_startup {
            let registry = registry.clone();
            let name = name.clone();
            // The registry records a load that fails, and `GET /models` shows it.
            tokio::spawn(async move { registry.acquire(&name, true).await });
        }
    }

    let app = server::routes(App {
        registry: registry.clone(),
        client,
        autoload: config.autoload,
        max_request_bytes: config.max_request_bytes,
    });
    let served = tokio::select! {
        result = async { axum::serve(listener, app).await } => {
            result.map_err(|error| format!("the server failed: {error}"))
        }
        _ = tokio::signal::ctrl_c() => Ok(()),
        _ = terminate.recv() => Ok(()),
    };
    registry.stop_all().await;
    served
}
