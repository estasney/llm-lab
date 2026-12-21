mod config;
mod registry;
mod server;

use std::process::ExitCode;

use axum::serve::ListenerExt;
use clap::Parser;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use hyperlocal::UnixConnector;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

use crate::config::{Arguments, Config};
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
    let config = Config::read(Arguments::parse())?;

    let socket_directory = tempfile::Builder::new()
        .prefix("llm-lab-router-")
        .tempdir()
        .map_err(|error| format!("cannot make the directory of the backend sockets: {error}"))?;
    let client = Client::builder(TokioExecutor::new()).build(UnixConnector);
    let mut alphabet: Vec<char> = sqids::DEFAULT_ALPHABET.chars().collect();
    fastrand::shuffle(&mut alphabet);
    let keys = sqids::Sqids::builder()
        .alphabet(alphabet)
        .min_length(8)
        .build()
        .map_err(|error| format!("cannot make the definition identifiers: {error}"))?;
    let registry = Registry::new(
        &config,
        client.clone(),
        socket_directory.path().to_owned(),
        keys,
    );

    let listener = TcpListener::bind(config.listen)
        .await
        .map_err(|error| format!("cannot listen on {}: {error}", config.listen))?
        .tap_io(|stream| {
            // Without TCP_NODELAY, the kernel holds back the small chunks of a streamed answer.
            if let Err(error) = stream.set_nodelay(true) {
                eprintln!("llm-lab-router: cannot set TCP_NODELAY on a connection: {error}");
            }
        });
    let mut terminate = signal(SignalKind::terminate())
        .map_err(|error| format!("cannot handle SIGTERM: {error}"))?;
    eprintln!("llm-lab-router: listens on {}", config.listen);

    for startup in config.definitions {
        let id = registry
            .define(startup.definition)
            .map_err(|error| format!("cannot make a definition identifier: {error}"))?;
        if startup.load_on_startup {
            registry
                .start_load(&id)
                .map_err(|error| format!("cannot start the load of a startup model: {error:?}"))?;
        }
    }

    let app = server::routes(App {
        registry: registry.clone(),
        client,
        autoload: config.autoload,
        max_request_bytes: config.max_request_bytes,
        backend_command: config.backend_command,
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
