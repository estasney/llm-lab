use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use http::Uri;
use http::uri::InvalidUri;
use serde::Deserialize;

/// Gives many vLLM models one address.
///
/// The router starts one backend process for each loaded model and sends each request to the process of its model.
/// The `model` field of a JSON body names the model, and `?model=<name>` names it for other requests.
///
/// When MODELS_MAX models are loaded, a request for a different model stops the idle model that was used least
/// recently. A model is idle when no request uses it and no request waits for it. The request waits until a model
/// is idle.
///
/// `GET /models` shows the models. `POST /models/load` and `POST /models/unload` take the body
/// `{"model": "<name>"}`, and `?wait=true` waits for the result. `?autoload=true` or `?autoload=false` replaces the
/// autoload setting for one request.
#[derive(Parser)]
#[command(version)]
pub struct Arguments {
    /// JSON file that defines the backends.
    ///
    /// `models` is an object from model name to model settings: `model` is the Hugging Face repository or the path
    /// (default: the model name), `args` holds more backend arguments, and `load_on_startup` loads the model when
    /// the router starts. `args` holds arguments for each backend. `command` is the backend program (default:
    /// ["vllm", "serve"]).
    backends: PathBuf,

    /// Address of the router
    #[arg(long, env = "LLM_LAB_ROUTER_LISTEN", default_value = "127.0.0.1:8000")]
    listen: SocketAddr,

    /// Largest number of models that are loaded at the same time
    #[arg(long, env = "LLM_LAB_ROUTER_MODELS_MAX", default_value = "1")]
    models_max: NonZeroUsize,

    /// Do not load a model on a request. `POST /models/load` loads a model
    #[arg(long, env = "LLM_LAB_ROUTER_NO_AUTOLOAD")]
    no_autoload: bool,

    /// Port of the backend of the first model. The model at position N of the sorted model names gets this port
    /// plus N
    #[arg(long, env = "LLM_LAB_ROUTER_BACKEND_PORT_BASE", default_value_t = 8100)]
    backend_port_base: u16,

    /// Time after which a load fails. It includes the model download
    #[arg(
        long,
        env = "LLM_LAB_ROUTER_LOAD_TIMEOUT_SECONDS",
        default_value_t = 1800
    )]
    load_timeout_seconds: u64,

    /// Time between SIGTERM and SIGKILL when a backend stops
    #[arg(
        long,
        env = "LLM_LAB_ROUTER_STOP_TIMEOUT_SECONDS",
        default_value_t = 10
    )]
    stop_timeout_seconds: u64,

    /// Largest request body
    #[arg(long, env = "LLM_LAB_ROUTER_MAX_REQUEST_BYTES", default_value_t = 64 * 1024 * 1024)]
    max_request_bytes: usize,
}

pub struct Config {
    pub listen: SocketAddr,
    pub models_max: NonZeroUsize,
    pub autoload: bool,
    pub load_timeout: Duration,
    pub stop_timeout: Duration,
    pub max_request_bytes: usize,
    pub models: Vec<Model>,
}

#[derive(Clone)]
pub struct Model {
    pub name: String,
    pub program: String,
    pub arguments: Vec<String>,
    pub port: u16,
    pub health: Uri,
    pub load_on_startup: bool,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Backends {
    command: CommandPrefix,
    args: Vec<String>,
    models: BTreeMap<String, ModelPreset>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ModelPreset {
    model: Option<String>,
    args: Vec<String>,
    load_on_startup: bool,
}

#[derive(Deserialize)]
#[serde(try_from = "Vec<String>")]
struct CommandPrefix {
    program: String,
    arguments: Vec<String>,
}

impl TryFrom<Vec<String>> for CommandPrefix {
    type Error = &'static str;

    fn try_from(command: Vec<String>) -> Result<Self, Self::Error> {
        let mut words = command.into_iter();
        let program = words.next().ok_or("`command` is empty")?;
        Ok(Self {
            program,
            arguments: words.collect(),
        })
    }
}

impl Default for Backends {
    fn default() -> Self {
        Self {
            command: CommandPrefix {
                program: "vllm".to_owned(),
                arguments: vec!["serve".to_owned()],
            },
            args: Vec::new(),
            models: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn read(arguments: Arguments) -> Result<Self, String> {
        let path = arguments.backends.display();
        let text = std::fs::read_to_string(&arguments.backends)
            .map_err(|error| format!("cannot read {path}: {error}"))?;
        let backends: Backends =
            serde_json::from_str(&text).map_err(|error| format!("{path}: {error}"))?;
        if backends.models.is_empty() {
            return Err(format!("{path}: `models` holds no model"));
        }
        let startup_count = backends
            .models
            .values()
            .filter(|preset| preset.load_on_startup)
            .count();
        if startup_count > arguments.models_max.get() {
            return Err(format!(
                "{startup_count} models have `load_on_startup`, but the largest number of loaded models is {}",
                arguments.models_max
            ));
        }
        let model_count = backends.models.len();
        let models = backends
            .models
            .into_iter()
            .enumerate()
            .map(|(position, (name, preset))| {
                let port = u16::try_from(position)
                    .ok()
                    .and_then(|offset| arguments.backend_port_base.checked_add(offset))
                    .ok_or_else(|| {
                        format!(
                            "the backend port base {} leaves no port for each of the {model_count} models",
                            arguments.backend_port_base
                        )
                    })?;
                let health = format!("http://127.0.0.1:{port}/health")
                    .parse()
                    .map_err(|error: InvalidUri| error.to_string())?;
                let source = preset.model.as_ref().unwrap_or(&name);
                let address = [
                    source,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "--served-model-name",
                    &name,
                ]
                .map(str::to_owned);
                let arguments = backends
                    .command
                    .arguments
                    .iter()
                    .cloned()
                    .chain(address)
                    .chain(backends.args.iter().cloned())
                    .chain(preset.args)
                    .collect();
                Ok(Model {
                    program: backends.command.program.clone(),
                    arguments,
                    port,
                    health,
                    load_on_startup: preset.load_on_startup,
                    name,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            listen: arguments.listen,
            models_max: arguments.models_max,
            autoload: !arguments.no_autoload,
            load_timeout: Duration::from_secs(arguments.load_timeout_seconds),
            stop_timeout: Duration::from_secs(arguments.stop_timeout_seconds),
            max_request_bytes: arguments.max_request_bytes,
            models,
        })
    }
}
