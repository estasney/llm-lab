use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use serde::Deserialize;

/// Gives many vLLM models one address.
///
/// The router starts one backend process for each loaded model and sends each request to the process of its model.
#[derive(Parser)]
#[command(version)]
pub struct Arguments {
    /// JSON file that defines the backends.
    ///
    /// `models` maps each model name to `model` (repository or path, default: the name), `args` and
    /// `load_on_startup`. `args` holds arguments for each backend. `command` holds the backend program (default:
    /// ["vllm", "serve"]).
    backends: PathBuf,

    /// Address of the router
    #[arg(long, env = "LLM_LAB_ROUTER_LISTEN", default_value = "127.0.0.1:8000")]
    listen: SocketAddr,

    /// Largest number of models that are loaded at the same time.
    ///
    /// At that number, a request for a different model stops the idle model that was used least recently. A model
    /// is idle when no request uses it and no request waits for it.
    #[arg(long, env = "LLM_LAB_ROUTER_MODELS_MAX", default_value = "1")]
    models_max: NonZeroUsize,

    /// Refuse a request for a model that is not loaded. Without this option, such a request loads the model
    #[arg(long, env = "LLM_LAB_ROUTER_NO_AUTOLOAD")]
    no_autoload: bool,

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

    /// Longest time that a backend with requests can send no answer data. After it, the router stops the backend.
    ///
    /// A request without `stream` gets no data until its answer is complete, so the time must exceed the longest
    /// such answer.
    #[arg(
        long,
        env = "LLM_LAB_ROUTER_STALL_TIMEOUT_SECONDS",
        default_value_t = 1800
    )]
    stall_timeout_seconds: u64,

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
    pub stall_timeout: Duration,
    pub max_request_bytes: usize,
    pub models: Vec<Model>,
}

#[derive(Clone)]
pub struct Model {
    pub name: String,
    pub program: String,
    pub arguments: Vec<String>,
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
        let models = backends
            .models
            .into_iter()
            .map(|(name, preset)| {
                let source = preset.model.as_ref().unwrap_or(&name);
                let arguments = backends
                    .command
                    .arguments
                    .iter()
                    .cloned()
                    .chain([
                        source.clone(),
                        "--served-model-name".to_owned(),
                        name.clone(),
                    ])
                    .chain(backends.args.iter().cloned())
                    .chain(preset.args)
                    .collect();
                Model {
                    program: backends.command.program.clone(),
                    arguments,
                    load_on_startup: preset.load_on_startup,
                    name,
                }
            })
            .collect();
        Ok(Self {
            listen: arguments.listen,
            models_max: arguments.models_max,
            autoload: !arguments.no_autoload,
            load_timeout: Duration::from_secs(arguments.load_timeout_seconds),
            stop_timeout: Duration::from_secs(arguments.stop_timeout_seconds),
            stall_timeout: Duration::from_secs(arguments.stall_timeout_seconds),
            max_request_bytes: arguments.max_request_bytes,
            models,
        })
    }
}
