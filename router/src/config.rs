use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::str::FromStr;
use std::time::Duration;

use clap::Parser;

/// Gives many vLLM models one address.
///
/// The router starts one backend process for each loaded model and sends each request to the process of its model.
#[derive(Parser)]
#[command(version)]
pub struct Arguments {
    #[arg(long = "model", value_name = "NAME=SOURCE")]
    models: Vec<ModelSource>,

    #[arg(long, value_name = "NAME=ARGUMENTS")]
    vllm_args: Vec<ModelArguments>,

    #[arg(long, value_name = "NAME")]
    load_on_startup: Vec<String>,

    #[arg(
        long,
        env = "LLM_LAB_ROUTER_BACKEND_COMMAND",
        value_name = "COMMAND",
        default_value = "vllm serve"
    )]
    backend_command: BackendCommand,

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
    pub backend_command: BackendCommand,
    pub definitions: Vec<StartupDefinition>,
}

pub struct StartupDefinition {
    pub definition: Definition,
    pub load_on_startup: bool,
}

pub struct Definition {
    pub name: String,
    pub program: String,
    pub arguments: Vec<String>,
}

impl Definition {
    pub fn new(
        name: String,
        source: String,
        command: &BackendCommand,
        arguments: Vec<String>,
    ) -> Self {
        let arguments = command
            .arguments
            .iter()
            .cloned()
            .chain([source, "--served-model-name".to_owned(), name.clone()])
            .chain(arguments)
            .collect();
        Self {
            name,
            program: command.program.clone(),
            arguments,
        }
    }
}

#[derive(Clone)]
struct ModelSource {
    name: String,
    source: String,
}

impl FromStr for ModelSource {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.split_once('=') {
            Some((name, source)) if !name.is_empty() && !source.is_empty() => Ok(Self {
                name: name.to_owned(),
                source: source.to_owned(),
            }),
            Some(_) | None => Err("the value must have the form NAME=SOURCE".to_owned()),
        }
    }
}

#[derive(Clone)]
struct ModelArguments {
    name: String,
    arguments: Vec<String>,
}

impl FromStr for ModelArguments {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.split_once('=') {
            Some((name, arguments)) if !name.is_empty() => Ok(Self {
                name: name.to_owned(),
                arguments: shell_words::split(arguments)
                    .map_err(|error| format!("cannot split the arguments: {error}"))?,
            }),
            Some(_) | None => Err("the value must have the form NAME=ARGUMENTS".to_owned()),
        }
    }
}

#[derive(Clone)]
pub struct BackendCommand {
    program: String,
    arguments: Vec<String>,
}

impl BackendCommand {
    pub fn from_words(words: Vec<String>) -> Result<Self, String> {
        let mut words = words.into_iter();
        let program = words.next().ok_or("the command is empty")?;
        Ok(Self {
            program,
            arguments: words.collect(),
        })
    }
}

impl FromStr for BackendCommand {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let words = shell_words::split(text)
            .map_err(|error| format!("cannot split the command: {error}"))?;
        Self::from_words(words)
    }
}

impl Config {
    pub fn read(arguments: Arguments) -> Result<Self, String> {
        let mut names = HashSet::new();
        for model in &arguments.models {
            if !names.insert(model.name.as_str()) {
                return Err(format!("more than one model has the name `{}`", model.name));
            }
        }
        let mut arguments_of_models = HashMap::new();
        for ModelArguments { name, arguments } in arguments.vllm_args {
            if !names.contains(name.as_str()) {
                return Err(format!("the arguments name the unknown model `{name}`"));
            }
            if arguments_of_models.contains_key(&name) {
                return Err(format!(
                    "the model `{name}` has more than one list of arguments"
                ));
            }
            arguments_of_models.insert(name, arguments);
        }
        if let Some(name) = arguments
            .load_on_startup
            .iter()
            .find(|name| !names.contains(name.as_str()))
        {
            return Err(format!(
                "the startup models include the unknown model `{name}`"
            ));
        }
        let startup_names: HashSet<String> = arguments.load_on_startup.into_iter().collect();
        if startup_names.len() > arguments.models_max.get() {
            return Err(format!(
                "{} models load on startup, but the largest number of loaded models is {}",
                startup_names.len(),
                arguments.models_max
            ));
        }
        let backend_command = arguments.backend_command;
        let definitions = arguments
            .models
            .into_iter()
            .map(|ModelSource { name, source }| {
                let load_on_startup = startup_names.contains(&name);
                let arguments = arguments_of_models.remove(&name).unwrap_or_default();
                StartupDefinition {
                    definition: Definition::new(name, source, &backend_command, arguments),
                    load_on_startup,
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
            backend_command,
            definitions,
        })
    }
}
