use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// The router configuration, as the JSON file gives it.
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub listen: SocketAddr,
    /// The largest number of backends that run at the same time.
    pub models_max: NonZeroUsize,
    /// Whether a request for a model that is not loaded starts its backend.
    pub autoload: bool,
    /// The program and its first arguments. The router adds the model source, the address and the model name.
    pub command: CommandPrefix,
    /// Arguments that each backend gets, before the arguments of its model.
    pub args: Vec<String>,
    /// The backend of the model at position N of the sorted model names listens on this port plus N.
    pub backend_port_base: u16,
    pub load_timeout_seconds: u64,
    pub stop_timeout_seconds: u64,
    /// Each backend writes its output to a file in this directory.
    pub log_dir: PathBuf,
    pub max_request_bytes: usize,
    pub models: BTreeMap<String, ModelPreset>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelPreset {
    /// The Hugging Face repository or the path of the model. Without it, the model name is the source.
    pub model: Option<String>,
    pub args: Vec<String>,
    pub load_on_startup: bool,
}

#[derive(Debug, Deserialize)]
#[serde(try_from = "Vec<String>")]
pub struct CommandPrefix {
    pub program: String,
    pub arguments: Vec<String>,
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

/// The command line and the port of the backend of one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backend {
    pub program: String,
    pub arguments: Vec<String>,
    pub port: u16,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: SocketAddr::from(([127, 0, 0, 1], 8000)),
            models_max: NonZeroUsize::MIN,
            autoload: true,
            command: CommandPrefix {
                program: "vllm".to_owned(),
                arguments: vec!["serve".to_owned()],
            },
            args: Vec::new(),
            backend_port_base: 8100,
            load_timeout_seconds: 1800,
            stop_timeout_seconds: 10,
            log_dir: PathBuf::from("/var/log/llm-lab-router"),
            max_request_bytes: 64 * 1024 * 1024,
            models: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        Self::parse(&text).map_err(|error| format!("{}: {error}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let config: Self = serde_json::from_str(text).map_err(|error| error.to_string())?;
        if config.models.is_empty() {
            return Err("`models` holds no model".to_owned());
        }
        let startup_count = config
            .models
            .values()
            .filter(|preset| preset.load_on_startup)
            .count();
        if startup_count > config.models_max.get() {
            return Err(format!(
                "{startup_count} models have `load_on_startup`, but `models_max` is {}",
                config.models_max
            ));
        }
        let last_port = usize::from(config.backend_port_base) + config.models.len() - 1;
        if last_port > usize::from(u16::MAX) {
            return Err(format!(
                "`backend_port_base` {} leaves no port for each of the {} models",
                config.backend_port_base,
                config.models.len()
            ));
        }
        Ok(config)
    }

    /// The backend of each model. The ports are stable for one configuration, in the order of the model names.
    pub fn backends(&self) -> BTreeMap<String, Backend> {
        (self.backend_port_base..=u16::MAX)
            .zip(&self.models)
            .map(|(port, (name, preset))| {
                let source = preset.model.as_ref().unwrap_or(name);
                let address = [
                    source,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "--served-model-name",
                    name,
                ]
                .map(str::to_owned);
                let arguments = self
                    .command
                    .arguments
                    .iter()
                    .cloned()
                    .chain(address)
                    .chain(self.args.iter().cloned())
                    .chain(preset.args.iter().cloned())
                    .collect();
                let backend = Backend {
                    program: self.command.program.clone(),
                    arguments,
                    port,
                };
                (name.clone(), backend)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_command_holds_source_address_name_and_arguments_in_order() {
        let config = Config::parse(
            r#"{
                "args": ["--dtype", "auto"],
                "backend_port_base": 9000,
                "models": {
                    "big": {"model": "org/big-model", "args": ["--gpu-memory-utilization", "0.5"]},
                    "small": {}
                }
            }"#,
        )
        .unwrap();

        let backends = config.backends();

        assert_eq!(
            backends["big"],
            Backend {
                program: "vllm".to_owned(),
                arguments: [
                    "serve",
                    "org/big-model",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "9000",
                    "--served-model-name",
                    "big",
                    "--dtype",
                    "auto",
                    "--gpu-memory-utilization",
                    "0.5",
                ]
                .map(str::to_owned)
                .to_vec(),
                port: 9000,
            }
        );
        assert_eq!(backends["small"].port, 9001);
        assert_eq!(backends["small"].arguments[1], "small");
    }

    #[test]
    fn parse_refuses_a_configuration_without_models() {
        let error = Config::parse("{}").unwrap_err();

        assert_eq!(error, "`models` holds no model");
    }

    #[test]
    fn parse_refuses_more_startup_models_than_models_max() {
        let error = Config::parse(
            r#"{"models": {"a": {"load_on_startup": true}, "b": {"load_on_startup": true}}}"#,
        )
        .unwrap_err();

        assert_eq!(
            error,
            "2 models have `load_on_startup`, but `models_max` is 1"
        );
    }

    #[test]
    fn parse_refuses_an_empty_command() {
        let error = Config::parse(r#"{"command": [], "models": {"a": {}}}"#).unwrap_err();

        assert!(error.contains("`command` is empty"), "{error}");
    }

    #[test]
    fn parse_refuses_an_unknown_key() {
        let error = Config::parse(r#"{"models": {"a": {}}, "model_max": 2}"#).unwrap_err();

        assert!(error.contains("unknown field `model_max`"), "{error}");
    }

    #[test]
    fn parse_refuses_backend_ports_above_the_port_range() {
        let error = Config::parse(r#"{"backend_port_base": 65535, "models": {"a": {}, "b": {}}}"#)
            .unwrap_err();

        assert_eq!(
            error,
            "`backend_port_base` 65535 leaves no port for each of the 2 models"
        );
    }
}
