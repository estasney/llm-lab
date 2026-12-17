use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;

use http::Uri;
use http::uri::InvalidUri;
use serde::Deserialize;

#[derive(Debug)]
pub struct Config {
    pub listen: SocketAddr,
    pub models_max: NonZeroUsize,
    pub autoload: bool,
    pub load_timeout: Duration,
    pub stop_timeout: Duration,
    pub log_dir: PathBuf,
    pub max_request_bytes: usize,
    pub models: Vec<Model>,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub name: String,
    pub program: String,
    pub arguments: Vec<String>,
    pub port: u16,
    pub health: Uri,
    pub log_path: PathBuf,
    pub load_on_startup: bool,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ConfigFile {
    listen: SocketAddr,
    models_max: NonZeroUsize,
    autoload: bool,
    command: CommandPrefix,
    args: Vec<String>,
    backend_port_base: u16,
    load_timeout_seconds: u64,
    stop_timeout_seconds: u64,
    log_dir: PathBuf,
    max_request_bytes: usize,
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

impl Default for ConfigFile {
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
        let file: ConfigFile = serde_json::from_str(text).map_err(|error| error.to_string())?;
        if file.models.is_empty() {
            return Err("`models` holds no model".to_owned());
        }
        let startup_count = file
            .models
            .values()
            .filter(|preset| preset.load_on_startup)
            .count();
        if startup_count > file.models_max.get() {
            return Err(format!(
                "{startup_count} models have `load_on_startup`, but `models_max` is {}",
                file.models_max
            ));
        }
        let model_count = file.models.len();
        let models = file
            .models
            .into_iter()
            .enumerate()
            .map(|(position, (name, preset))| {
                let port = u16::try_from(position)
                    .ok()
                    .and_then(|offset| file.backend_port_base.checked_add(offset))
                    .ok_or_else(|| {
                        format!(
                            "`backend_port_base` {} leaves no port for each of the {model_count} models",
                            file.backend_port_base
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
                let arguments = file
                    .command
                    .arguments
                    .iter()
                    .cloned()
                    .chain(address)
                    .chain(file.args.iter().cloned())
                    .chain(preset.args)
                    .collect();
                // A model name can hold `/`. The escape gives each model name a file name of its own.
                let log_file = format!("{}.log", name.replace('%', "%25").replace('/', "%2F"));
                Ok(Model {
                    program: file.command.program.clone(),
                    arguments,
                    port,
                    health,
                    log_path: file.log_dir.join(log_file),
                    load_on_startup: preset.load_on_startup,
                    name,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            listen: file.listen,
            models_max: file.models_max,
            autoload: file.autoload,
            load_timeout: Duration::from_secs(file.load_timeout_seconds),
            stop_timeout: Duration::from_secs(file.stop_timeout_seconds),
            log_dir: file.log_dir,
            max_request_bytes: file.max_request_bytes,
            models,
        })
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

        let [big, small] = config.models.as_slice() else {
            panic!("the configuration holds two models");
        };
        assert_eq!(big.program, "vllm");
        assert_eq!(
            big.arguments,
            [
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
        );
        assert_eq!(big.port, 9000);
        assert_eq!(small.port, 9001);
        assert_eq!(small.arguments[1], "small");
    }

    #[test]
    fn each_model_name_has_a_log_file_of_its_own_in_the_log_directory() {
        let config = Config::parse(
            r#"{"log_dir": "/logs", "models": {"org/model": {}, "org_model": {}, "org%2Fmodel": {}}}"#,
        )
        .unwrap();

        let log_paths: Vec<_> = config
            .models
            .iter()
            .map(|model| model.log_path.to_str().unwrap())
            .collect();

        assert_eq!(
            log_paths,
            [
                "/logs/org%252Fmodel.log",
                "/logs/org%2Fmodel.log",
                "/logs/org_model.log"
            ]
        );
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
