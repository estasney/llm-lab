use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::Full;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use tokio::process::{Child, Command};
use tokio::sync::watch;

use crate::config::{Backend, Config};

pub type BackendClient = Client<HttpConnector, Full<Bytes>>;

/// The models of the router and the backend process of each loaded model.
///
/// A backend holds one of `models_max` places from the start of its load until its process has ended. When no place
/// is free, a request for a model that is not loaded stops the idle backend that was used least recently. A backend
/// is idle when no request uses it and no request waits for it, so a model with work is never stopped for another
/// model.
pub struct Registry {
    models_max: usize,
    load_timeout: Duration,
    stop_timeout: Duration,
    log_dir: PathBuf,
    client: BackendClient,
    slots: Mutex<Slots>,
    /// Each change of a slot sends a value, and each task that waits for a state reads the slots again.
    changes: watch::Sender<()>,
}

struct Slots {
    models: BTreeMap<String, Slot>,
    last_generation: u64,
    stopping: bool,
}

struct Slot {
    backend: Backend,
    /// The number of `acquire` calls that have no lease yet.
    waiting: usize,
    phase: Phase,
}

/// Each load of a model has a generation of its own, so a lease or a failure of an earlier load is not taken for
/// one of the current load.
enum Phase {
    Unloaded {
        failure: Option<Failure>,
    },
    Loading {
        generation: u64,
    },
    Loaded {
        generation: u64,
        in_flight: usize,
        last_used: Instant,
    },
    /// The backend takes no new request. Its process is stopped when `in_flight` is 0.
    Unloading {
        generation: u64,
        in_flight: usize,
    },
}

#[derive(Debug, Clone)]
pub struct Failure {
    generation: u64,
    pub exit_code: Option<i32>,
    pub message: String,
}

#[derive(Debug)]
pub enum AcquireError {
    UnknownModel,
    NotLoaded,
    LoadFailed(Failure),
    Stopping,
}

pub struct ModelReport {
    pub name: String,
    pub command: Vec<String>,
    pub state: ModelState,
}

pub enum ModelState {
    Unloaded { failure: Option<Failure> },
    Loading,
    Loaded,
    Unloading,
}

/// The right to send one request to a loaded backend. The backend is not stopped while a lease of it exists.
pub struct Lease {
    registry: Arc<Registry>,
    model: String,
    generation: u64,
    pub port: u16,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slots = self.registry.lock();
        let Some(slot) = slots.models.get_mut(&self.model) else {
            return;
        };
        match &mut slot.phase {
            Phase::Loaded {
                generation,
                in_flight,
                ..
            }
            | Phase::Unloading {
                generation,
                in_flight,
            } if *generation == self.generation => {
                *in_flight -= 1;
                if *in_flight == 0 {
                    self.registry.changes.send_replace(());
                }
            }
            // The backend of this lease has ended.
            _ => {}
        }
    }
}

struct Waiter<'a> {
    registry: &'a Registry,
    model: &'a str,
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        let mut slots = self.registry.lock();
        if let Some(slot) = slots.models.get_mut(self.model) {
            slot.waiting -= 1;
            if slot.waiting == 0 {
                self.registry.changes.send_replace(());
            }
        }
    }
}

enum Ending {
    Exited(std::io::Result<ExitStatus>),
    LoadTimeout,
    UnloadRequested,
}

impl Registry {
    pub fn new(config: &Config, client: BackendClient) -> Arc<Self> {
        let models = config
            .backends()
            .into_iter()
            .map(|(name, backend)| {
                let slot = Slot {
                    backend,
                    waiting: 0,
                    phase: Phase::Unloaded { failure: None },
                };
                (name, slot)
            })
            .collect();
        Arc::new(Self {
            models_max: config.models_max.get(),
            load_timeout: Duration::from_secs(config.load_timeout_seconds),
            stop_timeout: Duration::from_secs(config.stop_timeout_seconds),
            log_dir: config.log_dir.clone(),
            client,
            slots: Mutex::new(Slots {
                models,
                last_generation: 0,
                stopping: false,
            }),
            changes: watch::Sender::new(()),
        })
    }

    pub fn knows(&self, model: &str) -> bool {
        self.lock().models.contains_key(model)
    }

    pub fn report(&self) -> Vec<ModelReport> {
        self.lock()
            .models
            .iter()
            .map(|(name, slot)| ModelReport {
                name: name.clone(),
                command: std::iter::once(&slot.backend.program)
                    .chain(&slot.backend.arguments)
                    .cloned()
                    .collect(),
                state: match &slot.phase {
                    Phase::Unloaded { failure } => ModelState::Unloaded {
                        failure: failure.clone(),
                    },
                    Phase::Loading { .. } => ModelState::Loading,
                    Phase::Loaded { .. } => ModelState::Loaded,
                    Phase::Unloading { .. } => ModelState::Unloading,
                },
            })
            .collect()
    }

    /// Waits until the backend of the model is loaded and returns a lease of it.
    ///
    /// With `autoload`, the call starts the backend when it does not run, after it has stopped an idle backend if
    /// no place is free. The call fails when the load that it waited for fails.
    pub async fn acquire(
        self: &Arc<Self>,
        model: &str,
        autoload: bool,
    ) -> Result<Lease, AcquireError> {
        let mut changes = self.changes.subscribe();
        match self.lock().models.get_mut(model) {
            Some(slot) => slot.waiting += 1,
            None => return Err(AcquireError::UnknownModel),
        }
        let _waiter = Waiter {
            registry: self,
            model,
        };
        let mut awaited_generation = None;
        loop {
            {
                let mut slots = self.lock();
                if slots.stopping {
                    return Err(AcquireError::Stopping);
                }
                let slot = slots
                    .models
                    .get_mut(model)
                    .ok_or(AcquireError::UnknownModel)?;
                match &mut slot.phase {
                    Phase::Loaded {
                        generation,
                        in_flight,
                        last_used,
                    } => {
                        *in_flight += 1;
                        *last_used = Instant::now();
                        return Ok(Lease {
                            registry: Arc::clone(self),
                            model: model.to_owned(),
                            generation: *generation,
                            port: slot.backend.port,
                        });
                    }
                    Phase::Loading { generation } => awaited_generation = Some(*generation),
                    Phase::Unloading { .. } => {}
                    Phase::Unloaded { failure } => {
                        if let Some(failure) = failure
                            && awaited_generation == Some(failure.generation)
                        {
                            return Err(AcquireError::LoadFailed(failure.clone()));
                        }
                        if !autoload {
                            return Err(AcquireError::NotLoaded);
                        }
                        awaited_generation = self.start_load_or_free_a_place(&mut slots, model);
                    }
                }
            }
            // The sender is a field of `self`, so the channel stays open.
            let _ = changes.changed().await;
        }
    }

    /// Stops the backend of the model after its requests in flight have ended. With `wait`, the call returns after
    /// the process has ended.
    pub async fn unload(&self, model: &str, wait: bool) -> Result<(), AcquireError> {
        let mut changes = self.changes.subscribe();
        let unloading = {
            let mut slots = self.lock();
            let slot = slots
                .models
                .get_mut(model)
                .ok_or(AcquireError::UnknownModel)?;
            match slot.phase {
                Phase::Loading { generation } => {
                    slot.phase = Phase::Unloading {
                        generation,
                        in_flight: 0,
                    };
                    Some(generation)
                }
                Phase::Loaded {
                    generation,
                    in_flight,
                    ..
                } => {
                    slot.phase = Phase::Unloading {
                        generation,
                        in_flight,
                    };
                    Some(generation)
                }
                Phase::Unloading { generation, .. } => Some(generation),
                Phase::Unloaded { .. } => None,
            }
        };
        self.changes.send_replace(());
        if let Some(generation) = unloading
            && wait
        {
            while self.lock().models[model].phase.generation() == Some(generation) {
                let _ = changes.changed().await;
            }
        }
        Ok(())
    }

    /// Stops each backend and returns after each process has ended. Each later `acquire` call fails.
    pub async fn stop_all(&self) {
        let mut changes = self.changes.subscribe();
        self.lock().stopping = true;
        self.changes.send_replace(());
        while self
            .lock()
            .models
            .values()
            .any(|slot| slot.phase.generation().is_some())
        {
            let _ = changes.changed().await;
        }
    }

    fn lock(&self) -> MutexGuard<'_, Slots> {
        // No code panics while it holds the lock, and each update of a slot is one assignment.
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts the load of the model when a place is free and returns its generation. Without a free place, it
    /// starts to unload the idle backend that was used least recently. It unloads one backend at a time.
    fn start_load_or_free_a_place(self: &Arc<Self>, slots: &mut Slots, model: &str) -> Option<u64> {
        let occupied = slots
            .models
            .values()
            .filter(|slot| slot.phase.generation().is_some())
            .count();
        if occupied < self.models_max {
            slots.last_generation += 1;
            let generation = slots.last_generation;
            let slot = slots.models.get_mut(model)?;
            slot.phase = Phase::Loading { generation };
            tokio::spawn(Arc::clone(self).supervise(
                model.to_owned(),
                generation,
                slot.backend.clone(),
            ));
            self.changes.send_replace(());
            return Some(generation);
        }
        let a_place_becomes_free = slots
            .models
            .values()
            .any(|slot| matches!(slot.phase, Phase::Unloading { .. }));
        if a_place_becomes_free {
            return None;
        }
        let idle = slots
            .models
            .values_mut()
            .filter_map(|slot| match slot.phase {
                Phase::Loaded {
                    generation,
                    in_flight: 0,
                    last_used,
                } if slot.waiting == 0 => Some((last_used, generation, slot)),
                _ => None,
            })
            .min_by_key(|(last_used, ..)| *last_used);
        if let Some((_, generation, slot)) = idle {
            slot.phase = Phase::Unloading {
                generation,
                in_flight: 0,
            };
            self.changes.send_replace(());
        }
        None
    }

    /// Runs the backend process of one load from its start to its end and records how it ended.
    async fn supervise(self: Arc<Self>, model: String, generation: u64, backend: Backend) {
        eprintln!("llm-lab-router: {model}: loading on port {}", backend.port);
        let failure = match self.spawn(&model, &backend) {
            Ok((mut child, group)) => {
                let ending = self
                    .await_ending(&model, generation, backend.port, &mut child)
                    .await;
                self.end_process_group(group, &mut child).await;
                match ending {
                    Ending::UnloadRequested => None,
                    Ending::LoadTimeout => Some((
                        None,
                        format!(
                            "the backend was not ready after {} seconds",
                            self.load_timeout.as_secs()
                        ),
                    )),
                    Ending::Exited(Ok(status)) => {
                        Some((status.code(), format!("the backend ended: {status}")))
                    }
                    Ending::Exited(Err(error)) => {
                        Some((None, format!("the wait for the backend failed: {error}")))
                    }
                }
            }
            Err(error) => Some((None, format!("the backend did not start: {error}"))),
        };
        match &failure {
            Some((_, message)) => eprintln!("llm-lab-router: {model}: failed: {message}"),
            None => eprintln!("llm-lab-router: {model}: unloaded"),
        }
        if let Some(slot) = self.lock().models.get_mut(&model) {
            slot.phase = Phase::Unloaded {
                failure: failure.map(|(exit_code, message)| Failure {
                    generation,
                    exit_code,
                    message,
                }),
            };
        }
        self.changes.send_replace(());
    }

    /// Starts the backend process and returns it with the id of its process group.
    fn spawn(&self, model: &str, backend: &Backend) -> std::io::Result<(Child, Pid)> {
        let log_path = self
            .log_dir
            .join(format!("{}.log", model.replace('/', "_")));
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)?;
        // The backend leads a process group of its own, so a signal to the group reaches its child processes.
        let child = Command::new(&backend.program)
            .args(&backend.arguments)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .process_group(0)
            .kill_on_drop(true)
            .spawn()?;
        let group = child
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .map(Pid::from_raw)
            .ok_or_else(|| std::io::Error::other("the backend has no process id"))?;
        Ok((child, group))
    }

    async fn await_ending(
        &self,
        model: &str,
        generation: u64,
        port: u16,
        child: &mut Child,
    ) -> Ending {
        let mut changes = self.changes.subscribe();
        let ending_before_ready = tokio::select! {
            status = child.wait() => Some(Ending::Exited(status)),
            () = tokio::time::sleep(self.load_timeout) => Some(Ending::LoadTimeout),
            () = self.await_unload_request(model, generation, &mut changes) => Some(Ending::UnloadRequested),
            () = self.await_health(port) => None,
        };
        if let Some(ending) = ending_before_ready {
            return ending;
        }
        if let Some(slot) = self.lock().models.get_mut(model)
            && matches!(slot.phase, Phase::Loading { .. })
        {
            slot.phase = Phase::Loaded {
                generation,
                in_flight: 0,
                last_used: Instant::now(),
            };
            eprintln!("llm-lab-router: {model}: loaded");
        }
        self.changes.send_replace(());
        tokio::select! {
            status = child.wait() => Ending::Exited(status),
            () = self.await_unload_request(model, generation, &mut changes) => Ending::UnloadRequested,
        }
    }

    /// Returns when the load of this generation must stop: it unloads and has no request in flight, or the router
    /// stops.
    async fn await_unload_request(
        &self,
        model: &str,
        generation: u64,
        changes: &mut watch::Receiver<()>,
    ) {
        loop {
            {
                let slots = self.lock();
                let drained = slots.models.get(model).is_some_and(|slot| {
                    matches!(
                        slot.phase,
                        Phase::Unloading { generation: unloading, in_flight: 0 } if unloading == generation
                    )
                });
                if slots.stopping || drained {
                    return;
                }
            }
            let _ = changes.changed().await;
        }
    }

    async fn await_health(&self, port: u16) {
        loop {
            let request =
                http::Request::get(format!("http://127.0.0.1:{port}/health")).body(Full::default());
            if let Ok(request) = request
                && let Ok(response) = self.client.request(request).await
                && response.status().is_success()
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// Ends the process group of the backend: SIGTERM, then SIGKILL after `stop_timeout`. A backend that ended by
    /// itself can leave child processes, and they get the same signals.
    async fn end_process_group(&self, group: Pid, child: &mut Child) {
        // A signal fails only when the group has no process, and then there is nothing to end.
        let _ = killpg(group, Signal::SIGTERM);
        let _ = tokio::time::timeout(self.stop_timeout, child.wait()).await;
        let _ = killpg(group, Signal::SIGKILL);
        let _ = child.wait().await;
    }
}

impl Phase {
    /// The generation of the load whose backend holds a place.
    fn generation(&self) -> Option<u64> {
        match self {
            Self::Unloaded { .. } => None,
            Self::Loading { generation }
            | Self::Loaded { generation, .. }
            | Self::Unloading { generation, .. } => Some(*generation),
        }
    }
}
