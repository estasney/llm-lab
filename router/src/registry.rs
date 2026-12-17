use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::Uri;
use http_body_util::Full;
use hyper_util::client::legacy::Client;
use hyperlocal::UnixConnector;
use nix::errno::Errno;
use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use tokio::process::{Child, Command};
use tokio::sync::Notify;

use crate::config::{Config, Model};

pub type BackendClient = Client<UnixConnector, Full<Bytes>>;

/// A backend holds one of `models_max` places from the start of its load until its process has ended. When no place
/// is free, a request for a model that is not loaded stops the idle backend that was used least recently. A backend
/// is idle when no request uses it and no request waits for it, so a model with work is never stopped for another
/// model.
pub struct Registry {
    models: Vec<Model>,
    models_max: usize,
    load_timeout: Duration,
    stop_timeout: Duration,
    stall_timeout: Duration,
    client: BackendClient,
    socket_directory: PathBuf,
    state: Mutex<State>,
    changes: Notify,
}

#[derive(Clone, Copy)]
pub struct ModelId(usize);

struct State {
    slots: Vec<Slot>,
    last_generation: u64,
    stopping: bool,
}

struct Slot {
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
        requests: Requests,
        last_used: Instant,
    },
    /// The backend takes no new request. Its process is stopped when no request is in flight.
    Unloading {
        generation: u64,
        requests: Requests,
    },
}

#[derive(Clone, Copy)]
struct Requests {
    in_flight: usize,
    /// The time of the latest answer data of the backend, or the start of its first request in flight.
    last_progress: Instant,
}

#[derive(Debug, Clone)]
pub struct Failure {
    generation: u64,
    pub exit_code: Option<i32>,
    pub message: String,
}

#[derive(Debug)]
pub enum AcquireError {
    NotLoaded,
    LoadFailed(Failure),
    Stopping,
}

pub struct ModelReport<'a> {
    pub model: &'a Model,
    pub state: ModelState,
    pub socket: Option<PathBuf>,
}

pub enum ModelState {
    Unloaded { failure: Option<Failure> },
    Loading,
    Loaded,
    Unloading,
}

/// The backend is not stopped while a lease of it exists.
pub struct Lease {
    registry: Arc<Registry>,
    model: ModelId,
    generation: u64,
    pub socket: PathBuf,
}

impl Lease {
    /// The backend sent answer data for the request of this lease.
    pub fn record_progress(&self) {
        let mut state = self.registry.state.lock().unwrap();
        if let Some(requests) = state.slots[self.model.0].phase.requests_of(self.generation) {
            requests.last_progress = Instant::now();
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.registry.state.lock().unwrap();
        if let Some(requests) = state.slots[self.model.0].phase.requests_of(self.generation) {
            requests.in_flight -= 1;
            if requests.in_flight == 0 {
                self.registry.changes.notify_waiters();
            }
        }
    }
}

/// A request that has no lease yet. Its model is not idle.
struct Waiter<'a> {
    registry: &'a Arc<Registry>,
    model: ModelId,
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        let mut state = self.registry.state.lock().unwrap();
        let slot = &mut state.slots[self.model.0];
        slot.waiting -= 1;
        if slot.waiting == 0 {
            self.registry.changes.notify_waiters();
        }
    }
}

impl Waiter<'_> {
    async fn lease(self, autoload: bool) -> Result<Lease, AcquireError> {
        let registry = self.registry;
        let mut awaited_generation = None;
        loop {
            // A `Notified` that exists before the check gets each later signal.
            let changed = registry.changes.notified();
            {
                let mut state = registry.state.lock().unwrap();
                if state.stopping {
                    return Err(AcquireError::Stopping);
                }
                match &mut state.slots[self.model.0].phase {
                    Phase::Loaded {
                        generation,
                        requests,
                        last_used,
                    } => {
                        let now = Instant::now();
                        if requests.in_flight == 0 {
                            requests.last_progress = now;
                        }
                        requests.in_flight += 1;
                        *last_used = now;
                        return Ok(Lease {
                            registry: Arc::clone(registry),
                            model: self.model,
                            generation: *generation,
                            socket: registry.socket(*generation),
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
                        awaited_generation =
                            registry.start_load_or_free_a_place(&mut state, self.model);
                    }
                }
            }
            changed.await;
        }
    }
}

enum Ending {
    Exited(std::io::Result<ExitStatus>),
    LoadTimeout,
    Stalled,
    UnloadRequested,
}

impl Registry {
    pub fn new(config: &Config, client: BackendClient, socket_directory: PathBuf) -> Arc<Self> {
        let slots = config
            .models
            .iter()
            .map(|_| Slot {
                waiting: 0,
                phase: Phase::Unloaded { failure: None },
            })
            .collect();
        Arc::new(Self {
            models: config.models.clone(),
            models_max: config.models_max.get(),
            load_timeout: config.load_timeout,
            stop_timeout: config.stop_timeout,
            stall_timeout: config.stall_timeout,
            client,
            socket_directory,
            state: Mutex::new(State {
                slots,
                last_generation: 0,
                stopping: false,
            }),
            changes: Notify::new(),
        })
    }

    pub fn find(&self, name: &str) -> Option<ModelId> {
        self.models
            .iter()
            .position(|model| model.name == name)
            .map(ModelId)
    }

    pub fn report(&self) -> Vec<ModelReport<'_>> {
        let state = self.state.lock().unwrap();
        self.models
            .iter()
            .zip(&state.slots)
            .map(|(model, slot)| ModelReport {
                model,
                state: match &slot.phase {
                    Phase::Unloaded { failure } => ModelState::Unloaded {
                        failure: failure.clone(),
                    },
                    Phase::Loading { .. } => ModelState::Loading,
                    Phase::Loaded { .. } => ModelState::Loaded,
                    Phase::Unloading { .. } => ModelState::Unloading,
                },
                socket: slot
                    .phase
                    .generation()
                    .map(|generation| self.socket(generation)),
            })
            .collect()
    }

    /// Waits until the model is loaded. The call fails when the load that it waited for fails.
    pub async fn acquire(
        self: &Arc<Self>,
        model: ModelId,
        autoload: bool,
    ) -> Result<Lease, AcquireError> {
        self.state.lock().unwrap().slots[model.0].waiting += 1;
        let waiter = Waiter {
            registry: self,
            model,
        };
        waiter.lease(autoload).await
    }

    /// `report` shows a load that failed.
    pub fn start_load(self: &Arc<Self>, model: ModelId) {
        let registry = Arc::clone(self);
        tokio::spawn(async move { registry.acquire(model, true).await });
    }

    pub fn start_startup_loads(self: &Arc<Self>) {
        for (index, model) in self.models.iter().enumerate() {
            if model.load_on_startup {
                self.start_load(ModelId(index));
            }
        }
    }

    /// The backend stops after its requests in flight have ended. With `wait`, the call returns after that.
    pub async fn unload(&self, model: ModelId, wait: bool) {
        let unloading = {
            let mut state = self.state.lock().unwrap();
            let slot = &mut state.slots[model.0];
            match slot.phase {
                Phase::Loading { generation } => {
                    slot.phase = Phase::Unloading {
                        generation,
                        requests: Requests {
                            in_flight: 0,
                            last_progress: Instant::now(),
                        },
                    };
                    Some(generation)
                }
                Phase::Loaded {
                    generation,
                    requests,
                    ..
                } => {
                    slot.phase = Phase::Unloading {
                        generation,
                        requests,
                    };
                    Some(generation)
                }
                Phase::Unloading { generation, .. } => Some(generation),
                Phase::Unloaded { .. } => None,
            }
        };
        self.changes.notify_waiters();
        if let Some(generation) = unloading
            && wait
        {
            self.wait_until(|state| state.slots[model.0].phase.generation() != Some(generation))
                .await;
        }
    }

    /// Returns after each backend process has ended. Each later `acquire` call fails.
    pub async fn stop_all(&self) {
        self.state.lock().unwrap().stopping = true;
        self.changes.notify_waiters();
        self.wait_until(|state| {
            state
                .slots
                .iter()
                .all(|slot| slot.phase.generation().is_none())
        })
        .await;
    }

    async fn wait_until(&self, reached: impl Fn(&State) -> bool) {
        loop {
            // A `Notified` that exists before the check gets each later signal.
            let changed = self.changes.notified();
            if reached(&self.state.lock().unwrap()) {
                return;
            }
            changed.await;
        }
    }

    /// Returns the generation of the load that it started. It unloads one backend at a time.
    fn start_load_or_free_a_place(
        self: &Arc<Self>,
        state: &mut State,
        model: ModelId,
    ) -> Option<u64> {
        let occupied = state
            .slots
            .iter()
            .filter(|slot| slot.phase.generation().is_some())
            .count();
        if occupied < self.models_max {
            state.last_generation += 1;
            let generation = state.last_generation;
            state.slots[model.0].phase = Phase::Loading { generation };
            tokio::spawn(Arc::clone(self).supervise(model, generation));
            self.changes.notify_waiters();
            return Some(generation);
        }
        let a_place_becomes_free = state
            .slots
            .iter()
            .any(|slot| matches!(slot.phase, Phase::Unloading { .. }));
        if a_place_becomes_free {
            return None;
        }
        let idle = state
            .slots
            .iter_mut()
            .filter_map(|slot| match slot.phase {
                Phase::Loaded {
                    generation,
                    requests: requests @ Requests { in_flight: 0, .. },
                    last_used,
                } if slot.waiting == 0 => Some((last_used, generation, requests, slot)),
                Phase::Unloaded { .. }
                | Phase::Loading { .. }
                | Phase::Loaded { .. }
                | Phase::Unloading { .. } => None,
            })
            .min_by_key(|(last_used, ..)| *last_used);
        if let Some((_, generation, requests, slot)) = idle {
            slot.phase = Phase::Unloading {
                generation,
                requests,
            };
            self.changes.notify_waiters();
        }
        None
    }

    /// Each load has a socket of its own, so a load does not find the file of an earlier load.
    fn socket(&self, generation: u64) -> PathBuf {
        self.socket_directory.join(format!("{generation}.sock"))
    }

    async fn supervise(self: Arc<Self>, id: ModelId, generation: u64) {
        let model = &self.models[id.0];
        let socket = self.socket(generation);
        let failure = match spawn(model, &socket) {
            Ok((mut child, group)) => {
                eprintln!(
                    "llm-lab-router: {}: loading on socket {} in process {group}",
                    model.name,
                    socket.display()
                );
                let ending = self.await_ending(id, generation, &socket, &mut child).await;
                self.end_process_group(model, group, &mut child).await;
                match ending {
                    Ending::UnloadRequested => None,
                    Ending::LoadTimeout => Some((
                        None,
                        format!(
                            "the backend was not ready after {} seconds",
                            self.load_timeout.as_secs()
                        ),
                    )),
                    Ending::Stalled => Some((
                        None,
                        format!(
                            "the backend had requests and sent no answer data for {} seconds",
                            self.stall_timeout.as_secs()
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
            Some((_, message)) => eprintln!("llm-lab-router: {}: failed: {message}", model.name),
            None => eprintln!("llm-lab-router: {}: unloaded", model.name),
        }
        self.state.lock().unwrap().slots[id.0].phase = Phase::Unloaded {
            failure: failure.map(|(exit_code, message)| Failure {
                generation,
                exit_code,
                message,
            }),
        };
        self.changes.notify_waiters();
    }

    async fn await_ending(
        &self,
        id: ModelId,
        generation: u64,
        socket: &Path,
        child: &mut Child,
    ) -> Ending {
        let health = hyperlocal::Uri::new(socket, "/health").into();
        let ending_before_ready = tokio::select! {
            status = child.wait() => Some(Ending::Exited(status)),
            () = tokio::time::sleep(self.load_timeout) => Some(Ending::LoadTimeout),
            () = self.await_unload_request(id, generation) => Some(Ending::UnloadRequested),
            () = self.await_health(health) => None,
        };
        if let Some(ending) = ending_before_ready {
            return ending;
        }
        {
            let mut state = self.state.lock().unwrap();
            let slot = &mut state.slots[id.0];
            if matches!(slot.phase, Phase::Loading { .. }) {
                let now = Instant::now();
                slot.phase = Phase::Loaded {
                    generation,
                    requests: Requests {
                        in_flight: 0,
                        last_progress: now,
                    },
                    last_used: now,
                };
                eprintln!("llm-lab-router: {}: loaded", self.models[id.0].name);
            }
        }
        self.changes.notify_waiters();
        tokio::select! {
            status = child.wait() => Ending::Exited(status),
            () = self.await_stall(id, generation) => Ending::Stalled,
            () = self.await_unload_request(id, generation) => Ending::UnloadRequested,
        }
    }

    /// Returns when the backend has had requests in flight and has sent no answer data for `stall_timeout`.
    async fn await_stall(&self, id: ModelId, generation: u64) {
        loop {
            let remaining = match self.state.lock().unwrap().slots[id.0]
                .phase
                .requests_of(generation)
            {
                Some(requests) if requests.in_flight > 0 => self
                    .stall_timeout
                    .saturating_sub(requests.last_progress.elapsed()),
                Some(_) | None => self.stall_timeout,
            };
            if remaining.is_zero() {
                return;
            }
            tokio::time::sleep(remaining).await;
        }
    }

    async fn await_unload_request(&self, id: ModelId, generation: u64) {
        self.wait_until(|state| {
            state.stopping
                || matches!(
                    state.slots[id.0].phase,
                    Phase::Unloading { generation: unloading, requests: Requests { in_flight: 0, .. } }
                        if unloading == generation
                )
        })
        .await;
    }

    async fn await_health(&self, health: Uri) {
        loop {
            if let Ok(response) = self.client.get(health.clone()).await
                && response.status().is_success()
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn end_process_group(&self, model: &Model, group: Pid, child: &mut Child) {
        signal_group(model, group, Signal::SIGTERM);
        if tokio::time::timeout(self.stop_timeout, child.wait())
            .await
            .is_err()
        {
            eprintln!(
                "llm-lab-router: {}: the backend did not end in {} seconds after SIGTERM",
                model.name,
                self.stop_timeout.as_secs()
            );
        }
        // A backend that ended by itself can leave child processes, so the group gets SIGKILL in each case.
        signal_group(model, group, Signal::SIGKILL);
        if let Err(error) = child.wait().await {
            eprintln!(
                "llm-lab-router: {}: the wait for the backend failed: {error}",
                model.name
            );
        }
    }
}

fn spawn(model: &Model, socket: &Path) -> std::io::Result<(Child, Pid)> {
    // The backend leads a process group of its own, so a signal to the group reaches its child processes.
    let child = Command::new(&model.program)
        .args(&model.arguments)
        .arg("--uds")
        .arg(socket)
        .stdin(Stdio::null())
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

fn signal_group(model: &Model, group: Pid, signal: Signal) {
    match killpg(group, signal) {
        // ESRCH: the group has no process.
        Ok(()) | Err(Errno::ESRCH) => {}
        Err(error) => eprintln!(
            "llm-lab-router: {}: {signal} did not reach the backend: {error}",
            model.name
        ),
    }
}

impl Phase {
    /// The requests of the backend of the load `generation`. A lease can exist after its backend has ended.
    fn requests_of(&mut self, generation: u64) -> Option<&mut Requests> {
        match self {
            Self::Loaded {
                generation: current,
                requests,
                ..
            }
            | Self::Unloading {
                generation: current,
                requests,
            } if *current == generation => Some(requests),
            Self::Unloaded { .. }
            | Self::Loading { .. }
            | Self::Loaded { .. }
            | Self::Unloading { .. } => None,
        }
    }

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
