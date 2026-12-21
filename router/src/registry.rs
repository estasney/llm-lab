use std::collections::hash_map::Entry as MapEntry;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::Uri;
use http_body_util::Full;
use hyper_util::client::legacy::Client;
use hyperlocal::UnixConnector;
use jiff::Timestamp;
use nix::errno::Errno;
use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use sqids::Sqids;
use tokio::process::{Child, Command};
use tokio::sync::Notify;

use crate::config::{Config, Definition};

pub type BackendClient = Client<UnixConnector, Full<Bytes>>;

/// A backend holds one of `models_max` places from the start of its load until its process has ended. When no place
/// is free, a request for a model that is not loaded stops the idle backend that was used least recently. A backend
/// is idle when no request uses it and no request waits for it, so a model with work is never stopped for another
/// model.
pub struct Registry {
    models_max: usize,
    load_timeout: Duration,
    stop_timeout: Duration,
    stall_timeout: Duration,
    client: BackendClient,
    socket_directory: PathBuf,
    keys: Sqids,
    state: Mutex<State>,
    changes: Notify,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DefinitionId(u64);

struct State {
    entries: BTreeMap<DefinitionId, Entry>,
    requests_waiting: HashMap<String, usize>,
    last_definition: u64,
    last_generation: u64,
    stopping: bool,
}

struct Entry {
    key: String,
    definition: Arc<Definition>,
    loads_waiting: usize,
    phase: Phase,
    last_stop: Option<Stop>,
}

/// Each load of a model has a generation of its own, so a lease of an earlier load is not taken for one of the
/// current load.
enum Phase {
    Unloaded,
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
        cause: UnloadCause,
    },
}

#[derive(Clone, Copy)]
struct Requests {
    in_flight: usize,
    /// The time of the latest answer data of the backend, or the start of its first request in flight.
    last_progress: Instant,
}

#[derive(Clone)]
pub struct Stop {
    pub reason: StopReason,
    pub message: String,
    pub time: Timestamp,
    generation: u64,
}

#[derive(Clone, Copy)]
pub enum StopReason {
    Unload(UnloadCause),
    Failure(FailureKind),
}

#[derive(Clone, Copy)]
pub enum UnloadCause {
    Requested,
    Evicted,
    Replaced,
}

#[derive(Clone, Copy)]
pub enum FailureKind {
    DidNotStart,
    Exited,
    LoadTimeout,
    Stalled,
}

#[derive(Debug)]
pub enum AcquireError {
    UnknownModel,
    UnknownDefinition,
    Ambiguous(Vec<String>),
    NotLoaded,
    BackendFailed(String),
    LoadStopped(String),
    Stopping,
}

pub struct UnknownDefinition;

pub enum RemoveError {
    UnknownDefinition,
    NotUnloaded,
}

pub struct DefinitionReport {
    pub key: String,
    pub definition: Arc<Definition>,
    pub state: DefinitionState,
    pub socket: Option<PathBuf>,
    pub last_stop: Option<Stop>,
}

pub enum DefinitionState {
    Unloaded,
    Loading,
    Loaded,
    Unloading,
    Failed,
}

/// The backend is not stopped while a lease of it exists.
pub struct Lease {
    registry: Arc<Registry>,
    id: DefinitionId,
    generation: u64,
    pub socket: PathBuf,
}

impl Lease {
    /// The backend sent answer data for the request of this lease.
    pub fn record_progress(&self) {
        let mut state = self.registry.state.lock().unwrap();
        if let Some(requests) = state.requests_of(self.id, self.generation) {
            requests.last_progress = Instant::now();
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.registry.state.lock().unwrap();
        if let Some(requests) = state.requests_of(self.id, self.generation) {
            requests.in_flight -= 1;
            if requests.in_flight == 0 {
                self.registry.changes.notify_waiters();
            }
        }
    }
}

enum Target {
    Name {
        name: String,
        autoload: bool,
    },
    Definition {
        id: DefinitionId,
        after_generation: u64,
    },
}

/// A request or a load command that has no lease yet. Its model is not idle.
struct Waiter {
    registry: Arc<Registry>,
    target: Target,
}

impl Drop for Waiter {
    fn drop(&mut self) {
        let mut state = self.registry.state.lock().unwrap();
        let none_waits = match &self.target {
            Target::Name { name, .. } => match state.requests_waiting.entry(name.clone()) {
                MapEntry::Occupied(mut count) => {
                    *count.get_mut() -= 1;
                    let none_waits = *count.get() == 0;
                    if none_waits {
                        count.remove();
                    }
                    none_waits
                }
                MapEntry::Vacant(_) => false,
            },
            Target::Definition { id, .. } => match state.entries.get_mut(id) {
                Some(entry) => {
                    entry.loads_waiting -= 1;
                    entry.loads_waiting == 0
                }
                None => false,
            },
        };
        if none_waits {
            self.registry.changes.notify_waiters();
        }
    }
}

impl Waiter {
    async fn lease(self) -> Result<Lease, AcquireError> {
        loop {
            // A `Notified` that exists before the check gets each later signal.
            let changed = self.registry.changes.notified();
            let outcome = {
                let mut state = self.registry.state.lock().unwrap();
                self.try_lease(&mut state)
            };
            if let Some(result) = outcome {
                return result;
            }
            changed.await;
        }
    }

    fn try_lease(&self, state: &mut State) -> Option<Result<Lease, AcquireError>> {
        if state.stopping {
            return Some(Err(AcquireError::Stopping));
        }
        let id = match &self.target {
            Target::Definition { id, .. } => *id,
            Target::Name { name, .. } => match state.resolve(name) {
                Ok(Some(id)) => id,
                Ok(None) => return None,
                Err(error) => return Some(Err(error)),
            },
        };
        let Some(entry) = state.entries.get_mut(&id) else {
            return Some(Err(AcquireError::UnknownDefinition));
        };
        match &mut entry.phase {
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
                Some(Ok(Lease {
                    registry: Arc::clone(&self.registry),
                    id,
                    generation: *generation,
                    socket: self.registry.socket(*generation),
                }))
            }
            Phase::Loading { .. } | Phase::Unloading { .. } => None,
            Phase::Unloaded => {
                match (&self.target, &entry.last_stop) {
                    (
                        Target::Definition {
                            after_generation, ..
                        },
                        Some(stop),
                    ) if stop.generation > *after_generation => {
                        let message = stop.message.clone();
                        return Some(Err(match stop.reason {
                            StopReason::Failure(_) => AcquireError::BackendFailed(message),
                            StopReason::Unload(_) => AcquireError::LoadStopped(message),
                        }));
                    }
                    (
                        Target::Name { .. },
                        Some(Stop {
                            reason: StopReason::Failure(_),
                            message,
                            ..
                        }),
                    ) => return Some(Err(AcquireError::BackendFailed(message.clone()))),
                    (
                        Target::Name {
                            autoload: false, ..
                        },
                        _,
                    ) => return Some(Err(AcquireError::NotLoaded)),
                    (Target::Definition { .. } | Target::Name { autoload: true, .. }, _) => {}
                }
                let definition = Arc::clone(&entry.definition);
                self.registry
                    .start_load_or_free_a_place(state, id, definition);
                None
            }
        }
    }
}

enum Ending {
    Failed { kind: FailureKind, message: String },
    Unloaded(UnloadCause),
    RouterStopped,
}

impl Registry {
    pub fn new(
        config: &Config,
        client: BackendClient,
        socket_directory: PathBuf,
        keys: Sqids,
    ) -> Arc<Self> {
        Arc::new(Self {
            models_max: config.models_max.get(),
            load_timeout: config.load_timeout,
            stop_timeout: config.stop_timeout,
            stall_timeout: config.stall_timeout,
            client,
            socket_directory,
            keys,
            state: Mutex::new(State {
                entries: BTreeMap::new(),
                requests_waiting: HashMap::new(),
                last_definition: 0,
                last_generation: 0,
                stopping: false,
            }),
            changes: Notify::new(),
        })
    }

    pub fn define(&self, definition: Definition) -> Result<String, sqids::Error> {
        let mut state = self.state.lock().unwrap();
        let number = state.last_definition + 1;
        let key = self.keys.encode(&[number])?;
        state.last_definition = number;
        state.entries.insert(
            DefinitionId(number),
            Entry {
                key: key.clone(),
                definition: Arc::new(definition),
                loads_waiting: 0,
                phase: Phase::Unloaded,
                last_stop: None,
            },
        );
        Ok(key)
    }

    pub fn remove(&self, key: &str) -> Result<(), RemoveError> {
        let mut state = self.state.lock().unwrap();
        let id = state.find(key).ok_or(RemoveError::UnknownDefinition)?;
        match state.entries.get(&id).map(|entry| &entry.phase) {
            None => Err(RemoveError::UnknownDefinition),
            Some(Phase::Unloaded) => {
                state.entries.remove(&id);
                drop(state);
                self.changes.notify_waiters();
                Ok(())
            }
            Some(Phase::Loading { .. } | Phase::Loaded { .. } | Phase::Unloading { .. }) => {
                Err(RemoveError::NotUnloaded)
            }
        }
    }

    pub fn report(&self) -> Vec<DefinitionReport> {
        let state = self.state.lock().unwrap();
        state
            .entries
            .values()
            .map(|entry| DefinitionReport {
                key: entry.key.clone(),
                definition: Arc::clone(&entry.definition),
                state: match (&entry.phase, &entry.last_stop) {
                    (
                        Phase::Unloaded,
                        Some(Stop {
                            reason: StopReason::Failure(_),
                            ..
                        }),
                    ) => DefinitionState::Failed,
                    (Phase::Unloaded, _) => DefinitionState::Unloaded,
                    (Phase::Loading { .. }, _) => DefinitionState::Loading,
                    (Phase::Loaded { .. }, _) => DefinitionState::Loaded,
                    (Phase::Unloading { .. }, _) => DefinitionState::Unloading,
                },
                socket: entry
                    .phase
                    .generation()
                    .map(|generation| self.socket(generation)),
                last_stop: entry.last_stop.clone(),
            })
            .collect()
    }

    /// Waits until a definition of the model `name` is loaded.
    pub async fn acquire(
        self: &Arc<Self>,
        name: &str,
        autoload: bool,
    ) -> Result<Lease, AcquireError> {
        *self
            .state
            .lock()
            .unwrap()
            .requests_waiting
            .entry(name.to_owned())
            .or_default() += 1;
        let waiter = Waiter {
            registry: Arc::clone(self),
            target: Target::Name {
                name: name.to_owned(),
                autoload,
            },
        };
        waiter.lease().await
    }

    pub async fn load(self: &Arc<Self>, key: &str) -> Result<(), AcquireError> {
        self.wait_for_load(key)?.lease().await.map(drop)
    }

    pub fn start_load(self: &Arc<Self>, key: &str) -> Result<(), AcquireError> {
        let waiter = self.wait_for_load(key)?;
        tokio::spawn(waiter.lease());
        Ok(())
    }

    fn wait_for_load(self: &Arc<Self>, key: &str) -> Result<Waiter, AcquireError> {
        let mut state = self.state.lock().unwrap();
        let id = state.find(key).ok_or(AcquireError::UnknownDefinition)?;
        let after_generation = state.last_generation;
        let entry = state
            .entries
            .get_mut(&id)
            .ok_or(AcquireError::UnknownDefinition)?;
        entry.loads_waiting += 1;
        Ok(Waiter {
            registry: Arc::clone(self),
            target: Target::Definition {
                id,
                after_generation,
            },
        })
    }

    /// The backend stops after its requests in flight have ended. With `wait`, the call returns after that.
    pub async fn unload(&self, key: &str, wait: bool) -> Result<(), UnknownDefinition> {
        let (id, unloading) = {
            let mut state = self.state.lock().unwrap();
            let id = state.find(key).ok_or(UnknownDefinition)?;
            let entry = state.entries.get_mut(&id).ok_or(UnknownDefinition)?;
            (id, entry.phase.begin_unload(UnloadCause::Requested))
        };
        self.changes.notify_waiters();
        if let Some(generation) = unloading
            && wait
        {
            self.wait_until(|state| {
                state
                    .entries
                    .get(&id)
                    .and_then(|entry| entry.phase.generation())
                    != Some(generation)
            })
            .await;
        }
        Ok(())
    }

    /// Returns after each backend process has ended. Each later `acquire` call fails.
    pub async fn stop_all(&self) {
        self.state.lock().unwrap().stopping = true;
        self.changes.notify_waiters();
        self.wait_until(|state| {
            state
                .entries
                .values()
                .all(|entry| entry.phase.generation().is_none())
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

    /// It unloads one backend at a time.
    fn start_load_or_free_a_place(
        self: &Arc<Self>,
        state: &mut State,
        id: DefinitionId,
        definition: Arc<Definition>,
    ) {
        let State {
            entries,
            requests_waiting,
            last_generation,
            ..
        } = state;
        let same_name = entries.values_mut().find(|entry| {
            entry.definition.name == definition.name && entry.phase.generation().is_some()
        });
        if let Some(entry) = same_name {
            if !matches!(entry.phase, Phase::Unloading { .. }) {
                entry.phase.begin_unload(UnloadCause::Replaced);
                self.changes.notify_waiters();
            }
            return;
        }
        let occupied = entries
            .values()
            .filter(|entry| entry.phase.generation().is_some())
            .count();
        if occupied < self.models_max {
            if let Some(entry) = entries.get_mut(&id) {
                *last_generation += 1;
                let generation = *last_generation;
                entry.phase = Phase::Loading { generation };
                let label = format!("{} ({})", definition.name, entry.key);
                tokio::spawn(Arc::clone(self).supervise(id, label, definition, generation));
                self.changes.notify_waiters();
            }
            return;
        }
        let a_place_becomes_free = entries
            .values()
            .any(|entry| matches!(entry.phase, Phase::Unloading { .. }));
        if a_place_becomes_free {
            return;
        }
        let idle = entries
            .values_mut()
            .filter(|entry| {
                entry.loads_waiting == 0 && !requests_waiting.contains_key(&entry.definition.name)
            })
            .filter_map(|entry| match entry.phase {
                Phase::Loaded {
                    requests: Requests { in_flight: 0, .. },
                    last_used,
                    ..
                } => Some((last_used, entry)),
                Phase::Unloaded
                | Phase::Loading { .. }
                | Phase::Loaded { .. }
                | Phase::Unloading { .. } => None,
            })
            .min_by_key(|(last_used, _)| *last_used);
        if let Some((_, entry)) = idle {
            entry.phase.begin_unload(UnloadCause::Evicted);
            self.changes.notify_waiters();
        }
    }

    /// Each load has a socket of its own, so a load does not find the file of an earlier load.
    fn socket(&self, generation: u64) -> PathBuf {
        self.socket_directory.join(format!("{generation}.sock"))
    }

    async fn supervise(
        self: Arc<Self>,
        id: DefinitionId,
        label: String,
        definition: Arc<Definition>,
        generation: u64,
    ) {
        let name = &definition.name;
        let socket = self.socket(generation);
        let ending = match spawn(&definition, &socket) {
            Ok((mut child, group)) => {
                eprintln!(
                    "llm-lab-router: {label}: loading on socket {} in process {group}",
                    socket.display()
                );
                let ending = self
                    .await_ending(id, &label, generation, &socket, &mut child)
                    .await;
                self.end_process_group(&label, group, &mut child).await;
                ending
            }
            Err(error) => Ending::Failed {
                kind: FailureKind::DidNotStart,
                message: format!("the backend did not start: {error}"),
            },
        };
        let stop = match ending {
            Ending::Failed { kind, message } => {
                eprintln!("llm-lab-router: {label}: failed: {message}");
                Some((StopReason::Failure(kind), message))
            }
            Ending::Unloaded(cause) => {
                let message = match cause {
                    UnloadCause::Requested => "a caller asked for the unload".to_owned(),
                    UnloadCause::Evicted => {
                        "the router gave the place of the backend to another model".to_owned()
                    }
                    UnloadCause::Replaced => {
                        format!("a load started for another definition of the model `{name}`")
                    }
                };
                eprintln!("llm-lab-router: {label}: unloaded: {message}");
                Some((StopReason::Unload(cause), message))
            }
            Ending::RouterStopped => None,
        };
        if let Some(entry) = self.state.lock().unwrap().entries.get_mut(&id) {
            entry.phase = Phase::Unloaded;
            if let Some((reason, message)) = stop {
                entry.last_stop = Some(Stop {
                    reason,
                    message,
                    time: Timestamp::now(),
                    generation,
                });
            }
        }
        self.changes.notify_waiters();
    }

    async fn await_ending(
        &self,
        id: DefinitionId,
        label: &str,
        generation: u64,
        socket: &Path,
        child: &mut Child,
    ) -> Ending {
        let health = hyperlocal::Uri::new(socket, "/health").into();
        let ending_before_ready = tokio::select! {
            status = child.wait() => Some(Ending::Failed {
                kind: FailureKind::Exited,
                message: describe_exit(status),
            }),
            () = tokio::time::sleep(self.load_timeout) => Some(Ending::Failed {
                kind: FailureKind::LoadTimeout,
                message: format!(
                    "the backend was not ready after {} seconds",
                    self.load_timeout.as_secs()
                ),
            }),
            ending = self.await_unload_request(id, generation) => Some(ending),
            () = self.await_health(health) => None,
        };
        if let Some(ending) = ending_before_ready {
            return ending;
        }
        if let Some(entry) = self.state.lock().unwrap().entries.get_mut(&id)
            && matches!(entry.phase, Phase::Loading { .. })
        {
            let now = Instant::now();
            entry.phase = Phase::Loaded {
                generation,
                requests: Requests {
                    in_flight: 0,
                    last_progress: now,
                },
                last_used: now,
            };
            eprintln!("llm-lab-router: {label}: loaded");
        }
        self.changes.notify_waiters();
        tokio::select! {
            status = child.wait() => Ending::Failed {
                kind: FailureKind::Exited,
                message: describe_exit(status),
            },
            () = self.await_stall(id, generation) => Ending::Failed {
                kind: FailureKind::Stalled,
                message: format!(
                    "the backend had requests and sent no answer data for {} seconds",
                    self.stall_timeout.as_secs()
                ),
            },
            ending = self.await_unload_request(id, generation) => ending,
        }
    }

    /// Returns when the backend has had requests in flight and has sent no answer data for `stall_timeout`.
    async fn await_stall(&self, id: DefinitionId, generation: u64) {
        loop {
            let remaining = match self.state.lock().unwrap().requests_of(id, generation) {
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

    async fn await_unload_request(&self, id: DefinitionId, generation: u64) -> Ending {
        loop {
            let changed = self.changes.notified();
            {
                let state = self.state.lock().unwrap();
                if state.stopping {
                    return Ending::RouterStopped;
                }
                if let Some(Entry {
                    phase:
                        Phase::Unloading {
                            generation: unloading,
                            requests: Requests { in_flight: 0, .. },
                            cause,
                        },
                    ..
                }) = state.entries.get(&id)
                    && *unloading == generation
                {
                    return Ending::Unloaded(*cause);
                }
            }
            changed.await;
        }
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

    async fn end_process_group(&self, name: &str, group: Pid, child: &mut Child) {
        signal_group(name, group, Signal::SIGTERM);
        if tokio::time::timeout(self.stop_timeout, child.wait())
            .await
            .is_err()
        {
            eprintln!(
                "llm-lab-router: {name}: the backend did not end in {} seconds after SIGTERM",
                self.stop_timeout.as_secs()
            );
        }
        // A backend that ended by itself can leave child processes, so the group gets SIGKILL in each case.
        signal_group(name, group, Signal::SIGKILL);
        if let Err(error) = child.wait().await {
            eprintln!("llm-lab-router: {name}: the wait for the backend failed: {error}");
        }
    }
}

fn spawn(definition: &Definition, socket: &Path) -> std::io::Result<(Child, Pid)> {
    // The backend leads a process group of its own, so a signal to the group reaches its child processes.
    let child = Command::new(&definition.program)
        .args(&definition.arguments)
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

fn describe_exit(status: std::io::Result<ExitStatus>) -> String {
    match status {
        Ok(status) => format!("the backend ended: {status}"),
        Err(error) => format!("the wait for the backend failed: {error}"),
    }
}

fn signal_group(name: &str, group: Pid, signal: Signal) {
    match killpg(group, signal) {
        // ESRCH: the group has no process.
        Ok(()) | Err(Errno::ESRCH) => {}
        Err(error) => {
            eprintln!("llm-lab-router: {name}: {signal} did not reach the backend: {error}");
        }
    }
}

impl State {
    /// The requests of the backend of the load `generation`. A lease can exist after its backend has ended.
    fn requests_of(&mut self, id: DefinitionId, generation: u64) -> Option<&mut Requests> {
        match &mut self.entries.get_mut(&id)?.phase {
            Phase::Loaded {
                generation: current,
                requests,
                ..
            }
            | Phase::Unloading {
                generation: current,
                requests,
                ..
            } if *current == generation => Some(requests),
            Phase::Unloaded
            | Phase::Loading { .. }
            | Phase::Loaded { .. }
            | Phase::Unloading { .. } => None,
        }
    }

    fn resolve(&self, name: &str) -> Result<Option<DefinitionId>, AcquireError> {
        let same_name: Vec<(DefinitionId, &Entry)> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.definition.name == name)
            .map(|(id, entry)| (*id, entry))
            .collect();
        let with_a_place = same_name
            .iter()
            .find(|(_, entry)| entry.phase.generation().is_some());
        if let Some((id, _)) = with_a_place {
            return Ok(Some(*id));
        }
        if same_name.iter().any(|(_, entry)| entry.loads_waiting > 0) {
            return Ok(None);
        }
        match same_name.as_slice() {
            [] => Err(AcquireError::UnknownModel),
            [(id, _)] => Ok(Some(*id)),
            [_, _, ..] => Err(AcquireError::Ambiguous(
                same_name
                    .iter()
                    .map(|(_, entry)| entry.key.clone())
                    .collect(),
            )),
        }
    }

    fn find(&self, key: &str) -> Option<DefinitionId> {
        self.entries
            .iter()
            .find(|(_, entry)| entry.key == key)
            .map(|(id, _)| *id)
    }
}

impl Phase {
    /// The generation of the load whose backend holds a place.
    fn generation(&self) -> Option<u64> {
        match self {
            Self::Unloaded => None,
            Self::Loading { generation }
            | Self::Loaded { generation, .. }
            | Self::Unloading { generation, .. } => Some(*generation),
        }
    }

    fn begin_unload(&mut self, cause: UnloadCause) -> Option<u64> {
        match *self {
            Self::Unloaded => None,
            Self::Loading { generation } => {
                *self = Self::Unloading {
                    generation,
                    requests: Requests {
                        in_flight: 0,
                        last_progress: Instant::now(),
                    },
                    cause,
                };
                Some(generation)
            }
            Self::Loaded {
                generation,
                requests,
                ..
            } => {
                *self = Self::Unloading {
                    generation,
                    requests,
                    cause,
                };
                Some(generation)
            }
            Self::Unloading { generation, .. } => Some(generation),
        }
    }
}
