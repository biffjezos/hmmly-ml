//! Model-independent session and job lifecycle.
//!
//! Pure logic and one storage trait; no I/O, no clock, no model types.
//!
//! - **Jobs** move through an explicit state machine ([`JobState::next`]);
//!   anything not in the table is refused, terminal states accept nothing.
//! - **Events** form an ordered, per-session log with sequence numbers, so a
//!   client can reconnect with the last number it saw ([`EventLog::since`]).
//!   If the numbers it needs were dropped, it gets [`SessionError::EventsGone`],
//!   never a silent gap.
//! - **Leases** give one worker at a time the right to run a job. Every
//!   acquire issues a larger fencing token, and writes carry that token, so a
//!   worker that lost its lease cannot write ([`Lease`]).
//! - **Storage** is the [`SessionStore`] trait; a reference [`MemoryStore`]
//!   is included for tests and single-process use. Databases live in their
//!   own crates.
//!
//! Time is always passed in as milliseconds by the caller. Authorization
//! (who may touch a session) is the server's business and not decided here.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::Mutex;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// The longest identifier accepted, in bytes.
pub const MAX_ID_BYTES: usize = 128;
/// The longest lease time-to-live accepted, in milliseconds (one day).
pub const MAX_LEASE_TTL_MS: u64 = 24 * 60 * 60 * 1000;
/// The longest progress detail text kept in an event, in bytes.
pub const MAX_DETAIL_BYTES: usize = 1024;

/// Errors from this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    /// An identifier is empty, too long, or has a character outside
    /// `A-Z a-z 0-9 _ - . :`.
    InvalidId,
    /// The action is not allowed in the job's current state.
    IllegalTransition {
        /// The state the job is in.
        from: JobState,
        /// The action that was refused.
        action: Action,
    },
    /// The requested sequence numbers were dropped from the event log.
    EventsGone {
        /// The oldest sequence number still available.
        oldest: u64,
    },
    /// The event log capacity must be at least 1.
    ZeroCapacity,
    /// The lease is held by someone else and has not expired.
    LeaseHeld,
    /// The caller does not hold the lease (wrong holder or stale token).
    NotLeaseHolder,
    /// The lease has expired.
    LeaseExpired,
    /// The time-to-live is zero, above [`MAX_LEASE_TTL_MS`], or overflows.
    InvalidTtl,
    /// The job or session already exists.
    AlreadyExists,
    /// The job does not exist.
    NotFound,
    /// The stored job changed since it was loaded (compare-and-swap failed).
    Conflict,
    /// A detail text is longer than [`MAX_DETAIL_BYTES`].
    DetailTooLong,
    /// The job is in a terminal state and cannot be given a lease.
    JobTerminal,
    /// The storage backend failed, or what it holds is damaged. The cause is
    /// not part of the error (it can name paths or internals).
    Storage,
    /// An artifact is larger than the store accepts.
    TooLarge,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId => write!(f, "invalid identifier"),
            Self::IllegalTransition { from, action } => {
                write!(f, "action {action:?} is not allowed in state {from:?}")
            }
            Self::EventsGone { oldest } => {
                write!(f, "events were dropped; the oldest available is {oldest}")
            }
            Self::ZeroCapacity => write!(f, "event log capacity must be at least 1"),
            Self::LeaseHeld => write!(f, "lease is held by another worker"),
            Self::NotLeaseHolder => write!(f, "caller does not hold the lease"),
            Self::LeaseExpired => write!(f, "lease has expired"),
            Self::InvalidTtl => write!(f, "invalid lease time-to-live"),
            Self::AlreadyExists => write!(f, "already exists"),
            Self::NotFound => write!(f, "not found"),
            Self::Conflict => write!(f, "the job changed since it was loaded"),
            Self::DetailTooLong => write!(f, "detail text is too long"),
            Self::JobTerminal => write!(f, "the job is in a terminal state"),
            Self::Storage => write!(f, "storage failure"),
            Self::TooLarge => write!(f, "artifact is too large"),
        }
    }
}

impl std::error::Error for SessionError {}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, SessionError>;

fn validate_id(text: &str) -> Result<()> {
    let ok = !text.is_empty()
        && text.len() <= MAX_ID_BYTES
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'));
    if ok {
        Ok(())
    } else {
        Err(SessionError::InvalidId)
    }
}

macro_rules! id_type {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        pub struct $name(String);

        impl $name {
            /// Validates and wraps an identifier.
            pub fn parse(text: &str) -> Result<Self> {
                validate_id(text)?;
                Ok(Self(text.to_owned()))
            }

            /// The identifier text.
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
    };
}

id_type!(
    /// Identifies a session: a durable workspace.
    SessionId
);
id_type!(
    /// Identifies a job within a session.
    JobId
);
id_type!(
    /// Identifies a worker that may hold a lease.
    WorkerId
);

id_type!(
    /// Identifies an artifact.
    ArtifactId
);

/// An immutable artifact a job read or produced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRef {
    /// Artifact identifier.
    pub id: ArtifactId,
    /// Artifact version.
    pub version: u32,
    /// Hex SHA-256 of the payload (corruption detection, not authentication).
    pub content_hash: String,
}

/// What a job does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobKind {
    /// Training.
    Training,
    /// Evaluation.
    Evaluation,
    /// Writing a checkpoint on its own.
    Checkpoint,
    /// Inference.
    Inference,
}

/// A job's lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobState {
    /// Created, not yet queued.
    Created,
    /// Waiting for a worker.
    Queued,
    /// Running on a worker.
    Running,
    /// Writing a checkpoint.
    Checkpointing,
    /// Explicitly paused.
    Paused,
    /// Finished successfully (terminal).
    Completed,
    /// Failed (terminal).
    Failed,
    /// Cancelled (terminal).
    Cancelled,
}

/// What can happen to a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Action {
    /// Put a created job in the queue.
    Enqueue,
    /// A worker starts the job.
    Start,
    /// Start writing a checkpoint.
    BeginCheckpoint,
    /// The checkpoint is written; keep running.
    FinishCheckpoint,
    /// Pause the job.
    Pause,
    /// Resume a paused job.
    Resume,
    /// Finish successfully.
    Complete,
    /// Fail.
    Fail,
    /// Cancel.
    Cancel,
}

impl Action {
    /// Whether only a worker holding the job's lease may perform it: the
    /// actions that run or finish the work itself.
    #[must_use]
    pub fn needs_lease(self) -> bool {
        matches!(
            self,
            Self::Start | Self::BeginCheckpoint | Self::FinishCheckpoint | Self::Complete
        )
    }
}

impl JobState {
    /// Whether no action can leave this state.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    /// The state after `action`, or an error if the table does not allow it.
    pub fn next(self, action: Action) -> Result<Self> {
        use Action as A;
        use JobState as S;
        let to = match (self, action) {
            (S::Created, A::Enqueue) => S::Queued,
            (S::Queued, A::Start)
            | (S::Paused, A::Resume)
            | (S::Checkpointing, A::FinishCheckpoint) => S::Running,
            (S::Running, A::BeginCheckpoint) => S::Checkpointing,
            (S::Running, A::Pause) => S::Paused,
            (S::Running | S::Checkpointing, A::Complete) => S::Completed,
            (S::Queued | S::Running | S::Checkpointing | S::Paused, A::Fail) => S::Failed,
            (S::Created | S::Queued | S::Running | S::Checkpointing | S::Paused, A::Cancel) => {
                S::Cancelled
            }
            _ => return Err(SessionError::IllegalTransition { from: self, action }),
        };
        Ok(to)
    }
}

/// A lease: one worker's time-limited right to run a job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    /// The holder.
    pub holder: WorkerId,
    /// Fencing token: larger for every acquire of the same job.
    pub token: u64,
    /// Expiry, in the caller's milliseconds.
    pub expires_at_ms: u64,
}

fn expiry(now_ms: u64, ttl_ms: u64) -> Result<u64> {
    if ttl_ms == 0 || ttl_ms > MAX_LEASE_TTL_MS {
        return Err(SessionError::InvalidTtl);
    }
    now_ms.checked_add(ttl_ms).ok_or(SessionError::InvalidTtl)
}

impl Lease {
    /// Whether the lease has expired at `now_ms`.
    #[must_use]
    pub fn is_expired(&self, now_ms: u64) -> bool {
        now_ms >= self.expires_at_ms
    }

    /// Acquires the lease for `holder`. `current` is the job's present lease
    /// and `last_token` the largest token ever issued for the job. Refused
    /// while another holder's lease has not expired. The new token is
    /// `last_token + 1`.
    pub fn acquire(
        current: Option<&Lease>,
        last_token: u64,
        holder: &WorkerId,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<Self> {
        let expires_at_ms = expiry(now_ms, ttl_ms)?;
        if let Some(held) = current
            && !held.is_expired(now_ms)
            && held.holder != *holder
        {
            return Err(SessionError::LeaseHeld);
        }
        let token = last_token.checked_add(1).ok_or(SessionError::InvalidTtl)?;
        Ok(Self {
            holder: holder.clone(),
            token,
            expires_at_ms,
        })
    }

    /// Extends the lease. Only the holder with the current token may, and
    /// only before it has expired.
    pub fn renew(&mut self, holder: &WorkerId, token: u64, now_ms: u64, ttl_ms: u64) -> Result<()> {
        self.check(holder, token, now_ms)?;
        self.expires_at_ms = expiry(now_ms, ttl_ms)?;
        Ok(())
    }

    /// Checks that `holder` with `token` may write at `now_ms`.
    pub fn check(&self, holder: &WorkerId, token: u64, now_ms: u64) -> Result<()> {
        if self.holder != *holder || self.token != token {
            return Err(SessionError::NotLeaseHolder);
        }
        if self.is_expired(now_ms) {
            return Err(SessionError::LeaseExpired);
        }
        Ok(())
    }
}

/// A job within a session.
///
/// The fields are private: a job changes only through [`Job::apply`],
/// [`Job::apply_as_worker`] and [`Job::grant_lease`], so the transition
/// table, the terminal states and the lease rule cannot be bypassed by
/// building a job by hand. (Deserializing a stored job is trusted: stores
/// must only hand back what they were given.)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Job {
    id: JobId,
    session: SessionId,
    kind: JobKind,
    state: JobState,
    version: u64,
    last_token: u64,
    lease: Option<Lease>,
}

impl Job {
    /// A new job in [`JobState::Created`].
    #[must_use]
    pub fn new(id: JobId, session: SessionId, kind: JobKind) -> Self {
        Self {
            id,
            session,
            kind,
            state: JobState::Created,
            version: 1,
            last_token: 0,
            lease: None,
        }
    }

    /// Job identifier.
    #[must_use]
    pub fn id(&self) -> &JobId {
        &self.id
    }

    /// The session it belongs to.
    #[must_use]
    pub fn session(&self) -> &SessionId {
        &self.session
    }

    /// What it does.
    #[must_use]
    pub fn kind(&self) -> JobKind {
        self.kind
    }

    /// Its state.
    #[must_use]
    pub fn state(&self) -> JobState {
        self.state
    }

    /// Increases by one on every change; used for compare-and-swap.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Largest fencing token ever issued for this job.
    #[must_use]
    pub fn last_token(&self) -> u64 {
        self.last_token
    }

    /// The current lease, if any.
    #[must_use]
    pub fn lease(&self) -> Option<&Lease> {
        self.lease.as_ref()
    }

    /// Applies a controller action (one a worker's lease is not needed for)
    /// and returns the changed job. Worker actions ([`Action::needs_lease`])
    /// are refused here: use [`Job::apply_as_worker`].
    pub fn apply(&self, action: Action) -> Result<Self> {
        if action.needs_lease() {
            return Err(SessionError::NotLeaseHolder);
        }
        self.transition(action)
    }

    /// Applies any action on behalf of a worker, which must hold the job's
    /// lease with `token` at `now_ms`.
    pub fn apply_as_worker(
        &self,
        action: Action,
        holder: &WorkerId,
        token: u64,
        now_ms: u64,
    ) -> Result<Self> {
        self.authorize(holder, token, now_ms)?;
        self.transition(action)
    }

    fn transition(&self, action: Action) -> Result<Self> {
        let state = self.state.next(action)?;
        let mut job = self.clone();
        job.state = state;
        job.version = job.version.checked_add(1).ok_or(SessionError::Conflict)?;
        if state.is_terminal() {
            job.lease = None;
        }
        Ok(job)
    }

    /// Grants `holder` the lease at `now_ms` for `ttl_ms` (see
    /// [`Lease::acquire`]) and bumps the version. The token is always
    /// `last_token + 1` and an unexpired lease of another holder is
    /// respected. Terminal jobs are refused. This is the only way a lease
    /// is installed.
    pub fn grant_lease(&self, holder: &WorkerId, now_ms: u64, ttl_ms: u64) -> Result<Self> {
        if self.state.is_terminal() {
            return Err(SessionError::JobTerminal);
        }
        let lease = Lease::acquire(self.lease.as_ref(), self.last_token, holder, now_ms, ttl_ms)?;
        let mut job = self.clone();
        job.last_token = lease.token;
        job.lease = Some(lease);
        job.version = job.version.checked_add(1).ok_or(SessionError::Conflict)?;
        Ok(job)
    }

    /// Extends the lease of `holder` (who must hold it with `token` at
    /// `now_ms`) by `ttl_ms` from now, and bumps the version. This is a
    /// worker's heartbeat; the token does not change.
    pub fn renew_lease(
        &self,
        holder: &WorkerId,
        token: u64,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<Self> {
        let mut job = self.clone();
        job.lease
            .as_mut()
            .ok_or(SessionError::NotLeaseHolder)?
            .renew(holder, token, now_ms, ttl_ms)?;
        job.version = job.version.checked_add(1).ok_or(SessionError::Conflict)?;
        Ok(job)
    }

    /// Checks that `holder` with `token` holds this job's lease at `now_ms`.
    pub fn authorize(&self, holder: &WorkerId, token: u64, now_ms: u64) -> Result<()> {
        self.lease
            .as_ref()
            .ok_or(SessionError::NotLeaseHolder)?
            .check(holder, token, now_ms)
    }
}

/// What an event reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventKind {
    /// The job was created.
    JobCreated,
    /// The job changed state.
    StateChanged {
        /// Previous state.
        from: JobState,
        /// New state.
        to: JobState,
    },
    /// Progress at a step, with a short detail text.
    Progress {
        /// The step.
        step: u64,
        /// Detail, at most [`MAX_DETAIL_BYTES`] bytes.
        detail: String,
    },
    /// The job produced an artifact.
    ArtifactProduced(ArtifactRef),
    /// A worker was granted the job's lease (the token is not in the event).
    LeaseGranted {
        /// The worker.
        worker: WorkerId,
    },
}

impl EventKind {
    /// Checks the event's own limits (the progress detail length). Stores
    /// call this before they keep an event.
    pub fn validate(&self) -> Result<()> {
        if let Self::Progress { detail, .. } = self
            && detail.len() > MAX_DETAIL_BYTES
        {
            return Err(SessionError::DetailTooLong);
        }
        Ok(())
    }
}

/// One entry of a session's event log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    /// Position in the session's log, starting at 1.
    pub seq: u64,
    /// The job concerned.
    pub job: JobId,
    /// What happened.
    pub kind: EventKind,
}

/// A bounded, ordered event log for one session.
#[derive(Debug, Clone)]
pub struct EventLog {
    capacity: usize,
    next_seq: u64,
    events: VecDeque<Event>,
}

impl EventLog {
    /// An empty log keeping at most `capacity` events.
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(SessionError::ZeroCapacity);
        }
        Ok(Self {
            capacity,
            next_seq: 1,
            events: VecDeque::new(),
        })
    }

    /// Appends an event and returns its sequence number. The oldest event is
    /// dropped when the log is full.
    pub fn append(&mut self, job: &JobId, kind: EventKind) -> Result<u64> {
        kind.validate()?;
        let seq = self.next_seq;
        self.next_seq = seq.checked_add(1).ok_or(SessionError::Conflict)?;
        if self.events.len() == self.capacity {
            self.events.pop_front();
        }
        self.events.push_back(Event {
            seq,
            job: job.clone(),
            kind,
        });
        Ok(seq)
    }

    /// Up to `limit` events with `seq > after`, in order. `after` is the last
    /// number the client saw (0 for none). If the next number the client
    /// needs was dropped, [`SessionError::EventsGone`] says where the log
    /// now starts.
    pub fn since(&self, after: u64, limit: usize) -> Result<Vec<Event>> {
        if let Some(oldest) = self.events.front().map(|event| event.seq)
            && oldest > after.saturating_add(1)
        {
            return Err(SessionError::EventsGone { oldest });
        }
        Ok(self
            .events
            .iter()
            .filter(|event| event.seq > after)
            .take(limit)
            .cloned()
            .collect())
    }
}

/// Where sessions' jobs and events are kept. Implementations make `commit`
/// atomic: the job and its event are stored together or not at all.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Stores a new job (state [`JobState::Created`], version 1) and appends
    /// [`EventKind::JobCreated`]. Returns the event's sequence number.
    async fn create_job(&self, job: &Job) -> Result<u64>;

    /// Loads a job.
    async fn load_job(&self, id: &JobId) -> Result<Job>;

    /// The job of `session` created last, whatever its state.
    /// [`SessionError::NotFound`] if the session has none.
    async fn newest_job(&self, session: &SessionId) -> Result<Job>;

    /// Stores `job` and appends `event` if the stored job's version is
    /// exactly `job.version - 1`; otherwise [`SessionError::Conflict`].
    /// Returns the event's sequence number.
    ///
    /// Stores trust that `job` was produced by this crate's methods
    /// ([`Job::apply`], [`Job::apply_as_worker`], [`Job::grant_lease`]) from
    /// the stored job: the transition table and the lease rule are enforced
    /// there, not in the store, and the store checks only the version.
    async fn commit(&self, job: &Job, event: EventKind) -> Result<u64>;

    /// Events of `session` after `after`, at most `limit`.
    async fn events_since(
        &self,
        session: &SessionId,
        after: u64,
        limit: usize,
    ) -> Result<Vec<Event>>;
}

/// Where immutable artifact bytes are kept. An artifact is identified by id
/// and version; its content hash is computed by the store. Bytes go in and
/// out in chunks, so that an artifact need not fit in memory.
///
/// Every call blocks on storage: call it from a thread that may block.
pub trait ArtifactStore: Send + Sync {
    /// The largest artifact this store accepts, in bytes.
    fn max_bytes(&self) -> u64;

    /// Starts version `version` of artifact `id`. Versions are immutable:
    /// an existing id and version is [`SessionError::AlreadyExists`], here
    /// or at [`ArtifactWriter::commit`]. Nothing is stored before the
    /// commit.
    fn begin(&self, id: &ArtifactId, version: u32) -> Result<Box<dyn ArtifactWriter>>;

    /// Opens a stored artifact; a missing one is [`SessionError::NotFound`].
    fn open(&self, id: &ArtifactId, version: u32) -> Result<ArtifactContent>;

    /// Every stored version of the artifacts whose id starts with `prefix`,
    /// ordered by id and version.
    fn list(&self, prefix: &str) -> Result<Vec<ArtifactEntry>>;

    /// The highest stored version of exactly artifact `id`; an unknown id is
    /// [`SessionError::NotFound`].
    fn latest(&self, id: &ArtifactId) -> Result<ArtifactEntry>;

    /// Removes every version of artifact `id`, and the bytes no other
    /// artifact shares; an unknown id is [`SessionError::NotFound`]. A
    /// reader opened before keeps its content.
    fn delete(&self, id: &ArtifactId) -> Result<()>;

    /// Removes version `version` of exactly artifact `id`, as
    /// [`ArtifactStore::delete`] removes all of them; a missing one is
    /// [`SessionError::NotFound`].
    fn delete_version(&self, id: &ArtifactId, version: u32) -> Result<()>;
}

/// One stored version of an artifact, as [`ArtifactStore::list`] and
/// [`ArtifactStore::latest`] report it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactEntry {
    /// The artifact's id and version, and the hash of its bytes.
    pub reference: ArtifactRef,
    /// The size in bytes.
    pub size: u64,
}

/// An artifact being written. Dropping it without [`ArtifactWriter::commit`]
/// stores nothing. It borrows nothing from the store, so that a caller can
/// hand it to a blocking thread for one chunk at a time.
pub trait ArtifactWriter: Send {
    /// Appends `chunk`. Passing the store's limit is
    /// [`SessionError::TooLarge`]. After any error the artifact cannot be
    /// committed.
    fn write(&mut self, chunk: &[u8]) -> Result<()>;

    /// Stores what was written and returns the reference with the SHA-256
    /// the store computed.
    fn commit(self: Box<Self>) -> Result<ArtifactRef>;
}

/// A stored artifact, opened for reading.
pub struct ArtifactContent {
    /// The size in bytes.
    pub size: u64,
    /// The SHA-256 recorded when it was stored, in lowercase hex.
    pub content_hash: String,
    /// The bytes. Damaged content is an [`std::io::Error`], raised before
    /// the last of the bytes is handed out.
    pub reader: Box<dyn std::io::Read + Send>,
}

/// A reference [`SessionStore`] in memory. Its job and log maps are
/// unbounded (only each log's length is capped).
pub struct MemoryStore {
    capacity: usize,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    jobs: HashMap<JobId, Job>,
    logs: HashMap<SessionId, EventLog>,
    newest: HashMap<SessionId, JobId>,
}

impl MemoryStore {
    /// A store keeping `event_capacity` events per session.
    pub fn new(event_capacity: usize) -> Result<Self> {
        EventLog::new(event_capacity)?;
        Ok(Self {
            capacity: event_capacity,
            inner: Mutex::new(Inner::default()),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // A panic while holding the lock cannot leave `Inner` half-written:
        // every method validates before it mutates.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[async_trait]
impl SessionStore for MemoryStore {
    async fn create_job(&self, job: &Job) -> Result<u64> {
        if job.state != JobState::Created || job.version != 1 {
            return Err(SessionError::Conflict);
        }
        let mut inner = self.lock();
        if inner.jobs.contains_key(&job.id) {
            return Err(SessionError::AlreadyExists);
        }
        if !inner.logs.contains_key(&job.session) {
            let log = EventLog::new(self.capacity)?;
            inner.logs.insert(job.session.clone(), log);
        }
        let log = inner
            .logs
            .get_mut(&job.session)
            .ok_or(SessionError::NotFound)?;
        let seq = log.append(&job.id, EventKind::JobCreated)?;
        inner.jobs.insert(job.id.clone(), job.clone());
        inner.newest.insert(job.session.clone(), job.id.clone());
        Ok(seq)
    }

    async fn newest_job(&self, session: &SessionId) -> Result<Job> {
        let inner = self.lock();
        inner
            .newest
            .get(session)
            .and_then(|id| inner.jobs.get(id))
            .cloned()
            .ok_or(SessionError::NotFound)
    }

    async fn load_job(&self, id: &JobId) -> Result<Job> {
        self.lock()
            .jobs
            .get(id)
            .cloned()
            .ok_or(SessionError::NotFound)
    }

    async fn commit(&self, job: &Job, event: EventKind) -> Result<u64> {
        let mut inner = self.lock();
        let stored = inner.jobs.get(&job.id).ok_or(SessionError::NotFound)?;
        if stored.session != job.session || stored.version.checked_add(1) != Some(job.version) {
            return Err(SessionError::Conflict);
        }
        let log = inner
            .logs
            .get_mut(&job.session)
            .ok_or(SessionError::NotFound)?;
        // Appending can refuse (detail too long): do it before storing, so a
        // refused event leaves the job unchanged.
        let seq = log.append(&job.id, event)?;
        inner.jobs.insert(job.id.clone(), job.clone());
        Ok(seq)
    }

    async fn events_since(
        &self,
        session: &SessionId,
        after: u64,
        limit: usize,
    ) -> Result<Vec<Event>> {
        self.lock()
            .logs
            .get(session)
            .ok_or(SessionError::NotFound)?
            .since(after, limit)
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use super::*;

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut future = pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    fn id<T>(parse: fn(&str) -> Result<T>, text: &str) -> T {
        parse(text).unwrap()
    }

    fn job() -> Job {
        Job::new(
            id(JobId::parse, "job-1"),
            id(SessionId::parse, "sess-1"),
            JobKind::Training,
        )
    }

    fn worker(text: &str) -> WorkerId {
        WorkerId::parse(text).unwrap()
    }

    #[test]
    fn ids_are_validated() {
        assert!(SessionId::parse("a-b_c.d:1").is_ok());
        for bad in ["", "a b", "a/b", "ä", &"x".repeat(MAX_ID_BYTES + 1)] {
            assert_eq!(
                SessionId::parse(bad),
                Err(SessionError::InvalidId),
                "{bad:?}"
            );
        }
        assert!(JobId::parse(&"x".repeat(MAX_ID_BYTES)).is_ok());
    }

    #[test]
    fn the_happy_path_walks_the_lifecycle() {
        let mut state = JobState::Created;
        for (action, expected) in [
            (Action::Enqueue, JobState::Queued),
            (Action::Start, JobState::Running),
            (Action::BeginCheckpoint, JobState::Checkpointing),
            (Action::FinishCheckpoint, JobState::Running),
            (Action::Pause, JobState::Paused),
            (Action::Resume, JobState::Running),
            (Action::BeginCheckpoint, JobState::Checkpointing),
            (Action::Complete, JobState::Completed),
        ] {
            state = state.next(action).unwrap();
            assert_eq!(state, expected);
        }
    }

    #[test]
    fn terminal_states_accept_nothing_and_unlisted_moves_are_refused() {
        let all = [
            Action::Enqueue,
            Action::Start,
            Action::BeginCheckpoint,
            Action::FinishCheckpoint,
            Action::Pause,
            Action::Resume,
            Action::Complete,
            Action::Fail,
            Action::Cancel,
        ];
        for state in [JobState::Completed, JobState::Failed, JobState::Cancelled] {
            assert!(state.is_terminal());
            for action in all {
                assert!(state.next(action).is_err(), "{state:?} {action:?}");
            }
        }
        // Not terminal, but these moves are not in the table.
        assert!(JobState::Created.next(Action::Start).is_err());
        assert!(JobState::Queued.next(Action::Complete).is_err());
        assert!(JobState::Paused.next(Action::BeginCheckpoint).is_err());
        assert!(JobState::Running.next(Action::Resume).is_err());
    }

    #[test]
    fn apply_bumps_the_version_and_drops_the_lease_when_terminal() {
        let queued = job().apply(Action::Enqueue).unwrap();
        assert_eq!(queued.version, 2);
        let w1 = worker("w1");
        let leased = queued.grant_lease(&w1, 1_000, 5_000).unwrap();
        let running = leased
            .apply_as_worker(Action::Start, &w1, 1, 1_001)
            .unwrap();
        assert!(running.lease.is_some());
        let done = running
            .apply_as_worker(Action::Complete, &w1, 1, 1_002)
            .unwrap();
        assert!(done.lease.is_none());
        assert_eq!(done.last_token, 1);
        assert!(done.apply(Action::Cancel).is_err());
    }

    #[test]
    fn a_lease_is_exclusive_until_it_expires_and_tokens_only_grow() {
        let w1 = worker("w1");
        let w2 = worker("w2");
        let first = Lease::acquire(None, 0, &w1, 1_000, 5_000).unwrap();
        assert_eq!(first.token, 1);
        assert_eq!(
            Lease::acquire(Some(&first), 1, &w2, 2_000, 5_000),
            Err(SessionError::LeaseHeld)
        );
        // The same holder may re-acquire; a new token is issued.
        let again = Lease::acquire(Some(&first), 1, &w1, 2_000, 5_000).unwrap();
        assert_eq!(again.token, 2);
        // After expiry another worker takes over with a larger token.
        let second = Lease::acquire(Some(&first), 1, &w2, 6_000, 5_000).unwrap();
        assert_eq!(second.token, 2);
        // The old holder's token is now rejected.
        assert_eq!(first.check(&w1, 1, 6_001), Err(SessionError::LeaseExpired));
        assert_eq!(
            second.check(&w1, 1, 6_001),
            Err(SessionError::NotLeaseHolder)
        );
        assert_eq!(
            second.check(&w2, 1, 6_001),
            Err(SessionError::NotLeaseHolder)
        );
        assert!(second.check(&w2, 2, 6_001).is_ok());
    }

    #[test]
    fn renew_needs_the_holder_the_token_and_time_left() {
        let w1 = worker("w1");
        let mut lease = Lease::acquire(None, 0, &w1, 0, 1_000).unwrap();
        assert!(lease.renew(&w1, 1, 500, 1_000).is_ok());
        assert_eq!(lease.expires_at_ms, 1_500);
        assert_eq!(
            lease.renew(&worker("w2"), 1, 600, 1_000),
            Err(SessionError::NotLeaseHolder)
        );
        assert_eq!(
            lease.renew(&w1, 2, 600, 1_000),
            Err(SessionError::NotLeaseHolder)
        );
        assert_eq!(
            lease.renew(&w1, 1, 1_500, 1_000),
            Err(SessionError::LeaseExpired)
        );
    }

    #[test]
    fn ttl_is_bounded_and_cannot_overflow() {
        let w1 = worker("w1");
        for ttl in [0, MAX_LEASE_TTL_MS + 1] {
            assert_eq!(
                Lease::acquire(None, 0, &w1, 0, ttl),
                Err(SessionError::InvalidTtl)
            );
        }
        assert_eq!(
            Lease::acquire(None, 0, &w1, u64::MAX, 1),
            Err(SessionError::InvalidTtl)
        );
        assert_eq!(
            Lease::acquire(None, u64::MAX, &w1, 0, 1),
            Err(SessionError::InvalidTtl)
        );
    }

    #[test]
    fn worker_actions_need_the_lease_and_controller_actions_do_not() {
        let w1 = worker("w1");
        let queued = job().apply(Action::Enqueue).unwrap();
        // `apply` refuses actions that run the work.
        for action in [Action::Start, Action::BeginCheckpoint, Action::Complete] {
            assert!(action.needs_lease());
            assert_eq!(queued.apply(action), Err(SessionError::NotLeaseHolder));
        }
        // No lease at all: even Start by a worker is refused.
        assert_eq!(
            queued.apply_as_worker(Action::Start, &w1, 1, 0),
            Err(SessionError::NotLeaseHolder)
        );
        let leased = queued.grant_lease(&w1, 0, 1_000).unwrap();
        // Wrong token, wrong worker, expired: refused.
        assert!(leased.apply_as_worker(Action::Start, &w1, 9, 1).is_err());
        assert!(
            leased
                .apply_as_worker(Action::Start, &worker("w2"), 1, 1)
                .is_err()
        );
        assert_eq!(
            leased.apply_as_worker(Action::Start, &w1, 1, 1_000),
            Err(SessionError::LeaseExpired)
        );
        assert!(leased.apply_as_worker(Action::Start, &w1, 1, 999).is_ok());
        // Cancel needs no lease.
        assert!(!Action::Cancel.needs_lease());
        assert!(leased.apply(Action::Cancel).is_ok());
    }

    #[test]
    fn grant_lease_keeps_tokens_growing_and_refuses_terminal_jobs() {
        let w1 = worker("w1");
        let w2 = worker("w2");
        let queued = job().apply(Action::Enqueue).unwrap();
        let first = queued.grant_lease(&w1, 0, 1_000).unwrap();
        assert_eq!(first.last_token(), 1);
        assert_eq!(first.version(), queued.version() + 1);
        assert_eq!(
            first.grant_lease(&w2, 500, 1_000),
            Err(SessionError::LeaseHeld),
            "another holder's live lease is respected"
        );
        let second = first.grant_lease(&w2, 1_000, 1_000).unwrap();
        assert_eq!(second.last_token(), 2, "takeover advances the token");
        assert_eq!(second.lease().map(|l| l.token), Some(2));
        let again = second.grant_lease(&w2, 1_001, 1_000).unwrap();
        assert_eq!(again.last_token(), 3, "re-grant also advances");
        assert_eq!(queued.grant_lease(&w1, 0, 0), Err(SessionError::InvalidTtl));
        let cancelled = again.apply(Action::Cancel).unwrap();
        assert_eq!(
            cancelled.grant_lease(&w1, 0, 1_000),
            Err(SessionError::JobTerminal)
        );
    }

    #[test]
    fn renew_lease_extends_only_for_the_holder_and_bumps_the_version() {
        let w1 = worker("w1");
        let queued = job().apply(Action::Enqueue).unwrap();
        let leased = queued.grant_lease(&w1, 0, 1_000).unwrap();
        let renewed = leased.renew_lease(&w1, 1, 500, 1_000).unwrap();
        assert_eq!(renewed.lease().map(|l| l.expires_at_ms), Some(1_500));
        assert_eq!(renewed.last_token(), 1);
        assert_eq!(renewed.version(), leased.version() + 1);
        assert_eq!(
            leased.renew_lease(&worker("w2"), 1, 500, 1_000),
            Err(SessionError::NotLeaseHolder)
        );
        assert_eq!(
            leased.renew_lease(&w1, 2, 500, 1_000),
            Err(SessionError::NotLeaseHolder)
        );
        assert_eq!(
            leased.renew_lease(&w1, 1, 1_000, 1_000),
            Err(SessionError::LeaseExpired)
        );
        assert_eq!(
            queued.renew_lease(&w1, 1, 0, 1_000),
            Err(SessionError::NotLeaseHolder),
            "no lease at all"
        );
        assert_eq!(
            leased.renew_lease(&w1, 1, 10, 0),
            Err(SessionError::InvalidTtl)
        );
    }

    #[test]
    fn authorize_refuses_a_job_without_a_lease() {
        assert_eq!(
            job().authorize(&worker("w1"), 1, 0),
            Err(SessionError::NotLeaseHolder)
        );
    }

    fn progress(step: u64) -> EventKind {
        EventKind::Progress {
            step,
            detail: String::new(),
        }
    }

    #[test]
    fn events_replay_from_the_last_seen_number() {
        let job_id = id(JobId::parse, "job-1");
        let mut log = EventLog::new(10).unwrap();
        for step in 0..5 {
            assert_eq!(log.append(&job_id, progress(step)).unwrap(), step + 1);
        }
        let all = log.since(0, 100).unwrap();
        assert_eq!(all.len(), 5);
        assert_eq!(all[0].seq, 1);
        let tail = log.since(3, 100).unwrap();
        assert_eq!(tail.iter().map(|e| e.seq).collect::<Vec<_>>(), [4, 5]);
        assert!(log.since(5, 100).unwrap().is_empty());
        assert_eq!(log.since(0, 2).unwrap().len(), 2);
    }

    #[test]
    fn a_reconnect_after_events_were_dropped_is_an_error_not_a_gap() {
        let job_id = id(JobId::parse, "job-1");
        let mut log = EventLog::new(3).unwrap();
        for step in 0..5 {
            log.append(&job_id, progress(step)).unwrap();
        }
        // Kept: 3, 4, 5.
        assert_eq!(
            log.since(0, 10),
            Err(SessionError::EventsGone { oldest: 3 })
        );
        assert_eq!(
            log.since(1, 10),
            Err(SessionError::EventsGone { oldest: 3 })
        );
        assert_eq!(log.since(2, 10).unwrap().len(), 3);
        assert_eq!(log.since(4, 10).unwrap().len(), 1);
    }

    #[test]
    fn log_limits_are_enforced() {
        assert_eq!(EventLog::new(0).unwrap_err(), SessionError::ZeroCapacity);
        let job_id = id(JobId::parse, "job-1");
        let mut log = EventLog::new(2).unwrap();
        let oversized = EventKind::Progress {
            step: 1,
            detail: "x".repeat(MAX_DETAIL_BYTES + 1),
        };
        assert_eq!(
            log.append(&job_id, oversized),
            Err(SessionError::DetailTooLong)
        );
        // A refused event does not consume a sequence number.
        assert_eq!(log.append(&job_id, progress(1)).unwrap(), 1);
    }

    #[test]
    fn the_store_runs_a_job_end_to_end() {
        let store = MemoryStore::new(100).unwrap();
        let job = job();
        assert_eq!(block_on(store.create_job(&job)).unwrap(), 1);
        assert_eq!(
            block_on(store.create_job(&job)),
            Err(SessionError::AlreadyExists)
        );

        let queued = job.apply(Action::Enqueue).unwrap();
        let seq = block_on(store.commit(
            &queued,
            EventKind::StateChanged {
                from: JobState::Created,
                to: JobState::Queued,
            },
        ))
        .unwrap();
        assert_eq!(seq, 2);

        let w1 = worker("w1");
        let leased = queued.grant_lease(&w1, 0, 1_000).unwrap();
        block_on(store.commit(&leased, progress(0))).unwrap();
        let running = leased.apply_as_worker(Action::Start, &w1, 1, 1).unwrap();
        block_on(store.commit(
            &running,
            EventKind::StateChanged {
                from: JobState::Queued,
                to: JobState::Running,
            },
        ))
        .unwrap();

        let loaded = block_on(store.load_job(&running.id)).unwrap();
        assert_eq!(loaded, running);
        let events = block_on(store.events_since(&running.session, 0, 100)).unwrap();
        assert_eq!(
            events.iter().map(|e| e.seq).collect::<Vec<_>>(),
            [1, 2, 3, 4]
        );
    }

    #[test]
    fn a_stale_writer_conflicts_and_changes_nothing() {
        let store = MemoryStore::new(100).unwrap();
        let job = job();
        block_on(store.create_job(&job)).unwrap();
        let queued = job.apply(Action::Enqueue).unwrap();
        let cancelled = job.apply(Action::Cancel).unwrap();
        block_on(store.commit(&queued, progress(0))).unwrap();
        // `cancelled` was computed from the same version-1 job: stale.
        assert_eq!(
            block_on(store.commit(&cancelled, progress(1))),
            Err(SessionError::Conflict)
        );
        assert_eq!(
            block_on(store.load_job(&job.id)).unwrap().state,
            JobState::Queued
        );
        let events = block_on(store.events_since(&job.session, 0, 100)).unwrap();
        assert_eq!(events.len(), 2);
    }

    #[test]
    fn a_refused_event_leaves_the_stored_job_unchanged() {
        let store = MemoryStore::new(100).unwrap();
        let job = job();
        block_on(store.create_job(&job)).unwrap();
        let queued = job.apply(Action::Enqueue).unwrap();
        let too_long = EventKind::Progress {
            step: 0,
            detail: "x".repeat(MAX_DETAIL_BYTES + 1),
        };
        assert_eq!(
            block_on(store.commit(&queued, too_long)),
            Err(SessionError::DetailTooLong)
        );
        assert_eq!(
            block_on(store.load_job(&job.id)).unwrap().state,
            JobState::Created
        );
    }

    #[test]
    fn unknown_jobs_and_sessions_are_not_found() {
        let store = MemoryStore::new(10).unwrap();
        assert_eq!(
            block_on(store.load_job(&id(JobId::parse, "nope"))),
            Err(SessionError::NotFound)
        );
        assert_eq!(
            block_on(store.events_since(&id(SessionId::parse, "nope"), 0, 1)),
            Err(SessionError::NotFound)
        );
        let queued = job().apply(Action::Enqueue).unwrap();
        assert_eq!(
            block_on(store.commit(&queued, progress(0))),
            Err(SessionError::NotFound)
        );
        assert_eq!(MemoryStore::new(0).err(), Some(SessionError::ZeroCapacity));
    }

    #[test]
    fn the_memory_store_knows_a_sessions_newest_job() {
        let store = MemoryStore::new(8).unwrap();
        let session = id(SessionId::parse, "sess-1");
        assert_eq!(
            block_on(store.newest_job(&session)),
            Err(SessionError::NotFound)
        );
        let new = |name: &str| Job::new(id(JobId::parse, name), session.clone(), JobKind::Training);
        for name in ["b", "a"] {
            block_on(store.create_job(&new(name))).unwrap();
        }
        assert_eq!(block_on(store.newest_job(&session)), Ok(new("a")));
    }
}
