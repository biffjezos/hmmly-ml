//! `SQLite` metadata store and filesystem artifact store for
//! [`hmmly_ml_session`].
//!
//! [`SqliteStore`] implements [`SessionStore`] (jobs and the per-session
//! event log, in one `SQLite` file) and [`ArtifactStore`] (immutable artifact
//! bytes as files, indexed in the same database). Large content never goes
//! into the database.
//!
//! - **Atomic commit**: a job change and its event are written in one
//!   `BEGIN IMMEDIATE` transaction, with the same compare-and-swap on the job
//!   version as the in-memory reference store.
//! - **Artifacts are content-addressed on disk**: the file name is the
//!   SHA-256 of the bytes, never text from a caller, so no identifier can
//!   name a path. Reads verify the hash. The hash detects corruption, not
//!   origin.
//! - **Schema**: `PRAGMA user_version` is checked; a database written by a
//!   newer version is refused.
//!
//! An existing database file and artifact directory keep their permissions;
//! only new ones are created private (Unix). Identical bytes share one
//! content file, so a future garbage collector must count references per
//! file. A crash can leave `.tmp-*` files in an artifact shard directory;
//! they are never read and are safe to delete when no process is writing.
//!
//! The calls are blocking: each takes a mutex and runs `SQLite` or file I/O
//! inside the async method. They are short, but a server should run them on
//! a blocking-capable thread rather than on a latency-sensitive reactor.
//! Errors say only [`SessionError::Storage`]; the cause (paths, `SQLite`
//! messages) is not part of them.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use hmmly_ml_artifact::content_hash;
use hmmly_ml_session::{
    ArtifactId, ArtifactRef, ArtifactStore, Event, EventKind, Job, JobId, JobState, SessionError,
    SessionId, SessionStore,
};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

type Result<T> = std::result::Result<T, SessionError>;

/// The schema version this crate writes and accepts.
const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &str = "
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    session TEXT NOT NULL,
    version INTEGER NOT NULL,
    body TEXT NOT NULL
) STRICT;
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    next_seq INTEGER NOT NULL
) STRICT;
CREATE TABLE events (
    session TEXT NOT NULL,
    seq INTEGER NOT NULL,
    job TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (session, seq)
) STRICT;
CREATE TABLE artifacts (
    id TEXT NOT NULL,
    version INTEGER NOT NULL,
    hash TEXT NOT NULL,
    size INTEGER NOT NULL,
    PRIMARY KEY (id, version)
) STRICT;
";

/// Limits chosen by the caller when opening a store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Events kept per session; older ones are deleted. At least 1.
    pub event_capacity: usize,
    /// The largest artifact accepted, in bytes.
    pub max_artifact_bytes: u64,
}

/// A SQLite-backed [`SessionStore`] and filesystem [`ArtifactStore`].
pub struct SqliteStore {
    conn: Mutex<Connection>,
    artifact_root: PathBuf,
    limits: Limits,
}

fn storage<E>(_cause: E) -> SessionError {
    SessionError::Storage
}

fn to_i64(value: u64) -> Result<i64> {
    i64::try_from(value).map_err(storage)
}

fn to_u64(value: i64) -> Result<u64> {
    u64::try_from(value).map_err(storage)
}

fn private_dir(path: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(storage)
}

impl SqliteStore {
    /// Opens (creating if needed) the database at `db_path` and the artifact
    /// directory at `artifact_root`. On Unix the directory is created with
    /// mode 0700 and the database file is set to 0600.
    pub fn open(db_path: &Path, artifact_root: &Path, limits: Limits) -> Result<Self> {
        if limits.event_capacity == 0 {
            return Err(SessionError::ZeroCapacity);
        }
        private_dir(artifact_root)?;
        let existed = db_path.exists();
        let mut conn = Connection::open(db_path).map_err(storage)?;
        #[cfg(unix)]
        if !existed {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(db_path, fs::Permissions::from_mode(0o600)).map_err(storage)?;
        }
        #[cfg(not(unix))]
        let _ = existed;
        conn.busy_timeout(std::time::Duration::from_secs(5))
            .map_err(storage)?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(storage)?;
        conn.pragma_update(None, "synchronous", "FULL")
            .map_err(storage)?;
        // The version is read inside the write transaction, so two
        // processes opening a fresh database cannot both create the schema.
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(storage)?;
        let version: i64 = tx
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .map_err(storage)?;
        match version {
            0 => {
                tx.execute_batch(SCHEMA).map_err(storage)?;
                tx.pragma_update(None, "user_version", SCHEMA_VERSION)
                    .map_err(storage)?;
            }
            SCHEMA_VERSION => {}
            _ => return Err(SessionError::Storage),
        }
        tx.commit().map_err(storage)?;
        Ok(Self {
            conn: Mutex::new(conn),
            artifact_root: artifact_root.to_owned(),
            limits,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        // A panic mid-call leaves at worst an open transaction, which rolls
        // back when its handle drops; the connection stays usable.
        self.conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn artifact_path(&self, hash: &str) -> PathBuf {
        // `hash` is lowercase hex computed here, never caller text.
        self.artifact_root.join(&hash[..2]).join(hash)
    }
}

fn append_event(
    tx: &Transaction<'_>,
    capacity: usize,
    session: &SessionId,
    job: &JobId,
    kind: &EventKind,
) -> Result<u64> {
    kind.validate()?;
    let body = serde_json::to_string(kind).map_err(storage)?;
    let next: i64 = tx
        .query_row(
            "SELECT next_seq FROM sessions WHERE id = ?1",
            [session.as_str()],
            |row| row.get(0),
        )
        .optional()
        .map_err(storage)?
        .ok_or(SessionError::NotFound)?;
    let seq = to_u64(next)?;
    let following = seq.checked_add(1).ok_or(SessionError::Conflict)?;
    tx.execute(
        "INSERT INTO events (session, seq, job, body) VALUES (?1, ?2, ?3, ?4)",
        params![session.as_str(), next, job.as_str(), body],
    )
    .map_err(storage)?;
    tx.execute(
        "UPDATE sessions SET next_seq = ?2 WHERE id = ?1",
        params![session.as_str(), to_i64(following)?],
    )
    .map_err(storage)?;
    let keep = i64::try_from(capacity).map_err(storage)?;
    tx.execute(
        "DELETE FROM events WHERE session = ?1 AND seq <= ?2",
        params![session.as_str(), next.saturating_sub(keep)],
    )
    .map_err(storage)?;
    Ok(seq)
}

fn job_body(job: &Job) -> Result<String> {
    serde_json::to_string(job).map_err(storage)
}

#[async_trait]
impl SessionStore for SqliteStore {
    async fn create_job(&self, job: &Job) -> Result<u64> {
        if job.state() != JobState::Created
            || job.version() != 1
            || job.last_token() != 0
            || job.lease().is_some()
        {
            return Err(SessionError::Conflict);
        }
        let body = job_body(job)?;
        let mut conn = self.lock();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(storage)?;
        let exists: bool = tx
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM jobs WHERE id = ?1)",
                [job.id().as_str()],
                |row| row.get(0),
            )
            .map_err(storage)?;
        if exists {
            return Err(SessionError::AlreadyExists);
        }
        tx.execute(
            "INSERT OR IGNORE INTO sessions (id, next_seq) VALUES (?1, 1)",
            [job.session().as_str()],
        )
        .map_err(storage)?;
        let seq = append_event(
            &tx,
            self.limits.event_capacity,
            job.session(),
            job.id(),
            &EventKind::JobCreated,
        )?;
        tx.execute(
            "INSERT INTO jobs (id, session, version, body) VALUES (?1, ?2, ?3, ?4)",
            params![
                job.id().as_str(),
                job.session().as_str(),
                to_i64(job.version())?,
                body
            ],
        )
        .map_err(storage)?;
        tx.commit().map_err(storage)?;
        Ok(seq)
    }

    async fn load_job(&self, id: &JobId) -> Result<Job> {
        let conn = self.lock();
        let body: String = conn
            .query_row(
                "SELECT body FROM jobs WHERE id = ?1",
                [id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(storage)?
            .ok_or(SessionError::NotFound)?;
        serde_json::from_str(&body).map_err(storage)
    }

    async fn newest_job(&self, session: &SessionId) -> Result<Job> {
        let conn = self.lock();
        // Jobs are only ever added, so the rowid is their order of creation.
        let body: String = conn
            .query_row(
                "SELECT body FROM jobs WHERE session = ?1 ORDER BY rowid DESC LIMIT 1",
                [session.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(storage)?
            .ok_or(SessionError::NotFound)?;
        serde_json::from_str(&body).map_err(storage)
    }

    async fn commit(&self, job: &Job, event: EventKind) -> Result<u64> {
        let body = job_body(job)?;
        let mut conn = self.lock();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(storage)?;
        let (stored_session, stored_version): (String, i64) = tx
            .query_row(
                "SELECT session, version FROM jobs WHERE id = ?1",
                [job.id().as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(storage)?
            .ok_or(SessionError::NotFound)?;
        if stored_session != job.session().as_str()
            || to_u64(stored_version)?.checked_add(1) != Some(job.version())
        {
            return Err(SessionError::Conflict);
        }
        let seq = append_event(
            &tx,
            self.limits.event_capacity,
            job.session(),
            job.id(),
            &event,
        )?;
        tx.execute(
            "UPDATE jobs SET version = ?2, body = ?3 WHERE id = ?1",
            params![job.id().as_str(), to_i64(job.version())?, body],
        )
        .map_err(storage)?;
        tx.commit().map_err(storage)?;
        Ok(seq)
    }

    async fn events_since(
        &self,
        session: &SessionId,
        after: u64,
        limit: usize,
    ) -> Result<Vec<Event>> {
        let conn = self.lock();
        // One read transaction, so the oldest-seq check and the rows come
        // from the same snapshot even with other processes writing.
        let conn = conn.unchecked_transaction().map_err(storage)?;
        let known: bool = conn
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM sessions WHERE id = ?1)",
                [session.as_str()],
                |row| row.get(0),
            )
            .map_err(storage)?;
        if !known {
            return Err(SessionError::NotFound);
        }
        let oldest: Option<i64> = conn
            .query_row(
                "SELECT MIN(seq) FROM events WHERE session = ?1",
                [session.as_str()],
                |row| row.get(0),
            )
            .map_err(storage)?;
        if let Some(oldest) = oldest {
            let oldest = to_u64(oldest)?;
            if oldest > after.saturating_add(1) {
                return Err(SessionError::EventsGone { oldest });
            }
        }
        let after = i64::try_from(after).unwrap_or(i64::MAX);
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut statement = conn
            .prepare(
                "SELECT seq, job, body FROM events
                 WHERE session = ?1 AND seq > ?2 ORDER BY seq LIMIT ?3",
            )
            .map_err(storage)?;
        let rows = statement
            .query_map(params![session.as_str(), after, limit], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .map_err(storage)?;
        let mut events = Vec::new();
        for row in rows {
            let (seq, job, body) = row.map_err(storage)?;
            events.push(Event {
                seq: to_u64(seq)?,
                job: JobId::parse(&job).map_err(storage)?,
                kind: serde_json::from_str(&body).map_err(storage)?,
            });
        }
        Ok(events)
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to `path` through a temporary file in the same directory,
/// so a reader never sees a partial file. Identical content under the same
/// name (the hash) is replaced harmlessly.
fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().ok_or(SessionError::Storage)?;
    private_dir(dir)?;
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = dir.join(format!(".tmp-{}-{unique}", std::process::id()));
    let result = (|| -> std::io::Result<()> {
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        // Best effort: the temporary file is not a stored artifact.
        let _ = fs::remove_file(&temp);
    }
    result.map_err(storage)
}

fn artifact_exists(conn: &Connection, id: &ArtifactId, version: u32) -> Result<bool> {
    conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM artifacts WHERE id = ?1 AND version = ?2)",
        params![id.as_str(), version],
        |row| row.get(0),
    )
    .map_err(storage)
}

#[async_trait]
impl ArtifactStore for SqliteStore {
    async fn put_artifact(
        &self,
        id: &ArtifactId,
        version: u32,
        bytes: &[u8],
    ) -> Result<ArtifactRef> {
        let size = u64::try_from(bytes.len()).map_err(storage)?;
        if size > self.limits.max_artifact_bytes {
            return Err(SessionError::TooLarge);
        }
        let hash = content_hash(bytes);
        // A refused put must change nothing, files included: look first
        // (short lock), write the content file without the lock, then look
        // again inside the transaction that inserts the row. Only a crash or
        // a true race between two puts of one id can leave an unreferenced
        // file, never a row without content. Identical bytes share one file.
        if artifact_exists(&self.lock(), id, version)? {
            return Err(SessionError::AlreadyExists);
        }
        write_atomically(&self.artifact_path(&hash), bytes)?;
        let mut conn = self.lock();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(storage)?;
        if artifact_exists(&tx, id, version)? {
            return Err(SessionError::AlreadyExists);
        }
        tx.execute(
            "INSERT INTO artifacts (id, version, hash, size) VALUES (?1, ?2, ?3, ?4)",
            params![id.as_str(), version, hash, to_i64(size)?],
        )
        .map_err(storage)?;
        tx.commit().map_err(storage)?;
        Ok(ArtifactRef {
            id: id.clone(),
            version,
            content_hash: hash,
        })
    }

    async fn get_artifact(&self, id: &ArtifactId, version: u32) -> Result<Vec<u8>> {
        let (hash, size): (String, i64) = {
            let conn = self.lock();
            conn.query_row(
                "SELECT hash, size FROM artifacts WHERE id = ?1 AND version = ?2",
                params![id.as_str(), version],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(storage)?
            .ok_or(SessionError::NotFound)?
        };
        let size = to_u64(size)?;
        let well_formed = hash.len() == 64
            && hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !well_formed || size > self.limits.max_artifact_bytes {
            return Err(SessionError::Storage);
        }
        let file = fs::File::open(self.artifact_path(&hash)).map_err(storage)?;
        let mut bytes = Vec::new();
        // One byte past the recorded size, so a grown file is noticed
        // without reading all of it.
        file.take(size.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(storage)?;
        if u64::try_from(bytes.len()).map_err(storage)? != size || content_hash(&bytes) != hash {
            return Err(SessionError::Storage);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use hmmly_ml_session::{Action, JobKind, MAX_DETAIL_BYTES, WorkerId};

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

    /// A fresh directory under the system temp dir, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "hmmly-store-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const LIMITS: Limits = Limits {
        event_capacity: 100,
        max_artifact_bytes: 1024,
    };

    fn open(dir: &TempDir, limits: Limits) -> SqliteStore {
        SqliteStore::open(
            &dir.path().join("db.sqlite"),
            &dir.path().join("art"),
            limits,
        )
        .unwrap()
    }

    fn job() -> Job {
        Job::new(
            JobId::parse("job-1").unwrap(),
            SessionId::parse("sess-1").unwrap(),
            JobKind::Training,
        )
    }

    fn progress(step: u64) -> EventKind {
        EventKind::Progress {
            step,
            detail: String::new(),
        }
    }

    #[test]
    fn a_job_runs_end_to_end_and_survives_a_reopen() {
        let dir = TempDir::new();
        let w1 = WorkerId::parse("w1").unwrap();
        let running = {
            let store = open(&dir, LIMITS);
            let created = job();
            assert_eq!(block_on(store.create_job(&created)), Ok(1));
            assert_eq!(
                block_on(store.create_job(&created)),
                Err(SessionError::AlreadyExists)
            );
            let queued = created.apply(Action::Enqueue).unwrap();
            assert_eq!(block_on(store.commit(&queued, progress(0))), Ok(2));
            let leased = queued.grant_lease(&w1, 0, 1_000).unwrap();
            assert_eq!(block_on(store.commit(&leased, progress(1))), Ok(3));
            let running = leased.apply_as_worker(Action::Start, &w1, 1, 1).unwrap();
            assert_eq!(block_on(store.commit(&running, progress(2))), Ok(4));
            running
        };
        let store = open(&dir, LIMITS);
        assert_eq!(block_on(store.load_job(running.id())).unwrap(), running);
        let events = block_on(store.events_since(running.session(), 0, 100)).unwrap();
        assert_eq!(
            events.iter().map(|e| e.seq).collect::<Vec<_>>(),
            [1, 2, 3, 4]
        );
        assert_eq!(events[0].kind, EventKind::JobCreated);
        let tail = block_on(store.events_since(running.session(), 3, 100)).unwrap();
        assert_eq!(tail.len(), 1);
        assert_eq!(
            block_on(store.events_since(running.session(), 0, 2))
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn a_stale_writer_conflicts_and_changes_nothing() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let created = job();
        block_on(store.create_job(&created)).unwrap();
        let queued = created.apply(Action::Enqueue).unwrap();
        let cancelled = created.apply(Action::Cancel).unwrap();
        block_on(store.commit(&queued, progress(0))).unwrap();
        assert_eq!(
            block_on(store.commit(&cancelled, progress(1))),
            Err(SessionError::Conflict)
        );
        assert_eq!(
            block_on(store.load_job(created.id())).unwrap().state(),
            JobState::Queued
        );
        let events = block_on(store.events_since(created.session(), 0, 100)).unwrap();
        assert_eq!(events.len(), 2, "no event for the refused write");
    }

    #[test]
    fn a_refused_event_leaves_job_and_log_unchanged() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let created = job();
        block_on(store.create_job(&created)).unwrap();
        let queued = created.apply(Action::Enqueue).unwrap();
        let too_long = EventKind::Progress {
            step: 0,
            detail: "x".repeat(MAX_DETAIL_BYTES + 1),
        };
        assert_eq!(
            block_on(store.commit(&queued, too_long)),
            Err(SessionError::DetailTooLong)
        );
        assert_eq!(
            block_on(store.load_job(created.id())).unwrap().state(),
            JobState::Created
        );
        assert_eq!(
            block_on(store.events_since(created.session(), 0, 100))
                .unwrap()
                .len(),
            1
        );
        // The sequence number was not consumed either.
        assert_eq!(block_on(store.commit(&queued, progress(0))), Ok(2));
    }

    #[test]
    fn a_job_must_be_new_to_be_created_and_known_to_be_committed() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let queued = job().apply(Action::Enqueue).unwrap();
        assert_eq!(
            block_on(store.create_job(&queued)),
            Err(SessionError::Conflict)
        );
        assert_eq!(
            block_on(store.commit(&queued, progress(0))),
            Err(SessionError::NotFound)
        );
        assert_eq!(
            block_on(store.load_job(&JobId::parse("nope").unwrap())),
            Err(SessionError::NotFound)
        );
        assert_eq!(
            block_on(store.events_since(&SessionId::parse("nope").unwrap(), 0, 1)),
            Err(SessionError::NotFound)
        );
    }

    #[test]
    fn the_newest_job_of_a_session_is_the_one_created_last() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let session = SessionId::parse("sess-1").unwrap();
        assert_eq!(
            block_on(store.newest_job(&session)),
            Err(SessionError::NotFound)
        );
        let new = |id: &str, session: &str| {
            Job::new(
                JobId::parse(id).unwrap(),
                SessionId::parse(session).unwrap(),
                JobKind::Training,
            )
        };
        for (id, of) in [("b", "sess-1"), ("a", "sess-1"), ("c", "other")] {
            block_on(store.create_job(&new(id, of))).unwrap();
        }
        assert_eq!(
            block_on(store.newest_job(&session)).unwrap(),
            new("a", "sess-1")
        );
        drop(store);
        let store = open(&dir, LIMITS);
        assert_eq!(
            block_on(store.newest_job(&session)).unwrap(),
            new("a", "sess-1")
        );
    }

    #[test]
    fn a_commit_cannot_move_a_job_to_another_session() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let created = job();
        block_on(store.create_job(&created)).unwrap();
        let moved = Job::new(
            created.id().clone(),
            SessionId::parse("other").unwrap(),
            JobKind::Training,
        )
        .apply(Action::Enqueue)
        .unwrap();
        assert_eq!(
            block_on(store.commit(&moved, progress(0))),
            Err(SessionError::Conflict)
        );
    }

    #[test]
    fn old_events_are_pruned_and_a_reconnect_gets_events_gone() {
        let dir = TempDir::new();
        let store = open(
            &dir,
            Limits {
                event_capacity: 3,
                ..LIMITS
            },
        );
        let created = job();
        block_on(store.create_job(&created)).unwrap();
        let mut current = created.apply(Action::Enqueue).unwrap();
        block_on(store.commit(&current, progress(0))).unwrap();
        for step in 1..4 {
            // A lease grant is a legal change that bumps the version.
            current = current
                .grant_lease(&WorkerId::parse("w1").unwrap(), step, 1)
                .unwrap();
            block_on(store.commit(&current, progress(step))).unwrap();
        }
        // Five events were written (1..=5); capacity 3 keeps 3, 4, 5.
        let session = created.session();
        assert_eq!(
            block_on(store.events_since(session, 0, 10)),
            Err(SessionError::EventsGone { oldest: 3 })
        );
        let kept = block_on(store.events_since(session, 2, 10)).unwrap();
        assert_eq!(kept.iter().map(|e| e.seq).collect::<Vec<_>>(), [3, 4, 5]);
    }

    #[test]
    fn open_refuses_zero_capacity_and_newer_schemas() {
        let dir = TempDir::new();
        assert_eq!(
            SqliteStore::open(
                &dir.path().join("a.sqlite"),
                &dir.path().join("art"),
                Limits {
                    event_capacity: 0,
                    ..LIMITS
                }
            )
            .err(),
            Some(SessionError::ZeroCapacity)
        );
        let db = dir.path().join("b.sqlite");
        {
            let conn = Connection::open(&db).unwrap();
            conn.pragma_update(None, "user_version", 99).unwrap();
        }
        assert_eq!(
            SqliteStore::open(&db, &dir.path().join("art"), LIMITS).err(),
            Some(SessionError::Storage)
        );
    }

    #[test]
    fn artifacts_round_trip_and_are_immutable() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let id = ArtifactId::parse("model-1").unwrap();
        let reference = block_on(store.put_artifact(&id, 1, b"weights")).unwrap();
        assert_eq!(reference.id, id);
        assert_eq!(reference.version, 1);
        assert_eq!(
            reference.content_hash,
            "9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"
        );
        assert_eq!(block_on(store.get_artifact(&id, 1)).unwrap(), b"weights");
        assert_eq!(
            block_on(store.put_artifact(&id, 1, b"weights")),
            Err(SessionError::AlreadyExists),
            "even the same bytes"
        );
        assert_eq!(
            block_on(store.put_artifact(&id, 1, b"other")),
            Err(SessionError::AlreadyExists)
        );
        assert!(block_on(store.put_artifact(&id, 2, b"weights")).is_ok());
        assert_eq!(
            block_on(store.get_artifact(&id, 3)),
            Err(SessionError::NotFound)
        );
    }

    fn artifact_files(root: &Path) -> usize {
        let Ok(shards) = fs::read_dir(root) else {
            return 0;
        };
        shards
            .map(|shard| fs::read_dir(shard.unwrap().path()).unwrap().count())
            .sum()
    }

    #[test]
    fn a_refused_put_adds_no_file() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let root = dir.path().join("art");
        let id = ArtifactId::parse("model-1").unwrap();
        block_on(store.put_artifact(&id, 1, b"weights")).unwrap();
        assert_eq!(artifact_files(&root), 1);
        for bytes in [&b"other"[..], b"weights", b"more"] {
            assert_eq!(
                block_on(store.put_artifact(&id, 1, bytes)),
                Err(SessionError::AlreadyExists)
            );
        }
        let over = vec![7_u8; 1025];
        assert_eq!(
            block_on(store.put_artifact(&id, 2, &over)),
            Err(SessionError::TooLarge)
        );
        assert_eq!(artifact_files(&root), 1, "nothing but the first file");
    }

    #[test]
    fn artifacts_over_the_limit_are_refused() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let id = ArtifactId::parse("big").unwrap();
        let at_limit = vec![7_u8; 1024];
        assert!(block_on(store.put_artifact(&id, 1, &at_limit)).is_ok());
        let over = vec![7_u8; 1025];
        assert_eq!(
            block_on(store.put_artifact(&id, 2, &over)),
            Err(SessionError::TooLarge)
        );
    }

    #[test]
    fn a_damaged_artifact_file_is_detected() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let id = ArtifactId::parse("m").unwrap();
        let reference = block_on(store.put_artifact(&id, 1, b"weights")).unwrap();
        let path = store.artifact_path(&reference.content_hash);
        fs::write(&path, b"weighTs").unwrap();
        assert_eq!(
            block_on(store.get_artifact(&id, 1)),
            Err(SessionError::Storage),
            "same length, different bytes"
        );
        fs::write(&path, b"weights and more").unwrap();
        assert_eq!(
            block_on(store.get_artifact(&id, 1)),
            Err(SessionError::Storage),
            "longer"
        );
        fs::remove_file(&path).unwrap();
        assert_eq!(
            block_on(store.get_artifact(&id, 1)),
            Err(SessionError::Storage),
            "missing file behind a row"
        );
    }

    #[test]
    fn artifact_ids_never_name_a_path() {
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        // Valid identifiers that look like path parts.
        for text in ["..", ".", "a..b"] {
            let id = ArtifactId::parse(text).unwrap();
            block_on(store.put_artifact(&id, 1, text.as_bytes())).unwrap();
            assert_eq!(
                block_on(store.get_artifact(&id, 1)).unwrap(),
                text.as_bytes()
            );
        }
        // Everything written is under the artifact root, as hash-named files.
        let root = dir.path().join("art");
        for shard in fs::read_dir(&root).unwrap() {
            let shard = shard.unwrap();
            assert_eq!(shard.file_name().len(), 2);
            for file in fs::read_dir(shard.path()).unwrap() {
                assert_eq!(file.unwrap().file_name().len(), 64);
            }
        }
        let outside: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| !n.starts_with("db.sqlite") && n != "art")
            .collect();
        assert!(outside.is_empty(), "{outside:?}");
    }

    #[cfg(unix)]
    #[test]
    fn the_database_and_artifact_directory_are_private_on_unix() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new();
        let store = open(&dir, LIMITS);
        let mode = |p: PathBuf| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(dir.path().join("db.sqlite")), 0o600);
        assert_eq!(mode(dir.path().join("art")), 0o700);
        // The write-ahead log and shared-memory files follow the database.
        for suffix in ["-wal", "-shm"] {
            let extra = dir.path().join(format!("db.sqlite{suffix}"));
            assert!(extra.exists(), "{suffix}");
            assert_eq!(mode(extra), 0o600, "{suffix}");
        }
        let id = ArtifactId::parse("m").unwrap();
        let reference = block_on(store.put_artifact(&id, 1, b"weights")).unwrap();
        let file = store.artifact_path(&reference.content_hash);
        assert_eq!(mode(file.clone()), 0o600);
        assert_eq!(mode(file.parent().unwrap().to_path_buf()), 0o700);
    }
}
