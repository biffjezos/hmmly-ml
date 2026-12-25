//! Thin Axum router for hmmly-ml: the common session, job and artifact
//! routes with fail-closed authentication, per-owner scoped ids and
//! request limits.
//!
//! This crate wires [`hmmly_ml_session`] traits to HTTP. It holds no model
//! code, no database and no token parser:
//!
//! - **Authentication is a seam.** The caller supplies an [`Authenticator`]
//!   that turns a bearer token into a [`Principal`] or refuses it. There is
//!   no anonymous mode and no default authenticator; [`router`] cannot be
//!   built without one. Only `GET /health` is public, and it says nothing
//!   but `ok`. [`require_bearer`] puts the same check on an application's
//!   own routes. [`read_router`] and [`artifact_router`] are the parts of
//!   [`router`] for an application that does the rest itself.
//! - **Ids are scoped per owner.** A user's session, job and artifact ids
//!   are stored under a prefix derived from their authenticated subject
//!   (see [`scope`]), so two users can use the same ids without meeting, no
//!   user can name another's resources, and there is no cross-owner
//!   existence signal: another owner's id is simply not found. The stores
//!   below are one global namespace and must never be exposed to callers
//!   except through this router.
//! - **Workers** are [`PrincipalKind::Service`] principals: they use only
//!   the `/v1/worker/...` routes, and their worker id is their
//!   authenticated subject, never a value from the request body. They name
//!   jobs by the `key` a job view shows its owner; how a worker learns it
//!   (queue, dispatcher) is the application's. Their artifact routes sit under
//!   the job and need its fencing token (`x-lease-token`): the server checks
//!   the lease, then uses the job owner's id prefix taken from the job itself,
//!   so a worker can touch only what its leased job's owner owns.
//! - **No capability leaks.** Job views never carry the lease or its fencing
//!   token; only the worker that was granted a lease sees its token.
//! - **Fail closed.** A bad [`Config`] is an error, not a default. Request
//!   bodies are capped, artifact uploads by the store's own limit and
//!   streamed to it. There is no CORS: a bearer token must not live in
//!   a web page, so browser apps reach this API through their own backend.
//!
//! Not here: rate limits, quotas and concurrent-job limits (put them in
//! front, at the reverse proxy or in an extra layer), TLS, and token
//! validation (that is the [`Authenticator`] the application provides).
//! The stores may block briefly inside their async methods; run the server on
//! a multi-threaded runtime.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::Json;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::header::{AUTHORIZATION, CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use futures_util::{StreamExt, stream};
use hmmly_ml_artifact::content_hash;
use hmmly_ml_session::{
    Action, ArtifactEntry, ArtifactId, ArtifactStore, EventKind, Job, JobId, JobKind, JobState,
    SessionError, SessionId, SessionStore, WorkerId,
};
use serde::{Deserialize, Serialize};
use std::io::Read;

/// The header a worker sends its fencing token in on artifact routes.
pub const LEASE_TOKEN: HeaderName = HeaderName::from_static("x-lease-token");

/// The longest bearer token accepted, in bytes.
pub const MAX_TOKEN_BYTES: usize = 4096;

/// Who is calling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrincipalKind {
    /// A person's session: may use the `/v1/...` routes on what they own.
    User,
    /// A worker or another service: may use only the `/v1/worker/...`
    /// routes. Its subject is its worker id.
    Service,
}

/// An authenticated caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Principal {
    /// The authenticated subject: the owner text for users, the worker id
    /// for services.
    pub subject: String,
    /// What kind of caller this is.
    pub kind: PrincipalKind,
}

/// Turns a bearer token into a principal. The application implements this
/// on top of its token library; refusing is `None` and says nothing more.
#[async_trait]
pub trait Authenticator: Send + Sync {
    /// The principal for `bearer`, or `None` if the token is not valid.
    async fn authenticate(&self, bearer: &str) -> Option<Principal>;
}

/// The clock, in milliseconds since the Unix epoch.
pub trait Clock: Send + Sync {
    /// The current time.
    fn now_ms(&self) -> u64;
}

/// The system clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Server settings. There is no `Default`: every limit is a decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// The largest request body in bytes. Artifact uploads are not bound by
    /// this but by the artifact store's limit.
    pub max_body_bytes: usize,
    /// The most events one events request returns.
    pub max_events_per_request: usize,
}

/// A refused [`Config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// A limit is zero.
    ZeroLimit,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroLimit => write!(f, "a limit must be at least 1"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    /// Checks the settings.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.max_body_bytes == 0 || self.max_events_per_request == 0 {
            return Err(ConfigError::ZeroLimit);
        }
        Ok(())
    }
}

/// What the server runs on.
#[derive(Clone)]
pub struct Services {
    /// Jobs and events.
    pub sessions: Arc<dyn SessionStore>,
    /// Artifact bytes.
    pub artifacts: Arc<dyn ArtifactStore>,
    /// Token validation.
    pub auth: Arc<dyn Authenticator>,
    /// Time.
    pub clock: Arc<dyn Clock>,
}

/// The longest subject accepted, in bytes.
pub const MAX_SUBJECT_BYTES: usize = 256;

fn valid_subject(subject: &str) -> bool {
    !subject.is_empty()
        && subject.len() <= MAX_SUBJECT_BYTES
        && !subject.chars().any(char::is_control)
}

/// The stored form of a user's id: a prefix derived from the subject, a
/// colon and the id as the user wrote it. Different subjects never share
/// an id, and the id is still checked as an ordinary identifier (so a long
/// one is refused).
#[must_use]
pub fn scope(subject: &str, id: &str) -> String {
    format!("{}:{id}", &content_hash(subject.as_bytes())[..32])
}

/// The id as the user wrote it, from its stored form.
fn unscope(stored: &str) -> &str {
    stored.split_once(':').map_or(stored, |(_, id)| id)
}

#[derive(Clone)]
struct AppState {
    services: Services,
    config: Arc<Config>,
}

/// An error response from this crate's own checks: a status and a fixed
/// code, never internal detail. (Axum's own rejections of malformed JSON,
/// paths or queries keep Axum's plain-text bodies.)
struct ApiError {
    status: StatusCode,
    code: &'static str,
    oldest: Option<u64>,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str) -> Self {
        Self {
            status,
            code,
            oldest: None,
        }
    }

    fn forbidden() -> Self {
        Self::new(StatusCode::FORBIDDEN, "forbidden")
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    oldest: Option<u64>,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorBody {
                error: self.code,
                oldest: self.oldest,
            }),
        )
            .into_response()
    }
}

impl From<SessionError> for ApiError {
    fn from(error: SessionError) -> Self {
        use SessionError as E;
        let (status, code) = match error {
            E::InvalidId => (StatusCode::BAD_REQUEST, "invalid_id"),
            E::InvalidTtl => (StatusCode::BAD_REQUEST, "invalid_ttl"),
            E::DetailTooLong => (StatusCode::BAD_REQUEST, "detail_too_long"),
            E::IllegalTransition { .. } | E::JobTerminal => {
                (StatusCode::CONFLICT, "illegal_transition")
            }
            E::LeaseHeld => (StatusCode::CONFLICT, "lease_held"),
            E::NotLeaseHolder | E::LeaseExpired => (StatusCode::CONFLICT, "lease_lost"),
            E::AlreadyExists => (StatusCode::CONFLICT, "already_exists"),
            E::Conflict => (StatusCode::CONFLICT, "conflict"),
            E::NotFound => (StatusCode::NOT_FOUND, "not_found"),
            E::TooLarge => (StatusCode::PAYLOAD_TOO_LARGE, "too_large"),
            E::EventsGone { oldest } => {
                return Self {
                    status: StatusCode::GONE,
                    code: "events_gone",
                    oldest: Some(oldest),
                };
            }
            E::ZeroCapacity | E::Storage => (StatusCode::INTERNAL_SERVER_ERROR, "internal"),
        };
        Self::new(status, code)
    }
}

type ApiResult<T> = Result<T, ApiError>;

fn id_error<T>(_: T) -> ApiError {
    ApiError::new(StatusCode::BAD_REQUEST, "invalid_id")
}

/// A job as the API shows it to its owner: no lease and no fencing token.
/// `key` is the stored id that worker routes use.
#[derive(Debug, Serialize)]
struct JobView {
    id: String,
    session: String,
    kind: JobKind,
    state: JobState,
    version: u64,
    key: String,
}

impl JobView {
    fn of(job: &Job) -> Self {
        Self {
            id: unscope(job.id().as_str()).to_owned(),
            session: unscope(job.session().as_str()).to_owned(),
            kind: job.kind(),
            state: job.state(),
            version: job.version(),
            key: job.id().as_str().to_owned(),
        }
    }
}

fn state(services: Services, config: Config) -> Result<AppState, ConfigError> {
    config.validate()?;
    Ok(AppState {
        services,
        config: Arc::new(config),
    })
}

fn read_routes() -> Router<AppState> {
    Router::new()
        .route("/v1/sessions/{session}/events", get(list_events))
        .route("/v1/jobs/{job}", get(get_job))
}

/// The part of [`router`] that changes nothing, for an application that
/// creates and drives jobs itself: a user's `GET /v1/jobs/{job}` and
/// `GET /v1/sessions/{session}/events`, authenticated and scoped as there.
/// Fails if the configuration is not valid.
pub fn read_router(services: Services, config: Config) -> Result<Router, ConfigError> {
    let state = state(services, config)?;
    let protected = require_bearer(read_routes(), state.services.auth.clone());
    Ok(protected
        .layer(middleware::from_fn(safety_headers))
        .with_state(state))
}

/// The artifact routes that take no upload, each for a user and scoped to
/// the subject. [`router`] adds the uploads and the workers' routes.
fn artifact_routes() -> Router<AppState> {
    Router::new()
        .route("/v1/artifacts", get(list_artifacts))
        .route(
            "/v1/artifacts/{id}",
            get(latest_artifact).delete(delete_artifact),
        )
        .route("/v1/artifacts/{id}/{version}", get(get_artifact))
}

/// The part of [`router`] that lists, reads and deletes a user's artifacts,
/// for an application that writes them itself, after checking them:
/// `GET /v1/artifacts`, `GET /v1/artifacts/{id}`,
/// `GET /v1/artifacts/{id}/{version}` and `DELETE /v1/artifacts/{id}`,
/// authenticated and scoped as there. Fails if the configuration is not
/// valid.
pub fn artifact_router(services: Services, config: Config) -> Result<Router, ConfigError> {
    let state = state(services, config)?;
    let protected = require_bearer(artifact_routes(), state.services.auth.clone());
    Ok(protected
        .layer(middleware::from_fn(safety_headers))
        .with_state(state))
}

/// Builds the router. Fails if the configuration is not valid.
pub fn router(services: Services, config: Config) -> Result<Router, ConfigError> {
    let state = state(services, config)?;
    let protected = read_routes()
        .route("/v1/sessions/{session}/jobs", post(create_job))
        .route("/v1/jobs/{job}/actions", post(job_action))
        .route("/v1/worker/jobs/{job}/lease", post(worker_lease))
        .route("/v1/worker/jobs/{job}/actions", post(worker_action))
        .route("/v1/worker/jobs/{job}/progress", post(worker_progress))
        .merge(artifact_routes())
        .route("/v1/artifacts/{id}/{version}", put(put_artifact))
        .route(
            "/v1/worker/jobs/{job}/artifacts/{id}/{version}",
            put(worker_put_artifact).get(worker_get_artifact),
        )
        .layer(DefaultBodyLimit::max(state.config.max_body_bytes));
    let protected = require_bearer(protected, state.services.auth.clone());
    Ok(Router::new()
        .route("/health", get(|| async { "ok" }))
        .merge(protected)
        .layer(middleware::from_fn(safety_headers))
        .with_state(state))
}

/// The token of the request's one `Authorization: Bearer ...` header: printable
/// ASCII without spaces, at most [`MAX_TOKEN_BYTES`]. Anything else, two such
/// headers included, is `None`.
#[must_use]
pub fn bearer(headers: &HeaderMap) -> Option<&str> {
    let mut values = headers.get_all(AUTHORIZATION).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let token = value.to_str().ok()?.strip_prefix("Bearer ")?;
    let ok = !token.is_empty()
        && token.len() <= MAX_TOKEN_BYTES
        && token.bytes().all(|b| b.is_ascii_graphic());
    ok.then_some(token)
}

/// Puts this crate's authentication in front of every route of `routes`, the
/// application's own as well as [`router`]'s: without a [`bearer`] token that
/// `auth` accepts the answer is 401, and with one the handler finds the
/// [`Principal`] in the request's extensions. It decides who is calling, not
/// what they may do: each handler checks [`Principal::kind`] and ownership.
pub fn require_bearer<S>(routes: Router<S>, auth: Arc<dyn Authenticator>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    routes.layer(middleware::from_fn_with_state(auth, authenticate))
}

async fn authenticate(
    State(auth): State<Arc<dyn Authenticator>>,
    mut request: Request,
    next: Next,
) -> Response {
    let unauthorized = || ApiError::new(StatusCode::UNAUTHORIZED, "unauthorized").into_response();
    let Some(token) = bearer(request.headers()) else {
        return unauthorized();
    };
    let Some(principal) = auth.authenticate(token).await else {
        return unauthorized();
    };
    if !valid_subject(&principal.subject) {
        return unauthorized();
    }
    request.extensions_mut().insert(principal);
    next.run(request).await
}

async fn safety_headers(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

/// Requires a user and returns the subject.
fn user(principal: &Principal) -> ApiResult<&str> {
    if principal.kind == PrincipalKind::User {
        Ok(&principal.subject)
    } else {
        Err(ApiError::forbidden())
    }
}

/// Requires a service and returns its worker id (its subject).
fn worker(principal: &Principal) -> ApiResult<WorkerId> {
    if principal.kind != PrincipalKind::Service {
        return Err(ApiError::forbidden());
    }
    WorkerId::parse(&principal.subject).map_err(|_| ApiError::forbidden())
}

/// The caller's own job: the id is scoped to the subject before it is
/// looked up, so another owner's job cannot be named.
async fn load_owned_job(state: &AppState, subject: &str, job: &str) -> ApiResult<Job> {
    let id = JobId::parse(&scope(subject, job)).map_err(id_error)?;
    Ok(state.services.sessions.load_job(&id).await?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateJob {
    job_id: String,
    kind: JobKind,
}

#[derive(Serialize)]
struct Created {
    job: JobView,
    event_seq: u64,
}

async fn create_job(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(session): Path<String>,
    Json(body): Json<CreateJob>,
) -> ApiResult<(StatusCode, Json<Created>)> {
    let subject = user(&principal)?;
    let session = SessionId::parse(&scope(subject, &session)).map_err(id_error)?;
    let job_id = JobId::parse(&scope(subject, &body.job_id)).map_err(id_error)?;
    let job = Job::new(job_id, session, body.kind);
    let event_seq = state.services.sessions.create_job(&job).await?;
    Ok((
        StatusCode::CREATED,
        Json(Created {
            job: JobView::of(&job),
            event_seq,
        }),
    ))
}

async fn get_job(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(job): Path<String>,
) -> ApiResult<Json<JobView>> {
    let job = load_owned_job(&state, user(&principal)?, &job).await?;
    Ok(Json(JobView::of(&job)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionBody {
    action: Action,
}

async fn state_change(state: &AppState, before: &Job, after: &Job) -> ApiResult<Json<JobView>> {
    state
        .services
        .sessions
        .commit(
            after,
            EventKind::StateChanged {
                from: before.state(),
                to: after.state(),
            },
        )
        .await?;
    Ok(Json(JobView::of(after)))
}

async fn job_action(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(job): Path<String>,
    Json(body): Json<ActionBody>,
) -> ApiResult<Json<JobView>> {
    let before = load_owned_job(&state, user(&principal)?, &job).await?;
    if body.action.needs_lease() {
        return Err(ApiError::new(StatusCode::FORBIDDEN, "worker_only"));
    }
    let after = before.apply(body.action)?;
    state_change(&state, &before, &after).await
}

#[derive(Deserialize)]
struct EventsQuery {
    after: Option<u64>,
    limit: Option<usize>,
}

#[derive(Serialize)]
struct EventView {
    seq: u64,
    job: String,
    kind: EventKind,
}

#[derive(Serialize)]
struct Events {
    events: Vec<EventView>,
    next_after: u64,
}

async fn list_events(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(session): Path<String>,
    Query(query): Query<EventsQuery>,
) -> ApiResult<Json<Events>> {
    let subject = user(&principal)?;
    let session = SessionId::parse(&scope(subject, &session)).map_err(id_error)?;
    let after = query.after.unwrap_or(0);
    let limit = query
        .limit
        .unwrap_or(state.config.max_events_per_request)
        .min(state.config.max_events_per_request);
    let events = state
        .services
        .sessions
        .events_since(&session, after, limit)
        .await?;
    let next_after = events.last().map_or(after, |event| event.seq);
    let events = events
        .into_iter()
        .map(|event| EventView {
            seq: event.seq,
            job: unscope(event.job.as_str()).to_owned(),
            kind: event.kind,
        })
        .collect();
    Ok(Json(Events { events, next_after }))
}

/// A job a service may act on: any job, found by id.
async fn load_job_for_worker(state: &AppState, job: &str) -> ApiResult<Job> {
    let id = JobId::parse(job).map_err(id_error)?;
    Ok(state.services.sessions.load_job(&id).await?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeaseBody {
    ttl_ms: u64,
}

#[derive(Serialize)]
struct LeaseGrant {
    token: u64,
    expires_at_ms: u64,
}

async fn worker_lease(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(job): Path<String>,
    Json(body): Json<LeaseBody>,
) -> ApiResult<Json<LeaseGrant>> {
    let worker = worker(&principal)?;
    let before = load_job_for_worker(&state, &job).await?;
    // Only work that is waiting (or running, for a takeover) takes a lease:
    // a worker cannot sit on a job that was never queued.
    if !matches!(before.state(), JobState::Queued | JobState::Running) {
        return Err(ApiError::new(StatusCode::CONFLICT, "illegal_transition"));
    }
    let after = before.grant_lease(&worker, state.services.clock.now_ms(), body.ttl_ms)?;
    state
        .services
        .sessions
        .commit(&after, EventKind::LeaseGranted { worker })
        .await?;
    let lease = after.lease().ok_or(SessionError::Storage)?;
    Ok(Json(LeaseGrant {
        token: lease.token,
        expires_at_ms: lease.expires_at_ms,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerActionBody {
    token: u64,
    action: Action,
}

async fn worker_action(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(job): Path<String>,
    Json(body): Json<WorkerActionBody>,
) -> ApiResult<Json<JobView>> {
    let worker = worker(&principal)?;
    let before = load_job_for_worker(&state, &job).await?;
    let after = before.apply_as_worker(
        body.action,
        &worker,
        body.token,
        state.services.clock.now_ms(),
    )?;
    state_change(&state, &before, &after).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProgressBody {
    token: u64,
    ttl_ms: u64,
    step: u64,
    detail: String,
}

async fn worker_progress(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(job): Path<String>,
    Json(body): Json<ProgressBody>,
) -> ApiResult<Json<JobView>> {
    let worker = worker(&principal)?;
    let before = load_job_for_worker(&state, &job).await?;
    let after = before.renew_lease(
        &worker,
        body.token,
        state.services.clock.now_ms(),
        body.ttl_ms,
    )?;
    state
        .services
        .sessions
        .commit(
            &after,
            EventKind::Progress {
                step: body.step,
                detail: body.detail,
            },
        )
        .await?;
    Ok(Json(JobView::of(&after)))
}

/// The stored artifact id of a user: scoped to the subject.
fn user_artifact_key(principal: &Principal, id: &str) -> ApiResult<ArtifactId> {
    ArtifactId::parse(&scope(user(principal)?, id)).map_err(id_error)
}

/// The stored artifact id of a worker: the prefix comes from the job's own
/// stored id, never from the caller, and only after the worker's lease on
/// that job is checked. An id with a colon still stays under the prefix.
async fn worker_artifact_key(
    state: &AppState,
    principal: &Principal,
    headers: &HeaderMap,
    job: &str,
    id: &str,
) -> ApiResult<ArtifactId> {
    let worker = worker(principal)?;
    let token = headers
        .get(LEASE_TOKEN)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .ok_or_else(|| ApiError::new(StatusCode::BAD_REQUEST, "invalid_token"))?;
    let job = load_job_for_worker(state, job).await?;
    job.authorize(&worker, token, state.services.clock.now_ms())?;
    let (prefix, _) = job
        .id()
        .as_str()
        .split_once(':')
        .ok_or(SessionError::Storage)?;
    ArtifactId::parse(&format!("{prefix}:{id}")).map_err(id_error)
}

#[derive(Serialize)]
struct ArtifactView {
    id: String,
    version: u32,
    content_hash: String,
}

/// How much of a download is read at a time.
const CHUNK_BYTES: usize = 1 << 20;

/// Runs a storage call on a thread that may block.
async fn blocking<T: Send + 'static>(
    call: impl FnOnce() -> Result<T, SessionError> + Send + 'static,
) -> Result<T, SessionError> {
    tokio::task::spawn_blocking(call)
        .await
        .unwrap_or(Err(SessionError::Storage))
}

/// Writes the request body into the store as it arrives. A blocking thread
/// is held only while the store works, never while the client is awaited, so
/// that slow uploads cannot stall other storage calls.
async fn store_artifact(
    state: &AppState,
    key: ArtifactId,
    id: String,
    version: u32,
    headers: &HeaderMap,
    body: Body,
) -> ApiResult<(StatusCode, Json<ArtifactView>)> {
    let artifacts = state.services.artifacts.clone();
    // A declared size over the limit is refused before reading; the store
    // counts what really arrives.
    let declared = headers
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    if declared.is_some_and(|size| size > artifacts.max_bytes()) {
        return Err(SessionError::TooLarge.into());
    }
    let mut writer = blocking(move || artifacts.begin(&key, version)).await?;
    // Leaving early drops the writer, which stores nothing.
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| ApiError::new(StatusCode::BAD_REQUEST, "incomplete_body"))?;
        writer = blocking(move || writer.write(&chunk).map(|()| writer)).await?;
    }
    let reference = blocking(move || writer.commit()).await?;
    Ok((
        StatusCode::CREATED,
        Json(ArtifactView {
            id,
            version,
            content_hash: reference.content_hash,
        }),
    ))
}

/// Streams a stored artifact. Damaged content ends the response early, short
/// of its `Content-Length`.
async fn fetch_artifact(state: &AppState, key: ArtifactId, version: u32) -> ApiResult<Response> {
    let artifacts = state.services.artifacts.clone();
    let content = blocking(move || artifacts.open(&key, version)).await?;
    let chunks = stream::try_unfold(content.reader, |mut reader| async move {
        let (chunk, reader) = blocking(move || {
            let mut chunk = Vec::new();
            (&mut reader)
                .take(CHUNK_BYTES as u64)
                .read_to_end(&mut chunk)
                .map_err(|_| SessionError::Storage)?;
            Ok((chunk, reader))
        })
        .await?;
        Ok::<_, SessionError>((!chunk.is_empty()).then(|| (Bytes::from(chunk), reader)))
    });
    Ok((
        [
            (
                CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            ),
            (CONTENT_LENGTH, HeaderValue::from(content.size)),
        ],
        Body::from_stream(chunks),
    )
        .into_response())
}

#[derive(Serialize)]
struct ListedArtifact {
    id: String,
    version: u32,
    size: u64,
    content_hash: String,
}

impl From<ArtifactEntry> for ListedArtifact {
    /// A stored entry under the id its owner wrote.
    fn from(entry: ArtifactEntry) -> Self {
        Self {
            id: unscope(entry.reference.id.as_str()).to_owned(),
            version: entry.reference.version,
            size: entry.size,
            content_hash: entry.reference.content_hash,
        }
    }
}

#[derive(Serialize)]
struct Artifacts {
    artifacts: Vec<ListedArtifact>,
}

/// The user's own artifacts, those their workers wrote included.
async fn list_artifacts(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
) -> ApiResult<Json<Artifacts>> {
    let prefix = scope(user(&principal)?, "");
    let store = state.services.artifacts.clone();
    let artifacts = blocking(move || store.list(&prefix))
        .await?
        .into_iter()
        .map(ListedArtifact::from)
        .collect();
    Ok(Json(Artifacts { artifacts }))
}

/// The highest version of one of the user's artifacts.
async fn latest_artifact(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(id): Path<String>,
) -> ApiResult<Json<ListedArtifact>> {
    let key = user_artifact_key(&principal, &id)?;
    let store = state.services.artifacts.clone();
    let entry = blocking(move || store.latest(&key)).await?;
    Ok(Json(entry.into()))
}

async fn delete_artifact(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    let key = user_artifact_key(&principal, &id)?;
    let store = state.services.artifacts.clone();
    blocking(move || store.delete(&key)).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn put_artifact(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    headers: HeaderMap,
    Path((id, version)): Path<(String, u32)>,
    body: Body,
) -> ApiResult<(StatusCode, Json<ArtifactView>)> {
    let key = user_artifact_key(&principal, &id)?;
    store_artifact(&state, key, id, version, &headers, body).await
}

async fn get_artifact(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    Path((id, version)): Path<(String, u32)>,
) -> ApiResult<Response> {
    let key = user_artifact_key(&principal, &id)?;
    fetch_artifact(&state, key, version).await
}

async fn worker_put_artifact(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    headers: HeaderMap,
    Path((job, id, version)): Path<(String, String, u32)>,
    body: Body,
) -> ApiResult<(StatusCode, Json<ArtifactView>)> {
    let key = worker_artifact_key(&state, &principal, &headers, &job, &id).await?;
    store_artifact(&state, key, id, version, &headers, body).await
}

async fn worker_get_artifact(
    State(state): State<AppState>,
    axum::Extension(principal): axum::Extension<Principal>,
    headers: HeaderMap,
    Path((job, id, version)): Path<(String, String, u32)>,
) -> ApiResult<Response> {
    let key = worker_artifact_key(&state, &principal, &headers, &job, &id).await?;
    fetch_artifact(&state, key, version).await
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use hmmly_ml_artifact::content_hash;
    use hmmly_ml_session::{ArtifactContent, ArtifactRef, ArtifactWriter, MemoryStore};
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;

    struct FakeAuth(HashMap<&'static str, Principal>);

    #[async_trait]
    impl Authenticator for FakeAuth {
        async fn authenticate(&self, bearer: &str) -> Option<Principal> {
            self.0.get(bearer).cloned()
        }
    }

    struct FakeClock(AtomicU64);

    impl Clock for FakeClock {
        fn now_ms(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    /// Artifacts by stored id and version.
    type Items = Arc<std::sync::Mutex<HashMap<(String, u32), Vec<u8>>>>;

    /// An in-memory artifact store with a size limit, for the tests.
    struct TestArtifacts {
        limit: usize,
        items: Items,
    }

    struct TestWriter {
        limit: usize,
        items: Items,
        id: ArtifactId,
        version: u32,
        bytes: Vec<u8>,
    }

    impl ArtifactWriter for TestWriter {
        fn write(&mut self, chunk: &[u8]) -> Result<(), SessionError> {
            if self.bytes.len() + chunk.len() > self.limit {
                return Err(SessionError::TooLarge);
            }
            self.bytes.extend_from_slice(chunk);
            Ok(())
        }

        fn commit(self: Box<Self>) -> Result<ArtifactRef, SessionError> {
            let mut items = self.items.lock().unwrap();
            let key = (self.id.as_str().to_owned(), self.version);
            if items.contains_key(&key) {
                return Err(SessionError::AlreadyExists);
            }
            let content_hash = content_hash(&self.bytes);
            items.insert(key, self.bytes);
            Ok(ArtifactRef {
                id: self.id,
                version: self.version,
                content_hash,
            })
        }
    }

    impl ArtifactStore for TestArtifacts {
        fn max_bytes(&self) -> u64 {
            u64::try_from(self.limit).unwrap()
        }

        fn begin(
            &self,
            id: &ArtifactId,
            version: u32,
        ) -> Result<Box<dyn ArtifactWriter>, SessionError> {
            Ok(Box::new(TestWriter {
                limit: self.limit,
                items: Arc::clone(&self.items),
                id: id.clone(),
                version,
                bytes: Vec::new(),
            }))
        }

        fn list(&self, prefix: &str) -> Result<Vec<ArtifactEntry>, SessionError> {
            let items = self.items.lock().unwrap();
            let mut entries: Vec<_> = items
                .iter()
                .filter(|((id, _), _)| id.starts_with(prefix))
                .map(|((id, version), bytes)| ArtifactEntry {
                    reference: ArtifactRef {
                        id: ArtifactId::parse(id).unwrap(),
                        version: *version,
                        content_hash: content_hash(bytes),
                    },
                    size: u64::try_from(bytes.len()).unwrap(),
                })
                .collect();
            entries.sort_by(|a, b| {
                let key =
                    |e: &ArtifactEntry| (e.reference.id.as_str().to_owned(), e.reference.version);
                key(a).cmp(&key(b))
            });
            Ok(entries)
        }

        fn latest(&self, id: &ArtifactId) -> Result<ArtifactEntry, SessionError> {
            self.list(id.as_str())?
                .into_iter()
                .rfind(|entry| entry.reference.id == *id)
                .ok_or(SessionError::NotFound)
        }

        fn delete_version(&self, id: &ArtifactId, version: u32) -> Result<(), SessionError> {
            let key = (id.as_str().to_owned(), version);
            let removed = self.items.lock().unwrap().remove(&key);
            removed.map(|_| ()).ok_or(SessionError::NotFound)
        }

        fn delete(&self, id: &ArtifactId) -> Result<(), SessionError> {
            let mut items = self.items.lock().unwrap();
            let before = items.len();
            items.retain(|(stored, _), _| stored != id.as_str());
            if items.len() == before {
                return Err(SessionError::NotFound);
            }
            Ok(())
        }

        fn open(&self, id: &ArtifactId, version: u32) -> Result<ArtifactContent, SessionError> {
            let bytes = self
                .items
                .lock()
                .unwrap()
                .get(&(id.as_str().to_owned(), version))
                .cloned()
                .ok_or(SessionError::NotFound)?;
            Ok(ArtifactContent {
                size: u64::try_from(bytes.len()).unwrap(),
                content_hash: content_hash(&bytes),
                reader: Box::new(std::io::Cursor::new(bytes)),
            })
        }
    }

    struct Harness {
        router: Router,
        clock: Arc<FakeClock>,
    }

    fn principal(subject: &str, kind: PrincipalKind) -> Principal {
        Principal {
            subject: subject.to_owned(),
            kind,
        }
    }

    fn harness_with(event_capacity: usize, max_body_bytes: usize, max_artifact: u64) -> Harness {
        let store = Arc::new(MemoryStore::new(event_capacity).unwrap());
        let artifacts = Arc::new(TestArtifacts {
            limit: usize::try_from(max_artifact).unwrap(),
            items: Items::default(),
        });
        let clock = Arc::new(FakeClock(AtomicU64::new(1_000)));
        let tokens = HashMap::from([
            ("alice-token", principal("alice", PrincipalKind::User)),
            ("bob-token", principal("bob", PrincipalKind::User)),
            ("w1-token", principal("w1", PrincipalKind::Service)),
            ("w2-token", principal("w2", PrincipalKind::Service)),
            ("bad-subject", principal("", PrincipalKind::User)),
        ]);
        let services = Services {
            sessions: store,
            artifacts,
            auth: Arc::new(FakeAuth(tokens)),
            clock: clock.clone(),
        };
        let router = router(
            services,
            Config {
                max_body_bytes,
                max_events_per_request: 50,
            },
        )
        .unwrap();
        Harness { router, clock }
    }

    fn harness() -> Harness {
        harness_with(100, 4096, 2048)
    }

    struct Reply {
        status: StatusCode,
        headers: HeaderMap,
        body: Vec<u8>,
    }

    impl Reply {
        fn json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap_or(Value::Null)
        }

        fn code(&self) -> String {
            self.json()["error"].as_str().unwrap_or("").to_owned()
        }
    }

    async fn send(h: &Harness, request: HttpRequest<Body>) -> Reply {
        let response = h.router.clone().oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = axum::body::to_bytes(body, 1 << 20).await.unwrap().to_vec();
        Reply {
            status: parts.status,
            headers: parts.headers,
            body,
        }
    }

    async fn call(h: &Harness, method: &str, uri: &str, token: &str, body: Option<Value>) -> Reply {
        let mut builder = HttpRequest::builder().method(method).uri(uri);
        if !token.is_empty() {
            builder = builder.header(AUTHORIZATION, format!("Bearer {token}"));
        }
        let request = match body {
            Some(value) => builder
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(value.to_string())),
            None => builder.body(Body::empty()),
        };
        send(h, request.unwrap()).await
    }

    async fn upload(h: &Harness, uri: &str, token: &str, bytes: Vec<u8>) -> Reply {
        let request = HttpRequest::builder()
            .method("PUT")
            .uri(uri)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .body(Body::from(bytes))
            .unwrap();
        send(h, request).await
    }

    #[tokio::test]
    async fn artifacts_stream_past_the_body_limit_and_keep_their_own() {
        // JSON bodies up to 64 bytes, artifacts up to 3 MiB.
        let h = harness_with(10, 64, 3 << 20);
        let bytes: Vec<u8> = (0..=250).cycle().take((2 << 20) + 5).collect();
        let up = upload(&h, "/v1/artifacts/big/1", "alice-token", bytes.clone()).await;
        assert_eq!(up.status, StatusCode::CREATED);
        let request = HttpRequest::builder()
            .uri("/v1/artifacts/big/1")
            .header(AUTHORIZATION, "Bearer alice-token")
            .body(Body::empty())
            .unwrap();
        let got = h.router.clone().oneshot(request).await.unwrap();
        assert_eq!(
            got.headers().get(CONTENT_LENGTH).unwrap(),
            &bytes.len().to_string()
        );
        let got = axum::body::to_bytes(got.into_body(), 3 << 20).await;
        assert_eq!(got.unwrap(), bytes);

        // Sent in pieces with no declared size, the limit still holds; a
        // body that breaks off stores nothing.
        let pieces = |last: Result<Vec<u8>, std::io::Error>| {
            let request = HttpRequest::builder()
                .method("PUT")
                .uri("/v1/artifacts/pieces/1")
                .header(AUTHORIZATION, "Bearer alice-token");
            let chunks = [Ok(vec![0; 2 << 20]), last];
            request
                .body(Body::from_stream(stream::iter(chunks)))
                .unwrap()
        };
        let over = send(&h, pieces(Ok(vec![0; 2 << 20]))).await;
        assert_eq!(
            (over.status, over.code()),
            (StatusCode::PAYLOAD_TOO_LARGE, "too_large".to_owned())
        );
        let broken = send(&h, pieces(Err(std::io::Error::other("gone")))).await;
        assert_eq!(
            (broken.status, broken.code()),
            (StatusCode::BAD_REQUEST, "incomplete_body".to_owned())
        );
        let missing = call(&h, "GET", "/v1/artifacts/pieces/1", "alice-token", None).await;
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn a_stalled_upload_holds_no_blocking_thread() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let h = harness();
            // A body that sends one chunk and then nothing, and says when
            // the server has come to wait for more.
            let (waiting, stalled) = tokio::sync::oneshot::channel();
            let body = stream::iter([Ok::<_, std::io::Error>(vec![0; 8])]).chain(stream::once(
                async move {
                    waiting.send(()).unwrap();
                    std::future::pending().await
                },
            ));
            let request = HttpRequest::builder()
                .method("PUT")
                .uri("/v1/artifacts/slow/1")
                .header(AUTHORIZATION, "Bearer alice-token")
                .body(Body::from_stream(body))
                .unwrap();
            let upload = tokio::spawn(h.router.clone().oneshot(request));
            stalled.await.unwrap();
            let list = call(&h, "GET", "/v1/artifacts", "bob-token", None);
            let list = tokio::time::timeout(std::time::Duration::from_secs(5), list).await;
            assert_eq!(list.expect("storage is stalled").status, StatusCode::OK);
            upload.abort();
        });
    }

    #[tokio::test]
    async fn listing_and_deleting_never_reach_another_owner() {
        let h = harness();
        for (who, id, bytes) in [
            ("alice-token", "model", &b"weights"[..]),
            ("alice-token", "other", b"o"),
            ("bob-token", "model", b"bobs"),
        ] {
            let up = upload(&h, &format!("/v1/artifacts/{id}/1"), who, bytes.to_vec()).await;
            assert_eq!(up.status, StatusCode::CREATED);
        }
        let list = call(&h, "GET", "/v1/artifacts", "alice-token", None).await;
        assert_eq!(
            list.json(),
            json!({"artifacts": [
                {"id": "model", "version": 1, "size": 7,
                 "content_hash": content_hash(b"weights")},
                {"id": "other", "version": 1, "size": 1,
                 "content_hash": content_hash(b"o")},
            ]})
        );

        let newer = upload(&h, "/v1/artifacts/model/2", "alice-token", b"w2".to_vec()).await;
        assert_eq!(newer.status, StatusCode::CREATED);
        let latest = call(&h, "GET", "/v1/artifacts/model", "alice-token", None).await;
        assert_eq!(
            latest.json(),
            json!({"id": "model", "version": 2, "size": 2,
                   "content_hash": content_hash(b"w2")})
        );
        // Not by a prefix of the id.
        let prefix = call(&h, "GET", "/v1/artifacts/mod", "alice-token", None).await;
        assert_eq!(prefix.status, StatusCode::NOT_FOUND);

        // Bob has no "other", and cannot name Alice's by its stored id.
        let stored = scope("alice", "other");
        for id in ["other", &stored] {
            let uri = format!("/v1/artifacts/{id}");
            for method in ["GET", "DELETE"] {
                let gone = call(&h, method, &uri, "bob-token", None).await;
                assert_eq!(gone.status, StatusCode::NOT_FOUND);
            }
        }
        let gone = call(&h, "DELETE", "/v1/artifacts/model", "bob-token", None).await;
        assert_eq!(gone.status, StatusCode::NO_CONTENT);
        let mine = call(&h, "GET", "/v1/artifacts/model/1", "alice-token", None).await;
        assert_eq!(mine.body, b"weights");

        // Neither a service nor an anonymous caller lists or deletes.
        for (method, uri) in [
            ("GET", "/v1/artifacts"),
            ("GET", "/v1/artifacts/model"),
            ("DELETE", "/v1/artifacts/model"),
        ] {
            let service = call(&h, method, uri, "w1-token", None).await;
            assert_eq!(service.status, StatusCode::FORBIDDEN);
            let nobody = call(&h, method, uri, "", None).await;
            assert_eq!(nobody.status, StatusCode::UNAUTHORIZED);
        }
    }

    /// A worker's artifact request on `job` (a stored job key). `lease` is
    /// the fencing token header, if any.
    async fn worker_artifact(
        h: &Harness,
        method: &str,
        bearer: &str,
        job: &str,
        lease: Option<&str>,
        (id, version): (&str, u32),
        bytes: &[u8],
    ) -> Reply {
        let mut builder = HttpRequest::builder()
            .method(method)
            .uri(format!("/v1/worker/jobs/{job}/artifacts/{id}/{version}"))
            .header(AUTHORIZATION, format!("Bearer {bearer}"));
        if let Some(lease) = lease {
            builder = builder.header(LEASE_TOKEN, lease);
        }
        send(h, builder.body(Body::from(bytes.to_vec())).unwrap()).await
    }

    /// The stored id of alice's job `j1`, as workers name it.
    fn worker_uri(leaf: &str) -> String {
        format!("/v1/worker/jobs/{}/{leaf}", scope("alice", "j1"))
    }

    async fn make_job(h: &Harness) {
        let reply = call(
            h,
            "POST",
            "/v1/sessions/s1/jobs",
            "alice-token",
            Some(json!({"job_id": "j1", "kind": "Training"})),
        )
        .await;
        assert_eq!(reply.status, StatusCode::CREATED, "{:?}", reply.json());
    }

    async fn enqueue(h: &Harness) {
        let reply = call(
            h,
            "POST",
            "/v1/jobs/j1/actions",
            "alice-token",
            Some(json!({"action": "Enqueue"})),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK);
    }

    async fn lease(h: &Harness, token: &str, ttl_ms: u64) -> Reply {
        call(
            h,
            "POST",
            &worker_uri("lease"),
            token,
            Some(json!({"ttl_ms": ttl_ms})),
        )
        .await
    }

    #[tokio::test]
    async fn only_health_is_public() {
        let h = harness();
        let ok = send(&h, HttpRequest::get("/health").body(Body::empty()).unwrap()).await;
        assert_eq!(ok.status, StatusCode::OK);
        assert_eq!(ok.body, b"ok");
        for (method, uri) in [
            ("GET", "/v1/jobs/j1"),
            ("GET", "/v1/sessions/s1/events"),
            ("POST", "/v1/sessions/s1/jobs"),
            ("POST", "/v1/worker/jobs/j1/lease"),
            ("GET", "/v1/artifacts/a/1"),
        ] {
            let reply = call(&h, method, uri, "", None).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{method} {uri}");
        }
    }

    #[tokio::test]
    async fn authentication_is_strict() {
        let h = harness();
        let uri = "/v1/jobs/j1";
        let with = |value: &str| {
            HttpRequest::get(uri)
                .header(AUTHORIZATION, value.to_owned())
                .body(Body::empty())
                .unwrap()
        };
        for value in [
            "alice-token",
            "Basic alice-token",
            "bearer alice-token",
            "Bearer ",
            "Bearer unknown",
            "Bearer alice-token extra",
            "Bearer bad-subject",
        ] {
            let reply = send(&h, with(value)).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{value:?}");
            assert_eq!(reply.code(), "unauthorized");
        }
        let long = format!("Bearer {}", "x".repeat(MAX_TOKEN_BYTES + 1));
        assert_eq!(send(&h, with(&long)).await.status, StatusCode::UNAUTHORIZED);
        let two = HttpRequest::get(uri)
            .header(AUTHORIZATION, "Bearer alice-token")
            .header(AUTHORIZATION, "Bearer alice-token")
            .body(Body::empty())
            .unwrap();
        assert_eq!(send(&h, two).await.status, StatusCode::UNAUTHORIZED);
        // A valid token gets past authentication (the job does not exist).
        let reply = call(&h, "GET", uri, "alice-token", None).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn an_applications_own_route_takes_the_same_authentication() {
        let auth = Arc::new(FakeAuth(HashMap::from([(
            "alice-token",
            Principal {
                subject: "alice".to_owned(),
                kind: PrincipalKind::User,
            },
        )])));
        let own = Router::new().route(
            "/own",
            get(|axum::Extension(p): axum::Extension<Principal>| async move { p.subject }),
        );
        let app = require_bearer(own, auth);
        for (token, status, body) in [
            (None, StatusCode::UNAUTHORIZED, None),
            (Some("Bearer other"), StatusCode::UNAUTHORIZED, None),
            (Some("Bearer alice-token"), StatusCode::OK, Some("alice")),
        ] {
            let mut request = HttpRequest::get("/own");
            if let Some(token) = token {
                request = request.header(AUTHORIZATION, token);
            }
            let reply = app
                .clone()
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(reply.status(), status, "{token:?}");
            if let Some(body) = body {
                let bytes = axum::body::to_bytes(reply.into_body(), 64).await.unwrap();
                assert_eq!(bytes, body.as_bytes());
            }
        }
    }

    #[tokio::test]
    async fn the_read_router_reads_and_changes_nothing() {
        let store = Arc::new(MemoryStore::new(8).unwrap());
        let job = Job::new(
            JobId::parse(&scope("alice", "j1")).unwrap(),
            SessionId::parse(&scope("alice", "s1")).unwrap(),
            JobKind::Training,
        );
        store.create_job(&job).await.unwrap();
        let services = Services {
            sessions: store,
            artifacts: Arc::new(TestArtifacts {
                limit: 0,
                items: Items::default(),
            }),
            auth: Arc::new(FakeAuth(HashMap::from([(
                "alice-token",
                principal("alice", PrincipalKind::User),
            )]))),
            clock: Arc::new(FakeClock(AtomicU64::new(0))),
        };
        let config = Config {
            max_body_bytes: 1024,
            max_events_per_request: 10,
        };
        let app = read_router(services, config).unwrap();
        for (method, uri, token, status) in [
            ("GET", "/v1/jobs/j1", "alice-token", StatusCode::OK),
            (
                "GET",
                "/v1/sessions/s1/events",
                "alice-token",
                StatusCode::OK,
            ),
            ("GET", "/v1/jobs/j1", "other", StatusCode::UNAUTHORIZED),
            (
                "POST",
                "/v1/sessions/s1/jobs",
                "alice-token",
                StatusCode::NOT_FOUND,
            ),
            (
                "POST",
                "/v1/jobs/j1/actions",
                "alice-token",
                StatusCode::NOT_FOUND,
            ),
            (
                "POST",
                "/v1/jobs/j1",
                "alice-token",
                StatusCode::METHOD_NOT_ALLOWED,
            ),
        ] {
            let request = HttpRequest::builder()
                .method(method)
                .uri(uri)
                .header(AUTHORIZATION, format!("Bearer {token}"))
                .body(Body::empty())
                .unwrap();
            let reply = app.clone().oneshot(request).await.unwrap();
            assert_eq!(reply.status(), status, "{method} {uri}");
        }
    }

    #[tokio::test]
    async fn the_artifact_router_serves_the_owners_files_and_takes_none() {
        let artifacts = Arc::new(TestArtifacts {
            limit: 64,
            items: Items::default(),
        });
        // The application writes to the store itself.
        let id = ArtifactId::parse(&scope("alice", "model")).unwrap();
        let mut writer = artifacts.begin(&id, 1).unwrap();
        writer.write(b"weights").unwrap();
        writer.commit().unwrap();
        let services = Services {
            sessions: Arc::new(MemoryStore::new(8).unwrap()),
            artifacts,
            auth: Arc::new(FakeAuth(HashMap::from([
                ("alice-token", principal("alice", PrincipalKind::User)),
                ("bob-token", principal("bob", PrincipalKind::User)),
                ("w1-token", principal("w1", PrincipalKind::Service)),
            ]))),
            clock: Arc::new(FakeClock(AtomicU64::new(0))),
        };
        let config = Config {
            max_body_bytes: 1024,
            max_events_per_request: 10,
        };
        let h = Harness {
            router: artifact_router(services, config).unwrap(),
            clock: Arc::new(FakeClock(AtomicU64::new(0))),
        };
        let version = "/v1/artifacts/model/1";
        for (method, uri, token, status) in [
            ("GET", "/v1/artifacts", "alice-token", StatusCode::OK),
            ("GET", "/v1/artifacts/model", "alice-token", StatusCode::OK),
            ("GET", version, "alice-token", StatusCode::OK),
            ("GET", version, "bob-token", StatusCode::NOT_FOUND),
            ("GET", version, "w1-token", StatusCode::FORBIDDEN),
            ("GET", version, "", StatusCode::UNAUTHORIZED),
            (
                "DELETE",
                "/v1/artifacts/model",
                "bob-token",
                StatusCode::NOT_FOUND,
            ),
            // No upload, and nothing of jobs, sessions or workers.
            (
                "PUT",
                version,
                "alice-token",
                StatusCode::METHOD_NOT_ALLOWED,
            ),
            (
                "DELETE",
                version,
                "alice-token",
                StatusCode::METHOD_NOT_ALLOWED,
            ),
            ("GET", "/v1/jobs/j1", "alice-token", StatusCode::NOT_FOUND),
            (
                "GET",
                "/v1/sessions/s1/events",
                "alice-token",
                StatusCode::NOT_FOUND,
            ),
            (
                "GET",
                "/v1/worker/jobs/j1/artifacts/model/1",
                "w1-token",
                StatusCode::NOT_FOUND,
            ),
            (
                "DELETE",
                "/v1/artifacts/model",
                "alice-token",
                StatusCode::NO_CONTENT,
            ),
            ("GET", version, "alice-token", StatusCode::NOT_FOUND),
        ] {
            let reply = call(&h, method, uri, token, None).await;
            assert_eq!(reply.status, status, "{method} {uri} {token}");
        }
    }

    #[test]
    fn config_is_validated() {
        let ok = Config {
            max_body_bytes: 1,
            max_events_per_request: 1,
        };
        assert_eq!(ok.validate(), Ok(()));
        let mut zero = ok.clone();
        zero.max_body_bytes = 0;
        assert_eq!(zero.validate(), Err(ConfigError::ZeroLimit));
        zero = ok.clone();
        zero.max_events_per_request = 0;
        assert_eq!(zero.validate(), Err(ConfigError::ZeroLimit));
    }

    #[tokio::test]
    async fn a_user_works_only_on_their_own_sessions() {
        let h = harness();
        make_job(&h).await;
        // The view has no lease and no token.
        let mine = call(&h, "GET", "/v1/jobs/j1", "alice-token", None).await;
        assert_eq!(mine.status, StatusCode::OK);
        assert_eq!(
            mine.json(),
            json!({
                "id": "j1", "session": "s1", "kind": "Training", "state": "Created",
                "version": 1, "key": scope("alice", "j1")
            })
        );
        // Bob sees nothing of it, whatever he tries.
        for (method, uri, body) in [
            ("GET", "/v1/jobs/j1", None),
            (
                "POST",
                "/v1/jobs/j1/actions",
                Some(json!({"action": "Cancel"})),
            ),
            ("GET", "/v1/sessions/s1/events", None),
        ] {
            let reply = call(&h, method, uri, "bob-token", body).await;
            assert_eq!(reply.status, StatusCode::NOT_FOUND, "{method} {uri}");
            assert_eq!(reply.code(), "not_found");
        }
        // A job that does not exist looks the same.
        let nope = call(&h, "GET", "/v1/jobs/nope", "bob-token", None).await;
        assert_eq!(
            (nope.status, nope.code()),
            (StatusCode::NOT_FOUND, "not_found".to_owned())
        );
        // Bob's own session is his.
        let own = call(
            &h,
            "POST",
            "/v1/sessions/s2/jobs",
            "bob-token",
            Some(json!({"job_id": "j2", "kind": "Inference"})),
        )
        .await;
        assert_eq!(own.status, StatusCode::CREATED);
        // Ids are per owner: Alice can use the very ids Bob uses, and there
        // is no sign that Bob has them. Her own repeat is a conflict.
        for (job, session) in [("j2", "s2"), ("j1", "s1")] {
            let body = Some(json!({"job_id": job, "kind": "Training"}));
            let uri = format!("/v1/sessions/{session}/jobs");
            let mine = call(&h, "POST", &uri, "alice-token", body.clone()).await;
            let expected = if job == "j1" {
                StatusCode::CONFLICT // Alice already made j1 in make_job
            } else {
                StatusCode::CREATED
            };
            assert_eq!(mine.status, expected, "{job}");
        }
        let bobs = call(&h, "GET", "/v1/jobs/j2", "bob-token", None).await;
        assert_eq!(bobs.json()["kind"], "Inference", "Bob's j2 is his own");
        let alices = call(&h, "GET", "/v1/jobs/j2", "alice-token", None).await;
        assert_eq!(alices.json()["kind"], "Training", "Alice's j2 is hers");
        assert_ne!(bobs.json()["key"], alices.json()["key"]);
        // Each sees only their own events for the same session id.
        let events = call(&h, "GET", "/v1/sessions/s2/events", "bob-token", None).await;
        assert_eq!(events.json()["events"].as_array().unwrap().len(), 1);
        assert_eq!(events.json()["events"][0]["job"], "j2");
    }

    #[tokio::test]
    async fn users_drive_controller_actions_only() {
        let h = harness();
        make_job(&h).await;
        enqueue(&h).await;
        let worker_only = call(
            &h,
            "POST",
            "/v1/jobs/j1/actions",
            "alice-token",
            Some(json!({"action": "Start"})),
        )
        .await;
        assert_eq!(worker_only.status, StatusCode::FORBIDDEN);
        assert_eq!(worker_only.code(), "worker_only");
        let again = call(
            &h,
            "POST",
            "/v1/jobs/j1/actions",
            "alice-token",
            Some(json!({"action": "Enqueue"})),
        )
        .await;
        assert_eq!(again.status, StatusCode::CONFLICT);
        assert_eq!(again.code(), "illegal_transition");
        let cancel = call(
            &h,
            "POST",
            "/v1/jobs/j1/actions",
            "alice-token",
            Some(json!({"action": "Cancel"})),
        )
        .await;
        assert_eq!(cancel.json()["state"], "Cancelled");
        let events = call(&h, "GET", "/v1/sessions/s1/events", "alice-token", None).await;
        assert_eq!(events.status, StatusCode::OK);
        let kinds: Vec<_> = events.json()["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["seq"].as_u64().unwrap())
            .collect();
        assert_eq!(kinds, [1, 2, 3]);
        assert_eq!(events.json()["next_after"], 3);
        // Unknown fields and wrong types are refused.
        let junk = call(
            &h,
            "POST",
            "/v1/jobs/j1/actions",
            "alice-token",
            Some(json!({"action": "Cancel", "extra": 1})),
        )
        .await;
        assert!(junk.status.is_client_error());
        let unknown = call(
            &h,
            "POST",
            "/v1/jobs/j1/actions",
            "alice-token",
            Some(json!({"action": "Explode"})),
        )
        .await;
        assert!(unknown.status.is_client_error());
    }

    #[tokio::test]
    async fn event_paging_and_gone() {
        let h = harness_with(3, 4096, 2048);
        make_job(&h).await;
        enqueue(&h).await;
        // Two events so far (1, 2); a third and fourth via a worker.
        let granted = lease(&h, "w1-token", 10_000).await;
        assert_eq!(granted.status, StatusCode::OK);
        let token = granted.json()["token"].as_u64().unwrap();
        for step in 0..2 {
            let reply = call(
                &h,
                "POST",
                &worker_uri("progress"),
                "w1-token",
                Some(json!({"token": token, "ttl_ms": 10_000, "step": step, "detail": "x"})),
            )
            .await;
            assert_eq!(reply.status, StatusCode::OK, "{:?}", reply.json());
        }
        // Events 1..=5 were written; capacity 3 keeps 3, 4, 5.
        let gone = call(
            &h,
            "GET",
            "/v1/sessions/s1/events?after=0",
            "alice-token",
            None,
        )
        .await;
        assert_eq!(gone.status, StatusCode::GONE);
        assert_eq!(gone.code(), "events_gone");
        assert_eq!(gone.json()["oldest"], 3);
        let page = call(
            &h,
            "GET",
            "/v1/sessions/s1/events?after=2&limit=2",
            "alice-token",
            None,
        )
        .await;
        assert_eq!(page.status, StatusCode::OK);
        assert_eq!(page.json()["events"].as_array().unwrap().len(), 2);
        assert_eq!(page.json()["next_after"], 4);
    }

    #[tokio::test]
    async fn a_worker_needs_the_lease_and_never_sees_the_user_routes() {
        let h = harness();
        make_job(&h).await;
        enqueue(&h).await;
        // Users cannot use worker routes; services cannot use user routes.
        assert_eq!(
            lease(&h, "alice-token", 1_000).await.status,
            StatusCode::FORBIDDEN
        );
        for (method, uri, body) in [
            ("GET", "/v1/jobs/j1", None),
            (
                "POST",
                "/v1/jobs/j1/actions",
                Some(json!({"action": "Cancel"})),
            ),
            ("GET", "/v1/sessions/s1/events", None),
            (
                "POST",
                "/v1/sessions/s1/jobs",
                Some(json!({"job_id": "j9", "kind": "Training"})),
            ),
        ] {
            let reply = call(&h, method, uri, "w1-token", body).await;
            assert_eq!(reply.status, StatusCode::FORBIDDEN, "{method} {uri}");
        }
        // Start without a lease is refused.
        let start = |token: u64| json!({"token": token, "action": "Start"});
        let none = call(
            &h,
            "POST",
            &worker_uri("actions"),
            "w1-token",
            Some(start(1)),
        )
        .await;
        assert_eq!(
            (none.status, none.code()),
            (StatusCode::CONFLICT, "lease_lost".to_owned())
        );

        let granted = lease(&h, "w1-token", 1_000).await;
        assert_eq!(granted.status, StatusCode::OK);
        assert_eq!(granted.json()["token"], 1);
        assert_eq!(granted.json()["expires_at_ms"], 2_000);
        // Another worker is refused while the lease is live.
        let held = lease(&h, "w2-token", 1_000).await;
        assert_eq!(
            (held.status, held.code()),
            (StatusCode::CONFLICT, "lease_held".to_owned())
        );
        // Wrong token, and the right token from the wrong worker.
        for (who, token) in [("w1-token", 9), ("w2-token", 1)] {
            let reply = call(&h, "POST", &worker_uri("actions"), who, Some(start(token))).await;
            assert_eq!(reply.code(), "lease_lost", "{who} {token}");
        }
        let running = call(
            &h,
            "POST",
            &worker_uri("actions"),
            "w1-token",
            Some(start(1)),
        )
        .await;
        assert_eq!(running.json()["state"], "Running");
        assert!(
            !String::from_utf8_lossy(&running.body).contains("token"),
            "no token in a job view"
        );
        // The user's view never shows the lease either.
        let view = call(&h, "GET", "/v1/jobs/j1", "alice-token", None).await;
        let text = String::from_utf8_lossy(&view.body).to_string();
        assert!(!text.contains("lease") && !text.contains("token"), "{text}");
    }

    /// A job running under w1's lease (token 1, expires at `2_000`).
    async fn running_under_w1(h: &Harness) {
        make_job(h).await;
        enqueue(h).await;
        assert_eq!(lease(h, "w1-token", 1_000).await.json()["token"], 1);
        let started = call(
            h,
            "POST",
            &worker_uri("actions"),
            "w1-token",
            Some(json!({"token": 1, "action": "Start"})),
        )
        .await;
        assert_eq!(started.json()["state"], "Running");
    }

    #[tokio::test]
    async fn an_expired_lease_cuts_the_worker_off_and_a_new_one_takes_over() {
        let h = harness();
        running_under_w1(&h).await;
        // The lease expires: the worker is cut off and w2 takes over.
        h.clock.0.store(2_000, Ordering::Relaxed);
        let late = call(
            &h,
            "POST",
            &worker_uri("actions"),
            "w1-token",
            Some(json!({"token": 1, "action": "Complete"})),
        )
        .await;
        assert_eq!(late.code(), "lease_lost");
        let taken = lease(&h, "w2-token", 1_000).await;
        assert_eq!(taken.json()["token"], 2);
        let stale = call(
            &h,
            "POST",
            &worker_uri("actions"),
            "w1-token",
            Some(json!({"token": 1, "action": "Complete"})),
        )
        .await;
        assert_eq!(stale.code(), "lease_lost");
        let done = call(
            &h,
            "POST",
            &worker_uri("actions"),
            "w2-token",
            Some(json!({"token": 2, "action": "Complete"})),
        )
        .await;
        assert_eq!(done.json()["state"], "Completed");
        // A finished job takes no lease.
        let after = lease(&h, "w1-token", 1_000).await;
        assert_eq!(
            (after.status, after.code()),
            (StatusCode::CONFLICT, "illegal_transition".to_owned())
        );
        // The lease grants are in the event log, without tokens.
        let events = call(&h, "GET", "/v1/sessions/s1/events", "alice-token", None).await;
        let text = String::from_utf8_lossy(&events.body).to_string();
        assert!(
            text.contains("LeaseGranted") && !text.contains("token"),
            "{text}"
        );
    }

    #[tokio::test]
    async fn artifacts_have_owners_and_limits() {
        let h = harness();
        let up = upload(
            &h,
            "/v1/artifacts/model-1/1",
            "alice-token",
            b"weights".to_vec(),
        )
        .await;
        assert_eq!(up.status, StatusCode::CREATED);
        assert_eq!(
            up.json()["content_hash"],
            "9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"
        );
        let got = call(&h, "GET", "/v1/artifacts/model-1/1", "alice-token", None).await;
        assert_eq!(
            (got.status, got.body.as_slice()),
            (StatusCode::OK, &b"weights"[..])
        );
        assert_eq!(
            got.headers.get(CONTENT_TYPE).unwrap(),
            "application/octet-stream"
        );
        assert_eq!(
            got.headers.get("x-content-type-options").unwrap(),
            "nosniff"
        );
        // Bob cannot read Alice's artifact; his model-1 is his own.
        let read = call(&h, "GET", "/v1/artifacts/model-1/1", "bob-token", None).await;
        assert_eq!(read.status, StatusCode::NOT_FOUND);
        let write = upload(&h, "/v1/artifacts/model-1/1", "bob-token", b"bobs".to_vec()).await;
        assert_eq!(write.status, StatusCode::CREATED);
        let again = call(&h, "GET", "/v1/artifacts/model-1/1", "alice-token", None).await;
        assert_eq!(again.body, b"weights", "Alice's bytes are untouched");
        // Immutable versions.
        let dup = upload(
            &h,
            "/v1/artifacts/model-1/1",
            "alice-token",
            b"weights".to_vec(),
        )
        .await;
        assert_eq!(
            (dup.status, dup.code()),
            (StatusCode::CONFLICT, "already_exists".to_owned())
        );
        // A service has no business on the user route, read or write.
        let read = call(&h, "GET", "/v1/artifacts/model-1/1", "w1-token", None).await;
        assert_eq!(read.status, StatusCode::FORBIDDEN);
        let write = upload(&h, "/v1/artifacts/ckpt/1", "w1-token", b"c".to_vec()).await;
        assert_eq!(write.status, StatusCode::FORBIDDEN);
        // Bad ids and missing versions.
        let bad = call(&h, "GET", "/v1/artifacts/a%20b/1", "alice-token", None).await;
        assert_eq!(bad.status, StatusCode::BAD_REQUEST);
        let missing = call(&h, "GET", "/v1/artifacts/model-1/9", "alice-token", None).await;
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn a_worker_reaches_artifacts_only_through_its_lease_and_in_the_owners_namespace() {
        let h = harness();
        make_job(&h).await;
        let job = scope("alice", "j1");
        let put = |who: &'static str, lease: Option<&'static str>, id: &'static str| {
            let (h, job) = (&h, job.clone());
            async move { worker_artifact(h, "PUT", who, &job, lease, (id, 1), b"from-worker").await }
        };
        // A job that was never queued takes no lease.
        let early = lease(&h, "w1-token", 1_000).await;
        assert_eq!(
            (early.status, early.code()),
            (StatusCode::CONFLICT, "illegal_transition".to_owned())
        );
        enqueue(&h).await;
        // Bob has an artifact and a job of his own.
        let bobs = upload(&h, "/v1/artifacts/secret/1", "bob-token", b"bobs".to_vec()).await;
        assert_eq!(bobs.status, StatusCode::CREATED);
        let bob_job = call(
            &h,
            "POST",
            "/v1/sessions/s9/jobs",
            "bob-token",
            Some(json!({"job_id": "jb", "kind": "Training"})),
        )
        .await;
        assert_eq!(bob_job.status, StatusCode::CREATED);
        let bob_key = scope("bob", "jb");
        // No lease yet, a missing header, a wrong token: nothing is written.
        assert_eq!(put("w1-token", Some("1"), "out").await.code(), "lease_lost");
        assert_eq!(put("w1-token", None, "out").await.code(), "invalid_token");
        assert_eq!(
            put("w1-token", Some("x"), "out").await.code(),
            "invalid_token"
        );
        assert_eq!(lease(&h, "w1-token", 1_000).await.json()["token"], 1);
        assert_eq!(put("w1-token", Some("9"), "out").await.code(), "lease_lost");
        assert_eq!(put("w2-token", Some("1"), "out").await.code(), "lease_lost");
        // Users and unknown jobs never get in.
        assert_eq!(
            put("alice-token", Some("1"), "out").await.status,
            StatusCode::FORBIDDEN
        );
        let other_job =
            worker_artifact(&h, "PUT", "w1-token", &bob_key, Some("1"), ("out", 1), b"x").await;
        assert_eq!(
            other_job.code(),
            "lease_lost",
            "w1 holds no lease on Bob's job"
        );
        let gone = call(&h, "GET", "/v1/artifacts/out/1", "alice-token", None).await;
        assert_eq!(gone.status, StatusCode::NOT_FOUND, "nothing was written");
        // The holder writes into the job owner's namespace, and the owner
        // reads it as an ordinary artifact.
        let ok = put("w1-token", Some("1"), "out").await;
        assert_eq!(ok.status, StatusCode::CREATED, "{:?}", ok.json());
        assert!(ok.json().get("key").is_none());
        let owner = call(&h, "GET", "/v1/artifacts/out/1", "alice-token", None).await;
        assert_eq!(owner.body, b"from-worker");
        let back = worker_artifact(&h, "GET", "w1-token", &job, Some("1"), ("out", 1), b"").await;
        assert_eq!(back.body, b"from-worker");
        // A colon in the id does not leave the owner's prefix: it cannot
        // name or squat Bob's namespace, and Bob's own ids stay free.
        let squat_id = scope("bob", "secret");
        let squat = worker_artifact(
            &h,
            "PUT",
            "w1-token",
            &job,
            Some("1"),
            (&squat_id, 1),
            b"evil",
        )
        .await;
        assert_eq!(squat.status, StatusCode::CREATED);
        let steal =
            worker_artifact(&h, "GET", "w1-token", &job, Some("1"), ("secret", 1), b"").await;
        assert_eq!(
            steal.status,
            StatusCode::NOT_FOUND,
            "Bob's secret is not under Alice's prefix"
        );
        let bobs_read = call(&h, "GET", "/v1/artifacts/secret/1", "bob-token", None).await;
        assert_eq!(bobs_read.body, b"bobs", "Bob's bytes are untouched");
        let bobs_new = upload(&h, "/v1/artifacts/out/1", "bob-token", b"bob-out".to_vec()).await;
        assert_eq!(
            bobs_new.status,
            StatusCode::CREATED,
            "no squatting of Bob's ids"
        );
        // An expired lease cuts it off, reads and writes alike.
        h.clock.0.store(2_000, Ordering::Relaxed);
        assert_eq!(
            put("w1-token", Some("1"), "late").await.code(),
            "lease_lost"
        );
        let late = worker_artifact(&h, "GET", "w1-token", &job, Some("1"), ("out", 1), b"").await;
        assert_eq!(late.code(), "lease_lost");
        let none = call(&h, "GET", "/v1/artifacts/late/1", "alice-token", None).await;
        assert_eq!(none.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn request_bodies_are_capped_twice() {
        let h = harness_with(100, 1024, 512);
        // Over the store's artifact limit but under the body limit.
        let big = upload(&h, "/v1/artifacts/a/1", "alice-token", vec![1; 600]).await;
        assert_eq!(big.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(big.code(), "too_large");
        // Over the body limit.
        let huge = upload(&h, "/v1/artifacts/a/2", "alice-token", vec![1; 2000]).await;
        assert_eq!(huge.status, StatusCode::PAYLOAD_TOO_LARGE);
        let at_limit = upload(&h, "/v1/artifacts/a/3", "alice-token", vec![1; 512]).await;
        assert_eq!(at_limit.status, StatusCode::CREATED);
    }

    #[tokio::test]
    async fn there_is_no_cors_and_every_response_has_safety_headers() {
        let h = harness();
        for uri in ["/health", "/v1/jobs/j1"] {
            let request = HttpRequest::get(uri)
                .header("origin", "https://app.example")
                .body(Body::empty())
                .unwrap();
            let reply = send(&h, request).await;
            assert!(
                !reply
                    .headers
                    .keys()
                    .any(|name| name.as_str().starts_with("access-control-")),
                "{uri}"
            );
            assert_eq!(
                reply.headers.get("x-content-type-options").unwrap(),
                "nosniff"
            );
            assert_eq!(reply.headers.get(CACHE_CONTROL).unwrap(), "no-store");
        }
        // A preflight is not answered: it needs a token like any request.
        let preflight = HttpRequest::builder()
            .method("OPTIONS")
            .uri("/v1/jobs/j1/actions")
            .header("origin", "https://app.example")
            .header("access-control-request-method", "POST")
            .body(Body::empty())
            .unwrap();
        let reply = send(&h, preflight).await;
        assert!(reply.status.is_client_error());
        assert!(reply.headers.get("access-control-allow-origin").is_none());
    }

    #[test]
    fn router_refuses_a_bad_config() {
        let result = router(
            Services {
                sessions: Arc::new(MemoryStore::new(1).unwrap()),
                artifacts: Arc::new(TestArtifacts {
                    limit: 1,
                    items: Items::default(),
                }),
                auth: Arc::new(FakeAuth(HashMap::new())),
                clock: Arc::new(SystemClock),
            },
            Config {
                max_body_bytes: 0,
                max_events_per_request: 1,
            },
        );
        assert_eq!(result.err(), Some(ConfigError::ZeroLimit));
    }

    #[test]
    fn scope_separates_subjects_and_stays_an_identifier() {
        assert_ne!(scope("alice", "j1"), scope("bob", "j1"));
        assert_eq!(scope("alice", "j1"), scope("alice", "j1"));
        assert_eq!(unscope(&scope("alice", "a:b")), "a:b");
        // A subject that looks like another's prefix still hashes apart.
        assert_ne!(scope("alice", "x"), scope(&scope("alice", ""), "x"));
        assert!(JobId::parse(&scope("alice", "j1")).is_ok());
        // The longest external id fits; one more does not.
        let longest = "x".repeat(hmmly_ml_session::MAX_ID_BYTES - 33);
        assert!(JobId::parse(&scope("alice", &longest)).is_ok());
        assert!(JobId::parse(&scope("alice", &format!("{longest}x"))).is_err());
    }

    #[tokio::test]
    async fn over_long_and_odd_ids_are_refused() {
        let h = harness();
        let longest = "x".repeat(hmmly_ml_session::MAX_ID_BYTES - 33);
        let ok = call(
            &h,
            "POST",
            &format!("/v1/sessions/{longest}/jobs"),
            "alice-token",
            Some(json!({"job_id": "j1", "kind": "Training"})),
        )
        .await;
        assert_eq!(ok.status, StatusCode::CREATED);
        let too_long = call(
            &h,
            "POST",
            &format!("/v1/sessions/{longest}x/jobs"),
            "alice-token",
            Some(json!({"job_id": "j1", "kind": "Training"})),
        )
        .await;
        assert_eq!(
            (too_long.status, too_long.code()),
            (StatusCode::BAD_REQUEST, "invalid_id".to_owned())
        );
        for bad in ["a%20b", "a%2Fb", "%C3%A4"] {
            let reply = call(&h, "GET", &format!("/v1/jobs/{bad}"), "alice-token", None).await;
            assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{bad}");
        }
    }
}
