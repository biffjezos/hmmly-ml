# Backend consolidation plan (revision 4)

Shared by scriptonait, fsd-17, bbn, fahrstuhlmusik and the hmmly-* libraries.
Revisions 4 (2026-12-23), 3 (2026-12-19) and 2 (2026-12-17) are at the top;
the original draft follows unchanged below them. Where they disagree the newest
revision wins.

## Revision 4: preprocessing to hmmly-media, models to hmmly-ml

Owner decision (2026-12-23). The owner's words to the regression gate, as the
gate relayed them, verbatim:

> "all preprocessing (text, audio, video), codecs, etc move to hmmly-media,
> everything that is closely machine learning related, like models move from
> the application layer hmmly-ml (-text, -audio, -video). The apps
> 'scriptonait', 'fahrstuhlmusik', 'fsd-17' have to import most of the code
> from the hmmly core libraries. If apps are missing code that is related code
> to ai (ml), or processing media, they should ask the respective devs to
> implement it. You will still have to approve and check for decoupled code,
> without duplicate code and also secure code."

What follows from it:

- Preprocessing and codecs (text, audio, video) belong to `hmmly-media`.
  Models belong to `hmmly-ml`. The audio model is `hmmly-ml-audio`; audio
  decoding, resampling and codec packing are `hmmly-media`'s (`hmmly-audio`).
  The owner said the same to the hmmly-ml developer on the same day.
- Where this differs from revisions 2 and 3, this revision wins.

Tokenizer (owner decision, same day, as the gate relayed it, verbatim):
"We move tokenizers to hmmly media. The projects that used the MIT license
must remove it and noy add any other license."

- The tokenizer belongs to `hmmly-media`. `hmmly-media` takes it;
  `hmmly-ml-llm-tokenizer` is deleted from `hmmly-ml` in a later change, after
  it has landed there. Until then it is a recorded second copy and gets no new
  features.
- License: the crates carry no license. No `license` field, no `LICENSE` file,
  and no other license in its place. Third-party license files and the
  third-party allow list of `cargo-deny` stay.

Training data (owner decision, same day, to the hmmly-ml developer,
verbatim): "Yes. Whole crate to hmmly-media, you keep the models."

- The `hmmly-ml-llm-data` row of revision 3 (corpus, prep, mix, qa,
  screenplay, instruct, json) belongs to `hmmly-media`. `hmmly-ml` does not
  create that crate.
- Code in those modules that runs a model (instruct's length guard uses the
  config, the model and generation) stays with the models in `hmmly-ml`.
- A neural codec such as EnCodec is a model and belongs to `hmmly-ml`
  (`hmmly-ml-audio`); conventional codecs belong to `hmmly-media` (owner
  decision, same day, relayed by the `hmmly-media` developer and the gate).
- The model crates take the tokenizer and data types from `hmmly-media`:
  `hmmly-ml` depends on `hmmly-media`, never the other way round. This
  replaces the direction in revision 2.

## Revision 3: language-model numerics and tokenizer move into hmmly-ml

Owner decision (2026-12-19): the language-model code of scriptonait's
`llm-core` belongs to `hmmly-ml`, not to `hmmly-media`. `hmmly-media` is for
preprocessing of media (for example PDF to text, raw data to WAV); it does not
hold models, activations or the tokenizer. This replaces the revision 2 rows
that put `hmmly-text` and `hmmly-ml-llm` in `hmmly-media`.

Names: the crates of this move are `hmmly-ml-llm-*`, in the `hmmly-ml-*`
family (hosting and running models), with the model crate itself named
`hmmly-ml-llm` as in revision 2. There is no third prefix.

| Crate (new, in `hmmly-ml`) | Takes from `llm-core` | Notes |
|---|---|---|
| `hmmly-ml-llm-ops` | `ops` (norm, RoPE, linear, attention, loss), `rng`, activations | Reference path with analytic backward and gradient checks. No direct registry dependencies (it reaches `serde` through `hmmly-compute-cpu` and `hmmly-compute`); path dependency on `hmmly-compute-cpu`, which owns the one matrix product (`matmul_f32`, transpose flags on both operands) and `OpError`. First, because every GPU kernel is checked against it. There is no second matmul in the workspace, apart from one documented exception: the one-row decode step `matvec_t_f32` / `linear_fwd_decode` (reordered sum, deterministic, not bit-equal to `matmul_f32`, within a stated bound; used only by decode). This is debt D-04: it is confined to that pair (`matmul_f32`, the blocked kernel, `linear_fwd` and `linear_bwd` stay bit-for-bit), and the SIMD request must either delete the pair or re-justify it with a measurement. The reason for it is the agent's second-hand account of what scriptonait said (no scriptonait test compares decode and prefill bitwise, tolerance about 1e-4); its speed figures are the agent's own measurement. Fallible allocation helpers (`reserve_f32`, `zeroed_f32`) are exported once from `hmmly-compute-cpu` and used by `hmmly-ml-llm-ops`. |
| `hmmly-ml-llm-tokenizer` | `tokenizer` | One tokenizer-kind selector (`TokenizerKind`: `bpe`, `unigram`) with one train, one encode (`Encoding::Plain` or `Encoding::Dropout`, BPE only, off by default) and one decode shape; bad input is an error, decode of an unknown id is an error. The BPE encoder and trainer give the same ids as scriptonait's `llm-core` tokenizer, except for letter runs longer than `MAX_WORD_BYTES` (128) bytes, which this crate splits to bound encoding time (agent's own comparison on two sample texts, not gate-verified). The `.tok` file has a new magic and a version; scriptonait's `SCTK` files are not read (no legacy path). Takes `Rng` from `hmmly-ml-llm-ops` (path dependency, no registry dependency). |
| `hmmly-ml-llm-data` | `corpus`, `prep`, `mix`, `qa`, `screenplay`, `instruct`, `json` | Text corpus handling that is tied to training; extraction from documents stays in `hmmly-media`. |
| `hmmly-ml-llm` | `config`, `model`, `checkpoint`, `train`, `generate`, `eval`, `bf16` | Depends on the three above and on `hmmly-ml-artifact`. |

Rules for this move:

- Every crate has zero dependencies unless a gate request adds one. Same
  lints as every crate, no `allow(`.
- A move is a series of gate requests, one crate (or part of one) each.
- Until a project adopts a crate, hmmly-ml holds a second copy of that code.
  This is a recorded debt: the project (scriptonait) deletes its in-tree copy
  in the SAME change that adopts the crate, not in a later one.
- There is no legacy path and no backwards compatibility. A checkpoint stores
  each model option by its id; a change of the format changes the format
  version; no reader accepts a checkpoint that lacks a field, and an unknown
  id is an error.
- Added with the move: feed-forward activation choice (`swiglu`, `geglu`,
  `squared_relu`; `swiglu` is only the default for new models); tokenizer
  kinds (BPE with optional BPE-dropout at training time, unigram LM). CUDA
  and WGSL kernels follow the reference path.

## Revision 2: what changes and why

The goal is smaller crates with one concern each, so a project pulls in only
what it uses and no crate is a second copy of another.

### 1. Repositories: from many to three

| Repository | Crates | Concern |
|---|---|---|
| `hmmly-security` | `hmmly-auth-core`, `hmmly-auth-axum`, `hmmly-auth-opaque`, `hmmly-auth-wasm`, `hmmly-keys`, `hmmly-verification` | Identity, tokens, encryption, key pinning, verification. Merges today's three repositories into one workspace with one CI, one release train, one security review. |
| `hmmly-ml` | `hmmly-ml-artifact`, `hmmly-ml-runtime`, `hmmly-compute`, `hmmly-compute-wgpu`, `hmmly-compute-cuda`, `hmmly-compute-cpu`, `hmmly-executor`, `hmmly-ml-session`, `hmmly-ml-store-sqlite`, `hmmly-ml-server` | Hosting and running models on any device. Knows nothing about text, audio or video. |
| `hmmly-media` | `hmmly-text` (tokenizer, corpus, extraction), `hmmly-audio` (decode, resample, codec packing), `hmmly-video` (later), and the model plugins `hmmly-ml-llm`, `hmmly-ml-audio` | Domain data processing and model families. Depends on `hmmly-ml`, never the reverse. |

Projects (scriptonait, fahrstuhlmusik, fsd-17, bbn) depend on released
versions of these, never on path copies. A third ML repository is only worth
it if the model plugins start releasing on a different cadence than the media
crates; until then keep them in `hmmly-media`.

### 2. Smaller crates than the draft

| Draft crate | Split into | Why |
|---|---|---|
| `hmmly-ml-core` | `hmmly-ml-artifact` (envelope, versioned checkpoint format, content hash, no traits) and `hmmly-ml-runtime` (ModelRuntime, Trainer, InferenceEngine, capability report) | A tool that only reads or converts checkpoints should not depend on the runtime traits. |
| `hmmly-compute` (device + actor) | `hmmly-compute` (device, buffer, capability contracts only) and `hmmly-executor` (the single-owner GPU thread: command queue, busy refusal, priority for CPU-preferred work) | The executor is generic scheduling, useful without any particular backend; the contracts must stay dependency-free. |
| `hmmly-ml-session` (logic + storage) | `hmmly-ml-session` (pure state machine: session, job, lease, event with sequence id; storage traits; no I/O) and `hmmly-ml-store-sqlite` (SQLite metadata + filesystem artifacts) | Lets the state machine be tested without a database and the browser reuse it with IndexedDB. |
| tokenizer/corpus inside `hmmly-ml-llm` | `hmmly-text` | Text preparation is used by more than the LLM (search, evaluation, bbn). |
| audio preprocessing inside `hmmly-ml-audio` | `hmmly-audio` | Same reason; the model plugin keeps only the model. |

### 3. CPU is an explicit backend, never a silent fallback

The draft says "no CPU fallback". Keep the invariant that nothing falls back
silently, but add `hmmly-compute-cpu` as an explicit backend: it is the
reference every GPU kernel is checked against (scriptonait's parity tests
already work this way), and scriptonait lets the user choose CPU inference so
it runs beside GPU training. The production server still refuses to start
without a GPU unless CPU is explicitly configured.

### 3a. Trait design: object-safe async

`ModelRuntime::create_trainer` and `create_inference` return `Box<dyn Trainer>`
and `Box<dyn InferenceEngine>`, so the draft's plain `async fn` in those traits
does not work. `Trainer` and `InferenceEngine` use the `async-trait` crate.
`ModelRuntime` itself is synchronous. Runtimes report a truthful
`CapabilityReport` and device requirements; an unsuitable device is refused
with `UnsupportedDevice`, never worked around. `hmmly-compute` is seeded from scriptonait's existing crate
(`ComputeBackend`, `DeviceRequirements`, `DeviceInfo`, `ComputeError`,
`ComputeDevice`, `ComputeActor`); the runtime is built on it, and scriptonait
deletes its in-tree copy when it adopts the released crate.

### 4. Kernels per GPU class (CUDA)

`hmmly-compute-cuda` owns architecture detection and NVRTC compilation of
multi-file kernel sources. At startup it reads the device's compute capability
and selects one entry file per class, falling back to the nearest lower class:
Pascal (sm_60/61), Volta (sm_70), Turing (sm_75), Ampere (sm_80/86), Ada
(sm_89), Hopper (sm_90), Blackwell (sm_100/120). Entry files include shared
headers: common elementwise/reduction ops, tiled FP32 matmul, FP16 WMMA
(sm_70+), BF16/TF32 MMA and cp.async (sm_80+), tiled attention. The generic
mechanics (detection, include resolution, compile cache) live in
`hmmly-compute-cuda`; model-specific kernels live in the model plugin. One
image serves every NVIDIA card; no per-card build. Tensor-core paths require
FP32 master weights with reduced-precision compute in the trainer.

### 5. Adoption rule

A trait or crate counts as done only when a real caller uses it. Today
scriptonait's `hmmly-ml-core` defines `Trainer`, `InferenceEngine` and
`ModelRuntime` but nothing implements them (section 2 splits it into
`hmmly-ml-artifact` and `hmmly-ml-runtime`; the split replaces `hmmly-ml-core`,
which is deleted once callers move), and scriptonait's GPU actor dispatches with enums
instead. Each phase ends with the old path deleted, not kept beside the new one.

### 6. Status in scriptonait (2026-12-17)

| Draft phase | Status |
|---|---|
| 1. ML contract | `hmmly-ml-core` exists, to be replaced by `hmmly-ml-artifact` + `hmmly-ml-runtime` (in `hmmly-ml`); traits not implemented by anything. |
| 2. Compute | `hmmly-compute` and `hmmly-compute-cuda` exist; wgpu not extracted (`llm-gpu` still app-local); executor still inside `llm-server`. |
| 3. Session/job | Not started. Event replay exists but without sequence ids. |
| 4. Model plugins | `hmmly-ml-llm` holds the CUDA trainer and model; tokenizer, corpus and training loop still in `llm-core`. |
| 5. Security and API | Not started; static bearer token remains. |
| 6. Deployment | CUDA image for vast.ai builds from `dev`; not yet run on real hardware. |

---

# Original draft

## Recommended split

I would create **three reusable Rust libraries and one thin server application**, rather than trying to turn either existing backend into the universal server.

The key design decision: separate *model/trainer contracts* from *GPU execution*, and separate both from *HTTP, sessions and authentication*. That lets the browser and server use the same ML contracts while choosing different execution devices.

## 1. The libraries I would release

I would use a small workspace, with independently versioned crates. The names below are proposed; the source projects to extract from are in the last column.

| New crate / release | Responsibility and public contract | Source to reuse |
|---|---|---|
| `hmmly-ml-core` | Model-agnostic contracts: `ModelDescriptor`, `ModelArtifact`, `ModelRuntime`, `Trainer`, `InferenceEngine`, tensor/batch metadata, checkpoint format, capability discovery and progress events. No HTTP or GPU dependencies. | Fahrstuhlmusik's `ModelArtifact`, `ModelRegistry`, `ModelRuntime` pattern; scriptonait's `llm-core` model/config/checkpoint concepts. |
| `hmmly-compute` | Device abstraction, device discovery, GPU resource ownership, command scheduling, buffer transfers and errors. A runtime asks for compute capabilities; it does not select CUDA or wgpu itself. | Scriptonait's `gpu_actor.rs` single-owner GPU thread; fahrstuhlmusik's `GpuEngine` lifecycle and kernel dispatch. |
| `hmmly-compute-wgpu` | Native wgpu execution for Vulkan, Metal and DX12, plus WebGPU for browser builds where supported. | Scriptonait's `llm-gpu` and its browser GPU implementation. |
| `hmmly-compute-cuda` | Native CUDA execution, CUDA memory/stream management and NVRTC kernel compilation. | Fahrstuhlmusik's `GpuEngine`, `cudarc` setup and `kernels.cu`; scriptonait's CUDA-capable model work if/when added. |
| `hmmly-ml-session` | Shared session/job lifecycle, persistence interfaces, checkpoints, dataset/model references, cancellation, leases and progress event history. | Scriptonait's session/run/event handling; fahrstuhlmusik's training sessions, model library and dataset manifest/ingest. |
| `hmmly-ml-server` | Thin Axum service: API routes, authentication/authorization, CORS, request limits, runtime registration and wiring the other crates together. Ship as a Docker image and optionally a Rust library for embedding. | Both existing server entry points and route handlers, but not their model-specific logic. |

I would also release **two model integration crates**, not put those model implementations into the shared core:

- `hmmly-ml-llm`: move the reusable LLM architecture, tokenizer/corpus, training loop and checkpoint integration from `scriptonait` here.
- `hmmly-ml-audio`: move audio decoding/preprocessing, codec and dataset preparation, EnCodec sequence packing, spectral/transformer model code and Burn training integration from `fahrstuhlmusik` here.

This is important: the shared libraries should know *how to host a model and run a training job*, not how to tokenize a book or preprocess audio.

## 2. Compute backends: one interface, two implementations

One technical distinction matters: **CUDA is not a native wgpu backend**. wgpu targets Vulkan, Metal, DX12 and WebGPU; CUDA/NVRTC needs its own native backend. I would expose both behind the same compute interface, rather than pretending they are interchangeable implementations of wgpu.

```text
hmmly-ml-runtime   ModelRuntime · Trainer · InferenceEngine   (asks for capabilities, not a vendor API)
        │
hmmly-compute      Device · Buffer · Queue · Capabilities      (contracts only)
   ├── hmmly-compute-wgpu   Vulkan · Metal · DX12 · WebGPU
   ├── hmmly-compute-cuda   CUDA · NVRTC · cudarc · per-architecture kernel classes
   └── hmmly-compute-cpu    reference and explicit, user-chosen CPU work only
```

The core interface should not expose `wgpu::Device`, `CudaContext`, `CudaFunction` or framework-specific tensor types. Those belong inside backend adapters. A model plugin can declare requirements such as shader support, CUDA kernels, memory size, data type support and required operations; the scheduler selects a compatible backend or returns a clear unsupported-device error.

**No CPU fallback:** make this a startup and scheduling invariant, not a preference. CPU may still be used for metadata, serialization, file I/O and deterministic unit tests, but never silently selected for model training or inference. Production server startup should fail if no supported GPU is available.

For the ML framework boundary, I would avoid committing the shared core to Burn or Candle. Keep those as implementation choices inside model plugins. Fahrstuhlmusik currently uses Burn for training and Candle for neural execution; that is useful code to reuse, but it should not become a dependency imposed on every model. Its CPU tests are fine as tests, not as a production execution backend.

## 3. Model and trainer contract

Fahrstuhlmusik's runtime-dispatch approach is the best starting point. Its model runtime already owns model-specific validation, training and generation, while the HTTP handlers dispatch through an interface. The limitation is that this interface currently lives inside the backend and the actual supported capabilities are narrower than the registry's model names might suggest.

I would move and formalize it in `hmmly-ml-core`:

```rust
pub trait ModelRuntime: Send + Sync {
    fn descriptor(&self) -> ModelDescriptor;

    fn validate_artifact(&self, artifact: &ModelArtifact) -> Result<()>;

    fn create_trainer(
        &self,
        device: &dyn ComputeDevice,
        config: TrainingConfig,
    ) -> Result<Box<dyn Trainer>>;

    fn create_inference(
        &self,
        device: &dyn ComputeDevice,
        artifact: &ModelArtifact,
    ) -> Result<Box<dyn InferenceEngine>>;
}

pub trait Trainer: Send {
    async fn train_batch(&mut self, batch: TrainingBatch) -> Result<TrainMetrics>;
    async fn checkpoint(&self) -> Result<ModelArtifact>;
    async fn finish(&mut self) -> Result<TrainingSummary>;
    async fn cancel(&mut self) -> Result<()>;
}

pub trait InferenceEngine: Send {
    async fn infer(&mut self, request: InferenceRequest)
        -> Result<InferenceOutput>;
}
```

The exact async trait mechanics can be adjusted for object safety and the chosen Rust toolchain. The important part is the ownership boundary:

- The **server** knows about registered runtimes, jobs, users, permissions and artifacts.
- The **model runtime** knows about its architecture, weights, validation, training and inference.
- The **compute backend** knows about GPU execution and memory.
- The **client** and **server** use the same model/trainer contract, but instantiate different device implementations.

I would make capability discovery explicit: a runtime can report `train_local`, `train_server`, `infer_local`, `infer_server`, supported backends and required device features. Do not advertise a capability just because a model type exists in a registry. Fahrstuhlmusik's own tests show why: its current public model catalog and actual generation support are not identical.

## 4. Sessions: unify the lifecycle, not the model state

Scriptonait has a useful idea in its GPU actor: one owner touches the GPU, and requests are serialized through a command channel. Its event history and late-subscriber handling are also worth preserving. Fahrstuhlmusik contributes the model library, dataset lifecycle and persistent artifact concepts.

I would move both toward one model-independent session/job system:

| Entity | Meaning |
|---|---|
| **Session** | A durable workspace: owner, model, dataset references, configuration and selected execution policy. |
| **Job** | One operation within a session: training, evaluation, checkpointing or inference. |
| **Artifact** | Immutable model/checkpoint output, identified by ID, version and content hash. |
| **Lease** | Time-limited ownership of a running job/device, preventing two workers from executing it concurrently. |
| **Event** | Ordered progress/status record, with a sequence ID so a client can reconnect without losing its place. |

The lifecycle should be shared across both applications:

`created → queued → running → checkpointing → completed`

with explicit `failed` and `cancelled` terminal states. A paused or suspended job should be represented explicitly rather than hidden in a session status.

I would keep large model weights, training batches and datasets out of the session database. Store metadata and references in a database; store checkpoints, model artifacts and datasets in a filesystem/object store. A session should point to immutable artifact versions, not carry a mutable copy of model weights in memory.

For an initial release, SQLite plus a filesystem artifact store is adequate for a single Vast.ai instance. Define storage traits so PostgreSQL and S3-compatible storage can be added later. For multiple server replicas, use a shared database and a durable event mechanism; an in-process broadcast channel alone is not sufficient. Preserve the good part of scriptonait's event design, but add reconnectable event IDs and durable job state.

## 5. Authentication and authorization

This is where I would reuse `hmmly-auth` rather than write another token parser.

| Component | Recommendation |
|---|---|
| Token signing and verification | `hmmly-auth-core` |
| Axum request authentication | `hmmly-auth-axum` |
| Password login, if needed | `hmmly-auth-opaque` and its WASM client |
| Browser OPAQUE integration | `hmmly-auth-wasm` |
| Application authorization | Policies in `hmmly-ml-server`, backed by your account/session/entitlement store |

`hmmly-auth` already has useful foundations: pinned JWT algorithms, key IDs and rotation, separate user and service token types, issuer/audience checks, token-version revocation, per-session locking and Axum extractors. It deliberately leaves database storage and application authorization to the consuming application, which is the right separation for this design.

I would not use the current optional static bearer-token mechanism from either backend as the production security model. Both currently allow an unset token to disable authentication. Scriptonait also accepts a bare token as well as a Bearer token. Replace that with:

- **Fail closed:** the server refuses to start in production unless signing/verifying keys and required auth configuration are present.
- **Minimum secret strength:** generated secrets should have at least 256 bits of cryptographic randomness. Validate key material at startup; do not merely check that a human password is a certain number of characters.
- **Short-lived scoped tokens:** user tokens identify the user and session; service tokens identify the calling service. Validate issuer, audience, expiry and token type.
- **Revocation:** use token version and `jti` session status for logout, revocation and locking.
- **Authorization per resource:** every session, dataset, model, artifact and job operation checks ownership or explicit permission. A valid JWT alone must not grant access to another user's work.
- **Rate limits and quotas:** constrain login attempts, job creation, GPU time, upload sizes and concurrent jobs per account.
- **No implicit anonymous mode:** a public health/liveness endpoint can remain unauthenticated, but it should expose no sensitive configuration or model information.

One caution: the `hmmly-auth` README says it is pre-release, has no chosen license yet and has not had an independent human security review. I would treat it as a promising candidate, not yet as an audited production security dependency. Resolve licensing and get an independent review before shipping it as the security boundary.

## 6. Where `hmmly-keys` fits

I would use `hmmly-keys` for **optional end-to-end encryption and key verification**, not as a replacement for HTTPS or authentication.

Its current design offers:
- Public-key sealed-box encryption using HPKE with P-256.
- Key fingerprints and key-change pins, so clients can detect an unexpected server-key change.
- Password-wrapped private-key material for client-side key storage.

A sensible division would be:

| Requirement | Mechanism |
|---|---|
| Encrypt all client/server traffic | HTTPS/TLS |
| Authenticate users and services | `hmmly-auth` |
| Authorize access to sessions and artifacts | Application policies and ownership checks |
| Encrypt sensitive uploaded data so the server cannot read it | Optional `hmmly-keys` sealed-box workflow |
| Detect unexpected server identity/key changes | `hmmly-keys` fingerprints and pins |

For example, a client could encrypt a private dataset or artifact to a server's public key before upload. That is useful only if the server does not need to inspect that data to train on it. If the server must process the plaintext, transport TLS is the appropriate protection; encrypting the payload to the server does not protect it from that server.

The `hmmly-keys` README also describes its formats as provisional, without independent human cryptographic review or a chosen license. I would not make it a mandatory dependency in the first server release. Resolve those issues and review the cryptographic protocol before relying on it for sensitive data.

## 7. Vast.ai and Docker deployment

I would make the server a single deployable image with optional backend features:

```toml
[features]
default = ["server", "cuda"]
server = ["dep:axum", "dep:tokio"]
wgpu = ["dep:wgpu"]
cuda = ["dep:cudarc"]
```

The actual feature graph would need to be arranged so browser-only builds do not pull in server or CUDA dependencies.

For Vast.ai, ship a CUDA-enabled Docker image as the first supported production target:

- CUDA runtime/toolkit and NVRTC versions pinned to the versions tested by the CUDA backend.
- NVIDIA container runtime access to the host GPU.
- GPU availability checked before the HTTP listener starts.
- Persistent volume mounted for datasets, checkpoints, model artifacts and session metadata.
- Required auth keys and configuration supplied through secrets/environment, never baked into the image.
- `ALLOWED_ORIGINS` configured explicitly; no permissive CORS.
- Health and readiness checks, with readiness reporting whether a usable GPU and storage are available.
- Configurable port and bind address, with the container listening on `0.0.0.0`.

Fahrstuhlmusik already has a good starting point here: it requires `ALLOWED_ORIGIN`, configures an explicit CORS origin and uses `/app/data` as its default data directory. Scriptonait's permissive CORS layer should be replaced. I would generalize the explicit-origin approach to a validated list of origins, with a production configuration that refuses wildcard origins.

The CUDA image should be the first supported Vast deployment. A separate native wgpu image can support Vulkan-capable environments, but I would not make it a prerequisite for the initial Vast release.

## 8. Concrete extraction plan

This is the order I would actually implement it in. It keeps both applications usable while the shared libraries mature.

| Phase | Extract / implement | What moves from the existing projects |
|---|---|---|
| **1. ML contract** | `hmmly-ml-core` | Fahrstuhlmusik's model artifact envelope, registry and runtime dispatch; scriptonait's model configuration and checkpoint interfaces. |
| **2. Compute** | `hmmly-compute`, `hmmly-compute-wgpu`, `hmmly-compute-cuda` | Scriptonait's single-owner GPU actor and wgpu integration; fahrstuhlmusik's CUDA engine, streams, kernels and NVRTC loading. |
| **3. Session/job system** | `hmmly-ml-session` | Scriptonait's session/run management, event history and checkpoint lifecycle; fahrstuhlmusik's dataset/model library and artifact persistence. |
| **4. Model plugins** | `hmmly-ml-llm`, `hmmly-ml-audio` | Move model-specific training, inference, preprocessing and checkpoint conversion out of both server binaries. |
| **5. Security and API** | `hmmly-ml-server` | Reuse `hmmly-auth-core` and `hmmly-auth-axum`; implement resource authorization, configured CORS, upload limits and common routes. |
| **6. Deployment** | Docker image and Vast configuration | Start from Fahrstuhlmusik's CUDA deployment assumptions; add secrets, persistent storage, health checks and pinned CUDA dependencies. |

The first two applications then become small compositions:

```text
scriptonait
  ├── hmmly-ml-llm
  ├── hmmly-compute-wgpu
  ├── hmmly-compute-cuda       (native CUDA client, if wanted)
  └── hmmly-ml-server          (remote training/inference)

fahrstuhlmusik
  ├── hmmly-ml-audio
  ├── hmmly-compute-cuda
  └── hmmly-ml-server
```

The browser client can use the same model and trainer contracts with `hmmly-compute-wgpu`; the server can use CUDA or native wgpu. The server does not need to know whether a model is an LLM, audio transformer or another model family.

## 9. Existing code: keep, move, or replace

| Existing code | Decision |
|---|---|
| Scriptonait `gpu_actor.rs` | **Keep the ownership/actor design**, move it into `hmmly-compute` and generalize it beyond the LLM trainer. |
| Scriptonait `protocol.rs` | **Replace its app-specific wire protocol** with common session/job/artifact APIs; retain model-specific payloads as plugin-defined data. |
| Scriptonait `llm-core` | **Move model-specific parts** into `hmmly-ml-llm`; move only generic artifact/checkpoint contracts into core. |
| Fahrstuhlmusik `ModelArtifact` and `ModelRegistry` | **Move and generalize** into `hmmly-ml-core`; keep architecture-specific validation in the plugin. |
| Fahrstuhlmusik `GpuEngine` | **Move CUDA mechanics** into `hmmly-compute-cuda`; keep model-specific kernels with the model plugin unless they are genuinely reusable. |
| Fahrstuhlmusik `dataset_*`, `audio_*`, `codec_*` | **Keep in `hmmly-ml-audio`**; these are audio-domain features, not generic server responsibilities. |
| Fahrstuhlmusik `neural_runtime.rs` and `burn_training.rs` | **Keep as model implementation code**, adapting them to the shared runtime/trainer interfaces. |
| Both `main.rs` files and route handlers | **Reduce to composition and app-specific configuration**; shared routes and middleware live in `hmmly-ml-server`. |
| Both existing token checks | **Remove** and replace with the `hmmly-auth` integration plus application-level authorization. |

Useful source files to use as the extraction starting points:

- [Scriptonait GPU actor](https://github.com/biffjezos/scriptonait/blob/dev/crates/llm-server/src/gpu_actor.rs)
- [Scriptonait wire protocol](https://github.com/biffjezos/scriptonait/blob/dev/crates/llm-server/src/protocol.rs)
- [Scriptonait current authentication middleware](https://github.com/biffjezos/scriptonait/blob/dev/crates/llm-server/src/auth.rs)
- [Fahrstuhlmusik model registry](https://github.com/biffjezos/fahrstuhlmusik/blob/main/backend/src/model_registry.rs)
- [Fahrstuhlmusik backend and runtime dispatch](https://github.com/biffjezos/fahrstuhlmusik/blob/main/backend/src/main.rs)
- [Fahrstuhlmusik neural runtime](https://github.com/biffjezos/fahrstuhlmusik/blob/main/backend/src/neural_runtime.rs)
- [hmmly-auth architecture](https://github.com/biffjezos/hmmly-auth/blob/main/ARCHITECTURE.md)
- [hmmly-keys design and status](https://github.com/biffjezos/hmmly-keys)

**My strongest recommendation:** build `hmmly-ml-core` first, then `hmmly-compute`, then `hmmly-ml-session`. Those three define the boundaries that prevent future duplication. Keep the LLM and audio code as independent plugins, and make the server a thin, secure host for them.
