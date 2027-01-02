//! Node-API bindings for `headroom-core`.
//!
//! This is the thin native half of the `headroom-ai-native` npm package;
//! `../index.js` validates arguments and turns results into the public shapes
//! documented in `../index.d.ts`. Everything here calls the same dispatchers
//! the Rust proxy uses, so a request compressed in-process comes out the same
//! as one sent through it.
//!
//! Like the proxy, compression fails open: a body that cannot be compressed
//! is reported as unchanged with a reason, never as a thrown error.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::Arc;

use headroom_core::ccr::{from_config, CcrBackendConfig, CcrStore, DEFAULT_CAPACITY, DEFAULT_TTL};
use headroom_core::compute_frozen_count;
use headroom_core::transforms::live_zone::{
    compress_anthropic_live_zone_with_ccr, compress_openai_chat_live_zone,
    compress_openai_responses_live_zone, AuthMode, BlockAction, BlockOutcome, ExclusionReason,
    LiveZoneError, LiveZoneOutcome, DEFAULT_MODEL,
};
use napi::bindgen_prelude::{AsyncTask, Buffer};
use napi::{Env, Error, Result, Status, Task};
use napi_derive::napi;
use serde_json::Value;

/// Request shape, by provider endpoint.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Anthropic,
    OpenAiChat,
    OpenAiResponses,
}

impl Format {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "anthropic" => Ok(Self::Anthropic),
            "openai-chat" => Ok(Self::OpenAiChat),
            "openai-responses" => Ok(Self::OpenAiResponses),
            other => Err(Error::new(
                Status::InvalidArg,
                format!("unknown request format {other:?}"),
            )),
        }
    }
}

/// What happened to one block. Fields that do not apply to `action` are absent.
#[napi(object)]
#[derive(Default)]
pub struct NativeBlock {
    pub message_index: u32,
    pub block_index: Option<u32>,
    pub block_type: String,
    pub action: String,
    pub strategy: Option<String>,
    pub content_type: Option<String>,
    pub reason: Option<String>,
    pub original_bytes: Option<u32>,
    pub compressed_bytes: Option<u32>,
    pub original_tokens: Option<u32>,
    pub compressed_tokens: Option<u32>,
}

#[napi(object)]
pub struct NativeResult {
    /// The rewritten request; absent when the caller should send its own.
    pub body: Option<Buffer>,
    /// Why the body could not be looked at, when it could not.
    pub reason: Option<String>,
    pub tokens_saved: u32,
    pub transforms_applied: Vec<String>,
    pub frozen_message_count: u32,
    pub blocks: Vec<NativeBlock>,
}

/// Owned result of a compression, built off the JS thread.
pub struct Outcome {
    body: Option<Vec<u8>>,
    reason: Option<&'static str>,
    tokens_saved: usize,
    transforms_applied: Vec<&'static str>,
    frozen_message_count: usize,
    blocks: Vec<BlockOutcome>,
}

impl Outcome {
    fn passthrough(reason: &'static str) -> Self {
        Self {
            body: None,
            reason: Some(reason),
            tokens_saved: 0,
            transforms_applied: Vec::new(),
            frozen_message_count: 0,
            blocks: Vec::new(),
        }
    }
}

impl From<Outcome> for NativeResult {
    fn from(o: Outcome) -> Self {
        Self {
            body: o.body.map(Buffer::from),
            reason: o.reason.map(str::to_string),
            tokens_saved: clamp(o.tokens_saved),
            transforms_applied: o.transforms_applied.iter().map(|s| s.to_string()).collect(),
            frozen_message_count: clamp(o.frozen_message_count),
            blocks: o.blocks.into_iter().map(NativeBlock::from).collect(),
        }
    }
}

impl From<BlockOutcome> for NativeBlock {
    fn from(outcome: BlockOutcome) -> Self {
        let mut block = NativeBlock {
            message_index: clamp(outcome.message_index),
            block_index: outcome.block_index.map(clamp),
            block_type: outcome.block_type,
            ..Default::default()
        };
        let action = match outcome.action {
            BlockAction::NoCompressionApplied { content_type } => {
                block.content_type = Some(content_type);
                "unchanged"
            }
            BlockAction::Compressed {
                strategy,
                original_bytes,
                compressed_bytes,
                original_tokens,
                compressed_tokens,
            } => {
                block.strategy = Some(strategy.to_string());
                block.original_bytes = Some(clamp(original_bytes));
                block.compressed_bytes = Some(clamp(compressed_bytes));
                block.original_tokens = Some(clamp(original_tokens));
                block.compressed_tokens = Some(clamp(compressed_tokens));
                "compressed"
            }
            BlockAction::RejectedNotSmaller {
                strategy,
                original_bytes,
                compressed_bytes,
                original_tokens,
                compressed_tokens,
            } => {
                block.strategy = Some(strategy.to_string());
                block.original_bytes = Some(clamp(original_bytes));
                block.compressed_bytes = Some(clamp(compressed_bytes));
                block.original_tokens = Some(clamp(original_tokens));
                block.compressed_tokens = Some(clamp(compressed_tokens));
                "not_smaller"
            }
            BlockAction::BelowByteThreshold {
                content_type,
                byte_count,
                ..
            } => {
                block.content_type = Some(content_type.to_string());
                block.original_bytes = Some(clamp(byte_count));
                "below_threshold"
            }
            BlockAction::CompressorError { strategy, error } => {
                block.strategy = Some(strategy.to_string());
                block.reason = Some(error);
                "error"
            }
            BlockAction::Excluded { reason } => {
                let reason = match reason {
                    ExclusionReason::BelowFrozenFloor => "frozen",
                    ExclusionReason::AboveLiveZone => "above_live_zone",
                    ExclusionReason::HotZoneBlockType => "hot_zone_block",
                    ExclusionReason::RetrievalOutput => "retrieval_output",
                };
                block.reason = Some(reason.to_string());
                "excluded"
            }
        };
        block.action = action.to_string();
        block
    }
}

fn clamp(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// One compression, detached from JS so it can run on any thread.
pub struct Job {
    format: Format,
    body: Vec<u8>,
    model: Option<String>,
    frozen_message_count: usize,
    store: Option<Arc<dyn CcrStore>>,
}

impl Job {
    fn new(
        format: String,
        body: Buffer,
        model: Option<String>,
        frozen_message_count: u32,
        store: Option<&NativeCcrStore>,
    ) -> Result<Self> {
        Ok(Self {
            format: Format::parse(&format)?,
            // Copied, so JS may reuse the buffer while a worker reads this.
            body: body.to_vec(),
            model,
            frozen_message_count: frozen_message_count as usize,
            store: store.map(|s| Arc::clone(&s.inner)),
        })
    }

    /// A panic must not cross the FFI boundary: on a libuv worker it would
    /// abort the whole Node process.
    fn run(&self) -> Outcome {
        catch_unwind(AssertUnwindSafe(|| self.dispatch()))
            .unwrap_or_else(|_| Outcome::passthrough("internal_error"))
    }

    fn dispatch(&self) -> Outcome {
        let Ok(parsed) = serde_json::from_slice::<Value>(&self.body) else {
            return Outcome::passthrough("body_not_json");
        };
        let model = self
            .model
            .as_deref()
            .or_else(|| parsed.get("model").and_then(Value::as_str))
            .unwrap_or(DEFAULT_MODEL);
        // `cache_control` markers always hold: the caller can freeze more of
        // the conversation than they do, never less.
        let frozen = match self.format {
            Format::Anthropic => compute_frozen_count(&parsed).max(self.frozen_message_count),
            _ => 0,
        };
        let result = match self.format {
            Format::Anthropic => compress_anthropic_live_zone_with_ccr(
                &self.body,
                frozen,
                AuthMode::Unknown,
                model,
                self.store.as_deref(),
            ),
            Format::OpenAiChat => {
                compress_openai_chat_live_zone(&self.body, AuthMode::Unknown, model)
            }
            Format::OpenAiResponses => {
                compress_openai_responses_live_zone(&self.body, AuthMode::Unknown, model)
            }
        };
        let (body, manifest) = match result {
            Ok(LiveZoneOutcome::Modified { new_body, manifest }) => {
                let json: Box<str> = new_body.into();
                (Some(String::from(json).into_bytes()), manifest)
            }
            Ok(LiveZoneOutcome::NoChange { manifest }) => (None, manifest),
            Err(LiveZoneError::BodyNotJson(_)) => return Outcome::passthrough("body_not_json"),
            Err(LiveZoneError::NoMessagesArray) => return Outcome::passthrough("no_messages"),
        };
        Outcome {
            body,
            reason: None,
            tokens_saved: manifest.tokens_saved(),
            transforms_applied: manifest.transforms_applied(),
            frozen_message_count: manifest.messages_below_frozen_floor,
            blocks: manifest.block_outcomes,
        }
    }
}

pub struct CompressTask(Job);

impl Task for CompressTask {
    type Output = Outcome;
    type JsValue = NativeResult;

    fn compute(&mut self) -> Result<Self::Output> {
        Ok(self.0.run())
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output.into())
    }
}

/// Compress on the libuv thread pool.
#[napi]
pub fn compress(
    format: String,
    body: Buffer,
    model: Option<String>,
    frozen_message_count: u32,
    store: Option<&NativeCcrStore>,
) -> Result<AsyncTask<CompressTask>> {
    let job = Job::new(format, body, model, frozen_message_count, store)?;
    Ok(AsyncTask::new(CompressTask(job)))
}

/// Compress on the calling thread.
#[napi]
pub fn compress_sync(
    format: String,
    body: Buffer,
    model: Option<String>,
    frozen_message_count: u32,
    store: Option<&NativeCcrStore>,
) -> Result<NativeResult> {
    let job = Job::new(format, body, model, frozen_message_count, store)?;
    Ok(job.run().into())
}

#[napi(object)]
pub struct NativeDetection {
    pub content_type: String,
    pub confidence: f64,
}

#[napi]
pub fn detect_content_type(content: String) -> Result<NativeDetection> {
    catch_unwind(|| headroom_core::transforms::detect_content_type(&content))
        .map(|d| NativeDetection {
            content_type: d.content_type.as_str().to_string(),
            confidence: d.confidence,
        })
        .map_err(|_| Error::new(Status::GenericFailure, "content detection failed"))
}

/// Originals of compressed blocks, keyed by the hash in their `<<ccr:HASH>>`
/// marker.
#[napi]
pub struct NativeCcrStore {
    inner: Arc<dyn CcrStore>,
}

#[napi]
impl NativeCcrStore {
    /// SQLite at `path`, or in memory without one.
    #[napi(constructor)]
    pub fn new(
        path: Option<String>,
        capacity: Option<u32>,
        ttl_seconds: Option<u32>,
    ) -> Result<Self> {
        let ttl_seconds = ttl_seconds.map_or(DEFAULT_TTL.as_secs(), u64::from);
        let config = match path {
            Some(path) => CcrBackendConfig::Sqlite {
                path: PathBuf::from(path),
                ttl_seconds,
            },
            None => CcrBackendConfig::InMemory {
                capacity: capacity.map_or(DEFAULT_CAPACITY, |c| c as usize),
                ttl_seconds,
            },
        };
        let store =
            from_config(&config).map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(Self {
            inner: Arc::from(store),
        })
    }

    #[napi]
    pub fn get(&self, hash: String) -> Option<String> {
        self.inner.get(&hash)
    }

    #[napi(getter)]
    pub fn size(&self) -> u32 {
        clamp(self.inner.len())
    }
}
