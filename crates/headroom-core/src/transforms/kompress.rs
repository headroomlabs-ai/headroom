//! Kompress — Rust port of `headroom.transforms.kompress_compressor`.
//!
//! A ModernBERT token compressor for prose / plain-text tool outputs.
//! Where SmartCrusher/Log/Search/Diff are deterministic structural
//! compressors, Kompress is an **ML** compressor: it runs the trained
//! `chopratejas/kompress-v2-base` model (a fine-tune of
//! `answerdotai/ModernBERT-base` with a token keep/discard head + a
//! span-importance CNN head, exported to ONNX) and keeps only the words
//! the model scores as salient.
//!
//! # Model layering
//!
//! - **Inference weights:** `chopratejas/kompress-v2-base` — the ONNX
//!   artifact (`onnx/kompress-int8-wo.onnx`, weight-only int8 via the
//!   `com.microsoft` `MatMulNBits` contrib op; falls through to
//!   `onnx/kompress-fp32.onnx` then `onnx/kompress-int8.onnx`). This is
//!   *the model behind text compression*.
//! - **Tokenizer:** `answerdotai/ModernBERT-base`'s `tokenizer.json`.
//!   Kompress is a fine-tune of ModernBERT and reuses its exact vocab,
//!   so the kompress repo ships no tokenizer of its own.
//!
//! # ONNX contract
//!
//! Inputs `input_ids` + `attention_mask` (both `int64`, shape
//! `[batch, seq]`); output `final_scores` (`f32`, shape `[batch, seq]`)
//! — per-token salience in `[0, 1]` with the dual-head logic baked into
//! the graph. Keep decision is `score > 0.5`.
//!
//! # Compression path (mirrors the Python ONNX/proxy path exactly)
//!
//! 1. Split words like Python's `str.split()`, remembering each word's
//!    line. Fewer than `min_words` (64) words, or a degraded instance
//!    (failed canary, failure latch) → passthrough.
//! 2. From each chunk start, take up to `chunk_words` (default 350) words and
//!    tokenize them as **pre-tokenized** input (`is_split_into_words=True`
//!    in `transformers`), truncating to 512 tokens. Only the words the
//!    tokenizer kept whole are scored; the next chunk starts at the first
//!    word it cut. A word too long for any window is kept.
//! 3. Run ONNX → `final_scores`. Reduce to **max score per word**.
//! 4. Keep word `w` (global index `w + chunk_start`) when its max score
//!    exceeds the threshold (default 0.5), or, when `target_ratio` is
//!    set, when it is in the top-`ratio` fraction by score. Must-keep words
//!    (numbers, paths, flags, negations, ...) and every word of a tabular
//!    row are kept regardless.
//! 5. Emit the kept words in original order: a space between words of one
//!    source line, a newline where they cross lines.
//!
//! Between chunks, the request deadline keeps the rest verbatim, and the
//! time budget or a busy execution slot passes the input through (see
//! "Safety bounds" below).
//!
//! # Parity
//!
//! Byte-exact against the Python reference on the ONNX path: tokenizer
//! `input_ids`/`word_ids` reproduce `transformers` exactly, ONNX scores
//! match to ~1e-6 (far below the 0.5 threshold), and the kept-word set +
//! joined output match byte-for-byte. See
//! `tests/parity/fixtures/kompress/` and `KompressComparator` in
//! `crates/headroom-parity`.
//!
//! # CCR
//!
//! This engine returns the compressed string only. CCR offload of the
//! dropped words (so the model can retrieve the original on demand) is
//! handled by the live-zone dispatcher via [`crate::ccr::CcrStore`],
//! exactly as for the Search/Log/Diff compressors — not inside this
//! engine. The Python reference's inline `[N items compressed... hash=]`
//! marker is intentionally **not** reproduced; the Rust side uses the
//! canonical `<<ccr:HASH>>` marker convention.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use regex::Regex;

use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;
use thiserror::Error;
use tokenizers::tokenizer::TruncationParams;
use tokenizers::{EncodeInput, InputSequence, Tokenizer};

// ─── Tunable defaults (parity-pinned to kompress-v2-base) ───────────────

/// HuggingFace repo holding the trained ONNX weights.
pub const DEFAULT_MODEL_ID: &str = "chopratejas/kompress-v2-base";
/// HuggingFace repo holding the tokenizer Kompress reuses.
pub const DEFAULT_TOKENIZER_REPO: &str = "answerdotai/ModernBERT-base";
/// Pinned commits of [`DEFAULT_MODEL_ID`] and [`DEFAULT_TOKENIZER_REPO`], the
/// snapshots the cache-only loader reads. Keep each equal to its entry in
/// `_PINNED_REVISIONS` (`headroom/onnx_runtime.py`), which is what the Python
/// side downloads; `tests/test_kompress_rust_pins.py` enforces it.
///
/// The same two commits live in [`crate::hf_pins`], which every download and
/// cache path resolves through; `hf_pins::tests::kompress_constants_agree_with
/// _the_pin_table` keeps the two from drifting. They are literals here because
/// the Python parity test reads this file's source text.
pub const DEFAULT_MODEL_REVISION: &str = "b1563631b35bfdcee37587ad530147497d820d4c";
pub const DEFAULT_TOKENIZER_REVISION: &str = "8949b909ec900327062f0ebf497f51aef5e6f0c8";
/// Words per inference chunk. Coupled to the model's training window;
/// kompress-v2-base was trained for 350.
pub const DEFAULT_CHUNK_WORDS: usize = 350;
/// Keep a word when its max per-token score exceeds this. Matches the
/// ONNX `get_keep_mask` hard-coded `> 0.5`.
pub const DEFAULT_SCORE_THRESHOLD: f32 = 0.5;
/// Floor under [`KompressConfig::min_words`]: inputs shorter than this many
/// words always pass through, whatever the config says.
pub const MIN_WORDS: usize = 10;
/// Default [`KompressConfig::min_words`], Python's `min_input_words`.
/// Word-dropping below this size is a net loss: a retrieval marker alone is
/// ~20 words, and short blocks are disproportionately instruction-like
/// (banners, section headers) where dropped words read as garbling.
pub const DEFAULT_MIN_INPUT_WORDS: usize = 64;
/// Max ModernBERT sequence length per chunk (truncation bound).
pub const MAX_SEQ_LEN: usize = 512;

/// ONNX artifact candidates, tried in order. The first is a fp32 model whose
/// input shape is frozen to a static `[1, MAX_SEQ_LEN]` — required by the
/// OpenVINO **NPU** EP, which cannot compile dynamic `seq` (it hangs during
/// graph compilation on the dynamic-shape variants). When a static model is
/// loaded, `ChunkScorer::score` right-pads each chunk to its fixed length (detected
/// via [`detect_static_seq`]); dynamic models take the chunk's natural length
/// and pay no padding cost. The static model is absent from a vanilla install
/// (it is generated separately for NPU deployments), so this entry is simply
/// skipped on CPU/GPU. The remaining variants are the dynamic fall-throughs:
/// weight-only int8 (smallest; `MatMulNBits`, unsupported on NPU), then dynamic
/// fp32 (lossless reference), then the v1-era dynamic int8. A candidate is
/// skipped on download miss or on session-load failure.
pub const ONNX_CANDIDATES: &[&str] = &[
    "onnx/kompress-fp32-static512.onnx",
    "onnx/kompress-int8-wo.onnx",
    "onnx/kompress-fp32.onnx",
    "onnx/kompress-int8.onnx",
];

// ─── Types ──────────────────────────────────────────────────────────────

/// Configuration for [`Kompress`]. Field defaults match kompress-v2-base;
/// domain-specific models override `model_id` + `chunk_words` together.
#[derive(Debug, Clone)]
pub struct KompressConfig {
    pub model_id: String,
    pub tokenizer_repo: String,
    pub chunk_words: usize,
    pub score_threshold: f32,
    /// Inputs with fewer words pass through untouched. Values below
    /// [`MIN_WORDS`] are raised to it.
    pub min_words: usize,
    /// Commit SHA to fetch `model_id` at. `None` uses the pinned revision from
    /// [`crate::hf_pins`] (or the default branch for an unpinned/custom repo).
    pub model_revision: Option<String>,
    /// Commit SHA to fetch `tokenizer_repo` at, same rules as
    /// [`Self::model_revision`].
    pub tokenizer_revision: Option<String>,
}

impl Default for KompressConfig {
    fn default() -> Self {
        Self {
            model_id: DEFAULT_MODEL_ID.to_string(),
            tokenizer_repo: DEFAULT_TOKENIZER_REPO.to_string(),
            chunk_words: DEFAULT_CHUNK_WORDS,
            score_threshold: DEFAULT_SCORE_THRESHOLD,
            min_words: DEFAULT_MIN_INPUT_WORDS,
            model_revision: None,
            tokenizer_revision: None,
        }
    }
}

/// Result of a Kompress compression. Mirrors the Python `KompressResult`
/// fields that the proxy path populates (CCR `cache_key` is owned by the
/// dispatcher, not this engine).
#[derive(Debug, Clone, PartialEq)]
pub struct KompressResult {
    pub compressed: String,
    pub original: String,
    /// Whitespace-split word count of the input.
    pub original_tokens: usize,
    /// Word count of the output.
    pub compressed_tokens: usize,
    /// `compressed_tokens / original_tokens`, computed in f64 to match the
    /// Python reference's `float` division bit-for-bit.
    pub compression_ratio: f64,
    pub model_used: String,
}

impl KompressResult {
    /// Words dropped (never negative).
    pub fn tokens_saved(&self) -> usize {
        self.original_tokens.saturating_sub(self.compressed_tokens)
    }

    /// True when nothing was compressed (output == input word stream).
    pub fn is_passthrough(&self) -> bool {
        self.compressed_tokens == self.original_tokens
    }
}

/// Per-call options for [`Kompress::compress_with`], mirroring the keyword
/// arguments of Python's `KompressCompressor.compress()`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompressOptions {
    /// Keep the top `target_ratio` fraction of words by score instead of
    /// the threshold rule. The proxy never sets this.
    pub target_ratio: Option<f64>,
    /// When the request began, so every block of one request shares one
    /// `HEADROOM_COMPRESSION_DEADLINE_MS` deadline (#3693). `None` starts
    /// the clock at this call.
    pub deadline_started_at: Option<Instant>,
    /// Lowers this call's time budget to what the caller's request-scoped
    /// ML budget has left (#3721).
    pub time_budget_cap: Option<Duration>,
}

#[derive(Debug, Error)]
pub enum KompressError {
    #[error("failed to load tokenizer for `{repo}`: {source}")]
    Tokenizer {
        repo: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("failed to download `{repo}` from HuggingFace Hub: {source}")]
    Hub {
        repo: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("no loadable ONNX artifact in `{model_id}` (tried {tried:?}): {source}")]
    Onnx {
        model_id: String,
        tried: Vec<String>,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// `HEADROOM_OFFLINE` is set, so the Hub fetch was refused before any
    /// socket was opened. A separate variant from [`Self::Hub`] for the same
    /// reason as [`crate::tokenizer::HfTokenizerError::Offline`]: retrying or
    /// falling back on a policy refusal is just a slower refusal.
    #[error(transparent)]
    Offline(#[from] crate::offline::OfflineEgressBlocked),
}

// ─── Compressor ─────────────────────────────────────────────────────────

/// A loaded Kompress model + tokenizer. Construct once (model load is
/// expensive) and share; `compress` takes `&self`.
///
/// One inference runs at a time, through an execution slot with a bounded
/// wait — matching the Python reference, which caps ONNX execution to one
/// concurrent call (the CPU provider does not parallelize the batch
/// dimension for this model). The session `Mutex` only provides the
/// `&mut Session` that `run` needs.
pub struct Kompress {
    config: KompressConfig,
    tokenizer: Tokenizer,
    session: Mutex<Session>,
    /// `Some(n)` when the loaded ONNX has a **fixed** sequence dimension (a
    /// static `[1, n]` input), in which case `ChunkScorer::score` right-pads every
    /// chunk to `n`. `None` for the usual dynamic-`seq` models, which take the
    /// chunk's natural length. Detected from the session's `input_ids` shape
    /// (see [`detect_static_seq`]). The static path exists for execution
    /// providers that cannot compile dynamic shapes (OpenVINO NPU); masked
    /// padding leaves the real-token scores unchanged, so output is identical.
    static_seq: Option<usize>,
    /// Per-instance safety state: the execution slot and the cached
    /// request deadline.
    guards: Guards,
}

impl std::fmt::Debug for Kompress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kompress")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Inspect a built session's `input_ids` input: return `Some(n)` if its
/// sequence dimension is a fixed `n > 0` (a static-shape model), else `None`
/// (dynamic `seq`). ONNX inputs are `[batch, seq]`; a dynamic dim is reported
/// as `-1` by ONNX Runtime.
fn detect_static_seq(session: &Session) -> Option<usize> {
    let outlet = session.inputs().iter().find(|o| o.name() == "input_ids")?;
    let seq = *outlet.dtype().tensor_shape()?.get(1)?;
    (seq > 0).then_some(seq as usize)
}

impl Kompress {
    /// Wrap built artifacts into a `Kompress`, detecting whether the loaded
    /// model has a static sequence length (so `ChunkScorer::score` knows to pad).
    fn assemble(config: KompressConfig, tokenizer: Tokenizer, session: Session) -> Self {
        let static_seq = detect_static_seq(&session);
        Self {
            config,
            tokenizer,
            session: Mutex::new(session),
            static_seq,
            guards: Guards::default(),
        }
    }

    /// Build from local artifact paths — no network. Used by tests and
    /// the parity harness against the on-disk HuggingFace cache.
    pub fn from_files(
        tokenizer_path: impl AsRef<Path>,
        onnx_path: impl AsRef<Path>,
        config: KompressConfig,
    ) -> Result<Self, KompressError> {
        let tokenizer = load_tokenizer(tokenizer_path.as_ref(), &config.tokenizer_repo)?;
        let session = build_session(onnx_path.as_ref()).map_err(|e| KompressError::Onnx {
            model_id: config.model_id.clone(),
            tried: vec![onnx_path.as_ref().display().to_string()],
            source: e,
        })?;
        Ok(Self::assemble(config, tokenizer, session))
    }

    /// Build by resolving artifacts from the HuggingFace Hub (cache-first,
    /// downloading on miss). Blocking - call off the hot path. Tries the
    /// [`ONNX_CANDIDATES`] in order.
    ///
    /// Both the model repo and the tokenizer repo are fetched at their pinned
    /// commit (`crate::hf_pins`), not `main`. The ONNX weights and the
    /// tokenizer they were exported against are one artifact pair: floating
    /// either changes compression output with no change here (GH #4939).
    /// [`KompressConfig`] carries optional `model_revision`/`tokenizer_revision`
    /// overrides for a caller with its own snapshot.
    pub fn from_pretrained(config: KompressConfig) -> Result<Self, KompressError> {
        // Pinned commits, resolved first (GH #4939): `Api::model` hard-codes
        // `main`, so every fetch below names its revision.
        let model_revision =
            crate::hf_pins::resolve(&config.model_id, config.model_revision.as_deref());
        let tokenizer_revision =
            crate::hf_pins::resolve(&config.tokenizer_repo, config.tokenizer_revision.as_deref());

        // Warm-cache path, network-free, mirroring `HfTokenizer::from_pretrained_at`.
        // `hf-hub` resolves every revision through `refs/<revision>`, but
        // Python's `huggingface_hub` writes `snapshots/<sha>/` with no
        // `refs/<sha>`, so a Python-seeded pin was a miss here and re-downloaded.
        // Reading the snapshot directly first makes that a hit — and lets an
        // air-gapped host serve a pre-seeded pin instead of refusing.
        //
        // The tokenizer is resolved separately from the weights and carried
        // into the fallback: when it is cached but the weights are not, asking
        // `hf-hub` for the tokenizer again would turn a cache hit into a
        // download request, and a failing tokenizer endpoint would abort before
        // the weights were ever requested. A cached tokenizer is reused as-is.
        let cached = Self::cached_tokenizer(&config);
        if let Some(kompress) = Self::from_cached_pair(&config, cached.as_ref(), model_revision) {
            return Ok(kompress);
        }

        // Air-gap chokepoint, shared with the tokenizer and embedder:
        // `hf_cache::hub_api` runs the guard before it builds the client (the
        // `ureq` agent and endpoint resolution happen in that constructor), and
        // it reads `HF_ENDPOINT`, `HF_TOKEN` and the one Hub cache directory
        // Python uses. Plain `Api::new()` honours none of those, so it would
        // write into `~/.cache` while the cache-first read above looks
        // elsewhere — and ignore a mirror or a gated-repo token.
        //
        // A caller that has the files outside the Hub cache should use
        // [`Self::from_files`], which is network-free by construction.
        let Some(cache) = crate::hf_cache::hub_cache_dir() else {
            // Offline still wins: the caller treats `Offline` as final, and a
            // missing cache directory is no reason to report a Hub failure.
            crate::offline::guard_egress("Kompress model download", &config.model_id)?;
            return Err(KompressError::Hub {
                repo: config.model_id.clone(),
                source: "no HuggingFace cache directory (set HF_HUB_CACHE or HF_HOME)".into(),
            });
        };
        let api = crate::hf_cache::hub_api(&cache, "Kompress model download", &config.model_id)
            .map_err(|e| match e {
                crate::hf_cache::HubApiError::Offline(blocked) => KompressError::Offline(blocked),
                crate::hf_cache::HubApiError::Build(source) => KompressError::Hub {
                    repo: config.model_id.clone(),
                    source: Box::new(source),
                },
            })?;

        // Only when nothing usable came from the cache: a `hf-hub` fetch here
        // would re-download the tokenizer we already have on disk.
        let tokenizer = match cached {
            Some(tokenizer) => tokenizer,
            None => {
                let tokenizer_api = match tokenizer_revision {
                    Some(rev) => api.repo(hf_hub::Repo::with_revision(
                        config.tokenizer_repo.clone(),
                        hf_hub::RepoType::Model,
                        rev.to_string(),
                    )),
                    None => api.model(config.tokenizer_repo.clone()),
                };
                let tok_path =
                    tokenizer_api
                        .get("tokenizer.json")
                        .map_err(|e| KompressError::Hub {
                            repo: config.tokenizer_repo.clone(),
                            source: Box::new(e),
                        })?;
                load_tokenizer(&tok_path, &config.tokenizer_repo)?
            }
        };

        let model_api = match model_revision {
            Some(rev) => api.repo(hf_hub::Repo::with_revision(
                config.model_id.clone(),
                hf_hub::RepoType::Model,
                rev.to_string(),
            )),
            None => api.model(config.model_id.clone()),
        };
        let mut last_err: Option<Box<dyn std::error::Error + Send + Sync>> = None;
        let mut tried: Vec<String> = Vec::new();
        for candidate in ONNX_CANDIDATES {
            tried.push((*candidate).to_string());
            let onnx_path: PathBuf = match model_api.get(candidate) {
                Ok(p) => p,
                Err(e) => {
                    last_err = Some(Box::new(e));
                    continue;
                }
            };
            match build_session(&onnx_path) {
                Ok(session) => {
                    return Ok(Self::assemble(config, tokenizer, session));
                }
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            }
        }
        Err(KompressError::Onnx {
            model_id: config.model_id.clone(),
            tried,
            source: last_err.unwrap_or_else(|| "no ONNX candidates configured".to_string().into()),
        })
    }

    /// Build from the Hub cache alone when **both** pinned artifacts are
    /// present: the tokenizer and one of the [`ONNX_CANDIDATES`]. Returns
    /// `Ok(None)`-shaped `None` otherwise, so the caller continues to the
    /// network path.
    ///
    /// Exactly one snapshot per repo — [`hf_cache_file_at`] — so a candidate
    /// that exists only under a different cached revision is a miss, and the
    /// tokenizer and weights always come from the same commit.
    ///
    /// `cached_tokenizer` is the tokenizer already loaded from that snapshot,
    /// loaded here so the caller can reuse it when the weights still have to be
    /// fetched.
    fn from_cached_pair(
        config: &KompressConfig,
        cached_tokenizer: Option<&Tokenizer>,
        model_revision: Option<&str>,
    ) -> Option<Self> {
        let tokenizer = cached_tokenizer?;
        for candidate in ONNX_CANDIDATES {
            let rel: Vec<&str> = candidate.split('/').collect();
            let Some(onnx_path) = hf_cache_file_at(&config.model_id, &rel, model_revision) else {
                continue;
            };
            if let Ok(session) = build_session(&onnx_path) {
                return Some(Self::assemble(config.clone(), tokenizer.clone(), session));
            }
        }
        None
    }

    /// The tokenizer for `config` from the Hub cache at its pin, if present.
    ///
    /// Loaded before the pair check so the fallback can reuse it: a cached
    /// tokenizer must never be re-fetched just because the weights were not
    /// cached, or a hit becomes a request that can fail first.
    fn cached_tokenizer(config: &KompressConfig) -> Option<Tokenizer> {
        let revision =
            crate::hf_pins::resolve(&config.tokenizer_repo, config.tokenizer_revision.as_deref());
        let path = hf_cache_file_at(&config.tokenizer_repo, &["tokenizer.json"], revision)?;
        load_tokenizer(&path, &config.tokenizer_repo).ok()
    }
    /// Cache-only construction: resolve the tokenizer + ONNX artifact from
    /// the local HuggingFace cache **without ever hitting the network**, and
    /// return `Ok(None)` when they are not present (or no candidate loads).
    ///
    /// This is the Rust mirror of the Python reference's
    /// `allow_download=False` path (`KompressModelNotCached` → defer): it lets
    /// the live-zone dispatcher attempt a load on a hot path without risking a
    /// blocking 261 MB download. When the model isn't cached the caller passes
    /// plain text through untouched, exactly as Python does when Kompress is
    /// unavailable.
    pub fn from_cache(config: KompressConfig) -> Result<Option<Self>, KompressError> {
        let Some(tok_path) = hf_cache_file_at(
            &config.tokenizer_repo,
            &["tokenizer.json"],
            config.tokenizer_revision.as_deref(),
        ) else {
            // Diagnostic: a `None` here is the #1 cause of a silent
            // `kompress_ready=false`. Name the repo, the cache and the revision
            // looked in so operators don't have to guess between "not
            // downloaded" and
            // "present but unreadable" (e.g. HF symlinks over `\\wsl$`, which
            // native Windows can't follow — `is_file()` returns false on
            // the unresolved symlink). Cache-only, so this is a defer, not an
            // error: the caller passes plain text through.
            tracing::warn!(
                event = "kompress_cache_miss",
                stage = "tokenizer",
                tokenizer_repo = %config.tokenizer_repo,
                revision = %cache_revision(&config.tokenizer_repo),
                hub_cache = ?crate::hf_cache::hub_cache_dir(),
                "Kompress deferred: tokenizer.json not found in the HF cache at the \
                 pinned revision (not downloaded yet — the Python side fetches the \
                 pin on its next Kompress load — or present but unreadable, e.g. HF \
                 symlinks over \\\\wsl$ which native Windows cannot follow)"
            );
            return Ok(None);
        };
        let tokenizer = load_tokenizer(&tok_path, &config.tokenizer_repo)?;
        let mut found_onnx = false;
        for candidate in ONNX_CANDIDATES {
            let rel: Vec<&str> = candidate.split('/').collect();
            let Some(onnx_path) =
                hf_cache_file_at(&config.model_id, &rel, config.model_revision.as_deref())
            else {
                continue;
            };
            found_onnx = true;
            match build_session(&onnx_path) {
                Ok(session) => {
                    return Ok(Some(Self::assemble(config, tokenizer, session)));
                }
                Err(e) => {
                    // The ONNX file is present but the session would not
                    // build — e.g. the active ORT execution provider rejects
                    // the graph (OpenVINO/NPU cannot compile the int8
                    // weight-only `MatMulNBits` op). Loudly surface it and try
                    // the next candidate (fp32) rather than die silently.
                    tracing::warn!(
                        event = "kompress_session_build_failed",
                        candidate = %candidate,
                        onnx_path = %onnx_path.display(),
                        error = %e,
                        "Kompress: ONNX found but session build failed; trying next candidate"
                    );
                }
            }
        }
        tracing::warn!(
            event = "kompress_cache_miss",
            stage = "onnx",
            model_id = %config.model_id,
            candidates = ?ONNX_CANDIDATES,
            any_onnx_found = found_onnx,
            revision = %cache_revision(&config.model_id),
            hub_cache = ?crate::hf_cache::hub_cache_dir(),
            "Kompress deferred: no usable ONNX session \
             (no candidate file in cache, or every candidate failed to build)"
        );
        Ok(None)
    }

    /// Model-decides compression (the proxy path): keep words scoring
    /// above `config.score_threshold`.
    pub fn compress(&self, content: &str) -> KompressResult {
        self.compress_with(content, CompressOptions::default())
    }

    /// Forced-ratio compression: keep the top `target_ratio` fraction of
    /// words by score (at least one). `None` defers to the threshold path.
    /// The proxy never sets this — only the user-facing API does.
    pub fn compress_with_ratio(&self, content: &str, target_ratio: Option<f64>) -> KompressResult {
        self.compress_with(
            content,
            CompressOptions {
                target_ratio,
                ..CompressOptions::default()
            },
        )
    }

    /// [`Self::compress`] with the per-call options Python's `compress()`
    /// takes: a forced ratio, the request-scoped deadline origin, and a cap
    /// on this call's time budget.
    pub fn compress_with(&self, content: &str, options: CompressOptions) -> KompressResult {
        compress_words(self, &self.guards, &self.config, content, options)
    }

    /// Probe inference latency and disable ML compression for this instance
    /// when it is too slow to finish inside a request (see
    /// `HEADROOM_KOMPRESS_CANARY_SECONDS`, default 5 s). Blocking, seconds on
    /// slow hardware: run it off the request path, after loading.
    pub fn run_canary(&self) {
        run_canary(self, &self.guards);
    }

    /// False once a failed canary or the failure latch has turned ML
    /// compression off for this instance: every call then passes through.
    pub fn is_enabled(&self) -> bool {
        self.guards.degraded.get().is_none()
    }

    /// The request deadline this instance enforces
    /// (`HEADROOM_COMPRESSION_DEADLINE_MS`, read once per instance), or `None`
    /// when it is disabled.
    #[cfg(test)]
    pub(crate) fn request_deadline(&self) -> Option<Duration> {
        let secs = *self.guards.deadline_s.get_or_init(request_deadline_seconds);
        (secs > 0.0)
            .then(|| Duration::try_from_secs_f64(secs).ok())
            .flatten()
    }

    /// Expose the active config (read-only).
    pub fn config(&self) -> &KompressConfig {
        &self.config
    }
}

// ─── Python-compatible text handling ────────────────────────────────────

/// `str.isspace()`: Unicode `White_Space` plus the four ASCII information
/// separators (`\x1c`-`\x1f`), which Python splits on and Rust does not.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Split into words like Python's `str.split()`, plus each word's source
/// line (lines split on `\n` only, as `content.split("\n")` does).
///
/// Reconstruction must never join words from different source lines onto
/// one line: that glues unrelated facts together (#3099).
fn words_by_line(content: &str) -> (Vec<&str>, Vec<usize>) {
    let mut words = Vec::new();
    let mut line_ids = Vec::new();
    for (line_idx, line) in content.split('\n').enumerate() {
        for word in line.split(py_isspace).filter(|w| !w.is_empty()) {
            words.push(word);
            line_ids.push(line_idx);
        }
    }
    (words, line_ids)
}

/// Rejoin kept words in order: a space between words of one source line, a
/// newline wherever consecutive kept words crossed a line boundary.
fn join_kept_words_by_line(
    words: &[&str],
    line_ids: &[usize],
    kept_ids: &BTreeSet<usize>,
) -> String {
    let mut out = String::new();
    let mut prev_line: Option<usize> = None;
    for &i in kept_ids {
        if let Some(prev) = prev_line {
            out.push(if line_ids[i] == prev { ' ' } else { '\n' });
        }
        out.push_str(words[i]);
        prev_line = Some(line_ids[i]);
    }
    out
}

/// `HEADROOM_KOMPRESS_MUST_KEEP=0` turns off the must-keep pattern and the
/// tabular-row protection; anything else (or unset) leaves both on. Read per
/// call, as Python does.
fn must_keep_enabled() -> bool {
    std::env::var("HEADROOM_KOMPRESS_MUST_KEEP").map_or(true, |v| v != "0")
}

/// Python `re` `\w` for a `str` pattern: `str.isalnum()` (letters and
/// numerics) or `_`. Not Rust's `\w`, which also takes combining marks.
fn py_is_word(c: char) -> bool {
    static NON_ASCII: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[\p{L}\p{N}]$").expect("valid regex"));
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    let mut buf = [0u8; 4];
    NON_ASCII.is_match(c.encode_utf8(&mut buf))
}

/// Directive words and boolean connectives the must-keep pattern pins,
/// matched case-insensitively as whole words. Dropping one inverts or
/// rewrites the surrounding instruction ("do not guess"), it does not
/// shorten it (#3545).
const MUST_KEEP_WORDS: &[&str] = &[
    "not",
    "never",
    "none",
    "cannot",
    "can't",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "shouldn't",
    "mustn't",
    "isn't",
    "aren't",
    "avoid",
    "refuse",
    "prohibited",
    "forbidden",
    "disallow",
    "unless",
    "except",
    "without",
    "must",
    "should",
    "shall",
    "required",
    "always",
    "only",
    "mandatory",
    "and",
    "or",
    "nor",
    "xor",
];

const FIELD_PREFIX: &str = r"[a-zA-Z_][a-zA-Z0-9_]*=";
static WINDOWS_FIELD_PATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[\[(]?(?:\w+_)?(?:path|file|dir|directory|folder)=[^/\\]*\\|=(?:[a-z]:|\.\.?|\\\\[^\\]+\\[^\\]+)\\").unwrap()
});
const DIMENSION_UNITS: &[&str] = &["x", "by", "in", "ft", "yd", "mm", "cm", "m"];
const DIMENSION_LABELS: &[&str] = &["w", "h", "d", "l"];
static FIELD_CONTINUATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^{FIELD_PREFIX}[^=\s]\S*$")).unwrap());
static FIELD: LazyLock<Regex> = LazyLock::new(|| {
    let prefix = FIELD_PREFIX;
    let field = format!(r"{prefix}[^=\s]+");
    let wrapped = format!(r"(?:\[{field}\]|\({field}\))[.,;:!?]*");
    // The closing bracket of a multi-field group may be on a later word.
    let first = format!(r"[\[(]{prefix}[^=\s\])][^=\s]*");
    // A quoted value may contain equals signs.
    let quoted = format!(r#"[\[(]?{prefix}(?:[^=\s"'\])][^=\s"']*)?["']\S*"#);
    Regex::new(&format!(r"^(?:{field}|{wrapped}|{first}|{quoted})$")).unwrap()
});

/// Whether `word` matches Python's `_KOMPRESS_MUST_KEEP_RE` anywhere (a
/// `re.search`): hex ids, standalone numbers, ALLCAPS, dotted paths, unix
/// paths, file extensions, CLI flags, CamelCase, and [`MUST_KEEP_WORDS`].
/// These carry meaning an agent cannot reconstruct, so the model never drops
/// them. Hand-written because two alternatives need look-around, which the
/// `regex` crate lacks; each branch is the search-equivalent of its
/// alternative, with Python's Unicode `\w`, `\d` and `\b`.
fn is_must_keep(word: &str) -> bool {
    static SNAKE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^_?[a-z][a-z0-9]*_[a-z0-9_]+$").unwrap());
    if FIELD.is_match(word) {
        return true;
    }
    // Python and Rust disagree on word boundaries next to variation selectors
    // and superscript digits. Use the same character classes as Python.
    for part in word.split(|c| !py_is_word(c)) {
        if SNAKE.is_match(part)
            || ((7..=64).contains(&part.len())
                && part.bytes().all(|b| b.is_ascii_hexdigit())
                && part.bytes().any(|b| b.is_ascii_digit()))
        {
            return true;
        }
    }
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\d+(?:\.\d+)?").expect("valid regex"));
    let c: Vec<char> = word.chars().collect();
    let n = c.len();
    let at = |i: usize| c.get(i).copied();
    let word_at = |i: usize| at(i).is_some_and(py_is_word);
    let lower_az = |x: char| x.is_ascii_lowercase();
    let lower_az09_ = |x: char| x.is_ascii_lowercase() || x.is_ascii_digit() || x == '_';
    // Index of the first char at or after `i` that fails `pred`.
    let run_end =
        |i: usize, pred: &dyn Fn(char) -> bool| (i..n).find(|&j| !pred(c[j])).unwrap_or(n);

    for i in 0..n {
        let starts_word = i == 0 || !py_is_word(c[i - 1]);
        // \b0x[0-9A-Fa-f]+\b
        if starts_word && c[i] == '0' && at(i + 1) == Some('x') {
            let end = run_end(i + 2, &|x| x.is_ascii_hexdigit());
            if end > i + 2 && !word_at(end) {
                return true;
            }
        }
        // [A-Z_]{2,}
        let caps = |x: char| x.is_ascii_uppercase() || x == '_';
        if caps(c[i]) && at(i + 1).is_some_and(caps) {
            return true;
        }
        if c[i] == '.' && i + 1 < n {
            // [a-z_][a-z0-9_]*\.[a-z0-9_]+
            if lower_az09_(c[i + 1])
                && c[..i]
                    .iter()
                    .rev()
                    .take_while(|&&x| lower_az09_(x))
                    .any(|&x| lower_az(x) || x == '_')
            {
                return true;
            }
            // \.[a-z]{2,4}\b
            let end = run_end(i + 1, &lower_az);
            if (2..=4).contains(&(end - i - 1)) && !word_at(end) {
                return true;
            }
        }
        // /[a-z0-9/._-]{2,}
        let path = |x: char| lower_az09_(x) || matches!(x, '/' | '.' | '-');
        if c[i] == '/' && at(i + 1).is_some_and(path) && at(i + 2).is_some_and(path) {
            return true;
        }
        // --?[a-z][\w-]*
        if c[i] == '-' && at(i + 1).is_some_and(lower_az) {
            return true;
        }
        // \b[A-Z][a-z]+[A-Z]\w*
        if starts_word
            && c[i].is_ascii_uppercase()
            && at(i + 1).is_some_and(lower_az)
            && at(run_end(i + 1, &lower_az)).is_some_and(|x| x.is_ascii_uppercase())
        {
            return true;
        }
        // (?i:\b(?:not|never|...|xor)\b)
        if starts_word
            && MUST_KEEP_WORDS.iter().any(|w| {
                let len = w.chars().count();
                i + len <= n
                    && w.chars()
                        .zip(&c[i..i + len])
                        .all(|(p, &t)| py_ignorecase_eq(p, t))
                    && !word_at(i + len)
            })
        {
            return true;
        }
    }

    // (?<![\w.])\d+(?:\.\d+)?(?![\w.]): the leftmost-longest number at
    // each run start is the only candidate Python's backtracking can accept.
    let boundary = |x: Option<char>| !x.is_some_and(|x| x == '.' || py_is_word(x));
    NUMBER.find_iter(word).any(|m| {
        boundary(word[..m.start()].chars().next_back()) && boundary(word[m.end()..].chars().next())
    })
}

/// Python `re.IGNORECASE` equality of an ASCII pattern char `p` with a text
/// char `t`: simple lowercase mapping, plus the two extra folds `sre` applies
/// to ASCII letters (`ı` matches `i`, `ſ` matches `s`).
fn py_ignorecase_eq(p: char, t: char) -> bool {
    if p == t {
        return true;
    }
    if !p.is_ascii_alphabetic() {
        return false;
    }
    let lower = match t {
        '\u{130}' => 'i', // İ: simple lowercase is `i` (the full mapping adds U+0307)
        '\u{131}' => 'i',
        '\u{17f}' => 's',
        _ => {
            let mut l = t.to_lowercase();
            match (l.next(), l.next()) {
                (Some(x), None) => x,
                _ => return false,
            }
        }
    };
    lower == p.to_ascii_lowercase()
}

/// Characters that may follow a complete field value.
const TRAILING: [char; 8] = [']', ')', '.', ',', ';', ':', '!', '?'];
const STRING_PREFIXES: [&str; 8] = ["r", "u", "b", "f", "br", "rb", "fr", "rf"];

/// Whether brackets pair up outside double quotes, ignoring trailing group closers.
fn brackets_balance(value: &str, suffix_start: usize) -> bool {
    let mut expected = Vec::new();
    let mut quote_end = None;
    for (index, ch) in value.char_indices() {
        if quote_end.is_some_and(|end| index <= end) {
            continue;
        }
        match ch {
            '"' => quote_end = value[index + 1..].find('"').map(|end| index + 1 + end),
            '[' => expected.push(']'),
            '(' => expected.push(')'),
            ']' | ')' => {
                if expected.last() == Some(&ch) {
                    expected.pop();
                } else if index < suffix_start {
                    return false;
                }
            }
            _ => {}
        }
    }
    expected.is_empty()
}

/// Whether two double quotes belong to one measurement, such as 6"x(8").
fn are_inch_marks(before: &str, inner: &str) -> bool {
    let after_digit = |text: &str| text.ends_with(|c: char| c.is_ascii_digit());
    if !after_digit(before) || !after_digit(inner) {
        return false;
    }
    let listed = |word: &str, list: &[&str]| list.iter().any(|w| w.eq_ignore_ascii_case(word));
    let only_dimensions = |text: &str, labels: &[&str]| {
        text.split(|c: char| !py_is_word(c) || c.is_ascii_digit())
            .filter(|word| !word.is_empty())
            .all(|word| listed(word, DIMENSION_UNITS) || listed(word, labels))
    };
    // The first number must stand alone, unlike v2.0"x(3".
    let mut start = before.len();
    while let Some(ch) = before[..start].chars().next_back() {
        let previous = start - ch.len_utf8();
        let joins_digits =
            matches!(ch, '.' | ',' | ':' | '/' | '+' | '-') && after_digit(&before[..previous]);
        if !py_is_word(ch) && !joins_digits {
            break;
        }
        start = previous;
    }
    let number = &before[start..];
    only_dimensions(number, &[]) && only_dimensions(inner, DIMENSION_LABELS)
}

fn opens_quote(value: &str, index: usize, quote: char, balanced: bool) -> bool {
    if !value[..index].chars().next_back().is_some_and(py_is_word) {
        return true;
    }
    // An unpaired quote after a word is an apostrophe or a unit (O'Brien, 6'2").
    let rest = &value[index + 1..];
    let Some(end) = rest.find(quote) else {
        return false;
    };
    let inner = &rest[..end];
    if quote == '"' {
        return !are_inch_marks(&value[..index], inner);
    }
    // Two single quotes after words are apostrophes when the brackets already pair up
    // (O'Connor/report[Q1's].txt), and a literal otherwise (r'abc[').
    !(balanced
        && inner.chars().next().is_some_and(py_is_word)
        && inner.chars().next_back().is_some_and(py_is_word))
}

/// Whether an unpaired quote after a word may open a value with spaces, as in r"a b".
fn may_span_words(before: &str, quote: char) -> bool {
    if quote == '"' {
        return !before.ends_with(|c: char| c.is_ascii_digit());
    }
    STRING_PREFIXES
        .iter()
        .any(|prefix| prefix.eq_ignore_ascii_case(before))
}

/// Whether a quote opens a value of its own instead of closing an earlier one.
fn starts_value(word: &str, index: usize, quote: char) -> bool {
    let previous = word[..index].chars().next_back();
    if !matches!(previous, None | Some('=' | '[' | '(')) {
        return false;
    }
    let rest = &word[index + 1..];
    if rest.chars().next().is_some_and(|c| !TRAILING.contains(&c)) {
        return true;
    }
    // A quoted delimiter is a value (pattern="]"), unless the next quote opens
    // another field (message="set a=",b="c").
    previous == Some('=')
        && rest
            .split_once(quote)
            .is_some_and(|(inner, _)| !inner.ends_with('='))
}

/// Find the closing quote on the same line, as a word index and a byte offset
/// in that word. `searched` holds the word before which no closing quote
/// exists, so repeated unpaired quotes do not scan the line again.
fn find_quote_end(
    words: &[&str],
    line_ids: &[usize],
    (start, offset): (usize, usize),
    quote: char,
    windows_path: bool,
    searched: &mut usize,
) -> Option<(usize, usize)> {
    let only_trailing = |text: &str| text.chars().all(|c| TRAILING.contains(&c));
    let mut fallback = None;
    let mut last = if start < *searched {
        start + 1
    } else {
        words.len()
    };
    for i in start..last {
        if line_ids[i] != line_ids[start] {
            last = i;
            break;
        }
        let word = words[i];
        let from = if i == start { offset } else { 0 };
        let mut previous = word[..from].chars().next_back();
        let mut chars = word[from..].char_indices();
        while let Some((index, ch)) = chars.next() {
            let index = from + index;
            let following = word[index + ch.len_utf8()..].chars().next();
            if ch == '\\' {
                // A Windows directory may end in a backslash before its quote.
                if windows_path && following == Some(quote) && only_trailing(&word[index + 2..]) {
                    return Some((i, index + 1));
                }
                previous = chars.next().map(|(_, escaped)| escaped);
                continue;
            }
            if ch == quote {
                if i != start && starts_value(word, index, quote) {
                    // This quote opens another value, so the first one is unpaired.
                    *searched = i;
                    return fallback;
                }
                if quote == '"'
                    || !(previous.is_some_and(py_is_word) && following.is_some_and(py_is_word))
                {
                    return Some((i, index));
                }
                // An apostrophe closes the value only when nothing else does.
                if i == start && fallback.is_none() {
                    fallback = Some((i, index));
                }
            }
            previous = Some(ch);
        }
    }
    *searched = last.max(*searched);
    fallback
}

/// Track the groups a field value opens and closes. Returns the last word it reaches.
fn scan_field_value(
    words: &[&str],
    line_ids: &[usize],
    mut word_index: usize,
    mut offset: usize,
    closers: &mut Vec<(char, bool)>,
    searched: &mut [usize; 2],
) -> usize {
    let mut windows_path = WINDOWS_FIELD_PATH.is_match(words[word_index]);
    'words: loop {
        let value = &words[word_index][offset..];
        let suffix_start = value.trim_end_matches(TRAILING).len();
        let balanced = brackets_balance(value, suffix_start);
        let mut quote_end = None;
        let mut chars = value.char_indices();
        while let Some((index, ch)) = chars.next() {
            if quote_end.is_some_and(|end| index <= end) {
                continue;
            }
            match ch {
                '\\' if !windows_path => {
                    chars.next();
                }
                '"' | '\'' => {
                    let opens = opens_quote(value, index, ch, balanced);
                    if !opens && !may_span_words(&value[..index], ch) {
                        continue;
                    }
                    let from = (word_index, offset + index + 1);
                    let searched = &mut searched[usize::from(ch == '"')];
                    match find_quote_end(words, line_ids, from, ch, windows_path, searched) {
                        None if opens => return word_index,
                        None => {}
                        Some((word, end)) if word == word_index => quote_end = Some(end - offset),
                        Some((word, end)) => {
                            // Continue after the closing quote in a later word.
                            word_index = word;
                            offset = end + 1;
                            windows_path = false;
                            continue 'words;
                        }
                    }
                }
                '[' => closers.push((']', false)),
                '(' => closers.push((')', false)),
                ']' | ')' => {
                    if index >= suffix_start {
                        close_field_group(closers, ch, true);
                    } else if closers.last().is_some_and(|&(end, _)| end == ch) {
                        closers.pop();
                    }
                    if closers.is_empty() {
                        return word_index;
                    }
                }
                _ => {}
            }
        }
        return word_index;
    }
}

// A lone delimiter value may have closed its group. Prefer a literal value
// unless a later delimiter needs to close an outer group.
fn close_field_group(closers: &mut Vec<(char, bool)>, end: char, attached: bool) -> bool {
    for (i, &(expected, may_be_closed)) in closers.iter().enumerate().rev() {
        if end == expected {
            // Across an ambiguous inner group, a suffix may belong to a
            // filename. Let later standalone delimiters settle both groups.
            if attached && i + 1 < closers.len() {
                closers[i].1 = true;
            } else {
                closers.truncate(i);
            }
            return true;
        }
        if !may_be_closed {
            break;
        }
    }
    false
}

/// Apply retention after scoring so a field group can span chunks on one line.
fn add_must_keep_words(kept_ids: &mut BTreeSet<usize>, words: &[&str], line_ids: &[usize]) {
    if !must_keep_enabled() {
        return;
    }
    let mut closers = Vec::new();
    let mut searched = [0; 2];
    let mut next_word = 0;
    for (i, word) in words.iter().enumerate() {
        // A quoted value may already have covered this word.
        if i < next_word {
            continue;
        }
        if i > 0 && line_ids[i] != line_ids[i - 1] {
            closers.clear();
        }
        let token = word.trim_end_matches(['.', ',', ';', ':', '!', '?']);
        if !closers.is_empty()
            && !token.is_empty()
            && token
                .chars()
                .all(|ch| matches!(ch, ']' | ')') && close_field_group(&mut closers, ch, false))
        {
            kept_ids.insert(i);
            continue;
        }
        if is_must_keep(word) {
            kept_ids.insert(i);
        }
        let grouped = !closers.is_empty() || word.starts_with(['[', '(']);
        if !grouped && !word.contains(['"', '\'']) {
            continue;
        }
        // A retained URL can contain more equals signs in its query.
        let continuation =
            !closers.is_empty() && kept_ids.contains(&i) && FIELD_CONTINUATION.is_match(word);
        if !continuation && !FIELD.is_match(word) {
            closers.clear();
            continue;
        }
        match word.as_bytes()[0] {
            b'[' => closers.push((']', false)),
            b'(' => closers.push((')', false)),
            _ => {}
        }
        let (_, value) = word.split_once('=').expect("field has an equals sign");
        if let Some((expected, may_be_closed)) = closers.last_mut() {
            if value.len() == 1 && value.starts_with(*expected) {
                *may_be_closed = true;
                continue;
            }
        }
        let value = value.strip_prefix([']', ')']).unwrap_or(value);
        let offset = word.len() - value.len();
        let last = scan_field_value(words, line_ids, i, offset, &mut closers, &mut searched);
        if last > i {
            // Keep a quoted value whole, including its spaces and closing quote.
            kept_ids.extend(i..=last);
            next_word = last + 1;
        }
        if !grouped {
            closers.clear();
        }
    }
}

/// Lines in a run of at least 3 consecutive lines that share a column count
/// of at least 3, where columns are separated by 2+ whitespace characters
/// (`ls -l`, `ps`, fixed-width tables). Such rows are kept whole (#3099).
/// Empty when [`must_keep_enabled`] is off.
fn tabular_protected_line_ids(content: &str) -> HashSet<usize> {
    let mut protected = HashSet::new();
    if !must_keep_enabled() {
        return protected;
    }
    let cols: Vec<usize> = content.split('\n').map(column_count).collect();
    let mut run_start = 0;
    for i in 1..=cols.len() {
        if i == cols.len() || cols[i] != cols[run_start] {
            if cols[run_start] >= 3 && i - run_start >= 3 {
                protected.extend(run_start..i);
            }
            run_start = i;
        }
    }
    protected
}

/// `len(re.split(r"\s{2,}", line.strip()))`, or 0 for a blank line.
fn column_count(line: &str) -> usize {
    let stripped = line.trim_matches(py_isspace);
    if stripped.is_empty() {
        return 0;
    }
    let mut columns = 1;
    let mut run = 0;
    for c in stripped.chars() {
        if py_isspace(c) {
            run += 1;
        } else {
            if run >= 2 {
                columns += 1;
            }
            run = 0;
        }
    }
    columns
}

// ─── Safety bounds ──────────────────────────────────────────────────────
//
// Ports of the Python reference's wall-clock and overload guards. Defaults
// sit well under the proxy's 30 s compression-stage timeout, so a slow model
// gives up (passes through) before the request is abandoned. Environment
// variables are read with Python's semantics, so one setting governs both.

/// Wall-clock budget for one call, seconds (`<= 0` disables).
const TIME_BUDGET_ENV: &str = "HEADROOM_KOMPRESS_TIME_BUDGET_SECONDS";
const DEFAULT_TIME_BUDGET_SECONDS: f64 = 20.0;
/// Max wait for the execution slot, seconds (`<= 0` disables this bound).
const ACQUIRE_TIMEOUT_ENV: &str = "HEADROOM_KOMPRESS_ACQUIRE_TIMEOUT_SECONDS";
const DEFAULT_ACQUIRE_TIMEOUT_SECONDS: f64 = 5.0;
/// Second bound on the slot wait, milliseconds (negative means don't wait).
const EXECUTION_WAIT_MS_ENV: &str = "HEADROOM_KOMPRESS_EXECUTION_TIMEOUT_MS";
const DEFAULT_EXECUTION_WAIT_MS: i64 = 3000;
/// Request-scoped deadline, milliseconds (`0` disables). Shared with the
/// rest of the compression pipeline.
const REQUEST_DEADLINE_ENV: &str = "HEADROOM_COMPRESSION_DEADLINE_MS";
const DEFAULT_REQUEST_DEADLINE_SECONDS: f64 = 20.0;

/// Python's `_env_float`: `None` when unset or blank, or (with a warning)
/// when not a number.
fn env_float(name: &str) -> Option<f64> {
    let raw = std::env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<f64>() {
        Ok(v) => Some(v),
        Err(_) => {
            tracing::warn!(env = name, value = %raw, "must be a number; ignoring");
            None
        }
    }
}

/// `default` when `name` is unset, the value when positive, else `None`.
fn positive_env_or(name: &str, default: f64) -> Option<f64> {
    match env_float(name) {
        None => Some(default),
        Some(v) if v > 0.0 => Some(v),
        Some(_) => None,
    }
}

fn acquire_timeout_seconds() -> Option<f64> {
    positive_env_or(ACQUIRE_TIMEOUT_ENV, DEFAULT_ACQUIRE_TIMEOUT_SECONDS)
}

/// The per-call budget, lowered to `cap` when the caller has less to give.
fn capped_time_budget(cap: Option<f64>) -> Option<f64> {
    let budget = positive_env_or(TIME_BUDGET_ENV, DEFAULT_TIME_BUDGET_SECONDS);
    match (budget, cap.map(|c| c.max(0.0))) {
        (budget, None) => budget,
        (None, cap) => cap,
        (Some(b), Some(c)) => Some(b.min(c)),
    }
}

fn execution_wait_budget_seconds() -> f64 {
    let Ok(raw) = std::env::var(EXECUTION_WAIT_MS_ENV) else {
        return DEFAULT_EXECUTION_WAIT_MS as f64 / 1000.0;
    };
    match raw.trim().parse::<i64>() {
        Ok(ms) if ms < 0 => {
            tracing::warn!(
                env = EXECUTION_WAIT_MS_ENV,
                value = %raw,
                "negative; not waiting for a busy execution slot"
            );
            0.0
        }
        Ok(ms) => ms as f64 / 1000.0,
        Err(_) => {
            tracing::warn!(env = EXECUTION_WAIT_MS_ENV, value = %raw, "invalid; using the default");
            DEFAULT_EXECUTION_WAIT_MS as f64 / 1000.0
        }
    }
}

fn request_deadline_seconds() -> f64 {
    match std::env::var(REQUEST_DEADLINE_ENV) {
        Err(_) => DEFAULT_REQUEST_DEADLINE_SECONDS,
        Ok(raw) => raw
            .trim()
            .parse::<f64>()
            .map_or(DEFAULT_REQUEST_DEADLINE_SECONDS, |ms| {
                (ms / 1000.0).max(0.0)
            }),
    }
}

/// First give-up is a warning with the knobs to turn; repeats are debug, so
/// a persistently slow machine doesn't log once per message.
fn log_giveup(reason: &str, n_words: usize) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if WARNED.swap(true, Ordering::Relaxed) {
        tracing::debug!(event = "kompress_giveup", reason, n_words);
    } else {
        tracing::warn!(
            event = "kompress_giveup",
            reason,
            n_words,
            "Kompress giving up; content passes through uncompressed. If this \
             persists, inference is too slow for inline compression: tune {TIME_BUDGET_ENV} / \
             {ACQUIRE_TIMEOUT_ENV} or disable Kompress"
        );
    }
}

/// One model execution at a time, with a bounded wait: Python's execution
/// semaphore (`HEADROOM_KOMPRESS_MAX_CONCURRENT` defaults to 1, and the one
/// ONNX session here can only run one call anyway). Without the bound, one
/// pathologically slow inference would queue every later request behind it.
#[derive(Default)]
struct ExecGate {
    busy: Mutex<bool>,
    freed: Condvar,
}

/// Holds the [`ExecGate`] until dropped.
struct ExecSlot<'a>(&'a ExecGate);

impl ExecGate {
    fn lock(&self) -> MutexGuard<'_, bool> {
        self.busy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Take the slot, waiting at most `timeout` (`None` waits for as long as
    /// it takes; zero only takes a free slot). `None` when it stayed busy.
    fn acquire(&self, timeout: Option<Duration>) -> Option<ExecSlot<'_>> {
        let mut busy = self.lock();
        match timeout {
            None => {
                while *busy {
                    busy = self
                        .freed
                        .wait(busy)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            }
            Some(timeout) => {
                if *busy && !timeout.is_zero() {
                    busy = self
                        .freed
                        .wait_timeout_while(busy, timeout, |busy| *busy)
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .0;
                }
                if *busy {
                    return None;
                }
            }
        }
        *busy = true;
        Some(ExecSlot(self))
    }
}

impl Drop for ExecSlot<'_> {
    fn drop(&mut self) {
        *self.0.lock() = false;
        self.0.freed.notify_one();
    }
}

/// Safety state one [`Kompress`] instance carries across calls.
#[derive(Default)]
struct Guards {
    gate: ExecGate,
    /// `HEADROOM_COMPRESSION_DEADLINE_MS` in seconds, read on first use:
    /// operator config, not re-read per call (as in Python).
    deadline_s: OnceLock<f64>,
    /// Why ML compression is off for the rest of the process (failed
    /// canary, or the failure latch); every call then passes through.
    degraded: OnceLock<String>,
    /// Consecutive failed calls, reset by any call that compressed.
    failures: AtomicU32,
}

/// Consecutive inference failures before Kompress latches to passthrough for
/// the rest of the process: rides out a transient error, but catches a model
/// that is broken for this install within the first few requests.
const INFERENCE_FAILURE_LATCH: u32 = 3;

impl Guards {
    /// Count a failed call and, at [`INFERENCE_FAILURE_LATCH`] in a row,
    /// disable ML compression. A model that fails every call would otherwise
    /// log one warning per request forever while nothing gets compressed.
    fn record_failure(&self, error: &BoxError) {
        let failures = self.failures.fetch_add(1, Ordering::Relaxed) + 1;
        if self.degraded.get().is_some() {
            return;
        }
        if failures < INFERENCE_FAILURE_LATCH {
            tracing::warn!(
                event = "kompress_inference_failed",
                failures,
                latch = INFERENCE_FAILURE_LATCH,
                error = %error,
                "Kompress compression failed; passing the input through"
            );
            return;
        }
        let reason = format!("{failures} consecutive inference failures: {error}");
        if self.degraded.set(reason).is_ok() {
            tracing::error!(
                event = "kompress_degraded",
                failures,
                error = %error,
                "Kompress inference failed {failures} times in a row; ML compression is \
                 DISABLED for this run and content passes through uncompressed"
            );
        }
    }
}

/// Startup canary threshold, seconds: a probe inference slower than this
/// disables Kompress (`<= 0` disables the check).
const CANARY_THRESHOLD_ENV: &str = "HEADROOM_KOMPRESS_CANARY_SECONDS";
const DEFAULT_CANARY_THRESHOLD_SECONDS: f64 = 5.0;
const CANARY_SENTENCE: &str = "Headroom probes model latency at startup so a degraded runtime is \
     detected before live traffic depends on it.";
/// Words in the canary probe, sized like a small real chunk.
const CANARY_WORDS: usize = 120;

/// Time one inference over the canary probe (the slot wait excluded).
fn timed_canary(scorer: &impl ChunkScorer, guards: &Guards) -> Result<Duration, BoxError> {
    let words: Vec<&str> = CANARY_SENTENCE
        .split_whitespace()
        .cycle()
        .take(CANARY_WORDS)
        .collect();
    let encoded = scorer.encode(&words)?;
    let _slot = guards.gate.acquire(None);
    let started = Instant::now();
    scorer.score(encoded)?;
    Ok(started.elapsed())
}

/// The startup canary: a machine where one small inference takes seconds
/// (degraded ONNX runtimes on Windows) can never compress inside the
/// proxy's stage timeout, so it passes everything through instead of timing
/// out every request. One retry, since the first run pays one-off warmup.
/// A probe that errors is skipped: `compress` handles a broken model.
fn run_canary(scorer: &impl ChunkScorer, guards: &Guards) {
    let Some(threshold) = positive_env_or(CANARY_THRESHOLD_ENV, DEFAULT_CANARY_THRESHOLD_SECONDS)
    else {
        return;
    };
    let probe = || -> Result<f64, BoxError> {
        let elapsed = timed_canary(scorer, guards)?.as_secs_f64();
        if elapsed > threshold {
            return Ok(timed_canary(scorer, guards)?.as_secs_f64());
        }
        Ok(elapsed)
    };
    let elapsed = match probe() {
        Ok(elapsed) => elapsed,
        Err(e) => {
            tracing::debug!(event = "kompress_canary_skipped", error = %e);
            return;
        }
    };
    if elapsed <= threshold {
        tracing::debug!(event = "kompress_canary", elapsed_s = elapsed);
        return;
    }
    let reason = format!("canary inference took {elapsed:.1}s (threshold {threshold:.1}s)");
    if guards.degraded.set(reason).is_ok() {
        tracing::warn!(
            event = "kompress_degraded",
            elapsed_s = elapsed,
            threshold_s = threshold,
            "Kompress canary inference took {elapsed:.1}s ({CANARY_WORDS}-word probe); ML \
             compression is DISABLED for this run and content passes through uncompressed. \
             Tune or disable the check with {CANARY_THRESHOLD_ENV}"
        );
    }
}

// ─── Chunk scoring ──────────────────────────────────────────────────────

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// One tokenized chunk: the model inputs, and the word each token came from
/// (`None` for special tokens).
struct EncodedChunk {
    ids: Vec<i64>,
    attn: Vec<i64>,
    word_ids: Vec<Option<u32>>,
}

/// The two model-facing steps of scoring one chunk. [`Kompress`] implements
/// them with the ModernBERT tokenizer and the ONNX session; the unit tests
/// substitute a fake so the chunking and safety logic run without the model.
trait ChunkScorer {
    /// Tokenize `words` as pre-split input, truncated to [`MAX_SEQ_LEN`].
    fn encode(&self, words: &[&str]) -> Result<EncodedChunk, BoxError>;
    /// Per-token salience for an encoded chunk, one score per token.
    fn score(&self, chunk: EncodedChunk) -> Result<Vec<f32>, BoxError>;
}

impl ChunkScorer for Kompress {
    fn encode(&self, words: &[&str]) -> Result<EncodedChunk, BoxError> {
        let encoding = self.tokenizer.encode(
            EncodeInput::Single(InputSequence::from(words.to_vec())),
            true,
        )?;
        Ok(EncodedChunk {
            ids: encoding.get_ids().iter().map(|&x| x as i64).collect(),
            attn: encoding
                .get_attention_mask()
                .iter()
                .map(|&x| x as i64)
                .collect(),
            word_ids: encoding.get_word_ids().to_vec(),
        })
    }

    fn score(&self, chunk: EncodedChunk) -> Result<Vec<f32>, BoxError> {
        let EncodedChunk {
            mut ids, mut attn, ..
        } = chunk;
        // Static-shape models (e.g. the OpenVINO NPU build, which cannot
        // compile a dynamic `seq`) require a fixed `[1, static_seq]` input, so
        // right-pad every chunk to that length. Real tokens occupy
        // `0..real_seq`; the tail is padding with `attention_mask = 0`, which
        // masks those positions out of self-attention — the scores at real
        // positions are identical to an unpadded run, so keep/discard decisions
        // (hence parity) are unchanged. The tokenizer truncates to
        // `MAX_SEQ_LEN`, so the chunk never exceeds a `static_seq` of that size.
        // Dynamic models (`static_seq == None`) take the chunk's natural length
        // and pay no padding cost — the default for CPU/GPU.
        let seq = match self.static_seq {
            Some(n) => {
                debug_assert!(ids.len() <= n);
                ids.resize(n, 0);
                attn.resize(n, 0);
                n
            }
            None => ids.len(),
        };

        let input_ids = Tensor::from_array(([1usize, seq], ids))?;
        let attention_mask = Tensor::from_array(([1usize, seq], attn))?;
        let mut session = self
            .session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let outputs = session.run(ort::inputs![
            "input_ids" => input_ids,
            "attention_mask" => attention_mask
        ])?;
        // `.get`, not indexing: ort panics on a missing output, which would
        // unwind into the request instead of reaching the failure latch.
        let (_shape, data) = outputs
            .get("final_scores")
            .ok_or("the ONNX model has no `final_scores` output")?
            .try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}

/// The compression path shared by every [`Kompress`] entry point, generic
/// over the scorer so tests can drive it without the model. A port of
/// Python's `KompressCompressor.compress` (ONNX path, `enable_ccr=False`).
fn compress_words(
    scorer: &impl ChunkScorer,
    guards: &Guards,
    config: &KompressConfig,
    content: &str,
    options: CompressOptions,
) -> KompressResult {
    let started_at = options.deadline_started_at.unwrap_or_else(Instant::now);
    let (words, line_ids) = words_by_line(content);
    let n_words = words.len();
    if n_words < config.min_words.max(MIN_WORDS) || guards.degraded.get().is_some() {
        return passthrough(config, content, n_words);
    }
    let protected_lines = tabular_protected_line_ids(content);

    // Cooperative wall-clock bounds. Inference is non-preemptible, so each
    // is checked at a chunk boundary (#1171):
    // - the request deadline keeps the unprocessed tail verbatim and returns
    //   the partial result;
    // - the per-call time budget gives up and passes the input through;
    // - the execution slot is waited for at most the smallest bound left.
    let deadline_s = *guards.deadline_s.get_or_init(request_deadline_seconds);
    let acquire_timeout = acquire_timeout_seconds();
    let budget = capped_time_budget(options.time_budget_cap.map(|d| d.as_secs_f64()));
    let budget_deadline = budget
        .and_then(|b| Duration::try_from_secs_f64(b).ok())
        .and_then(|b| Instant::now().checked_add(b));
    let request_left = || deadline_s - started_at.elapsed().as_secs_f64();

    let mut kept_ids: BTreeSet<usize> = BTreeSet::new();
    let mut chunk_count = 0usize;
    // Whether any chunk ran inference successfully. A call the deadline
    // cut off before its first score is no evidence the model works.
    let mut inference_landed = false;
    // The model reads at most MAX_SEQ_LEN tokens per chunk. A chunk of URLs,
    // code or citation markers tokenizes past that, and a word beyond the
    // cut would get no keep decision at all. Advance by the words the
    // tokenizer kept whole, so the rest start the next chunk and every word
    // is scored or kept (#4175, #4328, #4669).
    let mut chunk_start = 0usize;
    while chunk_start < n_words {
        let budget_left = budget_deadline.map(|d| signed_secs_until(d, Instant::now()));
        if budget_left.is_some_and(|left| left <= 0.0) {
            log_giveup("time budget exhausted", n_words);
            return passthrough(config, content, n_words);
        }
        if deadline_s > 0.0 && request_left() < 0.0 {
            // A partial compression that returns now beats a full one that
            // holds a non-preemptible worker for minutes.
            keep_remainder(&mut kept_ids, chunk_start, n_words, deadline_s, chunk_count);
            break;
        }
        chunk_count += 1;
        let end = (chunk_start + config.chunk_words).min(n_words);
        let chunk_words = &words[chunk_start..end];
        let encoded = match scorer.encode(chunk_words) {
            Ok(encoded) => encoded,
            Err(e) => {
                guards.record_failure(&e);
                return passthrough(config, content, n_words);
            }
        };
        let word_ids = encoded.word_ids.clone();
        let scored = words_seen_whole(&word_ids, word_ids.len(), chunk_words.len());
        if scored == 0 {
            // One word fills the window by itself (a long URL or a minified
            // line). The model cannot see it whole: keep it.
            kept_ids.insert(chunk_start);
            chunk_start += 1;
            continue;
        }

        let request_remaining = (deadline_s > 0.0).then(request_left);
        if request_remaining.is_some_and(|left| left <= 0.0) {
            keep_remainder(&mut kept_ids, chunk_start, n_words, deadline_s, chunk_count);
            break;
        }
        let wait = [acquire_timeout, budget_left, request_remaining]
            .into_iter()
            .flatten()
            .fold(execution_wait_budget_seconds(), f64::min)
            .max(0.0);
        let Some(slot) = guards.gate.acquire(Some(
            Duration::try_from_secs_f64(wait).unwrap_or(Duration::ZERO),
        )) else {
            tracing::warn!(
                event = "kompress_execution_saturated",
                wait_s = wait,
                chunk_start,
                "Kompress execution slot busy; passing the input through"
            );
            return passthrough(config, content, n_words);
        };
        // A chunk that fails inference passes the whole input through, as
        // the Python reference does.
        let scores = scorer.score(encoded);
        drop(slot);
        let scores = match scores {
            Ok(scores) => scores,
            Err(e) => {
                guards.record_failure(&e);
                return passthrough(config, content, n_words);
            }
        };
        inference_landed = true;
        // A word past `scored` is a prefix the cut left behind: it is
        // rescored with the next chunk and must not take a slot here.
        let word_scores = max_score_per_word(&word_ids, &scores, scored);
        select_words(
            config,
            &word_scores,
            chunk_start,
            options.target_ratio,
            &mut kept_ids,
        );
        chunk_start += scored;
    }

    add_must_keep_words(&mut kept_ids, &words, &line_ids);

    // Tabular rows stay whole, so a column is never dropped in one row and
    // kept in the next.
    kept_ids.extend((0..n_words).filter(|&i| protected_lines.contains(&line_ids[i])));

    if kept_ids.is_empty() {
        return passthrough(config, content, n_words);
    }

    // A real inference landed: clear the count, so only consecutive failures
    // reach the latch (as Python's `_inference_failures = 0`).
    if inference_landed {
        guards.failures.store(0, Ordering::Relaxed);
    }
    let compressed_tokens = kept_ids.len();
    KompressResult {
        compressed: join_kept_words_by_line(&words, &line_ids, &kept_ids),
        original: content.to_string(),
        original_tokens: n_words,
        compressed_tokens,
        compression_ratio: compressed_tokens as f64 / n_words as f64,
        model_used: config.model_id.clone(),
    }
}

/// The request deadline passed: keep every word from `chunk_start` on
/// verbatim, so the caller gets the partial result now.
fn keep_remainder(
    kept_ids: &mut BTreeSet<usize>,
    chunk_start: usize,
    n_words: usize,
    deadline_s: f64,
    chunks_done: usize,
) {
    kept_ids.extend(chunk_start..n_words);
    tracing::warn!(
        event = "kompress_deadline",
        deadline_s,
        words_done = chunk_start,
        n_words,
        chunks_done,
        "Kompress hit its request deadline; kept the remainder verbatim"
    );
}

/// `deadline - now` in seconds, negative once `deadline` has passed.
fn signed_secs_until(deadline: Instant, now: Instant) -> f64 {
    match deadline.checked_duration_since(now) {
        Some(left) => left.as_secs_f64(),
        None => -(now - deadline).as_secs_f64(),
    }
}

/// How many leading words of a chunk the model saw in full. `word_ids` maps
/// each token to its word; truncation can stop inside a word, so once the
/// chunk was cut (words are missing, or the token cap was hit) the last word
/// present may be a prefix and is not counted.
fn words_seen_whole(word_ids: &[Option<u32>], n_tokens: usize, n_words: usize) -> usize {
    let Some(last) = word_ids.iter().flatten().max().map(|&w| w as usize) else {
        return 0;
    };
    let cut = last + 1 < n_words || n_tokens >= MAX_SEQ_LEN;
    if cut {
        last
    } else {
        last + 1
    }
}

/// Reduce per-token scores to the **max score per word**, as
/// `(chunk-local word index, score)` in first-seen (word) order. Words at
/// index `limit` or beyond are left out.
fn max_score_per_word(word_ids: &[Option<u32>], scores: &[f32], limit: usize) -> Vec<(usize, f32)> {
    let mut word_scores: Vec<(usize, f32)> = Vec::new();
    let mut slot_of: HashMap<usize, usize> = HashMap::new();
    for (wid, &s) in word_ids.iter().zip(scores) {
        let Some(w) = wid.map(|w| w as usize).filter(|&w| w < limit) else {
            continue;
        };
        match slot_of.get(&w) {
            Some(&slot) if s > word_scores[slot].1 => word_scores[slot].1 = s,
            Some(_) => {}
            None => {
                slot_of.insert(w, word_scores.len());
                word_scores.push((w, s));
            }
        }
    }
    word_scores
}

/// Apply the threshold or top-k rule to one chunk's per-word scores,
/// inserting kept **global** word indices into `kept_ids`.
fn select_words(
    config: &KompressConfig,
    word_scores: &[(usize, f32)],
    chunk_start: usize,
    target_ratio: Option<f64>,
    kept_ids: &mut BTreeSet<usize>,
) {
    if word_scores.is_empty() {
        return;
    }
    match target_ratio {
        Some(ratio) => {
            // Stable top-k over words in first-seen order, so equal scores
            // break toward the lower word index — CPython's stable `sorted()`
            // over the insertion-ordered score dict.
            let mut ordered = word_scores.to_vec();
            ordered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let num_keep = ((ordered.len() as f64 * ratio) as usize).max(1);
            for &(w, _) in ordered.iter().take(num_keep) {
                kept_ids.insert(w + chunk_start);
            }
        }
        None => {
            for &(w, s) in word_scores {
                if s > config.score_threshold {
                    kept_ids.insert(w + chunk_start);
                }
            }
        }
    }
}

fn passthrough(config: &KompressConfig, content: &str, n_words: usize) -> KompressResult {
    KompressResult {
        compressed: content.to_string(),
        original: content.to_string(),
        original_tokens: n_words,
        compressed_tokens: n_words,
        compression_ratio: 1.0,
        model_used: config.model_id.clone(),
    }
}

// ─── Loading helpers ────────────────────────────────────────────────────

fn load_tokenizer(path: &Path, repo: &str) -> Result<Tokenizer, KompressError> {
    let mut tokenizer = Tokenizer::from_file(path).map_err(|e| KompressError::Tokenizer {
        repo: repo.to_string(),
        source: e,
    })?;
    // Match the Python reference: truncation=True, max_length=512.
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: MAX_SEQ_LEN,
            ..Default::default()
        }))
        .map_err(|e| KompressError::Tokenizer {
            repo: repo.to_string(),
            source: e,
        })?;
    Ok(tokenizer)
}

/// Decision behind [`ort_session_preconditions`]: an ONNX Runtime session may
/// only be built when the CPU can run the precompiled binary (else `SIGILL`,
/// #1723) and the dynamic loader is pinned (else `ort` deadlocks, #1715).
/// The CPU check comes first and `loader` is only invoked when it passes:
/// the loader initializes the native runtime, which itself can `SIGILL` on
/// a CPU without AVX2 (same order as the magika guard). `Err` carries a
/// stable `reason` tag plus detail for logging.
pub(crate) fn ort_session_gate(
    cpu_ok: bool,
    loader: impl FnOnce() -> Result<(), String>,
) -> Result<(), (&'static str, String)> {
    if !cpu_ok {
        return Err((
            "cpu_unsupported",
            "ONNX Runtime backend requires AVX2 on this x86 CPU".to_string(),
        ));
    }
    loader().map_err(|e| ("ort_loader_unavailable", e))
}

/// Run the two guards the crate requires before any `ort` session is built
/// (same pair, same order, as magika and the embedding scorer).
pub(crate) fn ort_session_preconditions() -> Result<(), (&'static str, String)> {
    ort_session_gate(
        crate::onnx_cpu::onnx_runtime_supported_by_cpu(),
        crate::transforms::magika_detector::dynamic_ort_loader_ready,
    )
}

fn build_session(path: &Path) -> Result<Session, Box<dyn std::error::Error + Send + Sync>> {
    // Every Kompress constructor (from_files / from_pretrained / from_cache)
    // funnels through here, so guarding here covers all of them.
    ort_session_preconditions().map_err(|(reason, e)| format!("{reason}: {e}"))?;
    // `ort` (api-22+) sets the "max efficiency" (prefer-NPU) device policy on
    // every new builder. With the pip ONNX Runtime on macOS that selects
    // CoreML, which takes about half the int8-wo graph in ~200 partitions and
    // runs each chunk ~3x slower than the CPU provider. Python runs this model
    // on `CPUExecutionProvider` only; prefer the CPU device to match.
    let opts = cpu_session_options();
    let err = ort::Error::<()>::from;
    let mut builder = Session::builder()?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(err)?
        .with_execution_providers([ort::ep::CPU::default()
            .with_arena_allocator(opts.arena)
            .build()])
        .map_err(err)?
        .with_memory_pattern(opts.arena)
        .map_err(err)?
        .with_intra_op_spinning(opts.spinning)
        .map_err(err)?
        .with_inter_op_spinning(opts.spinning)
        .map_err(err)?;
    if let Some(n) = opts.intra_threads {
        builder = builder.with_intra_threads(n).map_err(err)?;
    }
    if let Some(n) = opts.inter_threads {
        builder = builder.with_inter_threads(n).map_err(err)?;
    }
    Ok(builder.commit_from_file(path)?)
}

const ONNX_INTRA_THREADS_ENV: &str = "HEADROOM_KOMPRESS_ONNX_INTRA_THREADS";
const ONNX_INTER_THREADS_ENV: &str = "HEADROOM_KOMPRESS_ONNX_INTER_THREADS";
const ONNX_ALLOW_SPINNING_ENV: &str = "HEADROOM_ONNX_ALLOW_SPINNING";
const ONNX_CPU_ARENA_ENV: &str = "HEADROOM_ONNX_CPU_ARENA";

/// CPU session settings, the same as Python's `create_cpu_session_options`
/// (`headroom/onnx_runtime.py`) builds for Kompress, from the same env vars.
#[derive(Debug, PartialEq)]
struct CpuSessionOptions {
    intra_threads: Option<usize>,
    inter_threads: Option<usize>,
    /// Idle pool threads spin-wait. Off by default: a loaded model would peg
    /// every core between calls (#2495), and on a busy machine the spinning
    /// threads also slow the run itself.
    spinning: bool,
    /// CPU memory arena and memory-pattern cache. Off by default for lower
    /// retained RSS, except on Windows, where running without the arena is
    /// orders of magnitude slower (onnxruntime#11627).
    arena: bool,
}

fn cpu_session_options() -> CpuSessionOptions {
    CpuSessionOptions {
        intra_threads: env_positive_int(ONNX_INTRA_THREADS_ENV),
        inter_threads: env_positive_int(ONNX_INTER_THREADS_ENV),
        spinning: env_flag(ONNX_ALLOW_SPINNING_ENV).unwrap_or(false),
        arena: env_flag(ONNX_CPU_ARENA_ENV).unwrap_or(cfg!(windows)),
    }
}

/// Python's `_env_flag`: `Some` for a boolean word, `None` (with a warning
/// for anything but blank or `auto`) otherwise.
fn env_flag(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        "" | "auto" => None,
        _ => {
            tracing::warn!(env = name, value = %raw, "must be a boolean or 'auto'; using auto");
            None
        }
    }
}

/// Python's `_env_int` for a thread count: `None` when unset or blank, or
/// (with a warning) when not a positive integer.
fn env_positive_int(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<i64>() {
        Ok(v) if v > 0 => usize::try_from(v).ok(),
        _ => {
            tracing::warn!(env = name, value = %raw, "must be a positive integer; ignoring");
            None
        }
    }
}

/// Whether this process can build Kompress sessions: the same CPU-then-loader
/// preconditions every `Kompress` constructor checks, in the same order. The
/// CPU must run the precompiled ONNX Runtime (AVX2 on x86), and only then is
/// the library resolved (`ORT_DYLIB_PATH`, or the pip `onnxruntime` under
/// `VIRTUAL_ENV`, `CONDA_PREFIX` or `./.venv`) and committed, once per
/// process. `Err` is `"<reason>: <detail>"`. For harnesses that should skip,
/// not fail, on a machine that can't run Kompress.
pub fn onnx_runtime_ready() -> Result<(), String> {
    onnx_runtime_ready_with(
        crate::onnx_cpu::onnx_runtime_supported_by_cpu(),
        crate::transforms::magika_detector::dynamic_ort_loader_ready,
    )
}

/// [`onnx_runtime_ready`] with the CPU verdict and loader passed in, so tests
/// can check the loader never runs on an unsupported CPU.
fn onnx_runtime_ready_with(
    cpu_ok: bool,
    loader: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    ort_session_gate(cpu_ok, loader).map_err(|(reason, e)| format!("{reason}: {e}"))
}

/// The tokenizer and the ONNX artifact `onnx` (e.g.
/// `"onnx/kompress-int8-wo.onnx"`) that the cache-only loader reads for
/// `config`: the pinned snapshots in Python's hub cache, as
/// [`Kompress::from_cache`] finds them. `None` when either is missing. For
/// parity harnesses that load one specific artifact through
/// [`Kompress::from_files`], so they test the files production would load.
pub fn cached_artifacts(config: &KompressConfig, onnx: &str) -> Option<(PathBuf, PathBuf)> {
    let tokenizer = hf_cache_file_at(
        &config.tokenizer_repo,
        &["tokenizer.json"],
        config.tokenizer_revision.as_deref(),
    )?;
    let rel: Vec<&str> = onnx.split('/').collect();
    let model = hf_cache_file_at(&config.model_id, &rel, config.model_revision.as_deref())?;
    Some((tokenizer, model))
}

/// The revision of `repo` to load from the cache: its pin ([`crate::hf_pins`],
/// the same table the Python side and the download path use), otherwise `main`,
/// which is also what Python's `_resolve_revision` gives an unpinned repo.
/// `HEADROOM_HF_PIN=off` floats the pinned ones on `main` too.
fn cache_revision(repo: &str) -> &str {
    crate::hf_pins::revision(repo).unwrap_or("main")
}

/// [`cache_revision`] with a [`KompressConfig`] override honoured first, so a
/// caller that pointed the download at its own snapshot reads that snapshot
/// back instead of the default pin.
fn cache_revision_or<'a>(repo: &str, explicit: Option<&'a str>) -> &'a str {
    crate::hf_pins::resolve(repo, explicit).unwrap_or("main")
}

/// Resolve `rel` (e.g. `["tokenizer.json"]` or `["onnx", "kompress-int8-wo.onnx"]`)
/// in `repo`'s snapshot at [`cache_revision`], inside the one hub cache
/// directory Python's `huggingface_hub` would use
/// ([`crate::hf_cache::hub_cache_dir`]). Returns `None` if not present —
/// never touches the network.
///
/// One snapshot, not the first file found in any: with several revisions in
/// the cache (every pin bump leaves the old one behind), which one a
/// directory scan returned depended on filesystem order, and the tokenizer
/// and the ONNX file could come from different snapshots. And one cache, not
/// every root that exists: Python does not fall back to `~/.cache` when
/// `HF_HUB_CACHE` names another directory, so neither does this. `is_file`
/// follows the cache's symlinks, so a blob missing under a snapshot (or a
/// symlink native Windows cannot follow over `\\wsl$`) is a miss.
///
/// `explicit` is a [`KompressConfig`] revision override; `None` uses the pin.
fn hf_cache_file_at(repo: &str, rel: &[&str], explicit: Option<&str>) -> Option<PathBuf> {
    let cache = crate::hf_cache::hub_cache_dir()?;
    let mut path = crate::hf_cache::snapshot_path(&cache, repo, cache_revision_or(repo, explicit));
    for part in rel {
        path.push(part);
    }
    path.is_file().then_some(path)
}

/// [`hf_cache_file_at`] with no revision override. Kept for the tests, which
/// assert the pinned snapshot wins over a directory scan; production paths pass
/// a [`KompressConfig`] override so a caller's own snapshot is read back.
#[cfg_attr(not(test), allow(dead_code))]
fn hf_cache_file(repo: &str, rel: &[&str]) -> Option<PathBuf> {
    hf_cache_file_at(repo, rel, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_cache::tests::CacheEnv;

    /// The session settings follow the env vars Python's ONNX Kompress reads,
    /// with Python's defaults (no spinning; no arena off Windows) and its
    /// handling of bad values (ignored).
    #[test]
    fn cpu_session_options_follow_the_python_env_vars() {
        let _guard = crate::test_support::env_lock();
        let names = [
            ONNX_INTRA_THREADS_ENV,
            ONNX_INTER_THREADS_ENV,
            ONNX_ALLOW_SPINNING_ENV,
            ONNX_CPU_ARENA_ENV,
        ];
        let _env = CacheEnv::cleared_with(names.map(String::from));
        let python_defaults = CpuSessionOptions {
            intra_threads: None,
            inter_threads: None,
            spinning: false,
            arena: cfg!(windows),
        };
        assert_eq!(cpu_session_options(), python_defaults);

        std::env::set_var(ONNX_INTRA_THREADS_ENV, " 4 ");
        std::env::set_var(ONNX_INTER_THREADS_ENV, "2");
        std::env::set_var(ONNX_ALLOW_SPINNING_ENV, "Yes");
        std::env::set_var(ONNX_CPU_ARENA_ENV, "1");
        let overridden = CpuSessionOptions {
            intra_threads: Some(4),
            inter_threads: Some(2),
            spinning: true,
            arena: true,
        };
        assert_eq!(cpu_session_options(), overridden);

        std::env::set_var(ONNX_INTRA_THREADS_ENV, "0");
        std::env::set_var(ONNX_INTER_THREADS_ENV, "many");
        std::env::set_var(ONNX_ALLOW_SPINNING_ENV, "auto");
        std::env::set_var(ONNX_CPU_ARENA_ENV, "maybe");
        assert_eq!(cpu_session_options(), python_defaults);
    }

    /// Minimal valid `tokenizer.json`: WordLevel model, Whitespace
    /// pre-tokenizer, three-token vocabulary. Enough for `load_tokenizer` to
    /// produce a real `Tokenizer` without a multi-MB fixture.
    const TINY_TOKENIZER_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"hello": 0, "world": 1, "[UNK]": 2},
            "unk_token": "[UNK]"
        }
    }"#;

    /// Lay out `rel` under `repo`'s snapshot `commit` in the hub cache `cache`.
    fn cached_file(cache: &Path, repo: &str, commit: &str, rel: &str) -> PathBuf {
        let path = cache
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(commit)
            .join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, commit).unwrap();
        path
    }

    /// [`cached_file`] with real `tokenizer.json` bytes, for a test that has to
    /// actually load the tokenizer rather than just resolve its path.
    fn cached_tokenizer_json(cache: &Path, repo: &str, commit: &str) -> PathBuf {
        let path = cache
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(commit)
            .join("tokenizer.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, TINY_TOKENIZER_JSON).unwrap();
        path
    }

    /// The cache after a pin bump: the pinned snapshot sits between an older
    /// one and a newer `main`, and both other snapshots hold the same files.
    fn cache_with_three_snapshots(cache: &Path) {
        for repo in [DEFAULT_MODEL_ID, DEFAULT_TOKENIZER_REPO] {
            let pin = cache_revision(repo).to_string();
            for commit in [
                "0000000000000000000000000000000000000000",
                &pin,
                "ffffffffffffffffffffffffffffffffffffffff",
            ] {
                cached_file(cache, repo, commit, "tokenizer.json");
                cached_file(cache, repo, commit, ONNX_CANDIDATES[1]);
            }
            let refs = cache
                .join(format!("models--{}", repo.replace('/', "--")))
                .join("refs");
            std::fs::create_dir_all(&refs).unwrap();
            std::fs::write(
                refs.join("main"),
                "ffffffffffffffffffffffffffffffffffffffff",
            )
            .unwrap();
        }
    }

    /// Python loads the pinned snapshot of both repos; so must the cache-only
    /// loader, whatever order the filesystem lists the snapshots in.
    #[test]
    fn the_cache_lookup_reads_the_pinned_snapshot() {
        let _guard = crate::test_support::env_lock();
        let _env = CacheEnv::cleared_with(["HEADROOM_HF_PIN".to_string()]);
        let cache = tempfile::tempdir().unwrap();
        std::env::set_var("HF_HUB_CACHE", cache.path());
        cache_with_three_snapshots(cache.path());

        let tokenizer = hf_cache_file(DEFAULT_TOKENIZER_REPO, &["tokenizer.json"]).unwrap();
        assert!(tokenizer.ends_with(Path::new(DEFAULT_TOKENIZER_REVISION).join("tokenizer.json")));
        let rel: Vec<&str> = ONNX_CANDIDATES[1].split('/').collect();
        let onnx = hf_cache_file(DEFAULT_MODEL_ID, &rel).unwrap();
        assert!(onnx.ends_with(Path::new(DEFAULT_MODEL_REVISION).join(ONNX_CANDIDATES[1])));

        // A candidate the pinned snapshot lacks is a miss, even when another
        // snapshot has it.
        cached_file(
            cache.path(),
            DEFAULT_MODEL_ID,
            "ffffffffffffffffffffffffffffffffffffffff",
            ONNX_CANDIDATES[2],
        );
        let rel: Vec<&str> = ONNX_CANDIDATES[2].split('/').collect();
        assert_eq!(hf_cache_file(DEFAULT_MODEL_ID, &rel), None);
    }

    /// A Python-seeded pinned snapshot — `snapshots/<sha>/` with **no**
    /// `refs/<sha>` — is found by the pair lookup, so `from_pretrained` never
    /// reaches for the Hub.
    ///
    /// This covers the *selection* half of the warm-cache path: which snapshot
    /// `from_cached_pair` reads. It stops at the tokenizer lookup because a
    /// session needs the real 261 MB ONNX artifact; the tokenizer is the file
    /// `hf-hub`'s `refs/<sha>`-only resolution used to miss, so asserting it is
    /// found is the regression signal. The network half (that a hit returns
    /// without building a client) is covered for the tokenizer loader by
    /// `hf_impl::tests::from_pretrained_reads_a_python_style_sha_snapshot_without_a_ref`,
    /// which uses the same `hf_cache::snapshot_path` resolution.
    #[test]
    fn cached_pair_finds_a_python_style_snapshot_without_a_ref() {
        let _guard = crate::test_support::env_lock();
        let _env = CacheEnv::cleared_with(["HEADROOM_HF_PIN".to_string()]);
        let cache = tempfile::tempdir().unwrap();
        std::env::set_var("HF_HUB_CACHE", cache.path());

        let config = KompressConfig::default();
        // Both artifacts at their pins, Python layout, no refs/ entries at all.
        cached_file(
            cache.path(),
            DEFAULT_TOKENIZER_REPO,
            DEFAULT_TOKENIZER_REVISION,
            "tokenizer.json",
        );
        cached_file(
            cache.path(),
            DEFAULT_MODEL_ID,
            DEFAULT_MODEL_REVISION,
            ONNX_CANDIDATES[1],
        );
        let repo_dir = cache.path().join(format!(
            "models--{}",
            DEFAULT_TOKENIZER_REPO.replace('/', "--")
        ));
        assert!(!repo_dir
            .join("refs")
            .join(DEFAULT_TOKENIZER_REVISION)
            .exists());

        let tokenizer_revision = crate::hf_pins::resolve(&config.tokenizer_repo, None);
        let model_revision = crate::hf_pins::resolve(&config.model_id, None);
        let tok = hf_cache_file_at(
            &config.tokenizer_repo,
            &["tokenizer.json"],
            tokenizer_revision,
        )
        .expect("a Python-style pinned snapshot is a cache hit");
        assert!(tok.ends_with(Path::new(DEFAULT_TOKENIZER_REVISION).join("tokenizer.json")));
        let rel: Vec<&str> = ONNX_CANDIDATES[1].split('/').collect();
        let onnx = hf_cache_file_at(&config.model_id, &rel, model_revision)
            .expect("the weights at the pin are a cache hit");
        assert!(onnx.ends_with(Path::new(DEFAULT_MODEL_REVISION).join(ONNX_CANDIDATES[1])));
    }

    /// A tokenizer at the pin with the weights only under a *different*
    /// revision is not a usable pair: the weights must not be borrowed from
    /// another snapshot, so the warm-cache path declines and the network path
    /// is what would run.
    #[test]
    fn cached_pair_rejects_weights_from_a_different_revision() {
        let _guard = crate::test_support::env_lock();
        let _env = CacheEnv::cleared_with(["HEADROOM_HF_PIN".to_string()]);
        let cache = tempfile::tempdir().unwrap();
        std::env::set_var("HF_HUB_CACHE", cache.path());

        let config = KompressConfig::default();
        cached_file(
            cache.path(),
            DEFAULT_TOKENIZER_REPO,
            DEFAULT_TOKENIZER_REVISION,
            "tokenizer.json",
        );
        cached_file(
            cache.path(),
            DEFAULT_MODEL_ID,
            "ffffffffffffffffffffffffffffffffffffffff",
            ONNX_CANDIDATES[1],
        );

        let tokenizer_revision = crate::hf_pins::resolve(&config.tokenizer_repo, None);
        let model_revision = crate::hf_pins::resolve(&config.model_id, None);
        assert!(hf_cache_file_at(
            &config.tokenizer_repo,
            &["tokenizer.json"],
            tokenizer_revision
        )
        .is_some());
        let rel: Vec<&str> = ONNX_CANDIDATES[1].split('/').collect();
        assert_eq!(
            hf_cache_file_at(&config.model_id, &rel, model_revision),
            None,
            "weights at another revision must not satisfy the pair"
        );
    }

    /// Cached tokenizer + absent weights, downloads enabled: the fallback must
    /// **reuse** the cached tokenizer instead of asking the Hub for it.
    ///
    /// This is the case the review flagged. Seeding only the tokenizer makes
    /// `from_cached_pair` decline (no weights), so the loader takes the network
    /// path for the weights. If that path re-fetched the tokenizer, a Hub that
    /// cannot serve `tokenizer.json` would abort the load *before* the weights
    /// were ever requested — turning a partial cache into a hard failure.
    ///
    /// The stand-in endpoint answers tokenizer requests with 500 and records
    /// every path it is asked for. The assertions are about which paths were
    /// requested. Building the session needs the real 261 MB artifact, so the
    /// load is expected to fail — after the weight request, which is the
    /// ordering under test.
    /// Read up to the end of an HTTP request line. Returns `None` when the
    /// stream ends or fails before a newline arrives, so a partial request is
    /// never mistaken for a complete one.
    fn read_request_line(reader: &mut impl std::io::Read) -> Option<String> {
        let mut request_bytes = Vec::new();
        let mut buf = [0u8; 8192];
        while !request_bytes.contains(&b'\n') {
            match reader.read(&mut buf) {
                Ok(0) | Err(_) => return None,
                Ok(n) => request_bytes.extend_from_slice(&buf[..n]),
            }
        }
        let end = request_bytes.iter().position(|&b| b == b'\n')?;
        Some(String::from_utf8_lossy(&request_bytes[..end]).into_owned())
    }

    /// A reader that hands out its input one chunk per `read` call, the way a
    /// socket can deliver a request in pieces.
    struct ChunkedReader {
        chunks: std::collections::VecDeque<Vec<u8>>,
    }

    impl ChunkedReader {
        fn new(chunks: &[&str]) -> Self {
            Self {
                chunks: chunks.iter().map(|c| c.as_bytes().to_vec()).collect(),
            }
        }
    }

    impl std::io::Read for ChunkedReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let Some(chunk) = self.chunks.pop_front() else {
                return Ok(0);
            };
            let n = chunk.len().min(buf.len());
            buf[..n].copy_from_slice(&chunk[..n]);
            if n < chunk.len() {
                self.chunks.push_front(chunk[n..].to_vec());
            }
            Ok(n)
        }
    }

    #[test]
    fn stub_hub_skips_a_request_cut_off_before_its_newline() {
        let mut reader = ChunkedReader::new(&["GET /chopratejas/kompress-v2-base/resolve/"]);
        assert_eq!(read_request_line(&mut reader), None);
    }

    #[test]
    fn stub_hub_reads_a_request_line_that_arrives_in_pieces() {
        let mut reader = ChunkedReader::new(&[
            "GET /chopratejas/kom",
            "press-v2-base/resolve/main/model.onnx HT",
            "TP/1.1\r\nhost: 127.0.0.1\r\n\r\n",
        ]);
        let line = read_request_line(&mut reader).expect("the request line completes");
        assert_eq!(
            line.split_whitespace().nth(1),
            Some("/chopratejas/kompress-v2-base/resolve/main/model.onnx")
        );
    }

    #[test]
    fn cached_tokenizer_is_reused_when_only_the_weights_need_fetching() {
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        let _guard = crate::test_support::env_lock();
        let _env = CacheEnv::cleared_with(
            [
                "HEADROOM_HF_PIN",
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
                "HF_TOKEN_PATH",
                "HF_ENDPOINT",
            ]
            .map(String::from),
        );
        let cache = tempfile::tempdir().unwrap();
        std::env::set_var("HF_HUB_CACHE", cache.path());
        std::env::set_var("HOME", cache.path().join("home"));
        std::env::set_var("USERPROFILE", cache.path().join("home"));

        // Only the tokenizer is cached, at its pin, in Python's layout (no refs).
        cached_tokenizer_json(
            cache.path(),
            DEFAULT_TOKENIZER_REPO,
            DEFAULT_TOKENIZER_REVISION,
        );

        // Stand-in Hub: refuse tokenizer paths, 404 everything else, and record
        // every path asked for.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::env::set_var("HF_ENDPOINT", format!("http://127.0.0.1:{port}"));
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_in_server = Arc::clone(&seen);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_in_server = Arc::clone(&done);
        let server = std::thread::spawn(move || {
            // Serve until the client side says it is finished, so the test takes
            // as long as the load, not as long as this window. The deadline is
            // only a safety net against a hang.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !done_in_server.load(std::sync::atomic::Ordering::Relaxed)
                && std::time::Instant::now() < deadline
            {
                let Ok((mut conn, _)) = listener.accept() else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                };
                // On macOS and the BSDs an accepted socket inherits the
                // listener's non-blocking mode, so a read that comes before
                // the request bytes fails with `WouldBlock` and the client
                // sees a dropped connection. Read in blocking mode, with a
                // timeout so a stalled client cannot hang the test, until the
                // request line is in.
                if conn.set_nonblocking(false).is_err()
                    || conn
                        .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                        .is_err()
                {
                    continue;
                }
                // A connection that ends before its request line is complete
                // is not a request: skip it, so a cut-off path cannot count
                // as evidence below.
                let Some(request_line) = read_request_line(&mut conn) else {
                    continue;
                };
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_string();
                seen_in_server.lock().unwrap().push(path.clone());
                let status = if path.contains("tokenizer.json") {
                    // A Hub that cannot serve the tokenizer must not be asked.
                    "500 Internal Server Error"
                } else {
                    "404 Not Found"
                };
                let _ = write!(
                    conn,
                    "HTTP/1.1 {status}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                );
            }
        });

        let outcome = Kompress::from_pretrained(KompressConfig::default());
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        let paths = seen.lock().unwrap().clone();
        let _ = server.join();

        assert!(
            !paths.iter().any(|p| p.contains("tokenizer.json")),
            "the cached tokenizer was re-fetched instead of reused: {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p.contains("kompress")),
            "the weight request never happened: {paths:?}"
        );
        assert!(
            outcome.is_err(),
            "no ONNX artifact is on disk, so the load must report an error"
        );
    }

    /// `HEADROOM_HF_PIN=off` floats on `main` through `refs/main`, and a repo
    /// Kompress does not pin (a domain model) always does, as in Python.
    #[test]
    fn unpinned_lookups_follow_refs_main() {
        let _guard = crate::test_support::env_lock();
        let _env = CacheEnv::cleared_with(["HEADROOM_HF_PIN".to_string()]);
        let cache = tempfile::tempdir().unwrap();
        std::env::set_var("HF_HUB_CACHE", cache.path());
        cache_with_three_snapshots(cache.path());
        let newest = Path::new("ffffffffffffffffffffffffffffffffffffffff").join("tokenizer.json");

        std::env::set_var("HEADROOM_HF_PIN", "off");
        let tokenizer = hf_cache_file(DEFAULT_TOKENIZER_REPO, &["tokenizer.json"]).unwrap();
        assert!(tokenizer.ends_with(&newest));

        std::env::remove_var("HEADROOM_HF_PIN");
        let domain = "acme/kompress-legal";
        cached_file(
            cache.path(),
            domain,
            "ffffffffffffffffffffffffffffffffffffffff",
            "tokenizer.json",
        );
        let refs = cache
            .path()
            .join("models--acme--kompress-legal")
            .join("refs");
        std::fs::create_dir_all(&refs).unwrap();
        std::fs::write(
            refs.join("main"),
            "ffffffffffffffffffffffffffffffffffffffff",
        )
        .unwrap();
        assert!(hf_cache_file(domain, &["tokenizer.json"])
            .unwrap()
            .ends_with(&newest));
    }

    /// The Kompress lookup now names the directory Python would, including
    /// the cases the old root list missed: the legacy `HUGGINGFACE_HUB_CACHE`,
    /// `XDG_CACHE_HOME` and a `${VAR}` reference. And it reads only that one
    /// directory: a copy under `HOME` is not used when `HF_HUB_CACHE` points
    /// elsewhere.
    #[test]
    fn the_cache_lookup_uses_the_one_directory_python_uses() {
        let _guard = crate::test_support::env_lock();
        let _env = CacheEnv::cleared_with([
            "HEADROOM_HF_PIN".to_string(),
            "KOMPRESS_TEST_ROOT".to_string(),
        ]);
        let t = tempfile::tempdir().unwrap();
        let pin = cache_revision(DEFAULT_TOKENIZER_REPO).to_string();
        let lookup = || hf_cache_file(DEFAULT_TOKENIZER_REPO, &["tokenizer.json"]);
        std::env::set_var("HOME", t.path().join("home"));
        std::env::set_var("USERPROFILE", t.path().join("home"));

        let legacy = t.path().join("legacy");
        let want = cached_file(&legacy, DEFAULT_TOKENIZER_REPO, &pin, "tokenizer.json");
        std::env::set_var("HUGGINGFACE_HUB_CACHE", &legacy);
        assert_eq!(lookup(), Some(want));
        std::env::remove_var("HUGGINGFACE_HUB_CACHE");

        let xdg = t.path().join("xdg");
        let want = cached_file(
            &xdg.join("huggingface").join("hub"),
            DEFAULT_TOKENIZER_REPO,
            &pin,
            "tokenizer.json",
        );
        std::env::set_var("XDG_CACHE_HOME", &xdg);
        assert_eq!(lookup(), Some(want));
        std::env::remove_var("XDG_CACHE_HOME");

        let root = t.path().join("root");
        let want = cached_file(
            &root.join("hub"),
            DEFAULT_TOKENIZER_REPO,
            &pin,
            "tokenizer.json",
        );
        std::env::set_var("KOMPRESS_TEST_ROOT", &root);
        std::env::set_var("HF_HUB_CACHE", "${KOMPRESS_TEST_ROOT}/hub");
        assert_eq!(lookup(), Some(want));

        cached_file(
            &t.path()
                .join("home")
                .join(".cache")
                .join("huggingface")
                .join("hub"),
            DEFAULT_TOKENIZER_REPO,
            &pin,
            "tokenizer.json",
        );
        std::env::set_var("HF_HUB_CACHE", t.path().join("empty"));
        assert_eq!(lookup(), None);
    }

    #[test]
    fn ort_session_gate_rejects_unsupported_cpu_and_loader_failure() {
        assert_eq!(ort_session_gate(true, || Ok(())), Ok(()));
        let (reason, _) = ort_session_gate(false, || Ok(())).unwrap_err();
        assert_eq!(reason, "cpu_unsupported");
        let (reason, e) = ort_session_gate(true, || Err("no dylib".into())).unwrap_err();
        assert_eq!((reason, e.as_str()), ("ort_loader_unavailable", "no dylib"));
    }

    #[test]
    fn ort_session_gate_never_invokes_the_loader_on_an_unsupported_cpu() {
        // The loader initializes the native runtime, which can SIGILL on a CPU
        // without AVX2, so it must not run once the CPU check has failed.
        let called = std::cell::Cell::new(false);
        let out = ort_session_gate(false, || {
            called.set(true);
            Ok(())
        });
        assert_eq!(out.unwrap_err().0, "cpu_unsupported");
        assert!(!called.get(), "loader ran although the CPU check failed");
        // ...and it is invoked exactly when the CPU is fine.
        let called = std::cell::Cell::new(false);
        let _ = ort_session_gate(true, || {
            called.set(true);
            Ok(())
        });
        assert!(called.get());
    }

    #[test]
    fn onnx_runtime_ready_checks_the_cpu_before_the_loader() {
        // The public readiness check (used by harnesses to skip) must keep
        // the constructors' order: on an unsupported CPU it reports the CPU
        // reason without initializing the native runtime.
        let called = std::cell::Cell::new(false);
        let out = onnx_runtime_ready_with(false, || {
            called.set(true);
            Ok(())
        });
        let message = out.unwrap_err();
        assert!(message.starts_with("cpu_unsupported: "), "{message}");
        assert!(!called.get(), "loader ran although the CPU check failed");

        assert_eq!(
            onnx_runtime_ready_with(true, || Err("no dylib".into())),
            Err("ort_loader_unavailable: no dylib".to_string())
        );
        assert_eq!(onnx_runtime_ready_with(true, || Ok(())), Ok(()));
    }

    /// `from_pretrained` must refuse before a Hub client exists when the
    /// operator air-gapped the box.
    ///
    /// The model id cannot exist, which is what makes this a real assertion
    /// rather than a tautology: without the guard the call reaches `hf-hub`,
    /// dials `huggingface.co` and comes back a `Hub` error. Only the guard can
    /// produce `Offline`, and only by returning before `hf_cache::hub_api`
    /// builds the client — so `Offline` *is* the "no socket was opened"
    /// assertion here.
    #[test]
    fn from_pretrained_refuses_while_offline() {
        let _guard = crate::test_support::env_lock();
        std::env::set_var(crate::offline::OFFLINE_ENV, "1");
        let config = KompressConfig {
            model_id: "headroomlabs-ai/this-model-does-not-exist-a2".to_string(),
            ..KompressConfig::default()
        };
        let result = Kompress::from_pretrained(config);
        std::env::remove_var(crate::offline::OFFLINE_ENV);

        match result {
            Err(KompressError::Offline(blocked)) => {
                assert_eq!(blocked.purpose, "Kompress model download");
                assert_eq!(
                    blocked.destination,
                    "headroomlabs-ai/this-model-does-not-exist-a2"
                );
            }
            Err(other) => panic!("expected an offline refusal, got a network error: {other}"),
            Ok(_) => panic!("expected an offline refusal, got a loaded model"),
        }
    }

    #[test]
    fn config_defaults_match_kompress_v2_base() {
        let c = KompressConfig::default();
        assert_eq!(c.model_id, "chopratejas/kompress-v2-base");
        assert_eq!(c.tokenizer_repo, "answerdotai/ModernBERT-base");
        assert_eq!(c.chunk_words, 350);
        assert_eq!(c.score_threshold, 0.5);
        assert_eq!(c.min_words, 64);
    }

    /// Stand-in for the model: one token per word (200 for a word starting
    /// `wide`, 600 for `huge`) between `[CLS]` and `[SEP]`, truncated to
    /// [`MAX_SEQ_LEN`] like the real tokenizer, each token scored 0.9 when
    /// `keep(word)` and 0.1 otherwise. The verdict travels in the token id,
    /// so `score` needs no state.
    struct FakeScorer {
        keep: fn(&str) -> bool,
        /// How long each `score` call takes.
        delay: Duration,
        /// Make every `score` call fail.
        fail: bool,
    }

    impl FakeScorer {
        fn new(keep: fn(&str) -> bool) -> Self {
            Self {
                keep,
                delay: Duration::ZERO,
                fail: false,
            }
        }
    }

    impl ChunkScorer for FakeScorer {
        fn encode(&self, words: &[&str]) -> Result<EncodedChunk, BoxError> {
            let mut ids = vec![0];
            let mut word_ids = vec![None];
            'words: for (i, w) in words.iter().enumerate() {
                let tokens = if w.starts_with("wide") {
                    200
                } else if w.starts_with("huge") {
                    600
                } else {
                    1
                };
                for _ in 0..tokens {
                    if ids.len() == MAX_SEQ_LEN - 1 {
                        break 'words;
                    }
                    ids.push(i64::from((self.keep)(w)));
                    word_ids.push(Some(i as u32));
                }
            }
            ids.push(0);
            word_ids.push(None);
            Ok(EncodedChunk {
                attn: vec![1; ids.len()],
                ids,
                word_ids,
            })
        }

        fn score(&self, chunk: EncodedChunk) -> Result<Vec<f32>, BoxError> {
            std::thread::sleep(self.delay);
            if self.fail {
                return Err("inference failed".into());
            }
            Ok(chunk
                .ids
                .iter()
                .map(|&k| if k == 1 { 0.9 } else { 0.1 })
                .collect())
        }
    }

    fn test_config() -> KompressConfig {
        KompressConfig {
            min_words: MIN_WORDS,
            ..KompressConfig::default()
        }
    }

    fn compress_with_fake(keep: fn(&str) -> bool, content: &str) -> KompressResult {
        compress_words(
            &FakeScorer::new(keep),
            &Guards::default(),
            &test_config(),
            content,
            CompressOptions::default(),
        )
    }

    #[test]
    fn words_split_like_python_str_split() {
        // \x1c-\x1f are whitespace to Python, not to Rust's split_whitespace.
        let (words, lines) = words_by_line("a\u{1c}b  c\r\nd\n\ne\u{a0}f");
        assert_eq!(words, ["a", "b", "c", "d", "e", "f"]);
        assert_eq!(lines, [0, 0, 0, 1, 3, 3]);
    }

    #[test]
    fn kept_words_keep_their_line_breaks() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[]);
        let content = "alpha drop beta\ndrop drop\ngamma drop delta\nepsilon zeta eta theta";
        let r = compress_with_fake(|w| w != "drop", content);
        // Line 1 lost every word, so lines 0 and 2 meet with one newline.
        assert_eq!(
            r.compressed,
            "alpha beta\ngamma delta\nepsilon zeta eta theta"
        );
        assert_eq!(r.compressed_tokens, 8);
    }

    #[test]
    fn tabular_rows_are_kept_whole() {
        let _guard = crate::test_support::env_lock();
        std::env::remove_var("HEADROOM_KOMPRESS_MUST_KEEP");
        let table = "drop words before the listing here\n\
                     -rw-r--r--  1  user  staff  10  a.txt\n\
                     -rw-r--r--  1  user  staff  20  b.txt\n\
                     -rw-r--r--  1  user  staff  30  c.txt\n\
                     drop words after the listing";
        let protected = tabular_protected_line_ids(table);
        assert_eq!(protected, HashSet::from([1, 2, 3]));
        let r = compress_with_fake(|w| !w.starts_with("drop"), table);
        assert_eq!(
            r.compressed,
            "words before the listing here\n\
             -rw-r--r-- 1 user staff 10 a.txt\n\
             -rw-r--r-- 1 user staff 20 b.txt\n\
             -rw-r--r-- 1 user staff 30 c.txt\n\
             words after the listing"
        );
        // Every word of a row is kept even when the model drops it.
        let r = compress_with_fake(|w| w == "words", table);
        assert!(r.compressed.contains("-rw-r--r-- 1 user staff 20 b.txt"));

        // Two rows are not a table, and the must-keep switch turns it off.
        assert!(tabular_protected_line_ids("a  b  c\nd  e  f\nplain").is_empty());
        std::env::set_var("HEADROOM_KOMPRESS_MUST_KEEP", "0");
        assert!(tabular_protected_line_ids(table).is_empty());
        std::env::remove_var("HEADROOM_KOMPRESS_MUST_KEEP");
    }

    #[test]
    fn identifiers_survive_low_scores() {
        for word in [
            "ab3dff582d24",
            "(a123def)",
            "test_rejects_mismatch",
            "cache_key",
            "job=done",
            "_resolve_revision",
            "[status=active]",
            "(status=active).",
            "[status=active",
            "reason=timeout]",
            "[delimiter=]].",
            "delimiter=]",
            "expected=)",
            "[delimiter=]]",
            "(expected=))",
            "(status=active)",
            "➡️ab3dff582d24",
            "➡️cache_key",
        ] {
            assert!(is_must_keep(word), "{word}");
        }
        for word in [
            "defaced",
            "a123de",
            "plain",
            "a==b",
            "²ab3dff582d24",
            "²cache_key",
            "[a==b]",
            "[status=]",
            "(status=).",
            "[a==b",
            "(status=)",
        ] {
            assert!(!is_must_keep(word), "{word}");
        }
    }

    #[test]
    fn field_closers_stop_at_the_matching_delimiter() {
        let _guard = crate::test_support::env_lock();
        std::env::remove_var("HEADROOM_KOMPRESS_MUST_KEEP");
        for (field, expected) in [
            (
                "[status=active (region=west reason=timeout )]",
                "[status=active (region=west reason=timeout )]",
            ),
            (
                "(status=active [region=west reason=timeout ])",
                "(status=active [region=west reason=timeout ])",
            ),
            (
                "[status=active (region=west reason=timeout )];",
                "[status=active (region=west reason=timeout )];",
            ),
            ("[status=active (region=west ))", "[status=active (region=west"),
            ("[status=active (region=west ])", "[status=active (region=west"),
            ("[status=active (region=west );text", "[status=active (region=west"),
            ("[status=active (region=west ;", "[status=active (region=west"),
            ("[status=active (region=west detail=) file=/tmp/report] state=ready ) ]", "[status=active (region=west detail=) file=/tmp/report] state=ready ) ]"),
            ("(status=active [region=west detail=] file=/tmp/report) state=ready ] )", "(status=active [region=west detail=] file=/tmp/report) state=ready ] )"),
            ("[status=active (region=west detail=) file=/tmp/report] state=ready code=200 ) reason=ok ]", "[status=active (region=west detail=) file=/tmp/report] state=ready code=200 ) reason=ok ]"),
            ("[status=active (region=west detail=) file=/tmp/report] ) ]", "[status=active (region=west detail=) file=/tmp/report] ) ]"),
            ("(status=active [region=west detail=] file=/tmp/report) ] )", "(status=active [region=west detail=] file=/tmp/report) ] )"),
            ("(request=fetch (context=worker [region=west (job=done detail=) reason=timeout] ) )", "(request=fetch (context=worker [region=west (job=done detail=) reason=timeout] ) )"),
            ("[request=fetch [context=worker (region=west [job=done detail=] reason=timeout), ] ]", "[request=fetch [context=worker (region=west [job=done detail=] reason=timeout), ] ]"),
            (
                "[status=active (region=west detail=) file=/tmp/report]draft.log ) ]",
                "[status=active (region=west detail=) file=/tmp/report]draft.log ) ]",
            ),
            (
                "(status=active [region=west detail=] file=/tmp/report)draft.log ] )",
                "(status=active [region=west detail=] file=/tmp/report)draft.log ] )",
            ),
            (
                "[status=active (region=west detail=) reason=timeout ]",
                "[status=active (region=west detail=) reason=timeout ]",
            ),
            (
                "[status=active (region=west detail=) reason=timeout ) ]",
                "[status=active (region=west detail=) reason=timeout ) ]",
            ),
            (
                "[status=active (region=west detail=) ) reason=timeout ]",
                "[status=active (region=west detail=) ) reason=timeout ]",
            ),
            (
                "(status=active [region=west detail=] reason=timeout )",
                "(status=active [region=west detail=] reason=timeout )",
            ),
            (
                "[status=active (region=west detail=) ]",
                "[status=active (region=west detail=) ]",
            ),
            (
                "[status=active (region=west detail=) ) ]",
                "[status=active (region=west detail=) ) ]",
            ),
            (
                "(status=active [region=west detail=] )",
                "(status=active [region=west detail=] )",
            ),
            (
                "(status=active [region=west detail=] ] )",
                "(status=active [region=west detail=] ] )",
            ),
            (
                "[status=active delimiter=] ]",
                "[status=active delimiter=] ]",
            ),
            (
                "(status=active delimiter=) )",
                "(status=active delimiter=) )",
            ),
            ("[status=active]/worker ];", "[status=active]/worker"),
            ("(status=active)/worker )", "(status=active)/worker"),
            ("[status=items[0] ];", "[status=items[0] ];"),
            (r"[pattern=\] status=ready ]", r"[pattern=\] status=ready ]"),
            (r"(pattern=\) status=ready )", r"(pattern=\) status=ready )"),
            (
                r"[path=\\server\share\[logs] status=ready ]",
                r"[path=\\server\share\[logs] status=ready ]",
            ),
            (
                r"[path=..\logs\[archive] status=ready ]",
                r"[path=..\logs\[archive] status=ready ]",
            ),
            (
                r"[path=logs\[archive] status=ready ]",
                r"[path=logs\[archive] status=ready ]",
            ),
            (
                r"[path=\[archive] status=ready ]",
                r"[path=\[archive] status=ready ]",
            ),
            (
                r"[path=/tmp/report\] status=ready ]",
                r"[path=/tmp/report\] status=ready ]",
            ),
            (
                r"(file=./report\) status=ready )",
                r"(file=./report\) status=ready )",
            ),
            (
                r"[path=C:logs\[archive] status=ready ]",
                r"[path=C:logs\[archive] status=ready ]",
            ),
            (
                r"[path=\\server\[share] status=ready ]",
                r"[path=\\server\[share] status=ready ]",
            ),
            (
                r"[pattern=logs\] status=ready ]",
                r"[pattern=logs\] status=ready ]",
            ),
            (
                r"[path=C:\logs\[archive] status=ready ]",
                r"[path=C:\logs\[archive] status=ready ]",
            ),
            (
                "[status=active url=/api?mode=full ]",
                "[status=active url=/api?mode=full ]",
            ),
            (
                "[pattern=\"]\" status=active ]",
                "[pattern=\"]\" status=active ]",
            ),
            (
                "(pattern=\"[\" status=active )",
                "(pattern=\"[\" status=active )",
            ),
            (
                "[pattern=']' status=active ]",
                "[pattern=']' status=active ]",
            ),
            (
                r#"[status=active message="disk full" ]"#,
                r#"[status=active message="disk full" ]"#,
            ),
            (
                r#"(status=active message="disk is full" )"#,
                r#"(status=active message="disk is full" )"#,
            ),
            (
                r#"[status=active (message="disk full") ]"#,
                r#"[status=active (message="disk full") ]"#,
            ),
            (
                r#"[message="disk full", region=west ]"#,
                r#"[message="disk full", region=west ]"#,
            ),
            (
                r#"[status=active message='disk full' ]"#,
                r#"[status=active message='disk full' ]"#,
            ),
            (
                r#"[status=active message='can't open file' ]"#,
                r#"[status=active message='can't open file' ]"#,
            ),
            (
                r#"[status=active message="a ] b" region=west ]"#,
                r#"[status=active message="a ] b" region=west ]"#,
            ),
            (
                r#"[status=active message="say \"hi there\" now" ]"#,
                r#"[status=active message="say \"hi there\" now" ]"#,
            ),
            (
                r#"[status=active pattern=r"a [" ]"#,
                r#"[status=active pattern=r"a [" ]"#,
            ),
            (
                r#"[status=active pattern=rb'a (' ]"#,
                r#"[status=active pattern=rb'a (' ]"#,
            ),
            (
                r#"[status=active path="C:\my docs\" region=west ]"#,
                r#"[status=active path="C:\my docs\" region=west ]"#,
            ),
            (
                r#"[a="x y",b="z w" ]"#,
                r#"[a="x y",b="z w" ]"#,
            ),
            (
                r#"message="disk full""#,
                r#"message="disk full""#,
            ),
            (
                r#"message='disk is full',"#,
                r#"message='disk is full',"#,
            ),
            (
                r#"[status=active message=" disk full " ]"#,
                r#"[status=active message=" disk full " ]"#,
            ),
            (
                r#"[owner=R'Kelly pattern=']' ]"#,
                r#"[owner=R'Kelly pattern=']' ]"#,
            ),
            (
                r#"[status=active message="key=value missing" ]"#,
                r#"[status=active message="key=value missing" ]"#,
            ),
            (
                r#"(status=active message="a=1 b=2" )"#,
                r#"(status=active message="a=1 b=2" )"#,
            ),
            (
                r#"[query="a=b c" region=west ]"#,
                r#"[query="a=b c" region=west ]"#,
            ),
            (
                r#"[message="a=b" status=active ]"#,
                r#"[message="a=b" status=active ]"#,
            ),
            (
                r#"[status=active message='x==y failed' ]"#,
                r#"[status=active message='x==y failed' ]"#,
            ),
            (
                r#"[status=active pattern=r"a=b c" ]"#,
                r#"[status=active pattern=r"a=b c" ]"#,
            ),
            (
                r#"[status=active message='can't set a=b' ]"#,
                r#"[status=active message='can't set a=b' ]"#,
            ),
            (
                r#"message="key=value missing""#,
                r#"message="key=value missing""#,
            ),
            (
                r#"[status=active message="=] a" ]"#,
                r#"[status=active message="=] a" ]"#,
            ),
            (
                r#"a=="b=c d""#,
                r#""#,
            ),
            (
                r#"[a=="b=c" ]"#,
                r#""#,
            ),
            (
                r#"[owner="disk pattern="]" ]"#,
                r#"[owner="disk pattern="]" ]"#,
            ),
            (
                r#"(owner="disk pattern=")" )"#,
                r#"(owner="disk pattern=")" )"#,
            ),
            (
                r#"[message="set a=",b="c d" ]"#,
                r#"[message="set a=",b="c d" ]"#,
            ),
            (
                r#"message="disk full"#,
                r#"message="disk"#,
            ),
            (
                r#"[status=active size=6" free ]"#,
                r#"[status=active size=6""#,
            ),
            (
                r#"[status=active owner="disk region="west" ]"#,
                r#"[status=active owner="disk region="west" ]"#,
            ),
            (
                r#"message="disk full" now"#,
                r#"message="disk full""#,
            ),
            (
                r#"owner=O'Brien met O'Connor"#,
                r#"owner=O'Brien"#,
            ),
            (
                r#"[status=active (region=west owner=O'Brien) ]"#,
                r#"[status=active (region=west owner=O'Brien) ]"#,
            ),
            (
                r#"(status=active [region=west owner=O'Brien] )"#,
                r#"(status=active [region=west owner=O'Brien] )"#,
            ),
            (
                r#"[status=active (region=west owner=O'Brien's) ]"#,
                r#"[status=active (region=west owner=O'Brien's) ]"#,
            ),
            (
                r#"[status=active (region=west owner='O'Brien') ]"#,
                r#"[status=active (region=west owner='O'Brien') ]"#,
            ),
            (
                r#"[status=active (region=west height=6'2") ]"#,
                r#"[status=active (region=west height=6'2") ]"#,
            ),
            (
                r#"[status=active (region=west owner=R'Kelly) ]"#,
                r#"[status=active (region=west owner=R'Kelly) ]"#,
            ),
            (
                r#"[pattern=r"]" status=active ]"#,
                r#"[pattern=r"]" status=active ]"#,
            ),
            (
                r#"(pattern=rb'[' status=active )"#,
                r#"(pattern=rb'[' status=active )"#,
            ),
            (
                r#"(pattern=prefix"[" status=active )"#,
                r#"(pattern=prefix"[" status=active )"#,
            ),
            (
                r#"(pattern=prefix'[' status=active )"#,
                r#"(pattern=prefix'[' status=active )"#,
            ),
            (
                r#"[path=/home/O'Connor/report[Q1's].txt status=active ]"#,
                r#"[path=/home/O'Connor/report[Q1's].txt status=active ]"#,
            ),
            (
                r#"[status=active (path=/home/O'Connor/report[Q1's]) ]"#,
                r#"[status=active (path=/home/O'Connor/report[Q1's]) ]"#,
            ),
            (
                r#"(path=/home/O'Connor/report(Q1's).txt status=active )"#,
                r#"(path=/home/O'Connor/report(Q1's).txt status=active )"#,
            ),
            (
                r#"[pattern=r'abc[' status=active ]"#,
                r#"[pattern=r'abc[' status=active ]"#,
            ),
            (
                r#"[status=active (pattern=prefix'(') ]"#,
                r#"[status=active (pattern=prefix'(') ]"#,
            ),
            (
                r#"[status=active (pattern=prefix"abc(") ]"#,
                r#"[status=active (pattern=prefix"abc(") ]"#,
            ),
            (
                r#"(status=active [pattern=prefix"abc["] )"#,
                r#"(status=active [pattern=prefix"abc["] )"#,
            ),
            (
                r#"[status=active (pattern=prefix'abc(') ]"#,
                r#"[status=active (pattern=prefix'abc(') ]"#,
            ),
            (
                r#"[status=active (dimensions=6"x(8") ) ]"#,
                r#"[status=active (dimensions=6"x(8") ) ]"#,
            ),
            (
                r#"[status=active dimensions=6"×(8")×2ft ]"#,
                r#"[status=active dimensions=6"×(8")×2ft ]"#,
            ),
            (
                r#"[status=active (dimensions=6"x2ft(8") ) ]"#,
                r#"[status=active (dimensions=6"x2ft(8") ) ]"#,
            ),
            (
                r#"[status=active (size=1/2"W×(3/4"H)) ]"#,
                r#"[status=active (size=1/2"W×(3/4"H)) ]"#,
            ),
            (
                r#"[status=active (pattern=6"abc(8") ]"#,
                r#"[status=active (pattern=6"abc(8") ]"#,
            ),
            (
                r#"[status=active (pattern=v2"abc(3") ]"#,
                r#"[status=active (pattern=v2"abc(3") ]"#,
            ),
            (
                r#"(status=active [pattern=v2"abc[3"] )"#,
                r#"(status=active [pattern=v2"abc[3"] )"#,
            ),
            (
                r#"[status=active (pattern=v2"x(3") ]"#,
                r#"[status=active (pattern=v2"x(3") ]"#,
            ),
            (
                r#"[status=active (pattern=v2.0"x(3") ]"#,
                r#"[status=active (pattern=v2.0"x(3") ]"#,
            ),
            (
                r#"(status=active [pattern=v2.0.1"x[3"] )"#,
                r#"(status=active [pattern=v2.0.1"x[3"] )"#,
            ),
            (
                r#"[status=active (pattern=v2-1"x(3") ]"#,
                r#"[status=active (pattern=v2-1"x(3") ]"#,
            ),
            (
                r#"[status=active (dimensions=2.5"x(3.5")) ]"#,
                r#"[status=active (dimensions=2.5"x(3.5")) ]"#,
            ),
            (
                r#"[status=active (size=1-1/2"x(3")) ]"#,
                r#"[status=active (size=1-1/2"x(3")) ]"#,
            ),
            (
                r#"[status=active (dimensions=6.5"×(8")) ]"#,
                r#"[status=active (dimensions=6.5"×(8")) ]"#,
            ),
            (
                r#"[status=active dimensions=6"x(8") ]"#,
                r#"[status=active dimensions=6"x(8") ]"#,
            ),
            (
                r#"[status=active (height=6'2"x(8'1")) ]"#,
                r#"[status=active (height=6'2"x(8'1")) ]"#,
            ),
            (
                r#"(pattern=v2"abc[" status=active )"#,
                r#"(pattern=v2"abc[" status=active )"#,
            ),
            (
                r#"[path=O'Connor"["/report[Q1's].txt status=active ]"#,
                r#"[path=O'Connor"["/report[Q1's].txt status=active ]"#,
            ),
            (
                "[pattern=\"a\\\"]\" status=active ]",
                "[pattern=\"a\\\"]\" status=active ]",
            ),
        ] {
            let (words, lines) = words_by_line(field);
            let mut kept = BTreeSet::new();
            add_must_keep_words(&mut kept, &words, &lines);
            assert_eq!(
                join_kept_words_by_line(&words, &lines, &kept),
                expected,
                "{field}"
            );
        }
    }

    #[test]
    fn field_closers_stay_on_their_source_line() {
        let _guard = crate::test_support::env_lock();
        std::env::remove_var("HEADROOM_KOMPRESS_MUST_KEEP");
        let text =
            "alpha beta gamma [status=active reason=timeout ] (job=done ) [key=value\n] tail";
        let result = compress_with_fake(|_| false, text);
        assert_eq!(
            result.compressed,
            "[status=active reason=timeout ] (job=done ) [key=value"
        );
    }

    #[test]
    fn must_keep_words_survive_the_model() {
        let _guard = crate::test_support::env_lock();
        std::env::remove_var("HEADROOM_KOMPRESS_MUST_KEEP");
        for w in [
            "0x7fff2038",
            "(42)",
            "3.14,",
            "SIGILL",
            "__init__",
            "libsystem_kernel.dylib",
            "/usr/lib",
            "main.py",
            "--verbose",
            "-n",
            "IndexError",
            "NOT",
            "can't",
            "Or",
            "\u{17f}hould",
            "\u{131}sn't",
            "Only",
            "v1.0",
        ] {
            assert!(is_must_keep(w), "{w:?} should be must-keep");
        }
        for w in [
            "a1",
            "1.2.3",
            "0xg",
            "x42",
            "Dog",
            "orbit",
            "nothing",
            "noted",
            "file.",
            "\u{e9}t\u{e9}",
            "Abc",
            "/a",
            "a-",
        ] {
            assert!(!is_must_keep(w), "{w:?} should not be must-keep");
        }

        let content = "the server at 10.0.0.1 never answered so the retry \
                       loop in client.py gave up after 30 seconds with ETIMEDOUT";
        let r = compress_with_fake(|_| false, content);
        assert_eq!(r.compressed, "never client.py 30 ETIMEDOUT");
        std::env::set_var("HEADROOM_KOMPRESS_MUST_KEEP", "0");
        let r = compress_with_fake(|_| false, content);
        assert_eq!(r.compressed, content, "nothing kept: passthrough");
        std::env::remove_var("HEADROOM_KOMPRESS_MUST_KEEP");
    }

    #[test]
    fn words_seen_whole_drops_the_cut_word() {
        let ids = |v: &[Option<u32>]| v.to_vec();
        // Whole chunk seen.
        assert_eq!(
            words_seen_whole(&ids(&[None, Some(0), Some(1), None]), 4, 2),
            2
        );
        // Words missing: the last present one may be a prefix.
        assert_eq!(
            words_seen_whole(&ids(&[None, Some(0), Some(1), None]), 4, 5),
            1
        );
        // Token cap hit with every word present: same.
        assert_eq!(
            words_seen_whole(&ids(&[None, Some(0), Some(1), None]), 512, 2),
            1
        );
        assert_eq!(words_seen_whole(&ids(&[None, None]), 2, 3), 0);
    }

    #[test]
    fn words_past_the_token_cut_are_scored_by_the_next_window() {
        let _guard = crate::test_support::env_lock();
        // Chunk 1 holds 3 + 400 + 108 (truncated) tokens: `wide3` is cut, so
        // it and every word after it start the next window.
        let mut words = vec!["one", "two", "three", "wide1", "wide2", "wide3"];
        words.extend(["tail"; 20]);
        let content = words.join(" ");
        let r = compress_with_fake(|_| true, &content);
        assert_eq!(r.compressed, content, "every word was scored and kept");

        // A word too long for any window is kept, though the model kept
        // nothing: it never saw that word whole.
        let content = format!("{}hugeword {}", "drop ".repeat(10), "drop ".repeat(10));
        let r = compress_with_fake(|_| false, &content);
        assert_eq!(r.compressed, "hugeword");
    }

    #[test]
    fn short_inputs_pass_through_below_64_words() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[]);
        let scorer = FakeScorer::new(|w| w != "drop");
        let run = |n: usize, min_words: usize| {
            let content = "keep drop ".repeat(n / 2);
            let config = KompressConfig {
                min_words,
                ..KompressConfig::default()
            };
            compress_words(
                &scorer,
                &Guards::default(),
                &config,
                content.trim_end(),
                CompressOptions::default(),
            )
        };
        assert!(run(62, DEFAULT_MIN_INPUT_WORDS).is_passthrough());
        assert_eq!(run(64, DEFAULT_MIN_INPUT_WORDS).compressed_tokens, 32);
        // A config below the floor is raised to it.
        assert!(run(8, 1).is_passthrough());
        assert_eq!(run(10, 1).compressed_tokens, 5);
    }

    /// Unset every safety knob so a test sees the defaults, then set `extra`.
    fn safety_env(extra: &[(&str, &str)]) {
        for name in [
            TIME_BUDGET_ENV,
            ACQUIRE_TIMEOUT_ENV,
            EXECUTION_WAIT_MS_ENV,
            REQUEST_DEADLINE_ENV,
            CANARY_THRESHOLD_ENV,
            "HEADROOM_KOMPRESS_MUST_KEEP",
        ] {
            std::env::remove_var(name);
        }
        for (name, value) in extra {
            std::env::set_var(name, value);
        }
    }

    /// Five lines of 40 words, compressed 40 words per chunk; the fake model
    /// keeps every `keep`, so a fully compressed result has 100 words.
    fn five_chunks() -> (String, KompressConfig) {
        let line = "keep drop ".repeat(20);
        let content = [line.trim_end(); 5].join("\n");
        let config = KompressConfig {
            chunk_words: 40,
            ..test_config()
        };
        (content, config)
    }

    fn run_five(scorer: &FakeScorer, guards: &Guards, options: CompressOptions) -> KompressResult {
        let (content, config) = five_chunks();
        compress_words(scorer, guards, &config, &content, options)
    }

    fn keeper() -> FakeScorer {
        FakeScorer::new(|w| w == "keep")
    }

    fn slow_keeper() -> FakeScorer {
        FakeScorer {
            delay: Duration::from_millis(200),
            ..keeper()
        }
    }

    #[test]
    fn request_deadline_keeps_the_rest_verbatim() {
        let _guard = crate::test_support::env_lock();
        let (content, _) = five_chunks();
        let raw_line = content.lines().next().unwrap();
        let kept_line = "keep ".repeat(20);

        // Chunks start at >= 0, 300, 600, 900 and 1200 ms: the first always
        // runs, the fifth always starts past the 1000 ms deadline.
        safety_env(&[(REQUEST_DEADLINE_ENV, "1000")]);
        let scorer = FakeScorer {
            delay: Duration::from_millis(300),
            ..keeper()
        };
        let r = run_five(&scorer, &Guards::default(), CompressOptions::default());
        let lines: Vec<&str> = r.compressed.lines().collect();
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[0], kept_line.trim_end());
        assert_eq!(
            lines[4], raw_line,
            "the tail past the deadline is kept verbatim"
        );

        // A request that started before the deadline compresses nothing:
        // the deadline belongs to the request, shared across its blocks (#3693).
        let options = CompressOptions {
            deadline_started_at: Some(Instant::now() - Duration::from_millis(1500)),
            ..CompressOptions::default()
        };
        assert_eq!(
            run_five(&keeper(), &Guards::default(), options).compressed,
            content
        );
        // Zero disables it.
        safety_env(&[(REQUEST_DEADLINE_ENV, "0")]);
        let r = run_five(&keeper(), &Guards::default(), options);
        safety_env(&[]);
        assert_eq!(r.compressed_tokens, 100);
    }

    #[test]
    fn exhausted_time_budget_passes_the_input_through() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[(TIME_BUDGET_ENV, "0.3")]);
        // Unlike the deadline, the budget discards the partial work.
        let r = run_five(
            &slow_keeper(),
            &Guards::default(),
            CompressOptions::default(),
        );
        assert!(r.is_passthrough());
        assert_eq!(r.compressed, five_chunks().0);

        // The caller's cap lowers the budget, even to nothing.
        safety_env(&[]);
        let capped = CompressOptions {
            time_budget_cap: Some(Duration::ZERO),
            ..CompressOptions::default()
        };
        assert!(run_five(&keeper(), &Guards::default(), capped).is_passthrough());
        let r = run_five(&keeper(), &Guards::default(), CompressOptions::default());
        assert_eq!(r.compressed_tokens, 100);
    }

    #[test]
    fn a_busy_model_passes_the_input_through_after_a_bounded_wait() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[(EXECUTION_WAIT_MS_ENV, "50")]);
        let guards = Guards::default();
        let held = guards.gate.acquire(None).expect("a free gate");
        let started = Instant::now();
        let r = run_five(&keeper(), &guards, CompressOptions::default());
        let waited = started.elapsed();
        assert!(r.is_passthrough());
        assert!(
            waited >= Duration::from_millis(50) && waited < Duration::from_secs(2),
            "{waited:?}"
        );

        // Released by another thread inside the wait: the call goes ahead.
        safety_env(&[(EXECUTION_WAIT_MS_ENV, "2000")]);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                drop(held);
            });
            let r = run_five(&keeper(), &guards, CompressOptions::default());
            assert_eq!(r.compressed_tokens, 100);
        });
        safety_env(&[]);
    }

    #[test]
    fn safety_env_vars_parse_like_python() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[]);
        assert_eq!(acquire_timeout_seconds(), Some(5.0));
        assert_eq!(capped_time_budget(None), Some(20.0));
        assert_eq!(capped_time_budget(Some(3.0)), Some(3.0));
        assert_eq!(capped_time_budget(Some(-1.0)), Some(0.0));
        assert_eq!(execution_wait_budget_seconds(), 3.0);
        assert_eq!(request_deadline_seconds(), 20.0);
        safety_env(&[
            (TIME_BUDGET_ENV, "0"),
            (ACQUIRE_TIMEOUT_ENV, " 2.5 "),
            (EXECUTION_WAIT_MS_ENV, "-1"),
            (REQUEST_DEADLINE_ENV, "-5"),
        ]);
        assert_eq!(capped_time_budget(None), None);
        assert_eq!(capped_time_budget(Some(4.0)), Some(4.0));
        assert_eq!(acquire_timeout_seconds(), Some(2.5));
        assert_eq!(execution_wait_budget_seconds(), 0.0);
        assert_eq!(request_deadline_seconds(), 0.0);
        safety_env(&[
            (ACQUIRE_TIMEOUT_ENV, "soon"),
            (EXECUTION_WAIT_MS_ENV, "1.5"),
            (REQUEST_DEADLINE_ENV, "later"),
        ]);
        assert_eq!(acquire_timeout_seconds(), Some(5.0));
        assert_eq!(execution_wait_budget_seconds(), 3.0);
        assert_eq!(request_deadline_seconds(), 20.0);
        safety_env(&[]);
    }

    #[test]
    fn repeated_inference_failures_latch_to_passthrough() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[]);
        let failing = FakeScorer {
            fail: true,
            ..keeper()
        };
        let guards = Guards::default();
        // Two failures, then a success: the count resets.
        for _ in 0..2 {
            assert!(run_five(&failing, &guards, CompressOptions::default()).is_passthrough());
        }
        assert_eq!(
            run_five(&keeper(), &guards, CompressOptions::default()).compressed_tokens,
            100
        );
        assert!(guards.degraded.get().is_none());

        // Three in a row disable it, and a healthy model no longer runs.
        for _ in 0..3 {
            run_five(&failing, &guards, CompressOptions::default());
        }
        let reason = guards.degraded.get().expect("latched");
        assert!(
            reason.starts_with("3 consecutive inference failures"),
            "{reason}"
        );
        assert!(run_five(&keeper(), &guards, CompressOptions::default()).is_passthrough());
    }

    #[test]
    fn a_call_past_the_deadline_does_not_clear_inference_failures() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[(REQUEST_DEADLINE_ENV, "1000")]);
        let failing = FakeScorer {
            fail: true,
            ..keeper()
        };
        // A later block of a request whose deadline has passed: it scores
        // nothing, so it is no evidence the model works.
        let expired = CompressOptions {
            deadline_started_at: Some(Instant::now() - Duration::from_millis(1500)),
            ..CompressOptions::default()
        };
        let guards = Guards::default();
        for _ in 0..3 {
            run_five(&failing, &guards, CompressOptions::default());
            run_five(&keeper(), &guards, expired);
        }
        let reason = guards.degraded.get().expect(
            "three inference failures, separated only by calls that ran no inference, \
             must latch Kompress off",
        );
        assert!(
            reason.starts_with("3 consecutive inference failures"),
            "{reason}"
        );
    }

    #[test]
    fn a_slow_canary_disables_compression() {
        let _guard = crate::test_support::env_lock();
        safety_env(&[(CANARY_THRESHOLD_ENV, "0.05")]);
        let guards = Guards::default();
        run_canary(&keeper(), &guards);
        assert!(guards.degraded.get().is_none(), "a fast model passes");

        run_canary(&slow_keeper(), &guards);
        let reason = guards.degraded.get().expect("a slow model fails twice");
        assert!(reason.starts_with("canary inference took "), "{reason}");
        assert!(run_five(&keeper(), &guards, CompressOptions::default()).is_passthrough());

        // A failing probe is not a verdict, and <= 0 turns the check off.
        let guards = Guards::default();
        let failing = FakeScorer {
            fail: true,
            ..keeper()
        };
        run_canary(&failing, &guards);
        safety_env(&[(CANARY_THRESHOLD_ENV, "0")]);
        run_canary(&slow_keeper(), &guards);
        safety_env(&[]);
        assert!(guards.degraded.get().is_none());
    }

    #[test]
    fn result_helpers() {
        let r = KompressResult {
            compressed: "a b".into(),
            original: "a b c d".into(),
            original_tokens: 4,
            compressed_tokens: 2,
            compression_ratio: 0.5,
            model_used: DEFAULT_MODEL_ID.into(),
        };
        assert_eq!(r.tokens_saved(), 2);
        assert!(!r.is_passthrough());

        let p = KompressResult {
            compressed: "a b".into(),
            original: "a b".into(),
            original_tokens: 2,
            compressed_tokens: 2,
            compression_ratio: 1.0,
            model_used: DEFAULT_MODEL_ID.into(),
        };
        assert_eq!(p.tokens_saved(), 0);
        assert!(p.is_passthrough());
    }
}
