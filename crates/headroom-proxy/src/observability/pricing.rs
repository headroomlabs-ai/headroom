//! Per-token USD pricing — Phase H. Used to value spend and savings.
//!
//! Reads the LiteLLM price table already vendored for
//! [`crate::compression::model_limits`] — one embedded copy, two
//! consumers. No new data file, and no startup network dependency:
//! the table ships inside the binary and parses lazily on first
//! lookup.
//!
//! # Lookup discipline
//!
//! Lookup is exact-match over a small, deterministic candidate list
//! derived from the request's model id (lowercased, then: geo prefix
//! stripped, `:rev` suffix trimmed, provider path segment dropped).
//! We deliberately do NOT substring-scan the table: a short or
//! generic id must miss (and be logged) rather than misprice against
//! whichever stored id happens to contain it.
//!
//! **The unmodified id is always tried first**, because Bedrock
//! cross-region pricing is genuinely region-specific — e.g.
//! `eu.anthropic.claude-3-5-haiku-20241022-v1:0` bills at $0.25/M
//! against `anthropic.claude-3-5-haiku-20241022-v1:0`'s $0.80/M. Any
//! region the table tracks therefore gets its true price. The
//! geo-stripped candidate is only a *fallback* for a (region, model)
//! pair the table does not list, where the base price is a far
//! better estimate than $0 — approximate, but never silently
//! preferred over an exact regional entry.
//!
//! # Coverage
//!
//! The vendored snapshot tracks current model generations plus every
//! Bedrock/Vertex-prefixed id, but it does not carry every legacy
//! direct-API id (`claude-3-5-sonnet-20241022`, for one, is absent
//! while its Bedrock form is present), nor models released after the
//! snapshot. A miss falls back to the `llm-prices` crate, a dated,
//! source-cited table; only a miss in both prices at $0 with a WARN.
//! These are published list-price estimates. Without an exact cloud
//! catalog entry, Vertex or Bedrock may use the model maker's list
//! prices, which can omit regional premiums. Negotiated discounts and
//! account-specific charges are outside the rate table.
//!
//! # Long-context tiers
//!
//! Some models publish a second, higher rate card for long prompts
//! (LiteLLM's `*_above_<N>k_tokens` fields: Claude Haiku 5.5 above
//! 100K, Sonnet 4 / 4.5 above 200K, GPT-5.x above 272K). Above the
//! threshold the provider re-prices the WHOLE request — input, output
//! and cache alike — not just the tokens past it, so [`lookup_card`]
//! keeps both cards and [`PriceCard::for_prompt`] picks one from the
//! billed prompt. A tier field a row leaves out falls back to that
//! rate's base price, the same rule the Python cost path follows.
//!
//! # Unknown models price at $0
//!
//! A miss returns `None`; the ledger then records $0 for every USD
//! field and this module logs one WARN naming the model. We
//! deliberately do NOT substitute a blended fallback rate: phantom
//! dollars on a cost dashboard are worse than an obvious zero, and
//! the WARN tells an operator exactly which id to add by refreshing
//! the vendored table (`scripts/refresh_model_limits.sh`).

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use crate::bedrock::vendor::strip_geo_prefix;
use crate::compression::model_limits::VENDORED_JSON;

/// Per-token USD prices for one model. All fields are $/token
/// (LiteLLM stores them that way natively — no per-million
/// conversion happens here).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPrice {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

impl ModelPrice {
    /// USD saved by removing `tokens_saved` input tokens before they
    /// were sent (compression savings).
    pub fn compression_savings_usd(&self, tokens_saved: u64) -> f64 {
        tokens_saved as f64 * self.input
    }

    /// NET USD saved by prompt caching for one request: the read
    /// discount (`reads × (input − cache_read)`) minus the write
    /// premium (`writes × (cache_write − input)` — cache writes bill
    /// ABOVE list price, typically 1.25×). Reporting the gross read
    /// discount alone overstates the benefit on write-heavy traffic,
    /// which is exactly the phantom-dollars failure mode this module
    /// exists to avoid. Floored at $0 per request: a warm-up turn
    /// that only writes is an investment, not negative savings —
    /// its real cost is already carried by [`Self::input_cost_usd`].
    ///
    /// Known bias, stated because it's the honest thing to state:
    /// the ledger sums these per-request values, and a floored
    /// request contributes 0 rather than its true negative, so
    /// `sum(max(0, net))` ≥ `max(0, sum(net))`. Aggregate cache
    /// savings therefore skew slightly high. The gap is one write
    /// premium per floored request, which in practice means the
    /// first turn of a session: once a prefix is cached, later turns
    /// read far more than they write and net positive well clear of
    /// the floor (100k reads + 5k writes on Sonnet nets +$0.266, vs
    /// a $0.004 premium). Fixing it properly means accumulating a
    /// signed net and flooring once at the aggregate — worth doing
    /// if cache-heavy traffic ever makes the skew material, but not
    /// worth a signed accumulator (and a persisted-negative
    /// migration) for single-digit thousandths of a cent today.
    pub fn cache_savings_usd(&self, cache_read_tokens: u64, cache_write_tokens: u64) -> f64 {
        let read_discount = (self.input - self.cache_read).max(0.0);
        let write_premium = (self.cache_write - self.input).max(0.0);
        let net =
            cache_read_tokens as f64 * read_discount - cache_write_tokens as f64 * write_premium;
        net.max(0.0)
    }

    /// USD spent on generated output for a request. Output bills at
    /// its own rate — typically 4-5x input — so a "spend" figure that
    /// omits it understates the bill by more than it reports on a
    /// short-prompt/long-answer turn.
    pub fn output_cost_usd(&self, output_tokens: u64) -> f64 {
        output_tokens as f64 * self.output
    }

    /// USD actually spent on input for a request, using the cache
    /// breakdown when any segment is non-zero (never adding the
    /// total on top of the breakdown — that would double-count).
    pub fn input_cost_usd(
        &self,
        uncached_input_tokens: u64,
        cache_read_tokens: u64,
        cache_write_tokens: u64,
    ) -> f64 {
        uncached_input_tokens as f64 * self.input
            + cache_read_tokens as f64 * self.cache_read
            + cache_write_tokens as f64 * self.cache_write
    }
}

/// A model's rate cards: the base one, plus the long-context one for
/// models that publish it (see the module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriceCard {
    pub base: ModelPrice,
    pub long_context: Option<LongContextTier>,
}

/// The card a request bills at once its prompt passes `above_tokens`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongContextTier {
    /// Prompt size (uncached + cache read + cache write tokens) the
    /// request must exceed for this card to apply.
    pub above_tokens: u64,
    pub price: ModelPrice,
}

impl PriceCard {
    /// The rates a request with `prompt_tokens` of billed prompt pays.
    pub fn for_prompt(&self, prompt_tokens: u64) -> ModelPrice {
        match self.long_context {
            Some(tier) if prompt_tokens > tier.above_tokens => tier.price,
            _ => self.base,
        }
    }

    /// USD compression saved on one request: what it would have cost
    /// uncompressed minus what it did cost.
    ///
    /// Inside one tier that is the removed tokens at that tier's input
    /// rate. When the uncompressed prompt would have passed the
    /// long-context threshold and the forwarded one does not, the
    /// provider would have re-priced the WHOLE request — every input
    /// bucket and the output — at the long card, so the saving is the
    /// difference of the two full bills, not the removed tokens at the
    /// cheap rate.
    pub fn compression_savings_usd(
        &self,
        uncached_input_tokens: u64,
        cache_read_tokens: u64,
        cache_write_tokens: u64,
        output_tokens: u64,
        tokens_saved: u64,
    ) -> f64 {
        let prompt = uncached_input_tokens
            .saturating_add(cache_read_tokens)
            .saturating_add(cache_write_tokens);
        let sent = self.for_prompt(prompt);
        let unsent = self.for_prompt(prompt.saturating_add(tokens_saved));
        if unsent == sent {
            return sent.compression_savings_usd(tokens_saved);
        }
        let without = unsent.input_cost_usd(
            uncached_input_tokens.saturating_add(tokens_saved),
            cache_read_tokens,
            cache_write_tokens,
        ) + unsent.output_cost_usd(output_tokens);
        let with =
            sent.input_cost_usd(uncached_input_tokens, cache_read_tokens, cache_write_tokens)
                + sent.output_cost_usd(output_tokens);
        (without - with).max(0.0)
    }
}

static BOOK: OnceLock<HashMap<String, PriceCard>> = OnceLock::new();

/// Bounded once-per-model warn set so an unknown model logs one WARN,
/// not one per request. Capped so attacker-controlled model ids can't
/// grow it without bound; once full, further unknown models simply
/// stop logging (they still price at $0). RwLock so the steady-state
/// path for an already-known-unknown model (every miss after the
/// first) is a shared read, not serialized writes on the record path.
static WARNED: OnceLock<RwLock<std::collections::HashSet<String>>> = OnceLock::new();
const WARNED_CAP: usize = 256;

/// Parse the vendored table now instead of on the first recorded
/// request. Called once at startup (main.rs) so the ~1.4 MB JSON
/// parse never stalls tokio workers when a burst of first requests
/// lands together.
pub fn warm() {
    let _ = book();
}

fn book() -> &'static HashMap<String, PriceCard> {
    BOOK.get_or_init(parse_vendored)
}

/// A finite, non-negative price field, or `None`.
fn price_field(spec: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<f64> {
    spec.get(key)
        .and_then(|v| v.as_f64())
        .filter(|c| c.is_finite() && *c >= 0.0)
}

/// The row's long-context card, keyed off its
/// `input_cost_per_token_above_<N>k_tokens` field. Every row in the
/// vendored table publishes at most one such threshold.
fn parse_long_context_tier(
    spec: &serde_json::Map<String, serde_json::Value>,
    base: &ModelPrice,
) -> Option<LongContextTier> {
    let (thousands, input) = spec.keys().find_map(|key| {
        let n = key
            .strip_prefix("input_cost_per_token_above_")?
            .strip_suffix("k_tokens")?;
        if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some((n.parse::<u64>().ok()?, price_field(spec, key)?))
    })?;
    let tiered = |field: &str, fallback: f64| {
        price_field(spec, &format!("{field}_above_{thousands}k_tokens")).unwrap_or(fallback)
    };
    Some(LongContextTier {
        above_tokens: thousands.saturating_mul(1000),
        price: ModelPrice {
            input,
            output: tiered("output_cost_per_token", base.output),
            cache_read: tiered("cache_read_input_token_cost", base.cache_read),
            cache_write: tiered("cache_creation_input_token_cost", base.cache_write),
        },
    })
}

fn parse_vendored() -> HashMap<String, PriceCard> {
    let raw: serde_json::Value = serde_json::from_str(VENDORED_JSON)
        .expect("vendored LiteLLM JSON must parse — same invariant as model_limits");
    let mut out = HashMap::new();
    let Some(obj) = raw.as_object() else {
        return out;
    };
    for (model_id, spec) in obj {
        if model_id == "sample_spec" {
            continue;
        }
        let Some(spec) = spec.as_object() else {
            continue;
        };
        let input = spec.get("input_cost_per_token").and_then(|v| v.as_f64());
        let output = spec.get("output_cost_per_token").and_then(|v| v.as_f64());
        let (Some(input), Some(output)) = (input, output) else {
            continue;
        };
        if !input.is_finite() || !output.is_finite() || input < 0.0 || output < 0.0 {
            continue;
        }
        let base = ModelPrice {
            input,
            output,
            cache_read: price_field(spec, "cache_read_input_token_cost").unwrap_or(input),
            cache_write: price_field(spec, "cache_creation_input_token_cost").unwrap_or(input),
        };
        out.insert(
            model_id.to_ascii_lowercase(),
            PriceCard {
                long_context: parse_long_context_tier(spec, &base),
                base,
            },
        );
    }
    out
}

/// Candidate keys tried, in order, for a request model id. Exact
/// matches only — see module doc for why there is no substring scan.
fn candidates(model: &str) -> Vec<String> {
    let lower = model.trim().to_ascii_lowercase();
    let mut out = Vec::with_capacity(6);
    let mut push = |s: String| {
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    };
    push(lower.clone());
    // Bedrock cross-region profile: `eu.anthropic.claude…` falls back
    // to `anthropic.claude…` when the region itself isn't in the
    // table. GEO_PREFIXES (shared with the compression vendor gate)
    // covers every geo the vendored table fronts, `us-gov.` included.
    let geo = strip_geo_prefix(&lower).to_string();
    push(geo.clone());
    // Bedrock revision suffix: `…-v1:0`. ONLY a numeric suffix is
    // trimmed. A non-numeric colon suffix is a routing/tier variant
    // (`:exacto`, `:free`, `:nitro`) that can genuinely bill at its
    // own rate — the vendored table lists
    // `openrouter/z-ai/glm-4.6` at $0.40/M and its `:exacto` variant
    // at $0.45/M. Trimming those would hand an uncatalogued variant
    // its sibling's price with no warning: a confident wrong number,
    // which this module exists to avoid. They miss and WARN instead.
    push_revision_trimmed(&mut push, &geo);
    push_revision_trimmed(&mut push, &lower);
    // Provider-routed ids (`openai/gpt-4o`, `github-copilot/claude…`):
    // the bare tail is how LiteLLM stores first-party models. Try the
    // tail both verbatim and `:rev`-trimmed, so a combined
    // `vendor/model:rev` id can still reach a fully-stripped entry.
    if let Some((_, tail)) = lower.rsplit_once('/') {
        push(tail.to_string());
        push_revision_trimmed(&mut push, tail);
    }
    out
}

/// Push `id` minus a trailing `:<digits>` revision, if it has one.
fn push_revision_trimmed(push: &mut impl FnMut(String), id: &str) {
    if let Some((head, rev)) = id.rsplit_once(':') {
        if !rev.is_empty() && rev.bytes().all(|b| b.is_ascii_digit()) {
            push(head.to_string());
        }
    }
}

/// Look up a model's rate cards. `None` means "not in the vendored
/// table" — the caller records $0 for USD fields and this module logs
/// one WARN per distinct model id.
pub fn lookup_card(model: &str) -> Option<PriceCard> {
    lookup_card_on(model, None)
}

/// [`lookup_card`] for a request served by `upstream`: on a vendored
/// miss, `llm-prices` is asked for that provider's own price for the
/// id (`qwen/qwen3.8-27b` bills differently on OpenRouter and Groq).
pub fn lookup_card_on(model: &str, upstream: Option<llm_prices::Provider>) -> Option<PriceCard> {
    lookup_card_with_table(book(), model, upstream)
}

fn lookup_card_with_table(
    table: &HashMap<String, PriceCard>,
    model: &str,
    upstream: Option<llm_prices::Provider>,
) -> Option<PriceCard> {
    // A system inference-profile ARN names the same profile as its bare
    // id, so it prices exactly like that id.
    let id = system_inference_profile_id(model).unwrap_or(model);
    let keys = candidates(id);
    // Vendored keys that keep the profile's geo prefix come first. On
    // Bedrock the catalog's exact regional row comes next, before any
    // geo-stripped vendored entry: `jp.anthropic.claude-opus-4-7` bills
    // above `anthropic.claude-opus-4-7`.
    let has_geo = |key: &str| strip_geo_prefix(key).len() < key.len();
    let profile = keys.first().is_some_and(|key| has_geo(key));
    let (exact, stripped): (Vec<&String>, Vec<&String>) =
        keys.iter().partition(|key| !profile || has_geo(key));
    let vendored = |keys: &[&String]| keys.iter().find_map(|key| table.get(*key).copied());
    if let Some(card) = vendored(&exact) {
        return Some(card);
    }
    // A custom HTTP proxy may leave the upstream unknown. A geo-prefixed
    // profile still identifies a regional Bedrock rate. Do not override
    // an explicit non-Bedrock provider or guess for unqualified IDs.
    if upstream == Some(llm_prices::Provider::Bedrock) || (upstream.is_none() && profile) {
        if let Some(card) = bedrock_catalog_card(id) {
            return Some(card);
        }
    }
    if let Some(card) = vendored(&stripped) {
        return Some(card);
    }
    if let Some(card) = llm_prices_card(id, upstream) {
        return Some(card);
    }
    warn_once(model);
    None
}

/// The `llm-prices` Bedrock row whose id or alias is exactly `id`.
fn bedrock_catalog_card(id: &str) -> Option<PriceCard> {
    let id = id.trim();
    let row = llm_prices::Provider::Bedrock.lookup(id)?;
    let exact = row.provider == "bedrock"
        && std::iter::once(row.model)
            .chain(row.aliases.iter().copied())
            .any(|m| m.eq_ignore_ascii_case(id));
    exact.then(|| card_from_row(row)).flatten()
}

/// The profile id inside a system-defined Bedrock inference-profile ARN
/// (`arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-4-8`
/// -> `us.anthropic.claude-opus-4-8`), regional prefix kept. Application
/// inference profiles (`application-inference-profile/<opaque id>`) and
/// ids without a geo prefix are not system profiles and return `None`.
fn system_inference_profile_id(model: &str) -> Option<&str> {
    let model = model.trim();
    let mut parts = model.splitn(6, ':');
    let (arn, partition, service) = (parts.next()?, parts.next()?, parts.next()?);
    let (_region, _account, resource) = (parts.next()?, parts.next()?, parts.next()?);
    if !arn.eq_ignore_ascii_case("arn")
        || !partition.to_ascii_lowercase().starts_with("aws")
        || !service.eq_ignore_ascii_case("bedrock")
    {
        return None;
    }
    let (kind, id) = resource.split_once('/')?;
    let lower = id.to_ascii_lowercase();
    (kind.eq_ignore_ascii_case("inference-profile")
        && !id.contains('/')
        && strip_geo_prefix(&lower).len() < lower.len())
    .then_some(id)
}

/// The pricing provider for a ledger lane: Bedrock and Vertex lanes
/// name their own; the HTTP lanes use the ledger's upstream.
pub fn upstream_for_lane(
    lane: &str,
    upstream: Option<llm_prices::Provider>,
) -> Option<llm_prices::Provider> {
    match lane {
        "bedrock" => Some(llm_prices::Provider::Bedrock),
        "vertex" => Some(llm_prices::Provider::Vertex),
        _ => upstream,
    }
}

/// The pricing provider behind an `--upstream` host, if known.
pub fn provider_for_host(host: &str) -> Option<llm_prices::Provider> {
    use llm_prices::Provider as P;
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    [
        ("openrouter.ai", P::OpenRouter),
        ("groq.com", P::Groq),
        ("together.xyz", P::Together),
        ("together.ai", P::Together),
        ("fireworks.ai", P::Fireworks),
        ("anthropic.com", P::Anthropic),
        ("openai.com", P::OpenAi),
        ("deepseek.com", P::DeepSeek),
        ("mistral.ai", P::Mistral),
        ("x.ai", P::Xai),
    ]
    .into_iter()
    .find(|(d, _)| host == *d || host.ends_with(&format!(".{d}")))
    .map(|(_, p)| p)
}

/// Fallback card from `llm-prices` (USD per 1M tokens) for ids the
/// vendored snapshot does not carry.
fn llm_prices_card(model: &str, upstream: Option<llm_prices::Provider>) -> Option<PriceCard> {
    let row = match upstream {
        Some(p) => p.lookup(model)?,
        None => llm_prices::lookup(model)?,
    };
    // A non-numeric colon suffix (`:priority`) must name the row
    // exactly, or the variant would take its base model's price.
    let id = model.trim();
    if id
        .rsplit_once(':')
        .is_some_and(|(_, rev)| rev.is_empty() || !rev.bytes().all(|b| b.is_ascii_digit()))
        && !std::iter::once(row.model)
            .chain(row.aliases.iter().copied())
            .any(|m| m.eq_ignore_ascii_case(id))
    {
        return None;
    }
    card_from_row(row)
}

/// An `llm-prices` row (USD per 1M tokens) as a per-token rate card.
fn card_from_row(row: &llm_prices::Price) -> Option<PriceCard> {
    let per_token = |m: f64| m / 1_000_000.0;
    let (input, output) = (row.input?, row.output?);
    let base = ModelPrice {
        input: per_token(input),
        output: per_token(output),
        cache_read: per_token(row.cache_read.unwrap_or(input)),
        cache_write: per_token(row.cache_write("5m").unwrap_or(input)),
    };
    let long_context = row.long_context.map(|lc| {
        let cw = lc.cache_write.iter().find(|(ttl, _)| *ttl == "5m");
        LongContextTier {
            above_tokens: lc.threshold_tokens,
            price: ModelPrice {
                input: lc.input.map_or(base.input, per_token),
                output: lc.output.map_or(base.output, per_token),
                cache_read: lc.cache_read.map_or(base.cache_read, per_token),
                cache_write: cw.map_or(base.cache_write, |(_, v)| per_token(*v)),
            },
        }
    });
    Some(PriceCard { base, long_context })
}

/// Look up a model's base per-token pricing — the card a prompt below
/// any long-context threshold pays. See [`lookup_card`].
pub fn lookup(model: &str) -> Option<ModelPrice> {
    lookup_card(model).map(|card| card.base)
}

fn warn_once(model: &str) {
    let set = WARNED.get_or_init(|| RwLock::new(std::collections::HashSet::new()));
    {
        let read = set
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if read.len() >= WARNED_CAP || read.contains(model) {
            return;
        }
    }
    let mut write = set
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if write.len() >= WARNED_CAP || !write.insert(model.to_string()) {
        return;
    }
    drop(write);
    tracing::warn!(
        event = "stats_price_unknown_model",
        model = %model,
        "model id not in the vendored price table; both spend AND savings \
         for it record as $0 — refresh data/model_prices_and_context_window.json \
         via scripts/refresh_model_limits.sh to add it"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_anthropic_direct_id_prices() {
        let p = lookup("claude-sonnet-4-5-20250929").expect("priced");
        assert!(p.input > 0.0 && p.output > p.input);
        assert!(p.cache_read < p.input, "cache reads are discounted");
        assert!(p.cache_write > p.input, "cache writes carry a premium");
    }

    #[test]
    fn claude_haiku_5_5_base_rate_card() {
        let p = lookup("claude-haiku-5-5").expect("priced");
        assert!((p.input - 1e-7).abs() < 1e-15, "input $0.10/MTok");
        assert!((p.output - 5e-7).abs() < 1e-15, "output $0.50/MTok");
        assert!((p.cache_read - 1e-8).abs() < 1e-15, "cache read $0.01/MTok");
        assert!(
            (p.cache_write - 1.25e-7).abs() < 1e-15,
            "5m cache write $0.125/MTok"
        );
    }

    /// Haiku 5.5 re-prices the whole request at 5x once the prompt
    /// passes 100K; at exactly 100K it still pays the base card.
    #[test]
    fn claude_haiku_5_5_long_prompt_card_above_100k() {
        let card = lookup_card("claude-haiku-5-5").expect("priced");
        let tier = card.long_context.expect("Haiku 5.5 publishes a 100K tier");
        assert_eq!(tier.above_tokens, 100_000);
        assert_eq!(card.for_prompt(100_000), card.base);
        let long = card.for_prompt(100_001);
        assert!((long.input - 5e-7).abs() < 1e-15, "input $0.50/MTok");
        assert!((long.output - 2.5e-6).abs() < 1e-15, "output $2.50/MTok");
        assert!(
            (long.cache_read - 5e-8).abs() < 1e-15,
            "cache read $0.05/MTok"
        );
        assert!(
            (long.cache_write - 6.25e-7).abs() < 1e-15,
            "5m cache write $0.625/MTok"
        );
    }

    /// The threshold comes from each row's own field name, not a
    /// shared constant: Sonnet 4.5's card switches at 200K.
    #[test]
    fn long_context_threshold_is_read_per_model() {
        let card = lookup_card("claude-sonnet-4-5").expect("priced");
        let tier = card.long_context.expect("Sonnet 4.5 publishes a 200K tier");
        assert_eq!(tier.above_tokens, 200_000);
        assert_eq!(card.for_prompt(150_000), card.base);
        assert!((card.for_prompt(200_001).input - 6e-6).abs() < 1e-15);
    }

    /// Compression that keeps a prompt under the threshold saves the
    /// long card on the whole request, not just the removed tokens at
    /// the base rate: 110K -> 90K uncached on Haiku 5.5, 1K output, is
    /// (110K x $0.50 + 1K x $2.50) - (90K x $0.10 + 1K x $0.50) per MTok.
    #[test]
    fn compression_across_the_threshold_saves_the_whole_premium() {
        let card = lookup_card("claude-haiku-5-5").expect("priced");
        let usd = card.compression_savings_usd(90_000, 0, 0, 1_000, 20_000);
        assert!((usd - (0.0575 - 0.0095)).abs() < 1e-9, "usd: {usd}");
        // Inside one tier it stays removed tokens at that tier's rate.
        let below = card.compression_savings_usd(50_000, 0, 0, 1_000, 20_000);
        assert!((below - 20_000.0 * 1e-7).abs() < 1e-12, "below: {below}");
        let above = card.compression_savings_usd(120_000, 0, 0, 1_000, 20_000);
        assert!((above - 20_000.0 * 5e-7).abs() < 1e-12, "above: {above}");
    }

    /// A model without a published tier bills the base card at any size.
    #[test]
    fn flat_rated_model_has_no_long_context_tier() {
        let card = lookup_card("claude-opus-4-6").expect("priced");
        assert!(card.long_context.is_none());
        assert_eq!(card.for_prompt(900_000), card.base);
    }

    /// A tier that omits a rate falls back to that rate's base price.
    #[test]
    fn missing_tier_field_falls_back_to_base_rate() {
        let spec: serde_json::Map<String, serde_json::Value> = serde_json::from_str(
            r#"{"input_cost_per_token_above_128k_tokens": 2e-6,
                "output_cost_per_token_above_128k_tokens_priority": 9e-6}"#,
        )
        .unwrap();
        let base = ModelPrice {
            input: 1e-6,
            output: 4e-6,
            cache_read: 1e-7,
            cache_write: 1e-6,
        };
        let tier = parse_long_context_tier(&spec, &base).expect("tier parsed");
        assert_eq!(tier.above_tokens, 128_000);
        assert_eq!(tier.price.input, 2e-6);
        assert_eq!(
            tier.price.output, base.output,
            "a _priority variant is not the tier"
        );
        assert_eq!(tier.price.cache_read, base.cache_read);
    }

    /// Bedrock cross-region pricing is region-specific, so an exact
    /// regional entry must win over the geo-stripped base id.
    #[test]
    fn exact_regional_bedrock_entry_wins_over_base() {
        let base = lookup("anthropic.claude-3-5-haiku-20241022-v1:0").expect("base priced");
        let eu = lookup("eu.anthropic.claude-3-5-haiku-20241022-v1:0").expect("eu priced");
        assert!(
            (base.input - 8e-7).abs() < 1e-12,
            "base id prices at list rate, got {}",
            base.input
        );
        assert!(
            (eu.input - 2.5e-7).abs() < 1e-12,
            "eu id must use its own regional rate, got {}",
            eu.input
        );
        assert_ne!(
            base, eu,
            "geo-stripping must not clobber a tracked regional price"
        );
    }

    /// A region the table does NOT list falls back to the base id —
    /// approximate, but far better than $0.
    /// Every published geo prefix must fall back to the base entry
    /// when the table doesn't carry that exact (region, model) pair.
    /// Table-driven over GEO_PREFIXES itself, so adding a prefix
    /// without its pricing fallback fails here — the `au.`/`jp.`/
    /// `us-gov.` gap this PR fixes was exactly that.
    #[test]
    fn every_geo_prefix_falls_back_to_base_price() {
        const BASE: &str = "anthropic.claude-3-5-haiku-20241022-v1:0";
        let base = lookup(BASE).expect("base priced");
        for geo in crate::bedrock::vendor::GEO_PREFIXES {
            let id = format!("{geo}{BASE}");
            if book().get(&id).is_some() {
                continue; // table lists this region explicitly — priced on its own terms
            }
            assert_eq!(
                lookup(&id).unwrap_or_else(|| panic!("{id} must fall back")),
                base,
                "{geo} must strip to the base entry when unlisted"
            );
        }
    }

    #[test]
    fn provider_path_segment_falls_back_to_bare_tail() {
        let bare = lookup("gpt-4o").expect("bare id priced");
        let routed = lookup("openai/gpt-4o").expect("routed id priced");
        assert_eq!(bare, routed);
    }

    /// Ids newer than the vendored snapshot price from `llm-prices`
    /// instead of recording $0.
    #[test]
    fn vendored_miss_falls_back_to_llm_prices() {
        let mut table = HashMap::new();
        let model = "claude-opus-4-8";
        let card = lookup_card_with_table(&table, model, None).expect("priced via llm-prices");
        let p = card.base;
        let row = llm_prices::lookup(model).unwrap();
        assert!((p.input - row.input.unwrap() / 1e6).abs() < 1e-15);
        assert!((p.output - row.output.unwrap() / 1e6).abs() < 1e-15);
        assert!(p.cache_read < p.input && p.cache_write > p.input);
        let mut vendored = card;
        vendored.base.input *= 2.0;
        table.insert(model.to_owned(), vendored);
        assert_eq!(lookup_card_with_table(&table, model, None), Some(vendored));
    }

    /// An unlisted colon variant keeps missing; llm-prices would strip
    /// the whole `-v1:priority` suffix and price the base model.
    #[test]
    fn llm_prices_fallback_keeps_colon_variant_miss() {
        assert!(lookup_card("us.anthropic.claude-opus-4-8-v1:priority").is_none());
        assert!(lookup_card("us.anthropic.claude-opus-4-8-v1:").is_none());
    }

    /// A system inference-profile ARN prices like its bare profile id;
    /// opaque application profiles stay unpriced.
    #[test]
    fn regional_profile_keeps_its_rate_without_an_upstream_hint() {
        let id = "ca.anthropic.claude-sonnet-5-5";
        let arn = format!("arn:aws:bedrock:ca-central-1:123456789012:inference-profile/{id}");
        let mut table = HashMap::new();
        let bedrock =
            lookup_card_with_table(&table, id, Some(llm_prices::Provider::Bedrock)).unwrap();
        let mut base = bedrock;
        base.base.input = 2e-6;
        base.base.output = 10e-6;
        table.insert(strip_geo_prefix(id).to_owned(), base);
        for name in [id, arn.as_str()] {
            let card = lookup_card_with_table(&table, name, None).expect("regional price");
            assert_eq!(card, bedrock);
            let cost = card.base.input * 1e6 + card.base.output * 1e5;
            assert!((cost - 3.30).abs() < 1e-12, "{name}: {cost}");
        }
    }

    #[test]
    fn system_inference_profile_arn_prices_like_its_id() {
        use llm_prices::Provider;
        // (region, profile id, USD per 1M input, output). `jp.` Opus 4.7's
        // base id can be present at $5/$25; the exact Bedrock alias wins.
        for (region, id, input, output) in [
            ("us-east-1", "us.anthropic.claude-opus-4-8", 5.5, 27.5),
            ("ap-northeast-1", "jp.anthropic.claude-opus-4-7", 5.5, 27.5),
            ("ca-central-1", "ca.anthropic.claude-sonnet-5-5", 2.2, 11.0),
        ] {
            let arn = format!("arn:aws:bedrock:{region}:123456789012:inference-profile/{id}");
            let mut base = bedrock_catalog_card(id).unwrap();
            base.base.input = input / 1.1e6;
            base.base.output = output / 1.1e6;
            let table = HashMap::from([(strip_geo_prefix(id).to_owned(), base)]);
            let bare = lookup_card_with_table(&table, id, Some(Provider::Bedrock))
                .expect("bare id priced");
            let via_arn =
                lookup_card_with_table(&table, &arn, Some(Provider::Bedrock)).expect("ARN priced");
            assert_eq!(bare, via_arn, "{id}");
            assert!(
                (bare.base.input - input / 1e6).abs() < 1e-15
                    && (bare.base.output - output / 1e6).abs() < 1e-15,
                "{id}: {:?}",
                bare.base
            );
            assert_eq!(system_inference_profile_id(&arn), Some(id));
        }
        for opaque in [
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
            "arn:aws:bedrock:ca-central-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/a1b2c3d4e5f6",
        ] {
            assert_eq!(system_inference_profile_id(opaque), None);
            assert!(lookup_card_on(opaque, Some(Provider::Bedrock)).is_none());
        }
    }

    /// The same open-weight id bills at each upstream's own rate.
    #[test]
    fn llm_prices_fallback_uses_the_upstream_provider() {
        use llm_prices::Provider;
        let id = "qwen/qwen3.8-27b";
        let table = HashMap::new();
        let or = lookup_card_with_table(&table, id, Some(Provider::OpenRouter))
            .unwrap()
            .base;
        let groq = lookup_card_with_table(&table, id, Some(Provider::Groq))
            .unwrap()
            .base;
        assert!((or.input - 0.06e-6).abs() < 1e-15 && (or.output - 2.2e-6).abs() < 1e-15);
        assert!((groq.input - 0.8e-6).abs() < 1e-15 && (groq.output - 4.0e-6).abs() < 1e-15);
        assert_eq!(
            provider_for_host("openrouter.ai"),
            Some(Provider::OpenRouter)
        );
        assert_eq!(provider_for_host("api.groq.com"), Some(Provider::Groq));
        assert_eq!(provider_for_host("127.0.0.1"), None);
    }

    #[test]
    fn unknown_model_misses_instead_of_mispricing() {
        assert!(lookup("claude").is_none(), "generic id must not match");
        assert!(lookup("totally-unknown-model-xyz").is_none());
        assert!(lookup("").is_none());
    }

    #[test]
    fn case_insensitive_lookup() {
        assert_eq!(
            lookup("GPT-4o").expect("priced"),
            lookup("gpt-4o").expect("priced")
        );
    }

    /// A combined `vendor/model:rev` id must reach a table entry
    /// stored fully stripped — the slash-tail is also tried with its
    /// `:rev` suffix trimmed.
    #[test]
    fn provider_path_and_revision_compose() {
        let bare = lookup("gpt-4o").expect("bare id priced");
        let combined = lookup("openai/gpt-4o:2").expect("combined form priced");
        assert_eq!(bare, combined, "provider path + numeric revision compose");
    }

    /// A non-numeric colon suffix is a pricing-relevant variant, not a
    /// revision. It must NOT inherit the bare model's rate: the table
    /// prices `openrouter/z-ai/glm-4.6` at $0.40/M and `:exacto` at
    /// $0.45/M, so borrowing across that boundary invents dollars.
    #[test]
    fn variant_suffix_never_borrows_the_bare_models_price() {
        let bare = lookup("openrouter/z-ai/glm-4.6").expect("bare variant priced");
        let exacto = lookup("openrouter/z-ai/glm-4.6:exacto").expect("listed variant priced");
        assert_ne!(bare.input, exacto.input, "fixture guard: these must differ");
        // An UNLISTED variant must miss loudly, not silently take the
        // bare price.
        assert!(
            lookup("openrouter/z-ai/glm-4.6:priority").is_none(),
            "an uncatalogued variant must record $0 + WARN, never a guessed rate"
        );
    }

    #[test]
    fn usd_helpers_compute_list_price_math() {
        let p = ModelPrice {
            input: 3e-6,
            output: 15e-6,
            cache_read: 3e-7,
            cache_write: 3.75e-6,
        };
        assert!((p.compression_savings_usd(1_000_000) - 3.0).abs() < 1e-9);
        // Cache savings = read discount, NET of the write premium.
        assert!((p.cache_savings_usd(1_000_000, 0) - 2.7).abs() < 1e-9);
        // 1M reads save $2.70; 1M writes cost a $0.75 premium → net $1.95.
        assert!((p.cache_savings_usd(1_000_000, 1_000_000) - 1.95).abs() < 1e-9);
        // Write-only warm-up floors at $0, never negative savings
        // (the premium itself is billed via input_cost_usd).
        assert_eq!(p.cache_savings_usd(0, 1_000_000), 0.0);
        // Breakdown input cost: uncached + cache_read + cache_write.
        let usd = p.input_cost_usd(1_000_000, 1_000_000, 1_000_000);
        assert!((usd - (3.0 + 0.3 + 3.75)).abs() < 1e-9);
        // Inverted cache pricing clamps to $0, never negative savings.
        let inverted = ModelPrice {
            input: 1e-6,
            output: 1e-6,
            cache_read: 2e-6,
            cache_write: 1e-6,
        };
        assert_eq!(inverted.cache_savings_usd(1000, 0), 0.0);
    }
}
