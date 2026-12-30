//! Content-free features of one model request ("turn"), for telemetry.
//!
//! A turn is one model API call. Everything the beacon reports about a turn's
//! request is computed here, from the request body alone. The Python proxy
//! calls it through `headroom-py`; it lives in the core so the Rust proxy can
//! measure the same thing with the same code when it reports turns too.
//!
//! The output type is the privacy boundary: [`TurnFeatures`] holds counts,
//! token estimates and closed enums only. Two fields carry data derived from
//! the body, a retrieval hash and a content digest; both exist so the caller
//! can match one request against another in memory, and neither may be
//! exported. Tool names never leave this module: [`ToolCategory::of`] maps a
//! short list of built-in harness tools to a category and everything else to
//! `Mcp` or `Other`.
//!
//! Parallelism needs no response parsing. A client re-sends the previous
//! assistant message with every request, so the tool calls of the turn that
//! produced this request's tool results are counted from the request.
//!
//! Token figures use [`EstimatingCounter`], the proxy's character-density
//! fallback, not a real tokenizer: they are for composition shares, not bills.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::LazyLock;

use regex::Regex;
use serde::de::{Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::tokenizer::{EstimatingCounter, Tokenizer};

/// The request wire format a body is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// Anthropic `/v1/messages` (also Bedrock and Vertex Claude bodies).
    AnthropicMessages,
    /// OpenAI `/v1/chat/completions`.
    OpenAiChat,
    /// OpenAI `/v1/responses`.
    OpenAiResponses,
}

impl Dialect {
    /// Parse the name the Python binding passes.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "anthropic" => Some(Self::AnthropicMessages),
            "openai_chat" => Some(Self::OpenAiChat),
            "openai_responses" => Some(Self::OpenAiResponses),
            _ => None,
        }
    }

    /// Characters per token for the estimator: the Claude calibration the
    /// Python proxy uses for Anthropic, the generic one otherwise.
    fn chars_per_token(self) -> f64 {
        match self {
            Self::AnthropicMessages => 3.5,
            Self::OpenAiChat | Self::OpenAiResponses => 4.0,
        }
    }
}

/// Why a body could not be read.
///
/// The message says where the parser stopped, never what it found there: a
/// parser's own message quotes the text it choked on, and that text is a
/// request body.
#[derive(Debug, thiserror::Error)]
pub enum TurnFeaturesError {
    #[error(
        "request body could not be read ({:?} error at line {} column {})",
        .0.classify(), .0.line(), .0.column()
    )]
    InvalidBody(#[from] serde_json::Error),
}

/// List elements and nested objects one body may hold. A real request has a
/// few thousand messages and blocks; past this the body is not a request
/// worth describing, and reading on would cost memory in proportion to its
/// element count.
pub const MAX_NODES: usize = 100_000;
/// Retrieval calls read from the last assistant turn. The calls themselves
/// are all counted in [`TurnFeatures::tool_calls`].
pub const MAX_RETRIEVALS: usize = 64;
/// New tool results described one by one. A turn with more is still counted
/// in full by [`TurnFeatures::new_results`].
pub const MAX_NEW_RESULTS: usize = 256;
/// Distinct retrieval markers read from one tool result.
pub const MAX_MARKERS_PER_RESULT: usize = 16;

/// What kind of tool a call names. A closed set: the wire carries the
/// discriminant, never the name. Append only, so stored indices keep their
/// meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ToolCategory {
    Other = 0,
    Mcp = 1,
    Retrieve = 2,
    Read = 3,
    Bash = 4,
    Grep = 5,
    Glob = 6,
    Edit = 7,
    Write = 8,
    WebFetch = 9,
    WebSearch = 10,
    Task = 11,
    Todo = 12,
}

/// Names the CCR retrieval tool goes by: the injected tool and the aliases a
/// client gives the Headroom MCP server's copy. Mirrors
/// `headroom/ccr/tool_calls.py`.
const RETRIEVE_TOOL_NAMES: [&str; 4] = [
    "headroom_retrieve",
    "headroom_headroom_retrieve",
    "mcp__headroom__headroom_retrieve",
    "mcp_headroom_headroom_retrieve",
];

impl ToolCategory {
    /// Number of categories, i.e. the length of a per-category count array.
    pub const COUNT: usize = 13;

    /// Category of a tool name. Built-in harness tools match exactly; any
    /// other name is `Mcp` (by its `mcp_` prefix) or `Other`.
    pub fn of(name: &str) -> Self {
        if RETRIEVE_TOOL_NAMES
            .iter()
            .any(|known| known.eq_ignore_ascii_case(name))
        {
            return Self::Retrieve;
        }
        match name {
            "Read" | "read" | "read_file" | "NotebookRead" => Self::Read,
            "Bash" | "bash" | "BashOutput" | "KillShell" | "shell" | "local_shell"
            | "shell_command" | "exec_command" => Self::Bash,
            "Grep" | "grep" | "grep_files" => Self::Grep,
            "Glob" | "glob" | "LS" | "list_dir" | "list_files" => Self::Glob,
            "Edit"
            | "edit"
            | "MultiEdit"
            | "NotebookEdit"
            | "apply_patch"
            | "str_replace_editor"
            | "str_replace_based_edit_tool" => Self::Edit,
            "Write" | "write" | "write_file" => Self::Write,
            "WebFetch" | "web_fetch" => Self::WebFetch,
            "WebSearch" | "web_search" => Self::WebSearch,
            "Task" | "Agent" | "task" => Self::Task,
            "TodoWrite" | "update_plan" => Self::Todo,
            _ if name.starts_with("mcp_") => Self::Mcp,
            _ => Self::Other,
        }
    }
}

/// Estimated tokens by what they are. Sums to the request's estimated size,
/// less media, which is counted in blocks because it has no text to estimate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextTokens {
    pub system: u64,
    pub tool_defs: u64,
    /// User and assistant prose.
    pub text: u64,
    /// Tool call names and arguments.
    pub tool_use: u64,
    /// Tool output, over the whole history.
    pub tool_result: u64,
    /// Visible thinking or reasoning-summary text.
    pub thinking: u64,
    /// Thinking signatures and encrypted reasoning: opaque payloads the client
    /// must send back, priced by the provider at a rate this cannot see.
    pub opaque: u64,
    /// Images, documents and other parts with no text to estimate.
    pub media_blocks: u32,
}

/// One tool result that arrived with this request, after the last assistant
/// turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewToolResult {
    pub tokens: u64,
    /// Digest of the result's text, to tell whether a forwarded copy changed.
    /// In-memory matching only; never export.
    pub digest: u64,
    /// Retrieval-marker hashes found in the text. In-memory matching only;
    /// never export.
    pub markers: Vec<String>,
    /// Digest of the id of the call this result answers, 0 when it names
    /// none. Pairs a result with its forwarded copy whatever order the two
    /// bodies list them in. In-memory matching only; never export.
    pub call: u64,
    /// Another new result of the same body, sampled or not, names the same
    /// call, so the call does not identify this one.
    pub shared_call: bool,
}

/// How long the request asks the provider to keep its prompt cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum CacheTtl {
    /// The request marks no cache breakpoint.
    #[default]
    None = 0,
    /// `5m`, which is also what a breakpoint without a `ttl` means.
    FiveMinutes = 1,
    /// `1h`.
    OneHour = 2,
    /// A value this version does not know.
    Other = 3,
}

/// Features of one request body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnFeatures {
    /// `cache_control` markers in the request.
    pub breakpoints: u32,
    /// The longest lifetime any of them asks for: how long some of the prefix
    /// stays cached. A request can keep its system prompt for an hour and its
    /// history for five minutes; whether anything is read back follows the
    /// hour. An unknown value counts as longest, since it cannot be compared.
    pub cache_ttl: CacheTtl,
    /// Digest of the system prompt's text, 0 when there is none. Tells
    /// whether two requests share it. In-memory matching only; never export.
    pub system_digest: u64,
    /// Digest of the tool definitions, 0 when there are none. In-memory
    /// matching only; never export.
    pub tools_digest: u64,
    /// The model the body names, empty when it names none. A router may
    /// forward another than the client asked for, and a provider's cache is
    /// per model. In-memory matching only; never export.
    pub model: String,
    pub messages: u32,
    pub context: ContextTokens,
    /// Position of the last assistant turn in the message list, if any.
    pub assistant_index: Option<u32>,
    /// Tool calls the client ran for the last assistant turn.
    pub tool_calls: u32,
    /// The same calls by [`ToolCategory`] discriminant.
    pub tool_categories: [u32; ToolCategory::COUNT],
    /// One entry per retrieval call in the last assistant turn, for at most
    /// [`MAX_RETRIEVALS`]: the hash it asked for, or empty when none could be
    /// read. In-memory matching only; never export.
    pub retrievals: Vec<String>,
    /// Tool results that arrived after the last assistant turn.
    pub new_results: u32,
    /// The first [`MAX_NEW_RESULTS`] of them, and, when read with
    /// [`extract_forwarded`], the counterparts of the client's sample.
    pub new_tool_results: Vec<NewToolResult>,
}

/// How a tool result changed between the client's request and the forwarded
/// one, judged from the two texts alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FoldKind {
    /// Forwarded as it arrived.
    Unchanged = 0,
    /// Changed, and the forwarded text gained a retrieval marker.
    Retrievable = 1,
    /// Changed with no new marker: a reformat, a cleanup, or an unmarked cut.
    Rewritten = 2,
}

/// One new tool result, before and after the proxy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldOutcome {
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub kind: FoldKind,
    /// Marker hashes the forwarded text has and the client's did not.
    /// In-memory matching only; never export.
    pub new_markers: Vec<String>,
}

/// How many leading messages of a request get a history digest.
pub const MAX_HISTORY_DIGESTS: usize = 4_096;

/// A running digest of the conversation a request carries: entry `i` covers
/// its messages `0..=i`, for at most [`MAX_HISTORY_DIGESTS`] of them.
///
/// It lets a caller that kept the last entry of one request tell whether the
/// next request still starts with the same history, or rewrote it. Cache
/// breakpoints are left out, since clients and proxies move them every turn,
/// and so is formatting: the JSON values are hashed, not the bytes.
///
/// Empty for a body that cannot be read, that carries no list of messages,
/// or that names a `previous_response_id` or a `conversation` in place of
/// its history.
/// In-memory matching only; never export.
pub fn history_digests(body: &[u8]) -> Vec<u64> {
    #[derive(Deserialize)]
    struct History<'a> {
        #[serde(borrow, default)]
        messages: Option<&'a RawValue>,
        #[serde(borrow, default)]
        input: Option<&'a RawValue>,
        // Either one means the provider holds the conversation and `input`
        // is only what is new.
        #[serde(default)]
        previous_response_id: Option<IgnoredAny>,
        #[serde(default)]
        conversation: Option<IgnoredAny>,
    }
    let Ok(history) = serde_json::from_slice::<History<'_>>(body) else {
        return Vec::new();
    };
    if history.previous_response_id.is_some() || history.conversation.is_some() {
        return Vec::new();
    }
    let messages = match history.messages.or(history.input) {
        Some(messages) if messages.get().starts_with('[') => messages.get(),
        _ => return Vec::new(),
    };
    let mut reader = serde_json::Deserializer::from_str(messages);
    reader.deserialize_seq(RunningDigests).unwrap_or_default()
}

/// Visits a list, giving the digest of everything up to and including each
/// of its elements.
struct RunningDigests;

impl<'de> Visitor<'de> for RunningDigests {
    type Value = Vec<u64>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a list of messages")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<u64>, A::Error> {
        let mut hasher = std::hash::DefaultHasher::new();
        let mut digests = Vec::new();
        while digests.len() < MAX_HISTORY_DIGESTS {
            let Some(message) = seq.next_element::<&RawValue>()? else {
                return Ok(digests);
            };
            hash_json(message.get(), &mut hasher, Unhashed::OnBlock, None);
            digests.push(hasher.clone().finish());
        }
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(digests)
    }
}

/// Where [`hash_json`] leaves a `cache_control` member out of the digest:
/// only where the APIs define one. Anywhere else it is content, such as a
/// tool argument that happens to have that name.
#[derive(Clone, Copy, PartialEq)]
enum Unhashed {
    /// On the object being read, and nowhere inside it: a tool definition.
    OnDefinition,
    /// On the object being read, and on the blocks listed under its
    /// `content` or `tool_calls`: a message, a content block, a tool call.
    OnBlock,
    /// On each object of the list being read: the blocks of a message.
    OnBlocks,
    Nowhere,
}

/// A list or object [`hash_json`] is inside of.
enum Frame {
    /// How the elements of the list are read.
    List(Unhashed),
    Object {
        /// How the object itself is read.
        how: Unhashed,
        /// The sum of the digests of its members so far.
        members: u64,
        /// Whether a member's value is being read, and whether it counts.
        member: Option<bool>,
    },
}

/// Feed the JSON value `text` to `hasher`, leaving cache breakpoints out as
/// `how` says and setting `seen`, when given, once one was left out.
///
/// The digest is of the value, not of its spelling: it does not depend on
/// whitespace, on the order of an object's members, on how a string is
/// escaped, or on how a number is written (`1e2`, `1E+2` and `100.0` are one
/// number; `100`, an integer, is another, as `serde_json::Value` has it).
/// Every kind of value is hashed under its own tag, so `null`, `false`, `0`
/// and `""` differ. The walk keeps its own stack, so no depth of nesting
/// stops it. `text` must be valid JSON, as a [`RawValue`] is; other text is
/// still hashed, to no particular digest, and never panics.
fn hash_json(
    text: &str,
    hasher: &mut std::hash::DefaultHasher,
    how: Unhashed,
    seen: Option<&Cell<bool>>,
) {
    let bytes = text.as_bytes();
    let mut at = 0;
    let mut stack: Vec<Frame> = Vec::new();
    // One per member being read: its key and value are hashed on their own
    // and the digests added up, so member order does not matter.
    let mut members: Vec<std::hash::DefaultHasher> = Vec::new();
    let mut next = how;
    'value: loop {
        at = skip_space(bytes, at);
        let target = members.last_mut().unwrap_or(&mut *hasher);
        match bytes.get(at) {
            None => return,
            Some(b'[') => {
                b'['.hash(target);
                at += 1;
                let inside = match next {
                    Unhashed::OnBlocks => Unhashed::OnBlock,
                    _ => Unhashed::Nowhere,
                };
                stack.push(Frame::List(inside));
                at = skip_space(bytes, at);
                if bytes.get(at) != Some(&b']') {
                    next = inside;
                    continue 'value;
                }
            }
            Some(b'{') => {
                at += 1;
                stack.push(Frame::Object {
                    how: next,
                    members: 0,
                    member: None,
                });
            }
            Some(b'"') => {
                let end = string_end(bytes, at);
                (b's', &*decode_string(text.get(at..end).unwrap_or_default())).hash(target);
                at = end;
            }
            Some(b't') => {
                (b'b', true).hash(target);
                at += 4;
            }
            Some(b'f') => {
                (b'b', false).hash(target);
                at += 5;
            }
            Some(b'n') => {
                b'n'.hash(target);
                at += 4;
            }
            Some(_) => {
                let start = at;
                at += 1;
                while matches!(
                    bytes.get(at),
                    Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                ) {
                    at += 1;
                }
                hash_number(text.get(start..at).unwrap_or_default(), target);
            }
        }
        // Close what that value completes, up to where the next one starts.
        loop {
            at = skip_space(bytes, at);
            match stack.last_mut() {
                None => return,
                Some(Frame::List(inside)) => {
                    let inside = *inside;
                    at += 1;
                    if bytes.get(at - 1) == Some(&b',') {
                        next = inside;
                        continue 'value;
                    }
                    stack.pop();
                    b']'.hash(members.last_mut().unwrap_or(&mut *hasher));
                }
                Some(Frame::Object {
                    how,
                    members: sum,
                    member,
                }) => {
                    let opened = member.is_none();
                    if let Some(counts) = member.take() {
                        let digest = members.pop().map_or(0, |member| member.finish());
                        if counts {
                            *sum = sum.wrapping_add(digest);
                        }
                    }
                    let more = if opened {
                        bytes.get(at) != Some(&b'}')
                    } else {
                        at += 1;
                        bytes.get(at - 1) == Some(&b',')
                    };
                    if !more {
                        if opened {
                            at += 1;
                        }
                        let sum = *sum;
                        stack.pop();
                        let target = members.last_mut().unwrap_or(&mut *hasher);
                        b'{'.hash(target);
                        sum.hash(target);
                        continue;
                    }
                    at = skip_space(bytes, at);
                    let end = string_end(bytes, at);
                    let key = decode_string(text.get(at..end).unwrap_or_default());
                    at = skip_space(bytes, end) + 1; // the `:`
                    let mut digest = std::hash::DefaultHasher::new();
                    if matches!(*how, Unhashed::OnDefinition | Unhashed::OnBlock)
                        && key == "cache_control"
                    {
                        if let Some(seen) = seen {
                            seen.set(true);
                        }
                        *member = Some(false);
                    } else {
                        key.hash(&mut digest);
                        *member = Some(true);
                    }
                    next = match (*how, &*key) {
                        (Unhashed::OnBlock, "content" | "tool_calls") => Unhashed::OnBlocks,
                        _ => Unhashed::Nowhere,
                    };
                    members.push(digest);
                    continue 'value;
                }
            }
        }
    }
}

fn skip_space(bytes: &[u8], mut at: usize) -> usize {
    while matches!(bytes.get(at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        at += 1;
    }
    at
}

/// Where the JSON string starting at the quote at `at` ends, past its
/// closing quote.
fn string_end(bytes: &[u8], at: usize) -> usize {
    let mut index = at + 1;
    while let Some(&byte) = bytes.get(index) {
        match byte {
            b'\\' => index += 2,
            b'"' => return index + 1,
            _ => index += 1,
        }
    }
    bytes.len()
}

/// The text a JSON string literal, quotes included, stands for.
fn decode_string(literal: &str) -> Cow<'_, str> {
    if !literal.contains('\\') {
        let inner = literal.strip_prefix('"').unwrap_or(literal);
        return Cow::Borrowed(inner.strip_suffix('"').unwrap_or(inner));
    }
    serde_json::from_str::<String>(literal).map_or(Cow::Borrowed(literal), Cow::Owned)
}

/// Hash a JSON number by its exact value, never through a float: an integer as
/// its digits, any other number (`-0` too, as `serde_json` reads it) as its
/// sign, its significant digits and the power of ten that scales them. The two
/// kinds have their own tags, so `100` and `100.0` differ at any size.
fn hash_number(text: &str, hasher: &mut std::hash::DefaultHasher) {
    if text != "-0" && !text.contains(['.', 'e', 'E']) {
        return (b'i', text).hash(hasher);
    }
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (mantissa, power) = unsigned.split_once(['e', 'E']).unwrap_or((unsigned, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let significant = digits.trim_end_matches('0');
    let dropped = digits.len() - significant.len();
    let significant = significant.trim_start_matches('0');
    if significant.is_empty() {
        return (b'f', negative, "", 0i128).hash(hasher);
    }
    let scale = power.parse::<i128>().ok().and_then(|power| {
        power
            .checked_sub(fraction.len() as i128)?
            .checked_add(dropped as i128)
    });
    match scale {
        Some(scale) => (b'f', negative, significant, scale).hash(hasher),
        // An exponent past 128 bits: the spelling is all there is to go by.
        None => (b'x', text).hash(hasher),
    }
}

/// Pair the new tool results of the client's request with the forwarded ones.
///
/// A result that names a call no other result in its request names is paired
/// with the forwarded one that answers the same call, so the order the two
/// bodies list them in does not matter. The rest, which name no call or share
/// one, are paired by position among themselves. Read `outbound` with
/// [`extract_forwarded`], so the counterpart of every sampled client result is
/// kept wherever the forwarded body lists it.
///
/// `None` when the two requests do not carry the same number of new results,
/// or do not answer the same calls: there is no honest pairing then and the
/// caller reports no fold.
pub fn fold_outcomes(inbound: &TurnFeatures, outbound: &TurnFeatures) -> Option<Vec<FoldOutcome>> {
    if inbound.new_results != outbound.new_results {
        return None;
    }
    let (before, after) = (&inbound.new_tool_results, &outbound.new_tool_results);
    let known = known_calls(before);
    let mut by_call: HashMap<u64, &NewToolResult> = HashMap::new();
    let mut unknown = Vec::new();
    for one in after {
        if !known.contains(&one.call) {
            unknown.push(one);
        } else if one.shared_call {
            // Answered twice in the forwarded body: no single counterpart.
            return None;
        } else {
            by_call.insert(one.call, one);
        }
    }
    let mut unknown = unknown.into_iter();
    let forwarded: Vec<&NewToolResult> = before
        .iter()
        .map(|one| match by_call.get(&one.call) {
            Some(&same_call) => Some(same_call),
            None => unknown.next().filter(|other| other.call == one.call),
        })
        .collect::<Option<_>>()?;
    let outcomes = before
        .iter()
        .zip(forwarded)
        .map(|(before, after)| {
            let new_markers: Vec<String> = after
                .markers
                .iter()
                .filter(|hash| !before.markers.contains(hash))
                .cloned()
                .collect();
            let kind = if before.digest == after.digest && before.tokens == after.tokens {
                FoldKind::Unchanged
            } else if new_markers.is_empty() {
                FoldKind::Rewritten
            } else {
                FoldKind::Retrievable
            };
            FoldOutcome {
                tokens_in: before.tokens,
                tokens_out: after.tokens,
                kind,
                new_markers,
            }
        })
        .collect();
    Some(outcomes)
}

/// The calls of `results` that exactly one new result of their body names,
/// counting the results past the sample too.
fn known_calls(results: &[NewToolResult]) -> HashSet<u64> {
    results
        .iter()
        .filter(|one| one.call != 0 && !one.shared_call)
        .map(|one| one.call)
        .collect()
}

/// Read the features of one request body.
pub fn extract(body: &[u8], dialect: Dialect) -> Result<TurnFeatures, TurnFeaturesError> {
    read(body, dialect, HashSet::new())
}

/// Read the features of the body forwarded for `client`, to pair with it in
/// [`fold_outcomes`]. Beside the first [`MAX_NEW_RESULTS`] new tool results,
/// it keeps the one answering each call `client` sampled, wherever it sits:
/// a forwarded body may list its results in another order, and the plain
/// sample would then miss some counterparts.
pub fn extract_forwarded(
    body: &[u8],
    dialect: Dialect,
    client: &TurnFeatures,
) -> Result<TurnFeatures, TurnFeaturesError> {
    read(body, dialect, known_calls(&client.new_tool_results))
}

/// Read one body, keeping the new tool result that answers each call of
/// `wanted` beside the first [`MAX_NEW_RESULTS`] others.
fn read(
    body: &[u8],
    dialect: Dialect,
    wanted: HashSet<u64>,
) -> Result<TurnFeatures, TurnFeaturesError> {
    NODES_LEFT.set(MAX_NODES);
    let body: Body<'_> = serde_json::from_slice(body)?;
    let mut walk = Walk {
        counter: EstimatingCounter::new(dialect.chars_per_token()),
        features: TurnFeatures::default(),
        system: None,
        system_open: true,
        wanted,
        others: 0,
        calls: HashMap::new(),
    };
    walk.features.model = body.model.as_deref().unwrap_or_default().to_string();
    if let Some(tools) = body.tools.map(RawValue::get) {
        // Sized as text: the definitions are not deserialized, unless one of
        // them carries a cache breakpoint to count.
        walk.features.context.tool_defs = walk.estimate(tools);
        let (digest, marked) = tools_digest(tools);
        walk.features.tools_digest = digest;
        // Asked of the keys as read, not of the text: JSON may spell a key
        // with escapes.
        if marked {
            // A list too large to read fails the turn, as a body too large
            // does: a turn described without its breakpoints would be wrong.
            let definitions: Content<'_> = serde_json::from_str(tools)?;
            walk.breakpoints(&definitions);
        }
    }
    match dialect {
        Dialect::AnthropicMessages => {
            walk.system_prompt(&body.system);
            walk.anthropic(&Items::read(body.messages)?);
        }
        Dialect::OpenAiChat => walk.openai_chat(&Items::read(body.messages)?),
        Dialect::OpenAiResponses => {
            walk.system_prompt(&body.instructions);
            walk.openai_responses(&Items::read(body.input)?);
        }
    }
    // Set on the request itself, the provider places the breakpoint on the
    // last block.
    if let Some(automatic) = body.cache_control.as_deref() {
        walk.cache_control(automatic);
    }
    if let Some(hasher) = walk.system.take() {
        walk.features.system_digest = hasher.finish().max(1);
    }
    for one in &mut walk.features.new_tool_results {
        one.shared_call = walk.calls.get(&one.call).is_some_and(|&count| count > 1);
    }
    Ok(walk.features)
}

// ------------------------------------------------------------------ parsing --
//
// One permissive node type covers a message, a content block, a Responses
// item and a chat tool call: each is an object with some of the same optional
// keys. Strings borrow from the body where they hold no escapes, and tool
// definitions and call arguments stay raw, so a body is scanned rather than
// rebuilt. A key of an unexpected JSON type reads as absent instead of failing
// the body: telemetry must describe odd requests too.

thread_local! {
    /// What is left of [`MAX_NODES`] for the body being read on this thread.
    /// Set by [`extract`], spent wherever a node is read: each list element,
    /// and each object under a key.
    static NODES_LEFT: Cell<usize> = const { Cell::new(0) };
}

/// Take one node from the budget, or fail the body.
fn spend_node<E: serde::de::Error>() -> Result<(), E> {
    let left = NODES_LEFT.get();
    if left == 0 {
        return Err(E::custom("more elements than MAX_NODES"));
    }
    NODES_LEFT.set(left - 1);
    Ok(())
}

#[derive(Deserialize, Default)]
struct Body<'a> {
    #[serde(borrow, default)]
    system: Content<'a>,
    #[serde(borrow, default)]
    instructions: Content<'a>,
    #[serde(borrow, default)]
    tools: Option<&'a RawValue>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    model: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    messages: Option<&'a RawValue>,
    #[serde(borrow, default)]
    input: Option<&'a RawValue>,
    #[serde(borrow, default, deserialize_with = "lenient_node")]
    cache_control: Option<Box<Node<'a>>>,
}

#[derive(Deserialize, Default)]
struct Node<'a> {
    #[serde(rename = "type", borrow, default, deserialize_with = "lenient_str")]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    role: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    name: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    text: Option<Cow<'a, str>>,
    /// The text of an OpenAI `refusal` part.
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    refusal: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    thinking: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    signature: Option<Cow<'a, str>>,
    /// `redacted_thinking` payload.
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    data: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    encrypted_content: Option<Cow<'a, str>>,
    /// A cache breakpoint on this block, tool or message.
    #[serde(borrow, default, deserialize_with = "lenient_node")]
    cache_control: Option<Box<Node<'a>>>,
    /// Inside `cache_control`: how long to keep the cache.
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    ttl: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    content: Content<'a>,
    /// Responses reasoning summary.
    #[serde(borrow, default)]
    summary: Content<'a>,
    /// Anthropic tool call arguments.
    #[serde(borrow, default)]
    input: Option<&'a RawValue>,
    /// OpenAI tool call arguments, a JSON document inside a string.
    #[serde(borrow, default)]
    arguments: Option<&'a RawValue>,
    /// The call a tool result answers, as each dialect names it.
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    tool_use_id: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    tool_call_id: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "lenient_str")]
    call_id: Option<Cow<'a, str>>,
    /// Responses built-in shell call: the command.
    #[serde(borrow, default)]
    action: Option<&'a RawValue>,
    /// Responses built-in patch call: the diff.
    #[serde(borrow, default)]
    operation: Option<&'a RawValue>,
    #[serde(borrow, default)]
    tool_calls: Content<'a>,
    #[serde(borrow, default, deserialize_with = "lenient_node")]
    function: Option<Box<Node<'a>>>,
    /// Chat Completions call of a tool that takes free text.
    #[serde(borrow, default, deserialize_with = "lenient_node")]
    custom: Option<Box<Node<'a>>>,
    /// Chat Completions before `tool_calls`: one call, on the message.
    #[serde(borrow, default, deserialize_with = "lenient_node")]
    function_call: Option<Box<Node<'a>>>,
}

impl Node<'_> {
    /// The text of a content part, a refusal's included.
    fn part_text(&self) -> Option<&str> {
        self.text.as_deref().or(self.refusal.as_deref())
    }

    fn is_media(&self) -> bool {
        self.kind
            .as_deref()
            .is_some_and(|kind| MEDIA_PARTS.contains(&kind))
    }
}

/// Content parts that carry an image, a file, audio or video, in any dialect.
const MEDIA_PARTS: [&str; 15] = [
    "image",
    "document",
    "audio",
    "video",
    "image_url",
    "input_audio",
    "audio_url",
    "file",
    "video_url",
    "input_image",
    "input_file",
    "input_video",
    "input_video_reference",
    "output_image",
    "computer_screenshot",
];

/// A `content`-like value: a string, a list of nodes, or nothing usable.
#[derive(Default)]
enum Content<'a> {
    #[default]
    Empty,
    Text(Cow<'a, str>),
    Nodes(Vec<Node<'a>>),
}

impl<'a> Content<'a> {
    fn nodes(&self) -> &[Node<'a>] {
        match self {
            Self::Nodes(nodes) => nodes,
            _ => &[],
        }
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for Content<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ContentVisitor(PhantomData))
    }
}

struct ContentVisitor<'a>(PhantomData<&'a ()>);

impl<'de: 'a, 'a> Visitor<'de> for ContentVisitor<'a> {
    type Value = Content<'a>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a string, a list of objects, or any other value")
    }

    fn visit_borrowed_str<E>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Content::Text(Cow::Borrowed(value)))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Content::Text(Cow::Owned(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
        Ok(Content::Text(Cow::Owned(value)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut nodes = Vec::new();
        while let Some(element) = seq.next_element::<Element<'a>>()? {
            spend_node::<A::Error>()?;
            if let Element::Node(node) = element {
                nodes.push(*node);
            }
        }
        Ok(Content::Nodes(nodes))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Content::Empty)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(Content::Empty)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(Content::Empty)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(Content::Empty)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(Content::Empty)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Content::Empty)
    }
}

/// A list element: a node, a bare string (read as a text node), or skipped.
enum Element<'a> {
    Node(Box<Node<'a>>),
    Skipped,
}

impl<'de: 'a, 'a> Deserialize<'de> for Element<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ElementVisitor<'a>(PhantomData<&'a ()>);

        impl<'de: 'a, 'a> Visitor<'de> for ElementVisitor<'a> {
            type Value = Element<'a>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object, a string, or any other value")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let node = Node::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(Element::Node(Box::new(node)))
            }

            fn visit_borrowed_str<E>(self, value: &'de str) -> Result<Self::Value, E> {
                Ok(text_element(Cow::Borrowed(value)))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
                Ok(text_element(Cow::Owned(value.to_owned())))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Element::Skipped)
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(Element::Skipped)
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(Element::Skipped)
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(Element::Skipped)
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(Element::Skipped)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(Element::Skipped)
            }
        }

        deserializer.deserialize_any(ElementVisitor(PhantomData))
    }
}

fn text_element(text: Cow<'_, str>) -> Element<'_> {
    Element::Node(Box::new(Node {
        kind: Some(Cow::Borrowed("text")),
        text: Some(text),
        ..Node::default()
    }))
}

/// A string, or `None` for a key holding anything else.
fn lenient_str<'de: 'a, 'a, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Cow<'a, str>>, D::Error> {
    Ok(match Content::deserialize(deserializer)? {
        Content::Text(text) => Some(text),
        _ => None,
    })
}

/// An object, or `None` for a key holding anything else.
fn lenient_node<'de: 'a, 'a, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<Node<'a>>>, D::Error> {
    spend_node::<D::Error>()?;
    Ok(match Element::deserialize(deserializer)? {
        Element::Node(node) if node.kind.as_deref() != Some("text") => Some(node),
        _ => None,
    })
}

/// The messages or items of a request, each beside the JSON it was read from.
struct Items<'a> {
    list: Content<'a>,
    /// One per node of `list`.
    raw: Vec<&'a RawValue>,
}

impl<'a> Items<'a> {
    fn read(list: Option<&'a RawValue>) -> Result<Self, serde_json::Error> {
        let Some(list) = list.map(RawValue::get) else {
            return Ok(Self {
                list: Content::Empty,
                raw: Vec::new(),
            });
        };
        Ok(Self {
            list: serde_json::from_str(list)?,
            raw: raw_nodes(list),
        })
    }

    fn iter(&self) -> impl Iterator<Item = (&Node<'a>, &'a str)> {
        self.list
            .nodes()
            .iter()
            .zip(self.raw.iter().map(|raw| raw.get()))
    }
}

/// The elements of a JSON list that [`Content`] reads as nodes, as they are
/// spelled. Call it on a list that was read within [`MAX_NODES`].
fn raw_nodes(list: &str) -> Vec<&RawValue> {
    let mut elements: Vec<&RawValue> = serde_json::from_str(list).unwrap_or_default();
    elements.retain(|element| element.get().starts_with(['{', '"']));
    elements
}

/// The JSON of each content block of an Anthropic message.
fn raw_blocks(message: &str) -> Vec<&RawValue> {
    #[derive(Deserialize)]
    struct Message<'a> {
        #[serde(borrow, default)]
        content: Option<&'a RawValue>,
    }
    serde_json::from_str::<Message<'_>>(message)
        .ok()
        .and_then(|message| message.content)
        .map_or_else(Vec::new, |content| raw_nodes(content.get()))
}

// --------------------------------------------------------------- item texts --
//
// Tool results come in many shapes, and providers keep adding to them. So the
// text of one is not read from fields known to hold text: every string in it
// counts, except under the keys below, which hold no prose.

/// Names and states of an item, on the item itself. Deeper down the same keys
/// are part of what a tool returned.
const ITEM_KEYS: [&str; 12] = [
    "id",
    "call_id",
    "tool_use_id",
    "tool_call_id",
    "approval_request_id",
    "container_id",
    "role",
    "name",
    "status",
    "execution",
    "caller",
    "fingerprint",
];
/// The arguments of a call, which are sized as they are spelled.
const ARGUMENT_KEYS: [&str; 4] = ["arguments", "input", "action", "operation"];
/// What a call the provider ran came back with, on the call item itself.
const RESULT_KEYS: [&str; 5] = ["results", "outputs", "output", "result", "error"];
/// Tags, cache breakpoints, and what a provider adds about a text beside it.
const NO_TEXT_KEYS: [&str; 10] = [
    "type",
    "cache_control",
    "prompt_cache_breakpoint",
    "citations",
    "annotations",
    "logprobs",
    "media_type",
    "mimeType",
    "signature",
    "file_id",
];
/// An image, a file or a recording, by address or by content.
const PAYLOAD_KEYS: [&str; 7] = [
    "image_url",
    "audio_url",
    "video_url",
    "thumbnail_url",
    "input_audio",
    "file_data",
    "blob",
];
/// Lists and objects nested deeper than this are taken as one text each, as
/// they are spelled: each level reads what is inside it again.
const MAX_TEXT_DEPTH: usize = 16;

/// Visits the texts of an item in order, each with the key it is under.
struct Texts<'f> {
    each: &'f mut dyn FnMut(&str, &str),
    /// Media parts met on the way.
    media: u32,
}

impl Texts<'_> {
    /// Visit the texts under the keys of `item` that `wanted` accepts, and
    /// return how many media parts are among them.
    fn visit(item: &str, wanted: fn(&str) -> bool, each: &mut dyn FnMut(&str, &str)) -> u32 {
        let mut texts = Texts { each, media: 0 };
        if item.starts_with('{') {
            texts.object("", item, 0, wanted);
        }
        texts.media
    }

    fn value(&mut self, key: &str, raw: &str, depth: usize) {
        match raw.as_bytes().first() {
            Some(b'"') => {
                let text = decode_string(raw);
                let inline = is_data_uri(&text) && !PRINTED_KEYS.contains(&key);
                if !text.is_empty() && !inline {
                    (self.each)(key, &text);
                }
            }
            Some(b'[' | b'{') if depth >= MAX_TEXT_DEPTH => (self.each)(key, raw),
            Some(b'[') => {
                let list = TextList {
                    texts: self,
                    key,
                    depth,
                };
                // Cannot fail: a `RawValue` is valid JSON.
                let _ = serde_json::Deserializer::from_str(raw).deserialize_seq(list);
            }
            Some(b'{') => self.object(key, raw, depth, |_| true),
            _ => {}
        }
    }

    fn object(&mut self, under: &str, raw: &str, depth: usize, wanted: fn(&str) -> bool) {
        let tag = object_type(raw);
        let kind = tag.as_deref().unwrap_or_default();
        // The `source` of an image is part of it, not another one.
        let is_media = MEDIA_PARTS.contains(&kind) && under != "source";
        let members = TextMembers {
            is_media,
            holds_payload: is_media || matches!(kind, "base64" | "url" | "file"),
            is_generated_image: kind == "image_generation_call",
            has_media: is_media,
            texts: self,
            depth,
            wanted,
        };
        let has_media = serde_json::Deserializer::from_str(raw)
            .deserialize_map(members)
            .unwrap_or(false);
        self.media += u32::from(has_media);
    }
}

/// Keys of what a tool printed or said: text, even when it is a data URI.
const PRINTED_KEYS: [&str; 6] = ["text", "content", "output", "stdout", "stderr", "logs"];

/// `data:image/png;base64,...` and nothing after it: an attachment, under a
/// key not known to hold one.
fn is_data_uri(text: &str) -> bool {
    text.strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .is_some_and(|(header, payload)| {
            header.ends_with(";base64")
                && payload.bytes().all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'-' | b'_' | b'=')
                })
        })
}

/// The `type` of an object. Reads no further than that member, which is nearly
/// always the first: the object is read in full right after.
fn object_type(object: &str) -> Option<Cow<'_, str>> {
    struct Find<'c, 'a>(&'c mut Option<Cow<'a, str>>);

    impl<'de> Visitor<'de> for Find<'_, 'de> {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            while let Some((key, value)) = map.next_entry::<Cow<'de, str>, &RawValue>()? {
                if key == "type" {
                    *self.0 = value
                        .get()
                        .starts_with('"')
                        .then(|| decode_string(value.get()));
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    let mut found = None;
    // Stopping early reads as an error; what was found by then is kept.
    let _ = serde_json::Deserializer::from_str(object).deserialize_map(Find(&mut found));
    found
}

/// Keys that hold a text as such, whether it stands alone or in a part.
fn is_plain_text(key: &str) -> bool {
    matches!(key, "text" | "content" | "output")
}

struct TextList<'t, 'f, 'k> {
    texts: &'t mut Texts<'f>,
    key: &'k str,
    depth: usize,
}

impl<'de> Visitor<'de> for TextList<'_, '_, '_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a list")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while let Some(element) = seq.next_element::<&RawValue>()? {
            self.texts.value(self.key, element.get(), self.depth + 1);
        }
        Ok(())
    }
}

struct TextMembers<'t, 'f> {
    texts: &'t mut Texts<'f>,
    depth: usize,
    wanted: fn(&str) -> bool,
    is_media: bool,
    /// Its `data` or `url` is an attachment, not a text.
    holds_payload: bool,
    is_generated_image: bool,
    has_media: bool,
}

impl<'de> Visitor<'de> for TextMembers<'_, '_> {
    /// Whether the object is or holds an image, a file or a recording.
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an object")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<bool, A::Error> {
        while let Some((key, value)) = map.next_entry::<Cow<'de, str>, &RawValue>()? {
            let key = &*key;
            let value = value.get();
            if NO_TEXT_KEYS.contains(&key) || key.starts_with("encrypted_") || !(self.wanted)(key) {
                continue;
            }
            let is_payload = PAYLOAD_KEYS.contains(&key)
                || (self.holds_payload && matches!(key, "data" | "url" | "file_url"))
                || (self.is_media && matches!(key, "detail" | "format"))
                || (self.is_generated_image && matches!(key, "result" | "image_data"));
            if is_payload {
                self.has_media |= value.starts_with(['"', '{'])
                    && (self.is_generated_image
                        || matches!(key, "image_url" | "audio_url" | "video_url"));
            } else {
                self.texts.value(key, value, self.depth + 1);
            }
        }
        Ok(self.has_media)
    }
}

// ------------------------------------------------------------------ walking --

/// Retrieval markers the compressors emit, each capturing its hash. Mirrors
/// `CCRToolInjector._marker_patterns` in `headroom/ccr/tool_injection.py`.
static MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"<<ccr:([a-f0-9]{12,24})\b",
        r"|Retrieve (?:more|original): hash=([a-f0-9]{12,24})",
        r"|\[[^\[\]\n]{0,200}?compressed[^\[\]\n]{0,200}?hash=([a-f0-9]{24})\]",
    ))
    .expect("marker pattern is a valid regex")
});

fn push_markers(text: &str, markers: &mut Vec<String>) {
    if !text.contains("hash=") && !text.contains("<<ccr:") {
        return;
    }
    for captures in MARKER_RE.captures_iter(text) {
        if markers.len() >= MAX_MARKERS_PER_RESULT {
            return;
        }
        let hash = captures
            .iter()
            .skip(1)
            .flatten()
            .next()
            .map(|group| group.as_str());
        if let Some(hash) = hash {
            if !markers.iter().any(|known| known == hash) {
                markers.push(hash.to_owned());
            }
        }
    }
}

/// The hash a retrieval call asks for, read from its arguments.
fn retrieval_hash(arguments: Option<&RawValue>) -> String {
    #[derive(Deserialize)]
    struct Arguments<'a> {
        #[serde(borrow, default, deserialize_with = "lenient_str")]
        hash: Option<Cow<'a, str>>,
    }

    let Some(raw) = arguments.map(RawValue::get) else {
        return String::new();
    };
    // OpenAI carries the arguments as a JSON document inside a string.
    let unwrapped: Option<String> = if raw.starts_with('"') {
        serde_json::from_str(raw).ok()
    } else {
        None
    };
    let document = unwrapped.as_deref().unwrap_or(raw);
    let hash = serde_json::from_str::<Arguments<'_>>(document)
        .ok()
        .and_then(|arguments| arguments.hash.map(Cow::into_owned))
        .unwrap_or_default();
    let well_formed = (12..=24).contains(&hash.len())
        && hash
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
    if well_formed {
        hash
    } else {
        String::new()
    }
}

const RESPONSES_CLIENT_CALLS: [&str; 6] = [
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "shell_call",
    "apply_patch_call",
    "computer_call",
];

/// Everything an item says, less what only names it.
fn is_item_content(key: &str) -> bool {
    !ITEM_KEYS.contains(&key)
}

struct Walk {
    counter: EstimatingCounter,
    features: TurnFeatures,
    /// Running digest of the system prompt, once any of it has been seen.
    system: Option<std::hash::DefaultHasher>,
    /// No message other than a system one has been seen yet. Only the
    /// system messages that lead the conversation are its system prompt: a
    /// reminder injected later is history, and must not read as a new prompt.
    system_open: bool,
    /// Calls whose new result is kept beyond the sample; each is dropped
    /// once its result is seen.
    wanted: HashSet<u64>,
    /// New results kept that answer no call of `wanted`.
    others: usize,
    /// How many new results name each call, over the whole body.
    calls: HashMap<u64, u32>,
}

/// Digest of the tool definitions, or 0 for none, and whether any of them
/// may carry a cache breakpoint: one was seen, or the definitions are not a
/// list. The digest is the same however the JSON is laid out, and, for a list,
/// wherever a breakpoint sits on a definition.
fn tools_digest(tools: &str) -> (u64, bool) {
    struct Definitions<'m>(&'m Cell<bool>);

    impl<'de> Visitor<'de> for Definitions<'_> {
        type Value = u64;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a list of tool definitions")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<u64, A::Error> {
            let mut hasher = std::hash::DefaultHasher::new();
            let mut any = false;
            while let Some(definition) = seq.next_element::<&RawValue>()? {
                hash_json(
                    definition.get(),
                    &mut hasher,
                    Unhashed::OnDefinition,
                    Some(self.0),
                );
                any = true;
            }
            Ok(if any { hasher.finish().max(1) } else { 0 })
        }
    }

    let marked = Cell::new(false);
    let mut reader = serde_json::Deserializer::from_str(tools);
    let digest = reader
        .deserialize_seq(Definitions(&marked))
        .unwrap_or_else(|_| {
            // Not a list: hashed as the value it is, and its breakpoints
            // are left to the full read.
            marked.set(true);
            let mut hasher = std::hash::DefaultHasher::new();
            hash_json(tools, &mut hasher, Unhashed::Nowhere, None);
            hasher.finish().max(1)
        });
    (digest, marked.get())
}

impl Walk {
    /// Count the cache breakpoint on `node`, if it carries one.
    fn breakpoint(&mut self, node: &Node<'_>) {
        if let Some(control) = node.cache_control.as_deref() {
            self.cache_control(control);
        }
    }

    /// Count the cache breakpoints on the parts of `content`.
    fn breakpoints(&mut self, content: &Content<'_>) {
        for part in content.nodes() {
            self.breakpoint(part);
        }
    }

    fn cache_control(&mut self, control: &Node<'_>) {
        self.features.breakpoints += 1;
        let asked = match control.ttl.as_deref() {
            None | Some("5m") => CacheTtl::FiveMinutes,
            Some("1h") => CacheTtl::OneHour,
            Some(_) => CacheTtl::Other,
        };
        self.features.cache_ttl = self.features.cache_ttl.max(asked);
    }

    /// Record system-prompt content: its tokens, its digest, its breakpoints.
    fn system_prompt(&mut self, content: &Content<'_>) {
        self.features.context.system += self.content_text_tokens(content);
        let texts: Vec<&str> = match content {
            Content::Empty => Vec::new(),
            Content::Text(text) => vec![text],
            Content::Nodes(nodes) => {
                self.breakpoints(content);
                nodes
                    .iter()
                    .filter_map(|node| node.text.as_deref())
                    .collect()
            }
        };
        if self.system_open && !texts.is_empty() {
            let hasher = self
                .system
                .get_or_insert_with(std::hash::DefaultHasher::new);
            texts.iter().for_each(|text| text.hash(hasher));
        }
    }

    fn estimate(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        // ASCII has no dense-script characters and one byte per character, so
        // the estimator's answer is a division; skip its two decoding passes.
        if text.is_ascii() {
            let tokens = (text.len() as f64 / self.counter.chars_per_token() + 0.5) as u64;
            return tokens.max(1);
        }
        self.counter.count_text(text) as u64
    }

    fn estimate_opt(&self, text: &Option<Cow<'_, str>>) -> u64 {
        text.as_deref().map_or(0, |text| self.estimate(text))
    }

    fn estimate_raw(&self, raw: Option<&RawValue>) -> u64 {
        raw.map_or(0, |raw| self.estimate(raw.get()))
    }

    /// Tokens of the text in a string or in the text parts of a list.
    fn content_text_tokens(&self, content: &Content<'_>) -> u64 {
        match content {
            Content::Empty => 0,
            Content::Text(text) => self.estimate(text),
            Content::Nodes(nodes) => nodes
                .iter()
                .filter_map(Node::part_text)
                .map(|text| self.estimate(text))
                .sum(),
        }
    }

    fn count_media(&mut self, content: &Content<'_>) {
        let media = content
            .nodes()
            .iter()
            .filter(|node| node.is_media())
            .count();
        self.features.context.media_blocks += media as u32;
    }

    /// Tokens of the texts under the keys of `item` that `wanted` accepts. The
    /// media among them are counted as blocks.
    fn item_tokens(&mut self, item: &str, wanted: fn(&str) -> bool) -> u64 {
        let mut tokens = 0;
        let media = Texts::visit(item, wanted, &mut |_, text| tokens += self.estimate(text));
        self.features.context.media_blocks += media;
        tokens
    }

    /// Record one tool output: its tokens everywhere, and its identity when
    /// it arrived after the last assistant turn.
    fn tool_result(&mut self, item: &str, call: &Option<Cow<'_, str>>, is_new: bool) {
        let mut tokens = 0;
        let mut hasher = std::hash::DefaultHasher::new();
        let mut markers = Vec::new();
        let media = Texts::visit(item, is_item_content, &mut |key, text| {
            tokens += self.estimate(text);
            if !is_new {
                return;
            }
            // A text that moves between two named fields is a change; a
            // string made a list of one text part is not.
            if !is_plain_text(key) {
                key.hash(&mut hasher);
            }
            text.hash(&mut hasher);
            push_markers(text, &mut markers);
        });
        self.features.context.tool_result += tokens;
        self.features.context.media_blocks += media;
        if !is_new {
            return;
        }
        self.features.new_results += 1;
        let call = call.as_deref().map_or(0, |id| {
            let mut hasher = std::hash::DefaultHasher::new();
            id.hash(&mut hasher);
            hasher.finish().max(1)
        });
        if call != 0 {
            *self.calls.entry(call).or_default() += 1;
        }
        if !self.wanted.remove(&call) {
            if self.others >= MAX_NEW_RESULTS {
                return;
            }
            self.others += 1;
        }
        self.features.new_tool_results.push(NewToolResult {
            tokens,
            digest: hasher.finish(),
            markers,
            call,
            shared_call: false,
        });
    }

    /// Record one tool call: its tokens everywhere, and its category when the
    /// client ran it for the last assistant turn.
    fn tool_call(&mut self, name: Option<&str>, arguments: Option<&RawValue>, in_last_turn: bool) {
        self.features.context.tool_use +=
            name.map_or(0, |name| self.estimate(name)) + self.estimate_raw(arguments);
        if !in_last_turn {
            return;
        }
        let category = ToolCategory::of(name.unwrap_or_default());
        self.features.tool_calls += 1;
        self.features.tool_categories[category as usize] += 1;
        if category == ToolCategory::Retrieve && self.features.retrievals.len() < MAX_RETRIEVALS {
            self.features.retrievals.push(retrieval_hash(arguments));
        }
    }

    fn anthropic(&mut self, items: &Items<'_>) {
        let messages = items.list.nodes();
        let last_assistant = messages
            .iter()
            .rposition(|message| message.role.as_deref() == Some("assistant"));
        self.features.messages = messages.len() as u32;
        self.features.assistant_index = last_assistant.map(|index| index as u32);
        // A trailing assistant message of text alone is a prefill, the start of
        // the next reply: the completed turn is the one before it.
        let is_prefill = |message: &Node<'_>| match &message.content {
            Content::Nodes(blocks) => blocks
                .iter()
                .all(|block| block.kind.as_deref() == Some("text")),
            _ => true,
        };
        let last_turn = match last_assistant {
            Some(last) if last + 1 == messages.len() && is_prefill(&messages[last]) => messages
                [..last]
                .iter()
                .rposition(|message| message.role.as_deref() == Some("assistant")),
            other => other,
        };
        for (index, (message, raw)) in items.iter().enumerate() {
            let in_last_turn = Some(index) == last_turn;
            let after_last_turn = last_turn.is_some_and(|last| index > last);
            let blocks = match &message.content {
                Content::Nodes(blocks) => blocks,
                other => {
                    self.features.context.text += self.content_text_tokens(other);
                    continue;
                }
            };
            for (block, raw) in blocks.iter().zip(raw_blocks(raw)) {
                let raw = raw.get();
                self.breakpoint(block);
                match block.kind.as_deref().unwrap_or_default() {
                    "tool_use" => {
                        self.tool_call(block.name.as_deref(), block.input, in_last_turn);
                    }
                    "tool_result" => {
                        self.breakpoints(&block.content);
                        self.tool_result(raw, &block.tool_use_id, after_last_turn);
                    }
                    "thinking" | "redacted_thinking" => {
                        self.features.context.thinking += self.estimate_opt(&block.thinking);
                        self.features.context.opaque +=
                            self.estimate_opt(&block.signature) + self.estimate_opt(&block.data);
                    }
                    // Tools the provider runs itself: context, not a client call.
                    kind if kind.ends_with("_tool_use") => {
                        self.tool_call(block.name.as_deref(), block.input, false);
                    }
                    kind if kind.ends_with("_tool_result") => {
                        let tokens = self.item_tokens(raw, is_item_content);
                        self.features.context.tool_result += tokens;
                    }
                    "text" => self.features.context.text += self.estimate_opt(&block.text),
                    _ => {
                        let tokens = self.item_tokens(raw, is_item_content);
                        self.features.context.text += tokens;
                    }
                }
            }
        }
    }

    fn openai_chat(&mut self, items: &Items<'_>) {
        let messages = items.list.nodes();
        let last_assistant = messages
            .iter()
            .rposition(|message| message.role.as_deref() == Some("assistant"));
        self.features.messages = messages.len() as u32;
        self.features.assistant_index = last_assistant.map(|index| index as u32);
        for (index, (message, raw)) in items.iter().enumerate() {
            let in_last_turn = Some(index) == last_assistant;
            let after_last_turn = last_assistant.is_some_and(|last| index > last);
            let role = message.role.as_deref().unwrap_or_default();
            self.system_open &= matches!(role, "system" | "developer");
            // Gateways that speak Chat Completions to a caching provider
            // carry its breakpoints on messages of any role, on their parts
            // and on tool-call entries.
            self.breakpoint(message);
            for call in message.tool_calls.nodes() {
                self.breakpoint(call);
            }
            match role {
                "system" | "developer" => self.system_prompt(&message.content),
                "tool" | "function" => {
                    self.breakpoints(&message.content);
                    self.tool_result(raw, &message.tool_call_id, after_last_turn);
                }
                _ => {
                    self.breakpoints(&message.content);
                    self.features.context.text += self.content_text_tokens(&message.content)
                        + self.estimate_opt(&message.refusal);
                    self.count_media(&message.content);
                    let calls = message.tool_calls.nodes().iter();
                    let functions =
                        calls.map(|call| call.function.as_deref().or(call.custom.as_deref()));
                    for function in functions.chain(message.function_call.as_deref().map(Some)) {
                        self.tool_call(
                            function.and_then(|function| function.name.as_deref()),
                            function.and_then(|function| function.arguments.or(function.input)),
                            in_last_turn,
                        );
                    }
                }
            }
        }
    }

    fn openai_responses(&mut self, input: &Items<'_>) {
        let items = match &input.list {
            Content::Nodes(items) => items,
            other => {
                self.features.context.text += self.content_text_tokens(other);
                self.features.messages = u32::from(matches!(other, Content::Text(_)));
                return;
            }
        };
        self.features.messages = items.len() as u32;
        let is_output = |item: &Node<'_>| {
            item.kind
                .as_deref()
                .is_some_and(|kind| kind.ends_with("_output"))
        };
        let is_model_item = |item: &Node<'_>| {
            let kind = item.kind.as_deref().unwrap_or("message");
            kind == "reasoning"
                || kind.ends_with("_call")
                || (kind == "message" && item.role.as_deref() == Some("assistant"))
        };
        // The last model turn is the last run of model items, and the outputs
        // after it are new, whether or not a user message follows them. A
        // request that carries no model item continues a stored response:
        // everything in it is new.
        let outputs_start = items
            .iter()
            .rposition(is_model_item)
            .map_or(0, |last| last + 1);
        let turn_start = outputs_start
            - items[..outputs_start]
                .iter()
                .rev()
                .take_while(|item| is_model_item(item))
                .count();
        if turn_start < outputs_start {
            self.features.assistant_index = Some(turn_start as u32);
        }
        for (index, (item, raw)) in input.iter().enumerate() {
            let kind = item.kind.as_deref().unwrap_or("message");
            self.system_open &= matches!(item.role.as_deref(), Some("system" | "developer"));
            if is_output(item) {
                self.tool_result(raw, &item.call_id, index >= outputs_start);
            } else if kind.ends_with("_call") {
                let client_ran = RESPONSES_CLIENT_CALLS.contains(&kind);
                let in_last_turn = client_ran && (turn_start..outputs_start).contains(&index);
                // The built-in shell and patch calls carry no name: their
                // item type is the tool.
                let name = item.name.as_deref().or(match kind {
                    "local_shell_call" | "shell_call" => Some("shell"),
                    "apply_patch_call" => Some("apply_patch"),
                    _ => None,
                });
                let arguments = item.arguments.or(item.input);
                self.tool_call(
                    name,
                    arguments.or(item.action).or(item.operation),
                    in_last_turn,
                );
                // What else the call says, such as the code to run, and, for
                // a call the provider ran, what came back.
                self.features.context.tool_use += self.item_tokens(raw, |key| {
                    is_item_content(key)
                        && !ARGUMENT_KEYS.contains(&key)
                        && !RESULT_KEYS.contains(&key)
                });
                self.features.context.tool_result +=
                    self.item_tokens(raw, |key| RESULT_KEYS.contains(&key));
            } else if kind == "reasoning" || kind == "compaction" {
                self.features.context.thinking += self.content_text_tokens(&item.summary)
                    + self.content_text_tokens(&item.content);
                self.features.context.opaque += self.estimate_opt(&item.encrypted_content);
            } else if kind != "message" {
                let tokens = self.item_tokens(raw, is_item_content);
                let context = &mut self.features.context;
                match kind {
                    "mcp_list_tools" | "additional_tools" => context.tool_defs += tokens,
                    "program" => context.tool_use += tokens,
                    _ => context.text += tokens,
                }
            } else if matches!(item.role.as_deref(), Some("system" | "developer")) {
                self.system_prompt(&item.content);
            } else {
                self.features.context.text += self.content_text_tokens(&item.content);
                self.count_media(&item.content);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn features(body: serde_json::Value, dialect: Dialect) -> TurnFeatures {
        extract(body.to_string().as_bytes(), dialect).expect("body parses")
    }

    fn anthropic_tool_turn() -> serde_json::Value {
        json!({
            "model": "claude-test",
            "system": [{"type": "text", "text": "You are a careful assistant."}],
            "tools": [{"name": "Read", "input_schema": {"type": "object"}}, {"name": "Bash"}],
            "metadata": {"user_id": "user_canary"},
            "messages": [
                {"role": "user", "content": "find the bug"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "look at the file", "signature": "c2ln"},
                    {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "/src/a.py"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {"command": "ls -la"}},
                    {"type": "tool_use", "id": "toolu_3", "name": "mcp__jira__get_issue", "input": {}},
                    {"type": "tool_use", "id": "toolu_4", "name": "secret_internal_tool", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "line one\nline two"},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": [
                        {"type": "text", "text": "total 0"},
                        {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                    ]},
                    {"type": "tool_result", "tool_use_id": "toolu_3", "content": "issue body"},
                    {"type": "tool_result", "tool_use_id": "toolu_4", "content": "ok"},
                ]},
            ],
        })
    }

    #[test]
    fn anthropic_counts_the_tool_calls_of_the_resent_assistant_turn() {
        let found = features(anthropic_tool_turn(), Dialect::AnthropicMessages);

        assert_eq!(found.messages, 3);
        assert_eq!(found.assistant_index, Some(1));
        assert_eq!(found.tool_calls, 4);
        assert_eq!(found.tool_categories[ToolCategory::Read as usize], 1);
        assert_eq!(found.tool_categories[ToolCategory::Bash as usize], 1);
        assert_eq!(found.tool_categories[ToolCategory::Mcp as usize], 1);
        assert_eq!(found.tool_categories[ToolCategory::Other as usize], 1);
        assert_eq!(found.new_results, 4);
        assert_eq!(found.new_tool_results.len(), 4);
        assert_eq!(found.context.media_blocks, 1);
        assert!(found.context.system > 0);
        assert!(found.context.tool_defs > 0);
        assert!(found.context.thinking > 0);
        assert!(found.context.opaque > 0);
        assert!(found.context.tool_use > 0);
        assert!(found.context.tool_result > 0);
        assert!(found.retrievals.is_empty());
    }

    #[test]
    fn a_new_user_prompt_has_no_tool_turn() {
        let found = features(
            json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
                {"role": "user", "content": "next question"},
            ]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!(found.tool_calls, 0);
        assert!(found.new_tool_results.is_empty());
        assert_eq!(found.assistant_index, Some(1));
    }

    #[test]
    fn a_retrieval_riding_with_another_call_is_reported_with_its_hash() {
        let found = features(
            json!({"messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "a", "name": "mcp__headroom__headroom_retrieve",
                     "input": {"hash": "0123456789abcdef01234567"}},
                    {"type": "tool_use", "id": "b", "name": "Grep", "input": {"pattern": "x"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "original rows"},
                    {"type": "tool_result", "tool_use_id": "b", "content": "match"},
                ]},
            ]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!(
            found.retrievals,
            vec!["0123456789abcdef01234567".to_string()]
        );
        assert_eq!(found.tool_calls, 2);
        assert_eq!(found.tool_categories[ToolCategory::Retrieve as usize], 1);
        assert_eq!(found.tool_categories[ToolCategory::Grep as usize], 1);
    }

    #[test]
    fn a_retrieval_with_an_unreadable_hash_is_still_counted() {
        let found = features(
            json!({"messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "a", "name": "headroom_retrieve",
                     "input": {"hash": "../../etc/passwd"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "miss"},
                ]},
            ]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!(found.retrievals, vec![String::new()]);
    }

    #[test]
    fn every_marker_shape_yields_its_hash_once() {
        let mut markers = Vec::new();
        push_markers(
            concat!(
                "rows <<ccr:aaaaaaaaaaaa 40_rows_offloaded>> ",
                "[100 items compressed to 10. Retrieve more: hash=bbbbbbbbbbbbbbbbbbbbbbbb] ",
                "[Read content stale. Retrieve original: hash=cccccccccccc] ",
                "[5 lines compressed. hash=dddddddddddddddddddddddd] ",
                "again <<ccr:aaaaaaaaaaaa,blob,12>>",
            ),
            &mut markers,
        );

        assert_eq!(
            markers,
            vec![
                "aaaaaaaaaaaa",
                "bbbbbbbbbbbbbbbbbbbbbbbb",
                "cccccccccccc",
                "dddddddddddddddddddddddd",
            ]
        );
    }

    #[test]
    fn fold_outcomes_classify_each_new_result_by_how_it_changed() {
        let client = anthropic_tool_turn();
        let mut forwarded = client.clone();
        let results = forwarded["messages"][2]["content"]
            .as_array_mut()
            .expect("tool results");
        results[0]["content"] = json!("line one <<ccr:abcdefabcdef 1_rows_offloaded>>");
        results[2]["content"] = json!("issue");
        let inbound = features(client, Dialect::AnthropicMessages);
        let outbound = features(forwarded, Dialect::AnthropicMessages);

        let outcomes = fold_outcomes(&inbound, &outbound).expect("same number of results");

        let kinds: Vec<FoldKind> = outcomes.iter().map(|outcome| outcome.kind).collect();
        assert_eq!(
            kinds,
            vec![
                FoldKind::Retrievable,
                FoldKind::Unchanged,
                FoldKind::Rewritten,
                FoldKind::Unchanged,
            ]
        );
        assert_eq!(outcomes[0].new_markers, vec!["abcdefabcdef".to_string()]);
        assert!(outcomes[2].tokens_out <= outcomes[2].tokens_in);
    }

    #[test]
    fn fold_outcomes_refuse_to_pair_requests_with_different_result_counts() {
        let inbound = features(anthropic_tool_turn(), Dialect::AnthropicMessages);
        let outbound = features(
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!(fold_outcomes(&inbound, &outbound), None);
    }

    #[test]
    fn fold_outcomes_pair_every_sampled_result_when_the_forwarded_order_differs() {
        let calls = MAX_NEW_RESULTS + 1;
        let mut input = vec![json!({"role": "user", "content": "run them"})];
        input.extend((0..calls).map(|i| {
            json!({"type": "function_call", "name": "shell", "call_id": format!("c{i}"), "arguments": "{}"})
        }));
        let outputs: Vec<serde_json::Value> = (0..calls)
            .map(|i| json!({"type": "function_call_output", "call_id": format!("c{i}"), "output": format!("out {i}")}))
            .collect();
        let mut moved = outputs.clone();
        moved.rotate_right(1);
        let body = |outputs: Vec<serde_json::Value>| {
            let mut items = input.clone();
            items.extend(outputs);
            serde_json::to_vec(&json!({ "input": items })).unwrap()
        };
        let dialect = Dialect::OpenAiResponses;
        let inbound = extract(&body(outputs), dialect).unwrap();
        let outbound = extract_forwarded(&body(moved), dialect, &inbound).unwrap();

        let outcomes = fold_outcomes(&inbound, &outbound).expect("every sampled call is answered");

        assert_eq!(outcomes.len(), MAX_NEW_RESULTS);
        assert!(outcomes.iter().all(|fold| fold.kind == FoldKind::Unchanged));
    }

    #[test]
    fn a_call_answered_again_past_the_sample_pairs_the_same_whether_read_once_or_twice() {
        let output = |i: usize| json!({"type": "function_call_output", "call_id": format!("c{i}"), "output": format!("out {i}")});
        let mut outputs: Vec<serde_json::Value> = (0..MAX_NEW_RESULTS).map(output).collect();
        outputs.push(output(0));
        let body = serde_json::to_vec(&json!({"previous_response_id": "resp_1", "input": outputs}))
            .unwrap();
        let dialect = Dialect::OpenAiResponses;
        let client = extract(&body, dialect).unwrap();
        let forwarded = extract_forwarded(&body, dialect, &client).unwrap();

        let read_once = fold_outcomes(&client, &client);
        let read_twice = fold_outcomes(&client, &forwarded);

        assert_eq!(read_once, read_twice, "identical bytes give one answer");
        assert_eq!(read_once.map(|folds| folds.len()), Some(MAX_NEW_RESULTS));
    }

    #[test]
    fn a_forwarded_body_answering_a_sampled_call_twice_past_the_sample_has_no_folds() {
        let output = |i: usize| json!({"type": "function_call_output", "call_id": format!("c{i}"), "output": format!("out {i}")});
        let mut outputs: Vec<serde_json::Value> = (0..MAX_NEW_RESULTS + 1).map(output).collect();
        let body = |outputs: &[serde_json::Value]| {
            serde_json::to_vec(&json!({"previous_response_id": "resp_1", "input": outputs}))
                .unwrap()
        };
        let dialect = Dialect::OpenAiResponses;
        let client = extract(&body(&outputs), dialect).unwrap();
        outputs[MAX_NEW_RESULTS] = output(0);
        let forwarded = extract_forwarded(&body(&outputs), dialect, &client).unwrap();

        assert_eq!(fold_outcomes(&client, &forwarded), None);
    }

    #[test]
    fn a_breakpoint_after_a_tool_schema_past_the_depth_limit_is_counted() {
        let mut schema = json!({"type": "string"});
        for _ in 0..140 {
            schema = json!({"type": "array", "items": schema});
        }
        let body = json!({
            "tools": [
                {"name": "deep", "input_schema": schema},
                {"name": "Bash", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        });
        let read = |text: Vec<u8>| extract(&text, Dialect::AnthropicMessages).unwrap();
        let compact = read(serde_json::to_vec(&body).unwrap());
        let pretty = read(serde_json::to_vec_pretty(&body).unwrap());

        assert_eq!(
            (compact.breakpoints, compact.cache_ttl),
            (1, CacheTtl::OneHour)
        );
        assert_eq!(
            compact.tools_digest, pretty.tools_digest,
            "layout is not content"
        );
    }

    #[test]
    fn digests_are_of_the_json_value_at_any_depth() {
        // Each spelling of the same object, nested in a tool schema and in a
        // tool call's input, under none, some and more lists than the parser
        // allows by default.
        const SAME: [&str; 8] = [
            r#"{"a":"x","b":1,"c":100.0}"#,
            r#"{"b":1,"a":"x","c":100.0}"#,
            r#"{"a":"\u0078","b":1,"c":100.0}"#,
            r#"{"\u0061":"x","b":1,"c":100.0}"#,
            r#"{"a":"x","b":1,"c":1e2}"#,
            r#"{"a":"x","b":1,"c":1E+2}"#,
            "{ \"c\" : 10.0e1 ,\n\t\"b\" : 1 , \"a\" : \"\\u0078\" }",
            r#"[{"a":"x","b":1,"c":100.0}]"#,
        ];
        const OTHER: [&str; 4] = [
            r#"{"a":"y","b":1,"c":100.0}"#,
            r#"{"a":"x","b":1.0,"c":100.0}"#,
            r#"{"a":"x","b":1}"#,
            r#"{"a":"x","b":1,"c":100.0,"d":null}"#,
        ];
        let digests = |object: &str, depth: usize| {
            let nested = format!("{}{object}{}", "[".repeat(depth), "]".repeat(depth));
            let tools = format!(
                r#"[{{"name":"deep","input_schema":{{"type":"object","properties":{{"p":{nested}}}}}}}]"#
            );
            let messages = format!(
                r#"[{{"role":"user","content":"hi"}},{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{"v":{nested}}}}}]}}]"#
            );
            let body = format!(r#"{{"tools":{tools},"messages":{messages}}}"#);
            let tools = extract(body.as_bytes(), Dialect::AnthropicMessages)
                .unwrap()
                .tools_digest;
            (tools, history_digests(body.as_bytes()))
        };
        for depth in [0, 70, 200] {
            // The first entry nests its object in one list fewer.
            let original = digests(SAME[0], depth + 1);
            assert_eq!(original.1.len(), 2);
            for (index, spelling) in SAME.iter().enumerate().skip(1) {
                let depth = if index == SAME.len() - 1 {
                    depth
                } else {
                    depth + 1
                };
                assert_eq!(digests(spelling, depth), original, "{spelling} at {depth}");
            }
            for changed in OTHER {
                let other = digests(changed, depth + 1);
                assert_ne!(other.0, original.0, "{changed} at {depth}");
                assert_ne!(other.1[1], original.1[1], "{changed} at {depth}");
                assert_eq!(other.1[0], original.1[0], "{changed} at {depth}");
            }
        }
    }

    #[test]
    fn digests_are_of_the_exact_number() {
        // The number as a tool schema's default and as a tool call's argument.
        let digests = |number: &str| {
            let body = format!(
                r#"{{"tools":[{{"name":"f","input_schema":{{"default":{number}}}}}],"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{"v":{number}}}}}]}}]}}"#
            );
            let tools = extract(body.as_bytes(), Dialect::AnthropicMessages)
                .unwrap()
                .tools_digest;
            let history = history_digests(body.as_bytes());
            assert_eq!(history.len(), 2);
            (tools, history[1])
        };
        for (one, other) in [
            ("18446744073709551616", "18446744073709551617"),
            ("-9223372036854775809", "-9223372036854775810"),
            ("18446744073709551616", "18446744073709551616.0"),
            ("100", "100.0"),
            ("0.123456789012345678901", "0.123456789012345678902"),
            ("90071992547409.90", "90071992547409.91"),
            ("1e-400", "0.0"),
            ("1e400", "2e400"),
            ("1e400", "1e401"),
            ("1.5", "-1.5"),
        ] {
            let (one_tools, one_history) = digests(one);
            let (other_tools, other_history) = digests(other);
            assert_ne!(one_tools, other_tools, "tools: {one} and {other}");
            assert_ne!(one_history, other_history, "history: {one} and {other}");
        }
        for same in [
            &["100.0", "1e2", "1E+2", "10.0e1", "1000e-1", "0.1e03"][..],
            &["18446744073709551616.0", "1.8446744073709551616e19"],
            &["0.0", "0e5", "0.000"],
            &["1e400", "10e399", "0.01e402"],
        ] {
            for spelling in same {
                assert_eq!(digests(spelling), digests(same[0]), "{spelling}");
            }
        }
    }

    #[test]
    fn openai_chat_reads_tool_calls_and_tool_messages() {
        let found = features(
            json!({
                "tools": [{"type": "function", "function": {"name": "shell"}}],
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": [{"type": "text", "text": "list files"},
                                                 {"type": "image_url", "image_url": {"url": "data:x"}}]},
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": "shell", "arguments": "{\"command\":[\"ls\"]}"}},
                        {"id": "c2", "type": "function",
                         "function": {"name": "headroom_retrieve",
                                      "arguments": "{\"hash\":\"0123456789ab\"}"}},
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
                    {"role": "tool", "tool_call_id": "c2", "content": "rows"},
                ],
            }),
            Dialect::OpenAiChat,
        );

        assert_eq!(found.tool_calls, 2);
        assert_eq!(found.tool_categories[ToolCategory::Bash as usize], 1);
        assert_eq!(found.retrievals, vec!["0123456789ab".to_string()]);
        assert_eq!(found.new_tool_results.len(), 2);
        assert_eq!(found.context.media_blocks, 1);
        assert!(found.context.system > 0);
    }

    #[test]
    fn openai_responses_counts_each_shell_output_stream() {
        let shell_output = |stdout: &str, stderr: &str| {
            features(
                json!({"input": [{
                    "type": "shell_call_output",
                    "call_id": "c",
                    "output": [{"stdout": stdout, "stderr": stderr,
                                "outcome": {"type": "exit", "exit_code": 0}}]
                }]}),
                Dialect::OpenAiResponses,
            )
        };
        let baseline = shell_output("hello", "warning");
        let marker = "more output. Retrieve more: hash=0123456789ab";
        assert!(baseline.context.tool_result > 0);
        for changed in [
            shell_output(marker, "warning"),
            shell_output("hello", marker),
        ] {
            assert!(changed.context.tool_result > baseline.context.tool_result);
            assert_ne!(
                changed.new_tool_results[0].digest,
                baseline.new_tool_results[0].digest
            );
            assert_eq!(changed.new_tool_results[0].markers, ["0123456789ab"]);
        }
        assert_ne!(
            shell_output("hello", "warning").new_tool_results[0].digest,
            shell_output("warning", "hello").new_tool_results[0].digest
        );
    }

    #[test]
    fn openai_responses_reads_the_last_model_turn_and_its_outputs() {
        let found = features(
            json!({
                "instructions": "be brief",
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "run both"}]},
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}],
                     "encrypted_content": "b3BhcXVl"},
                    {"type": "function_call", "name": "shell", "call_id": "c1",
                     "arguments": "{\"command\":[\"ls\"]}"},
                    // The built-in patch tool: its item carries no name.
                    {"type": "apply_patch_call", "call_id": "c2", "operation": {"type": "update_file"}},
                    {"type": "web_search_call", "id": "ws1"},
                    {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
                    {"type": "apply_patch_call_output", "call_id": "c2", "output": "done"},
                ],
            }),
            Dialect::OpenAiResponses,
        );

        assert_eq!(found.tool_calls, 2);
        assert_eq!(found.tool_categories[ToolCategory::Bash as usize], 1);
        assert_eq!(found.tool_categories[ToolCategory::Edit as usize], 1);
        assert_eq!(found.new_tool_results.len(), 2);
        assert_eq!(found.assistant_index, Some(1));
        assert!(found.context.thinking > 0);
        assert!(found.context.opaque > 0);
        assert!(found.context.system > 0);
    }

    #[test]
    fn a_responses_request_ending_in_a_user_message_still_finds_the_model_turn() {
        let found = features(
            json!({"input": [
                {"role": "user", "content": "run it"},
                {"type": "function_call", "name": "shell", "call_id": "c1", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
                {"role": "user", "content": "and now explain"},
            ]}),
            Dialect::OpenAiResponses,
        );

        assert_eq!(found.assistant_index, Some(1));
        assert_eq!(found.tool_calls, 1);
        assert_eq!(found.new_results, 1);
    }

    #[test]
    fn responses_native_calls_and_compaction_count_their_payloads() {
        let tokens = |item: serde_json::Value| {
            features(json!({"input": [item]}), Dialect::OpenAiResponses).context
        };
        let command = "cargo test --workspace --no-fail-fast -- --nocapture ".repeat(20);
        let bare = tokens(json!({"type": "local_shell_call", "call_id": "c1"}));
        let shell = tokens(json!({"type": "local_shell_call", "call_id": "c1",
                                  "action": {"type": "exec", "command": [command]}}));
        let patch = tokens(json!({"type": "apply_patch_call", "call_id": "c1",
                                  "operation": {"type": "update_file", "diff": command}}));
        let compaction = tokens(json!({"type": "compaction", "encrypted_content": command}));

        assert!(shell.tool_use > bare.tool_use + 100);
        assert!(patch.tool_use > 100);
        assert!(compaction.opaque > 100);
    }

    #[test]
    fn a_legacy_chat_function_call_is_a_tool_call() {
        let found = features(
            json!({"messages": [
                {"role": "user", "content": "fetch it"},
                {"role": "assistant", "content": null, "function_call": {
                    "name": "headroom_retrieve", "arguments": "{\"hash\":\"0123456789ab\"}"}},
                {"role": "function", "name": "headroom_retrieve", "content": "rows"},
            ]}),
            Dialect::OpenAiChat,
        );

        assert_eq!(found.tool_calls, 1);
        assert_eq!(found.retrievals, vec!["0123456789ab".to_string()]);
        assert_eq!(found.new_results, 1);
    }

    #[test]
    fn tool_arguments_nested_past_the_parser_depth_limit_do_not_cost_the_turn() {
        // Arguments are skipped, not parsed, so their depth is not the
        // reader's concern, for an ordinary call or a retrieval.
        let deep = format!("{}1{}", "[".repeat(5_000), "]".repeat(5_000));
        for name in ["Read", "headroom_retrieve"] {
            let body = format!(
                r#"{{"messages":[{{"role":"assistant","content":[{{"type":"tool_use","name":"{name}","input":{deep}}}]}}]}}"#
            );
            let found = extract(body.as_bytes(), Dialect::AnthropicMessages).expect("body reads");
            assert_eq!(found.tool_calls, 1);
        }
    }

    #[test]
    fn responses_outputs_without_their_calls_still_count_as_new_results() {
        let found = features(
            json!({"previous_response_id": "resp_1", "input": [
                {"type": "function_call_output", "call_id": "c1", "output": "a"},
                {"type": "function_call_output", "call_id": "c2", "output": "b"},
            ]}),
            Dialect::OpenAiResponses,
        );

        assert_eq!(found.tool_calls, 0);
        assert_eq!(found.new_tool_results.len(), 2);
        assert_eq!(found.assistant_index, None);
    }

    #[test]
    fn a_stored_response_continuation_counts_outputs_sent_before_user_text() {
        let found = features(
            json!({"previous_response_id": "resp_1", "input": [
                {"type": "function_call_output", "call_id": "c1", "output": "a"},
                {"role": "user", "content": "and also check the logs"},
            ]}),
            Dialect::OpenAiResponses,
        );

        assert_eq!(found.new_results, 1);
        assert_eq!(found.assistant_index, None);
    }

    #[test]
    fn cache_breakpoints_are_counted_and_the_longest_sets_the_lifetime() {
        let body = |history_ttl: serde_json::Value| {
            json!({
                "tools": [{"name": "Read"}, {"name": "Bash", "cache_control": {"type": "ephemeral"}}],
                "system": [{"type": "text", "text": "rules", "cache_control": history_ttl.clone()}],
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
                ]}],
            })
        };
        let hour = features(
            body(json!({"type": "ephemeral", "ttl": "1h"})),
            Dialect::AnthropicMessages,
        );
        let default = features(
            body(json!({"type": "ephemeral"})),
            Dialect::AnthropicMessages,
        );
        let unknown = features(
            body(json!({"type": "ephemeral", "ttl": "6h"})),
            Dialect::AnthropicMessages,
        );
        let none = features(
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            Dialect::AnthropicMessages,
        );
        let automatic = features(
            json!({"cache_control": {"type": "ephemeral", "ttl": "1h"},
                   "messages": [{"role": "user", "content": "hi"}]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!((hour.breakpoints, hour.cache_ttl), (3, CacheTtl::OneHour));
        assert_eq!(default.cache_ttl, CacheTtl::FiveMinutes);
        assert_eq!(unknown.cache_ttl, CacheTtl::Other);
        assert_eq!((none.breakpoints, none.cache_ttl), (0, CacheTtl::None));
        assert_eq!(
            (automatic.breakpoints, automatic.cache_ttl),
            (1, CacheTtl::OneHour)
        );
    }

    #[test]
    fn the_system_and_tools_digests_say_which_part_two_requests_share() {
        let request = |system: &str, tool: &str, prompt: &str| {
            features(
                json!({"system": system, "tools": [{"name": tool}],
                       "messages": [{"role": "user", "content": prompt}]}),
                Dialect::AnthropicMessages,
            )
        };
        let first = request("rules", "Read", "one");
        let other_prompt = request("rules", "Read", "two");
        let other_system = request("other rules", "Read", "one");
        let other_tools = request("rules", "Bash", "one");
        let bare = features(json!({"messages": []}), Dialect::AnthropicMessages);

        assert_eq!(first.system_digest, other_prompt.system_digest);
        assert_eq!(first.tools_digest, other_prompt.tools_digest);
        assert_ne!(first.system_digest, other_system.system_digest);
        assert_eq!(first.tools_digest, other_system.tools_digest);
        assert_ne!(first.tools_digest, other_tools.tools_digest);
        assert_eq!((bare.system_digest, bare.tools_digest), (0, 0));

        let chat = |system: &str| {
            features(
                json!({"messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": "hi"}]}),
                Dialect::OpenAiChat,
            )
            .system_digest
        };
        assert_eq!(chat("rules"), chat("rules"));
        assert_ne!(chat("rules"), chat("other rules"));
    }

    #[test]
    fn a_system_message_in_the_middle_of_the_history_is_not_the_system_prompt() {
        let reminder = json!({"role": "system", "content": "reminder: be brief"});
        let digest = |dialect: Dialect, key: &str, later: &[serde_json::Value]| {
            let mut messages = vec![
                json!({"role": "system", "content": "rules"}),
                json!({"role": "developer", "content": "more rules"}),
                json!({"role": "user", "content": "hi"}),
            ];
            messages.extend_from_slice(later);
            features(json!({ key: messages }), dialect).system_digest
        };
        for (dialect, key) in [
            (Dialect::OpenAiChat, "messages"),
            (Dialect::OpenAiResponses, "input"),
        ] {
            let plain = digest(dialect, key, &[]);
            assert_ne!(plain, 0);
            assert_eq!(plain, digest(dialect, key, std::slice::from_ref(&reminder)));
        }
        let lead = features(
            json!({"messages": [{"role": "system", "content": "rules"}, reminder,
                                {"role": "user", "content": "hi"}]}),
            Dialect::OpenAiChat,
        );
        assert_ne!(
            lead.system_digest,
            digest(Dialect::OpenAiChat, "messages", &[])
        );
        assert!(lead.context.system > 0);
    }

    #[test]
    fn a_history_digest_survives_a_moved_breakpoint_and_not_a_rewrite() {
        let digests = |messages: serde_json::Value| {
            history_digests(&serde_json::to_vec(&json!({ "messages": messages })).unwrap())
        };
        let block = |text: &str, cached: bool| {
            let mut block = json!({"type": "text", "text": text});
            if cached {
                block["cache_control"] = json!({"type": "ephemeral"});
            }
            json!({"role": "user", "content": [block]})
        };
        let first = digests(json!([block("one", false), block("two", true)]));
        let next = digests(json!([
            block("one", false),
            block("two", false),
            block("three", true)
        ]));
        let rewritten = digests(json!([
            block("one", false),
            block("2", false),
            block("three", true)
        ]));

        assert_eq!(first.len(), 2);
        assert_eq!(
            next[..2],
            first[..],
            "a breakpoint that moved on is not a rewrite"
        );
        assert_eq!(rewritten[0], first[0]);
        assert_ne!(rewritten[1], first[1]);
        assert_ne!(first[0], first[1]);

        // Formatting is not content, and a body without its history has none.
        let spaced =
            br#"{ "messages" : [ {"role":"user",  "content":[{"type":"text","text":"one"}]} ] }"#;
        assert_eq!(history_digests(spaced)[0], first[0]);
        let incremental =
            br#"{"previous_response_id": "r1", "input": [{"role": "user", "content": "hi"}]}"#;
        assert!(history_digests(incremental).is_empty());
        assert!(history_digests(br#"{"input": "hi"}"#).is_empty());
        assert!(history_digests(b"not json").is_empty());

        let long = json!((0..MAX_HISTORY_DIGESTS + 5)
            .map(|n| json!({"n": n}))
            .collect::<Vec<_>>());
        assert_eq!(digests(long).len(), MAX_HISTORY_DIGESTS);
    }

    #[test]
    fn chat_breakpoints_are_counted_on_messages_of_every_role_and_tool_calls() {
        let hour = json!({"type": "ephemeral", "ttl": "1h"});
        let five = json!({"type": "ephemeral"});
        let found = features(
            json!({"model": "gpt-x", "messages": [
                {"role": "system", "content": "rules", "cache_control": five},
                {"role": "system", "content": [{"type": "text", "text": "more", "cache_control": five}]},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "cache_control": five,
                     "function": {"name": "shell", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "cache_control": five,
                 "content": [{"type": "text", "text": "out", "cache_control": hour}]},
            ]}),
            Dialect::OpenAiChat,
        );

        assert_eq!((found.breakpoints, found.cache_ttl), (5, CacheTtl::OneHour));
        assert_eq!(found.model, "gpt-x");
    }

    #[test]
    fn a_breakpoint_inside_an_anthropic_tool_result_is_counted() {
        let found = features(
            json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": "out",
                     "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!((found.breakpoints, found.cache_ttl), (1, CacheTtl::OneHour));
    }

    #[test]
    fn the_tools_digest_is_zero_for_no_tools_and_ignores_layout() {
        let digest = |body: &str| {
            extract(body.as_bytes(), Dialect::OpenAiResponses)
                .unwrap()
                .tools_digest
        };
        let tools = digest(r#"{"tools": [{"name": "a", "parameters": {"x": 1, "y": [2]}}]}"#);

        assert_eq!(digest(r#"{"input": "hi"}"#), 0);
        assert_eq!(digest(r#"{"tools": []}"#), 0);
        assert_eq!(digest(r#"{"tools": [ ]}"#), 0);
        assert_ne!(tools, 0);
        assert_eq!(
            tools,
            digest(r#"{"tools":[ { "parameters":{"y":[2],"x":1},  "name":"a" } ]}"#)
        );
        assert_ne!(
            tools,
            digest(r#"{"tools": [{"name": "a", "parameters": {"x": 1, "y": [3]}}]}"#)
        );
        assert_ne!(
            digest(r#"{"tools": [{"name": "a"}, {"name": "b"}]}"#),
            digest(r#"{"tools": [{"name": "b"}, {"name": "a"}]}"#),
            "the order of the tools is part of the prefix"
        );
    }

    #[test]
    fn a_marked_tool_list_too_large_to_read_fails_the_turn() {
        let tool = r#"{"name": "t", "cache_control": {"type": "ephemeral"}}"#;
        let tools = vec![tool; MAX_NODES].join(",");
        let body = format!(r#"{{"tools": [{tools}], "messages": []}}"#);

        assert!(extract(body.as_bytes(), Dialect::AnthropicMessages).is_err());
    }

    fn history_of(messages: serde_json::Value) -> Vec<u64> {
        history_digests(&serde_json::to_vec(&json!({ "messages": messages })).unwrap())
    }

    #[test]
    fn null_and_false_do_not_share_a_history_digest() {
        let digest =
            |value: serde_json::Value| history_of(json!([{"role": "user", "flag": value}]));

        let all = [
            json!(null),
            json!(false),
            json!(0),
            json!(""),
            json!([]),
            json!({}),
        ];
        for (index, one) in all.iter().enumerate() {
            for other in &all[index + 1..] {
                assert_ne!(
                    digest(one.clone()),
                    digest(other.clone()),
                    "{one} and {other}"
                );
            }
        }
    }

    #[test]
    fn a_tool_argument_named_cache_control_changes_the_history_digest() {
        let call = |argument: &str, marked: bool| {
            let mut block = json!({"type": "tool_use", "id": "t1", "name": "set",
                                   "input": {"cache_control": argument, "nested": {"cache_control": argument}}});
            if marked {
                block["cache_control"] = json!({"type": "ephemeral"});
            }
            history_of(json!([{"role": "assistant", "content": [block]}]))
        };
        assert_ne!(
            call("on", false),
            call("off", false),
            "an argument is content"
        );
        assert_eq!(
            call("on", false),
            call("on", true),
            "a breakpoint on the block is not"
        );

        let chat = |arguments: &str, marked: bool| {
            let mut entry = json!({"id": "c1", "type": "function",
                                   "function": {"name": "set", "cache_control": arguments}});
            if marked {
                entry["cache_control"] = json!({"type": "ephemeral"});
            }
            history_of(json!([{"role": "assistant", "tool_calls": [entry]}]))
        };
        assert_ne!(chat("on", false), chat("off", false));
        assert_eq!(chat("on", false), chat("on", true));

        let result = |marked: bool| {
            let mut part = json!({"type": "text", "text": "out"});
            if marked {
                part["cache_control"] = json!({"type": "ephemeral"});
            }
            history_of(json!([{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [part]}]}]))
        };
        assert_eq!(
            result(false),
            result(true),
            "a breakpoint inside a tool result"
        );
    }

    #[test]
    fn a_stored_conversation_delta_has_no_history_digests() {
        let input = r#""input": [{"role": "user", "content": "hi"}]"#;
        let digests = |extra: &str| history_digests(format!("{{{extra}{input}}}").as_bytes());

        assert_eq!(digests("").len(), 1);
        assert!(digests(r#""previous_response_id": "resp_1", "#).is_empty());
        assert!(digests(r#""conversation": "conv_1", "#).is_empty());
        assert!(digests(r#""conversation": {"id": "conv_1"}, "#).is_empty());
        assert_eq!(
            digests(r#""conversation": null, "previous_response_id": null, "#).len(),
            1
        );
    }

    #[test]
    fn an_escaped_cache_control_key_is_counted_and_left_out_of_the_tools_digest() {
        let read = |key: &str, schema: &str| {
            let body = format!(
                r#"{{"tools": [{{"name": "Read", {key}"input_schema": {schema}}}], "messages": []}}"#
            );
            let found = extract(body.as_bytes(), Dialect::AnthropicMessages).unwrap();
            (found.breakpoints, found.cache_ttl, found.tools_digest)
        };
        let plain = read(
            r#""cache_control": {"type": "ephemeral", "ttl": "1h"}, "#,
            "{}",
        );
        let escaped = read(
            r#""cache\u005fcontrol": {"type": "ephemeral", "ttl": "1h"}, "#,
            "{}",
        );
        let unmarked = read("", "{}");

        assert_eq!((plain.0, plain.1), (1, CacheTtl::OneHour));
        assert_eq!(escaped, plain, "an escaped key is the same key");
        assert_eq!(
            unmarked.2, plain.2,
            "a breakpoint is not part of the definitions"
        );
        // The text alone is not a breakpoint: here it is a parameter's name.
        let parameter = read(
            "",
            r#"{"properties": {"cache_control": {"type": "string"}}}"#,
        );
        assert_eq!(parameter.0, 0);
        assert_ne!(parameter.2, unmarked.2);
    }

    #[test]
    fn reordered_results_are_paired_by_the_call_they_answer() {
        // Each request opens with the model's turn, so the results are new.
        let request = |dialect: Dialect, results: serde_json::Value| {
            let mut results = results.as_array().unwrap().clone();
            let body = match dialect {
                Dialect::AnthropicMessages => json!({"messages": [
                    {"role": "assistant", "content": "running"},
                    {"role": "user", "content": results}]}),
                Dialect::OpenAiChat => {
                    results.insert(0, json!({"role": "assistant", "content": "running"}));
                    json!({ "messages": results })
                }
                Dialect::OpenAiResponses => {
                    results.insert(
                        0,
                        json!({"type": "function_call", "name": "shell",
                                             "call_id": "a", "arguments": "{}"}),
                    );
                    json!({ "input": results })
                }
            };
            features(body, dialect)
        };
        let result = |dialect: Dialect, id: &str, text: &str| match dialect {
            Dialect::AnthropicMessages => {
                json!({"type": "tool_result", "tool_use_id": id, "content": text})
            }
            Dialect::OpenAiChat => json!({"role": "tool", "tool_call_id": id, "content": text}),
            Dialect::OpenAiResponses => {
                json!({"type": "function_call_output", "call_id": id, "output": text})
            }
        };
        for dialect in [
            Dialect::AnthropicMessages,
            Dialect::OpenAiChat,
            Dialect::OpenAiResponses,
        ] {
            let one = |id: &str, text: &str| result(dialect, id, text);
            let client = request(
                dialect,
                json!([one("a", "first"), one("b", "second "), one("c", "third")]),
            );
            // The same three, in another order, the second one rewritten.
            let forwarded = request(
                dialect,
                json!([one("c", "third"), one("a", "first"), one("b", "2nd")]),
            );
            let kinds: Vec<FoldKind> = fold_outcomes(&client, &forwarded)
                .unwrap()
                .iter()
                .map(|fold| fold.kind)
                .collect();
            assert_eq!(
                kinds,
                [
                    FoldKind::Unchanged,
                    FoldKind::Rewritten,
                    FoldKind::Unchanged
                ],
                "{dialect:?}"
            );

            // Results that answer other calls are not the same results.
            let others = request(
                dialect,
                json!([one("a", "first"), one("b", "second"), one("z", "third")]),
            );
            assert!(fold_outcomes(&client, &others).is_none(), "{dialect:?}");
        }

        // With no call named, position is all there is.
        let unnamed = |texts: [&str; 2]| {
            request(
                Dialect::AnthropicMessages,
                json!([{"type": "tool_result", "content": texts[0]},
                       {"type": "tool_result", "content": texts[1]}]),
            )
        };
        let folds = fold_outcomes(&unnamed(["x", "y"]), &unnamed(["x", "y"])).unwrap();
        assert!(folds.iter().all(|fold| fold.kind == FoldKind::Unchanged));
    }

    #[test]
    fn a_named_result_is_never_paired_with_one_that_answers_another_call() {
        let request = |id: &str| {
            features(
                json!({"messages": [
                    {"role": "assistant", "content": "running"},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": id, "content": "same"},
                        {"type": "tool_result", "content": "also same"}]}]}),
                Dialect::AnthropicMessages,
            )
        };
        assert_eq!(fold_outcomes(&request("a"), &request("b")), None);

        // The call both requests name still pairs, and the unnamed rest by position.
        let folds = fold_outcomes(&request("a"), &request("a")).unwrap();
        assert_eq!(folds.len(), 2);
        assert!(folds.iter().all(|fold| fold.kind == FoldKind::Unchanged));
    }

    #[test]
    fn moving_a_cache_breakpoint_does_not_change_the_tools_digest() {
        let tools = |first: serde_json::Value, second: serde_json::Value| {
            features(
                json!({"tools": [first, second], "messages": []}),
                Dialect::AnthropicMessages,
            )
            .tools_digest
        };
        let control = json!({"type": "ephemeral"});
        let plain = tools(json!({"name": "Read"}), json!({"name": "Bash"}));

        assert_eq!(
            plain,
            tools(
                json!({"name": "Read", "cache_control": control}),
                json!({"name": "Bash"})
            )
        );
        assert_eq!(
            plain,
            tools(
                json!({"name": "Read"}),
                json!({"name": "Bash", "cache_control": control})
            )
        );
        assert_ne!(
            plain,
            tools(json!({"name": "Read"}), json!({"name": "Grep"}))
        );
        // A parameter that happens to be called `cache_control` is a definition.
        assert_ne!(
            tools(
                json!({"name": "Read", "input_schema": {"cache_control": 1}}),
                json!({})
            ),
            tools(json!({"name": "Read", "input_schema": {}}), json!({}))
        );
    }

    #[test]
    fn keys_of_an_unexpected_type_read_as_absent() {
        let found = features(
            json!({
                "system": 7,
                "tools": {"not": "a list"},
                "messages": [
                    {"role": "user", "content": {"unexpected": "object"}},
                    {"role": "assistant", "content": [
                        "bare string",
                        17,
                        {"type": "tool_use", "name": 5, "input": "not an object"},
                        {"type": ["text"], "text": null},
                    ]},
                ],
            }),
            Dialect::AnthropicMessages,
        );

        assert_eq!(found.messages, 2);
        assert_eq!(found.tool_calls, 1);
        assert_eq!(found.tool_categories[ToolCategory::Other as usize], 1);
    }

    #[test]
    fn ascii_text_is_estimated_exactly_as_the_estimator_would() {
        let walk = Walk {
            counter: EstimatingCounter::new(3.5),
            features: TurnFeatures::default(),
            system: None,
            system_open: true,
            wanted: HashSet::new(),
            others: 0,
            calls: HashMap::new(),
        };

        for text in ["", "a", "abcd", &"x".repeat(35), &"line\n".repeat(999)] {
            assert_eq!(walk.estimate(text), walk.counter.count_text(text) as u64);
        }
        assert_eq!(walk.estimate("héllo 世界"), 3);
    }

    #[test]
    fn a_body_that_is_not_json_is_an_error() {
        assert!(extract(b"not json", Dialect::AnthropicMessages).is_err());
    }

    #[test]
    fn an_error_says_where_the_body_broke_and_quotes_none_of_it() {
        let error = extract(
            br#""zq7canary in a body that is one string""#,
            Dialect::OpenAiChat,
        )
        .expect_err("a string is not a request");

        let message = error.to_string();
        assert!(message.contains("line 1"), "{message}");
        assert!(!message.contains("zq7canary"), "{message}");
    }

    #[test]
    fn a_body_with_more_elements_than_the_budget_is_an_error() {
        let within = format!(r#"{{"messages":[{}]}}"#, vec!["{}"; MAX_NODES].join(","));
        let over = format!(
            r#"{{"messages":[{}]}}"#,
            vec!["{}"; MAX_NODES + 1].join(",")
        );

        let found = extract(within.as_bytes(), Dialect::AnthropicMessages).expect("within budget");
        assert_eq!(found.messages as usize, MAX_NODES);
        assert!(extract(over.as_bytes(), Dialect::AnthropicMessages).is_err());
        // The budget is per body: the next one starts with all of it.
        assert!(extract(within.as_bytes(), Dialect::AnthropicMessages).is_ok());

        // Objects nested under a key are nodes too, not only list elements.
        let chain = format!("{}{{}}{}", r#"{"function":"#.repeat(100), "}".repeat(100));
        let nested = format!(
            r#"{{"messages":[{}]}}"#,
            vec![chain.as_str(); MAX_NODES / 100].join(",")
        );
        assert!(extract(nested.as_bytes(), Dialect::OpenAiChat).is_err());
    }

    #[test]
    fn a_turn_with_many_results_counts_all_and_describes_a_bounded_number() {
        let results: Vec<_> = (0..MAX_NEW_RESULTS + 5)
            .map(|n| json!({"type": "tool_result", "tool_use_id": n.to_string(), "content": "ok"}))
            .collect();
        let markers: String = (0..MAX_MARKERS_PER_RESULT + 5)
            .map(|n| format!("<<ccr:{n:024x}>> "))
            .collect();
        let found = features(
            json!({"messages": [
                {"role": "assistant", "content": [{"type": "text", "text": "running"}]},
                {"role": "user", "content": [{"type": "tool_result", "content": markers}]},
                {"role": "user", "content": results},
            ]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!(found.new_results as usize, MAX_NEW_RESULTS + 6);
        assert_eq!(found.new_tool_results.len(), MAX_NEW_RESULTS);
        assert_eq!(
            found.new_tool_results[0].markers.len(),
            MAX_MARKERS_PER_RESULT
        );
    }

    #[test]
    fn a_turn_with_many_retrievals_counts_all_and_reads_a_bounded_number() {
        let calls: Vec<_> = (0..MAX_RETRIEVALS + 5)
            .map(|n| {
                json!({"type": "tool_use", "name": "headroom_retrieve",
                       "input": {"hash": format!("{n:024x}")}})
            })
            .collect();
        let found = features(
            json!({"messages": [{"role": "assistant", "content": calls}]}),
            Dialect::AnthropicMessages,
        );

        assert_eq!(found.tool_calls as usize, MAX_RETRIEVALS + 5);
        assert_eq!(found.retrievals.len(), MAX_RETRIEVALS);
    }

    #[test]
    fn tool_names_map_to_a_closed_set() {
        assert_eq!(ToolCategory::of("Read"), ToolCategory::Read);
        assert_eq!(ToolCategory::of("Agent"), ToolCategory::Task);
        assert_eq!(
            ToolCategory::of("HEADROOM_RETRIEVE"),
            ToolCategory::Retrieve
        );
        assert_eq!(
            ToolCategory::of("mcp__github__create_issue"),
            ToolCategory::Mcp
        );
        assert_eq!(ToolCategory::of("read"), ToolCategory::Read);
        assert_eq!(
            ToolCategory::of("mcp_github_create_issue"),
            ToolCategory::Mcp
        );
        assert_eq!(ToolCategory::of("Reader"), ToolCategory::Other);
        assert_eq!(ToolCategory::of(""), ToolCategory::Other);
        assert_eq!(ToolCategory::Todo as usize + 1, ToolCategory::COUNT);
    }

    #[test]
    fn an_anthropic_prefill_does_not_hide_the_tool_turn_before_it() {
        let turn = |last: Option<serde_json::Value>| {
            let mut messages = vec![
                json!({"role": "user", "content": "go"}),
                json!({"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}},
                ]}),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "a line"},
                ]}),
            ];
            messages.extend(last.map(|content| json!({"role": "assistant", "content": content})));
            features(json!({"messages": messages}), Dialect::AnthropicMessages)
        };
        let plain = turn(None);
        assert_eq!((plain.tool_calls, plain.new_results), (1, 1));

        for prefill in [json!("{"), json!([{"type": "text", "text": "{"}])] {
            let found = turn(Some(prefill));
            assert_eq!((found.tool_calls, found.new_results), (1, 1));
            assert_eq!(found.new_tool_results.len(), 1);
            assert!(found.context.text > plain.context.text);
            // Still the last assistant message: the history check drops a
            // trailing one by this position.
            assert_eq!(found.assistant_index, Some(3));
        }

        // A paused turn sent back to be continued is not a prefill: its calls
        // and results were counted when the turn began.
        let paused = turn(Some(json!([
            {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}},
        ])));
        assert_eq!((paused.tool_calls, paused.new_results), (0, 0));
    }

    #[test]
    fn a_responses_computer_screenshot_is_one_media_block() {
        for screenshot in [
            json!({"type": "computer_screenshot", "file_id": "f2"}),
            json!({"type": "computer_screenshot", "image_url": "data:image/png;base64,AAAA"}),
        ] {
            let found = features(
                json!({"input": [
                    {"type": "computer_call", "call_id": "c1", "action": {"type": "screenshot"}},
                    {"type": "computer_call_output", "call_id": "c1", "output": screenshot},
                ]}),
                Dialect::OpenAiResponses,
            );
            assert_eq!(found.new_results, 1);
            assert_eq!(found.context.media_blocks, 1);
            assert_eq!(found.context.tool_result, 0);
        }
    }

    #[test]
    fn every_openai_chat_attachment_type_is_media() {
        let parts = ["image_url", "input_audio", "audio_url", "video_url", "file"];
        let content: Vec<_> = parts.iter().map(|kind| json!({"type": kind})).collect();
        let found = features(
            json!({"messages": [{"role": "user", "content": content}]}),
            Dialect::OpenAiChat,
        );
        assert_eq!(found.context.media_blocks as usize, parts.len());
    }

    #[test]
    fn a_responses_refusal_is_text_and_not_media() {
        let output = |refusal: &str| {
            features(
                json!({"input": [
                    {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c1", "output": [
                        {"type": "output_text", "text": "partial"},
                        {"type": "refusal", "refusal": refusal},
                        {"type": "input_image", "file_id": "f1"},
                    ]},
                ]}),
                Dialect::OpenAiResponses,
            )
        };
        let (short, long) = (output("n/a"), output("cannot comply with this request"));

        assert_eq!(short.context.media_blocks, 1);
        assert!(long.context.tool_result > short.context.tool_result);
        assert_ne!(
            short.new_tool_results[0].digest,
            long.new_tool_results[0].digest
        );
    }

    /// Every text field `item` holds, changed one at a time, must change what
    /// `read` reports. A field is a string `@name` in `item`.
    fn assert_every_text_counts(
        item: &serde_json::Value,
        read: impl Fn(serde_json::Value) -> (u64, Option<u64>),
    ) {
        let spelled = item.to_string();
        let names: Vec<&str> = spelled
            .split("\"@")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect();
        assert!(!names.is_empty(), "no text field in {item}");
        let fill = |long: &str| {
            let filled = names.iter().fold(spelled.clone(), |body, name| {
                let text = if *name == long {
                    "a much longer text than before"
                } else {
                    "text"
                };
                body.replace(&format!("\"@{name}\""), &format!("\"{text}\""))
            });
            read(serde_json::from_str(&filled).expect("still JSON"))
        };
        let (tokens, digest) = fill("");
        for name in &names {
            let (more, other) = fill(name);
            assert!(more > tokens, "{name} adds no tokens in {item}");
            if digest.is_some() {
                assert_ne!(other, digest, "{name} is not in the digest of {item}");
            }
        }
    }

    fn only_result(found: &TurnFeatures) -> (u64, Option<u64>) {
        assert_eq!(found.new_tool_results.len(), 1);
        let result = &found.new_tool_results[0];
        assert_eq!(found.context.tool_result, result.tokens);
        (result.tokens, Some(result.digest))
    }

    #[test]
    fn an_event_stream_in_a_tool_output_is_text_though_it_starts_like_a_data_uri() {
        let found = features(
            json!({"input": [{"type": "shell_call_output", "call_id": "c", "output": [
                {"stdout": "data: {\"delta\":1}", "stderr": ""},
            ]}]}),
            Dialect::OpenAiResponses,
        );
        assert!(found.context.tool_result > 0);
    }

    #[test]
    fn every_text_in_a_responses_output_item_counts() {
        for item in [
            json!({"type": "function_call_output", "output": "@output"}),
            json!({"type": "function_call_output", "output": [
                {"type": "input_text", "text": "@text"},
                {"type": "input_file", "filename": "@filename", "file_id": "f1"},
            ]}),
            json!({"type": "custom_tool_call_output", "output": "@output"}),
            json!({"type": "local_shell_call_output", "id": "l1", "output": "@output"}),
            json!({"type": "shell_call_output", "output": [
                {"stdout": "@out", "stderr": "@err", "outcome": {"type": "timeout"}},
                {"stdout": "@out2", "stderr": "@err2", "outcome": {"type": "exit", "exit_code": 1}},
            ]}),
            json!({"type": "apply_patch_call_output", "status": "failed", "output": "@output"}),
            json!({"type": "computer_call_output",
                   "output": {"type": "computer_screenshot", "file_id": "f1"},
                   "acknowledged_safety_checks": [{"id": "s1", "message": "@message"}]}),
            json!({"type": "clock_call_output", "output": "@output"}),
            json!({"type": "video_read_call_output", "output": "@error"}),
            json!({"type": "program_output", "result": "@result"}),
            json!({"type": "tool_search_output", "tools": [
                {"type": "function", "name": "@name", "description": "@description",
                 "parameters": {"properties": {"p": {"description": "@parameter"}}}},
            ]}),
            // A shape no version knows yet.
            json!({"type": "future_call_output", "output": {"report": {"lines": ["@a", "@b"]}},
                   "notes": "@notes"}),
        ] {
            assert_every_text_counts(&item, |mut item| {
                item["call_id"] = json!("c1");
                only_result(&features(
                    json!({"input": [item]}),
                    Dialect::OpenAiResponses,
                ))
            });
        }
    }

    #[test]
    fn every_text_in_a_provider_run_responses_item_counts_as_context() {
        for item in [
            json!({"type": "file_search_call", "queries": ["@query"],
                   "results": [{"filename": "@filename", "text": "@text", "file_id": "f1"}]}),
            json!({"type": "web_search_call", "action": {"type": "search", "query": "@query"},
                   "results": [{"type": "text_result", "snippet": "@snippet", "title": "@title"}]}),
            json!({"type": "code_interpreter_call", "code": "@code",
                   "outputs": [{"type": "logs", "logs": "@logs"}]}),
            json!({"type": "mcp_call", "name": "@name", "arguments": "@arguments", "output": "@output"}),
            json!({"type": "mcp_call", "name": "n", "arguments": "{}",
                   "error": {"type": "http_error", "code": 500, "message": "@message"}}),
            json!({"type": "mcp_list_tools", "tools": [{"name": "@name", "description": "@text"}]}),
            json!({"type": "mcp_approval_response", "approve": false, "reason": "@reason"}),
            json!({"type": "program", "code": "@code"}),
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "@summary"}],
                   "content": [{"type": "reasoning_text", "text": "@content"}]}),
            json!({"type": "future_item", "body": {"prose": "@prose"}}),
        ] {
            assert_every_text_counts(&item, |item| {
                let found = features(json!({"input": [item]}), Dialect::OpenAiResponses);
                let context = found.context;
                let tokens = context.tool_defs
                    + context.text
                    + context.tool_use
                    + context.tool_result
                    + context.thinking;
                (tokens, None)
            });
        }
    }

    #[test]
    fn every_text_in_an_anthropic_tool_result_counts() {
        for content in [
            json!("@content"),
            json!([
                {"type": "text", "text": "@text"},
                {"type": "search_result", "source": "@source", "title": "@title",
                 "content": [{"type": "text", "text": "@found"}]},
                {"type": "document", "title": "@name", "context": "@context",
                 "source": {"type": "text", "media_type": "text/plain", "data": "@data"}},
                {"type": "document", "source": {"type": "content", "content": "@inner"}},
                {"type": "tool_reference", "tool_name": "@tool"},
            ]),
        ] {
            assert_every_text_counts(&content, |content| {
                only_result(&features(
                    json!({"messages": [
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read"}]},
                        {"role": "user", "content": [
                            7, {"type": "tool_result", "tool_use_id": "t1", "content": content},
                        ]},
                    ]}),
                    Dialect::AnthropicMessages,
                ))
            });
        }
        for block in [
            json!({"type": "web_search_tool_result", "content": [
                {"type": "web_search_result", "title": "@title", "url": "@url", "encrypted_content": "x"}]}),
            json!({"type": "web_fetch_tool_result", "content": {"type": "web_fetch_result", "url": "@url",
                "content": {"type": "document", "source": {"type": "text", "data": "@data"}}}}),
            json!({"type": "code_execution_tool_result", "content": {
                "type": "code_execution_result", "stdout": "@out", "stderr": "@err", "content": []}}),
            json!({"type": "bash_code_execution_tool_result", "content": {
                "type": "bash_code_execution_result", "stdout": "@out", "stderr": "@err"}}),
            json!({"type": "text_editor_code_execution_tool_result", "content": {
                "type": "text_editor_code_execution_str_replace_result", "lines": ["@line"]}}),
            json!({"type": "tool_search_tool_result", "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [{"type": "tool_reference", "tool_name": "@tool"}]}}),
            json!({"type": "advisor_tool_result", "content": {"type": "advisor_result", "text": "@text"}}),
            json!({"type": "mcp_tool_result", "content": [{"type": "text", "text": "@text"}]}),
        ] {
            assert_every_text_counts(&block, |block| {
                let found = features(
                    json!({"messages": [{"role": "assistant", "content": [block]}]}),
                    Dialect::AnthropicMessages,
                );
                (found.context.tool_result, None)
            });
        }
    }

    #[test]
    fn every_text_in_a_chat_tool_message_and_custom_call_counts() {
        for content in [
            json!("@content"),
            json!([{"type": "text", "text": "@a"}, {"note": "@b"}]),
        ] {
            assert_every_text_counts(&content, |content| {
                only_result(&features(
                    json!({"messages": [
                        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "f"}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": content},
                    ]}),
                    Dialect::OpenAiChat,
                ))
            });
        }
        let call =
            json!({"id": "c1", "type": "custom", "custom": {"name": "@name", "input": "@input"}});
        assert_every_text_counts(&call, |call| {
            let found = features(
                json!({"messages": [{"role": "assistant", "tool_calls": [call]}]}),
                Dialect::OpenAiChat,
            );
            assert_eq!(found.tool_calls, 1);
            (found.context.tool_use, None)
        });
    }

    #[test]
    fn media_in_a_tool_result_is_counted_and_its_bytes_are_not_text() {
        let bytes = "A".repeat(4_000);
        let uri = format!("data:image/png;base64,{bytes}");
        for (output, media) in [
            (json!({"type": "computer_screenshot", "image_url": uri}), 1),
            (json!([{"type": "input_image", "image_url": uri}]), 1),
            (json!([{"type": "input_file", "file_data": bytes}]), 1),
            (json!([{"type": "input_audio", "audio_url": uri}]), 1),
            (
                json!([{"type": "image", "data": bytes, "mimeType": "image/png"}]),
                1,
            ),
            (
                json!([{"type": "image", "source": {"type": "base64", "data": bytes}}]),
                1,
            ),
            (
                json!([{"type": "document", "source": {"type": "file", "file_id": "f"}}]),
                1,
            ),
            (
                json!({"frames": [{"image_url": uri}, {"image_url": uri}], "audio": {"audio_url": uri}}),
                3,
            ),
            (json!({"unknown_picture": uri}), 0),
        ] {
            let found = features(
                json!({"input": [{"type": "function_call_output", "call_id": "c", "output": output}]}),
                Dialect::OpenAiResponses,
            );
            assert_eq!(found.context.media_blocks, media, "{output}");
            assert_eq!(found.context.tool_result, 0, "{output}");
        }
        for key in ["result", "image_data"] {
            let generated = features(
                json!({"input": [{"type": "image_generation_call", "id": "i", key: bytes}]}),
                Dialect::OpenAiResponses,
            );
            assert_eq!(generated.context.media_blocks, 1, "{key}");
            assert_eq!(generated.context.tool_result, 0, "{key}");
            assert_eq!(generated.context.tool_use, 0, "{key}");
        }
    }

    #[test]
    fn a_printed_data_uri_and_the_text_after_one_are_text() {
        let read = |field: &str, text: &str| {
            only_result(&features(
                json!({"input": [{"type": "shell_call_output", "call_id": "c", "output": [{field: text}]}]}),
                Dialect::OpenAiResponses,
            ))
        };
        let uri = "data:image/png;base64,AAAA";
        for field in ["stdout", "stderr", "logs"] {
            assert!(read(field, uri).0 > 0, "{field}");
        }
        let (one, two) = (format!("{uri}\nsaved"), format!("{uri}\nfailed: disk full"));
        assert_ne!(read("stdout", &one), read("stdout", &two));
        assert_ne!(read("unknown", &one), read("unknown", &two));
    }

    #[test]
    fn a_tool_output_nested_past_the_limit_is_still_compared() {
        let read = |text: &str| {
            let nested = format!(r#"{}"{text}"{}"#, "[".repeat(5_000), "]".repeat(5_000));
            let body = format!(
                r#"{{"input":[{{"type":"future_call_output","call_id":"c","output":{nested}}}]}}"#
            );
            only_result(&extract(body.as_bytes(), Dialect::OpenAiResponses).expect("body parses"))
        };
        assert_ne!(read("one").1, read("two").1);
    }

    #[test]
    fn moving_a_cache_breakpoint_or_wrapping_a_string_leaves_a_result_unchanged() {
        let read = |content: serde_json::Value| {
            only_result(&features(
                json!({"messages": [
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read"}]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": content}]},
                ]}),
                Dialect::AnthropicMessages,
            ))
        };
        let plain = read(json!("a line"));
        assert_eq!(read(json!([{"type": "text", "text": "a line"}])), plain);
        assert_eq!(
            read(
                json!([{"type": "text", "text": "a line", "cache_control": {"type": "ephemeral"}}])
            ),
            plain
        );
    }
}
