//! CodeCompressor — Rust port of `headroom.transforms.code_compressor`.
//!
//! AST-preserving compression for source code. Unlike the ML Kompress
//! engine or the deterministic structural compressors (Log/Search/Diff),
//! this parses code into a tree-sitter AST and selectively compresses
//! function bodies while preserving imports, signatures, type definitions,
//! decorators, and top-level code. The output is guaranteed to be
//! syntactically valid (re-parsed; on ERROR/MISSING it returns the
//! original).
//!
//! # Grammar-version parity (the make-or-break invariant)
//!
//! The Python reference parses with `tree_sitter_language_pack`'s bundled
//! grammars; this port uses the per-language `tree-sitter-<lang>` crates.
//! Byte-parity requires node-for-node identical ASTs (same node `kind`
//! strings, same tree shape, same `start_point`/`end_point` rows). The
//! Cargo pins (`tree-sitter-python = "=0.25.0"`, …) match the exact PyPI
//! wheel versions the fixtures were recorded against; a canary over 9
//! samples × 8 languages confirmed 100% identical node-type + line-span
//! trees. See `crates/headroom-core/Cargo.toml` for the full pin table.
//!
//! # Parity scope
//!
//! All slicing that the Python reference does by *byte offset into a `str`*
//! (`code[node.start_byte:node.end_byte]`) is reproduced here as correct
//! UTF-8 byte slicing (`&code[start..end]`). For ASCII inputs these are
//! identical; for non-ASCII identifiers/strings the Python path is latently
//! buggy (slices a `str` by byte index) and the two diverge. Parity
//! fixtures are therefore ASCII; non-ASCII is out of parity scope, exactly
//! as the line-based body slicing (which both sides do by row, and which is
//! always correct) sidesteps the issue for the main compression path.
//!
//! # CCR
//!
//! Like the other engines, the Rust port returns the compressed string
//! only. The Python inline `# [N tokens compressed... hash=]` marker is
//! intentionally not reproduced; live-zone CCR uses the `<<ccr:>>`
//! convention via the dispatcher. Parity fixtures are recorded with
//! `enable_ccr=False` so the output is deterministic and store-independent.

use std::collections::{BTreeSet, HashMap};

use tree_sitter::{Language, Node, Parser, Tree};

// ─── Enums ──────────────────────────────────────────────────────────────

/// Supported programming languages. `value()` matches the Python
/// `CodeLanguage` enum `.value` strings (used in the serialized result).
///
/// `Perl`, `Csharp`, `Php` and `Bash` are recognized (detection, hints) but
/// have no grammar in this port: Perl and Bash are returned unchanged exactly
/// as the Python reference does, and C#/PHP fall back to passthrough because
/// their tree-sitter grammars are not linked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodeLanguage {
    Python,
    Javascript,
    Typescript,
    Go,
    Rust,
    Java,
    C,
    Cpp,
    Perl,
    Csharp,
    Php,
    Bash,
    Unknown,
}

impl CodeLanguage {
    pub fn value(self) -> &'static str {
        match self {
            CodeLanguage::Python => "python",
            CodeLanguage::Javascript => "javascript",
            CodeLanguage::Typescript => "typescript",
            CodeLanguage::Go => "go",
            CodeLanguage::Rust => "rust",
            CodeLanguage::Java => "java",
            CodeLanguage::C => "c",
            CodeLanguage::Cpp => "cpp",
            CodeLanguage::Perl => "perl",
            CodeLanguage::Csharp => "csharp",
            CodeLanguage::Php => "php",
            CodeLanguage::Bash => "bash",
            CodeLanguage::Unknown => "unknown",
        }
    }

    /// Parse from a canonical lowercase language name (the `value()`
    /// strings). `None` for anything else; see [`coerce_language`] for
    /// aliases and fence tags.
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "python" => CodeLanguage::Python,
            "javascript" => CodeLanguage::Javascript,
            "typescript" => CodeLanguage::Typescript,
            "go" => CodeLanguage::Go,
            "rust" => CodeLanguage::Rust,
            "java" => CodeLanguage::Java,
            "c" => CodeLanguage::C,
            "cpp" => CodeLanguage::Cpp,
            "perl" => CodeLanguage::Perl,
            "csharp" => CodeLanguage::Csharp,
            "php" => CodeLanguage::Php,
            "bash" => CodeLanguage::Bash,
            "unknown" => CodeLanguage::Unknown,
            _ => return None,
        })
    }

    /// The tree-sitter grammar for this language, or `None` when this port
    /// links no grammar for it.
    fn grammar(self) -> Option<Language> {
        Some(match self {
            CodeLanguage::Python => tree_sitter_python::LANGUAGE.into(),
            CodeLanguage::Javascript => tree_sitter_javascript::LANGUAGE.into(),
            CodeLanguage::Typescript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            CodeLanguage::Go => tree_sitter_go::LANGUAGE.into(),
            CodeLanguage::Rust => tree_sitter_rust::LANGUAGE.into(),
            CodeLanguage::Java => tree_sitter_java::LANGUAGE.into(),
            CodeLanguage::C => tree_sitter_c::LANGUAGE.into(),
            CodeLanguage::Cpp => tree_sitter_cpp::LANGUAGE.into(),
            CodeLanguage::Perl
            | CodeLanguage::Csharp
            | CodeLanguage::Php
            | CodeLanguage::Bash
            | CodeLanguage::Unknown => return None,
        })
    }
}

/// Map a language hint or markdown fence tag to a [`CodeLanguage`].
/// Mirrors Python `coerce_language`: canonical names and common aliases
/// (`js`/`ts`/`py`/`sh`...) map to their language; anything else is
/// `Unknown`, so the caller falls back to content detection.
pub fn coerce_language(value: &str) -> CodeLanguage {
    let key = value.trim().to_lowercase();
    if let Some(lang) = CodeLanguage::from_name(&key) {
        return lang;
    }
    match key.as_str() {
        "js" | "jsx" | "mjs" | "cjs" | "node" => CodeLanguage::Javascript,
        "ts" | "tsx" => CodeLanguage::Typescript,
        "py" | "python3" => CodeLanguage::Python,
        "golang" => CodeLanguage::Go,
        "rs" => CodeLanguage::Rust,
        "c++" | "cxx" | "cc" | "hpp" => CodeLanguage::Cpp,
        "pl" => CodeLanguage::Perl,
        "phtml" | "php5" | "php7" | "php8" => CodeLanguage::Php,
        "shell" | "sh" | "zsh" | "shellscript" => CodeLanguage::Bash,
        _ => CodeLanguage::Unknown,
    }
}

/// How to handle Python docstrings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocstringMode {
    Full,
    FirstLine,
    Remove,
    /// Alias for `Remove` (deprecated).
    None,
}

impl DocstringMode {
    pub fn value(self) -> &'static str {
        match self {
            DocstringMode::Full => "full",
            DocstringMode::FirstLine => "first_line",
            DocstringMode::Remove => "remove",
            DocstringMode::None => "none",
        }
    }

    pub fn from_value(s: &str) -> Option<Self> {
        Some(match s {
            "full" => DocstringMode::Full,
            "first_line" => DocstringMode::FirstLine,
            "remove" => DocstringMode::Remove,
            "none" => DocstringMode::None,
            _ => return None,
        })
    }
}

// ─── Language config ────────────────────────────────────────────────────

/// Data-driven AST node-type tables + syntactic conventions for one
/// language. Mirrors the Python `LangConfig` frozen dataclass.
struct LangConfig {
    import_nodes: &'static [&'static str],
    function_nodes: &'static [&'static str],
    class_nodes: &'static [&'static str],
    type_nodes: &'static [&'static str],
    body_node_types: &'static [&'static str],
    decorator_node: Option<&'static str>,
    comment_prefix: &'static str,
    uses_colon_after_signature: bool,
    package_node: Option<&'static str>,
    /// Node types that hold class/impl members when they differ from a
    /// function body's block (`class_body`, `declaration_list`, ...). Empty
    /// means "same as `body_node_types`".
    class_body_node_types: &'static [&'static str],
}

impl LangConfig {
    fn is_import(&self, k: &str) -> bool {
        self.import_nodes.contains(&k)
    }
    fn is_function(&self, k: &str) -> bool {
        self.function_nodes.contains(&k)
    }
    fn is_class(&self, k: &str) -> bool {
        self.class_nodes.contains(&k)
    }
    fn is_type(&self, k: &str) -> bool {
        self.type_nodes.contains(&k)
    }
    fn is_body(&self, k: &str) -> bool {
        self.body_node_types.contains(&k)
    }
    fn is_class_body(&self, k: &str) -> bool {
        if self.class_body_node_types.is_empty() {
            self.is_body(k)
        } else {
            self.class_body_node_types.contains(&k)
        }
    }
}

/// Returns the `LangConfig` for a language, or `None` for `Unknown`
/// (mirrors `_LANG_CONFIGS.get(language)`).
fn lang_config(language: CodeLanguage) -> Option<LangConfig> {
    Some(match language {
        CodeLanguage::Python => LangConfig {
            import_nodes: &[
                "future_import_statement",
                "import_statement",
                "import_from_statement",
            ],
            function_nodes: &["function_definition"],
            class_nodes: &["class_definition"],
            type_nodes: &["type_alias_statement"],
            body_node_types: &["block"],
            decorator_node: Some("decorated_definition"),
            comment_prefix: "#",
            uses_colon_after_signature: true,
            package_node: None,
            class_body_node_types: &[],
        },
        CodeLanguage::Javascript => LangConfig {
            import_nodes: &["import_statement", "import_declaration"],
            function_nodes: &["function_declaration", "method_definition"],
            class_nodes: &["class_declaration"],
            type_nodes: &[],
            body_node_types: &["statement_block"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: None,
            class_body_node_types: &["class_body"],
        },
        CodeLanguage::Typescript => LangConfig {
            import_nodes: &["import_statement", "import_declaration"],
            function_nodes: &["function_declaration", "method_definition"],
            class_nodes: &["class_declaration"],
            type_nodes: &["interface_declaration", "type_alias_declaration"],
            body_node_types: &["statement_block"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: None,
            class_body_node_types: &["class_body"],
        },
        CodeLanguage::Go => LangConfig {
            import_nodes: &["import_declaration"],
            function_nodes: &["function_declaration", "method_declaration"],
            class_nodes: &[],
            type_nodes: &["type_declaration"],
            body_node_types: &["block"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: Some("package_clause"),
            class_body_node_types: &[],
        },
        CodeLanguage::Rust => LangConfig {
            import_nodes: &["use_declaration"],
            function_nodes: &["function_item"],
            class_nodes: &["impl_item"],
            type_nodes: &["struct_item", "enum_item", "type_item", "trait_item"],
            body_node_types: &["block"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: None,
            class_body_node_types: &["declaration_list"],
        },
        CodeLanguage::Java => LangConfig {
            import_nodes: &["import_declaration"],
            function_nodes: &["method_declaration", "constructor_declaration"],
            class_nodes: &["class_declaration", "interface_declaration"],
            type_nodes: &["enum_declaration"],
            body_node_types: &["block"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: Some("package_declaration"),
            class_body_node_types: &["class_body"],
        },
        CodeLanguage::C => LangConfig {
            import_nodes: &["preproc_include"],
            function_nodes: &["function_definition"],
            class_nodes: &[],
            type_nodes: &["struct_specifier", "enum_specifier", "type_definition"],
            body_node_types: &["compound_statement"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: None,
            class_body_node_types: &[],
        },
        CodeLanguage::Cpp => LangConfig {
            import_nodes: &["preproc_include"],
            function_nodes: &["function_definition"],
            class_nodes: &["class_specifier"],
            type_nodes: &["struct_specifier", "enum_specifier", "type_definition"],
            body_node_types: &["compound_statement"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: None,
            class_body_node_types: &["field_declaration_list"],
        },
        CodeLanguage::Perl
        | CodeLanguage::Csharp
        | CodeLanguage::Php
        | CodeLanguage::Bash
        | CodeLanguage::Unknown => return None,
    })
}

// ─── Config ─────────────────────────────────────────────────────────────

/// Configuration for code-aware compression. Field defaults match the
/// Python `CodeCompressorConfig` dataclass. The `preserve_*` and
/// `compress_comments` flags are vestigial in the reference (the extractor
/// always preserves structure regardless), kept here for fidelity.
#[derive(Debug, Clone)]
pub struct CodeCompressorConfig {
    pub preserve_imports: bool,
    pub preserve_signatures: bool,
    pub preserve_type_annotations: bool,
    pub preserve_decorators: bool,
    pub docstring_mode: DocstringMode,
    pub target_compression_rate: f64,
    pub max_body_lines: i64,
    pub compress_comments: bool,
    pub min_tokens_for_compression: i64,
    pub language_hint: Option<String>,
    pub fallback_to_kompress: bool,
    pub semantic_analysis: bool,
    pub enable_ccr: bool,
    pub ccr_ttl: i64,
}

impl Default for CodeCompressorConfig {
    fn default() -> Self {
        Self {
            preserve_imports: true,
            preserve_signatures: true,
            preserve_type_annotations: true,
            preserve_decorators: true,
            docstring_mode: DocstringMode::FirstLine,
            target_compression_rate: 0.2,
            max_body_lines: 5,
            compress_comments: true,
            min_tokens_for_compression: 100,
            language_hint: None,
            fallback_to_kompress: true,
            semantic_analysis: true,
            enable_ccr: true,
            ccr_ttl: 300,
        }
    }
}

// ─── Result ─────────────────────────────────────────────────────────────

/// Result of code-aware compression. Field set + serialization mirror the
/// Python `CodeCompressionResult` dataclass (via `asdict`); the `@property`
/// derivatives (`tokens_saved`, `savings_percentage`, `summary`) are not
/// serialized and live as methods here.
#[derive(Debug, Clone, PartialEq)]
pub struct CodeCompressionResult {
    pub compressed: String,
    pub original: String,
    pub original_tokens: i64,
    pub compressed_tokens: i64,
    pub compression_ratio: f64,
    pub language: CodeLanguage,
    pub language_confidence: f64,
    pub preserved_imports: i64,
    pub preserved_signatures: i64,
    pub compressed_bodies: i64,
    pub syntax_valid: bool,
    pub cache_key: Option<String>,
    /// Short-name → score (round-3), insertion order is irrelevant to the
    /// serialized object (compared as a map).
    pub symbol_scores: Vec<(String, f64)>,
}

impl CodeCompressionResult {
    pub fn tokens_saved(&self) -> i64 {
        (self.original_tokens - self.compressed_tokens).max(0)
    }

    pub fn savings_percentage(&self) -> f64 {
        if self.original_tokens == 0 {
            0.0
        } else {
            (self.tokens_saved() as f64 / self.original_tokens as f64) * 100.0
        }
    }
}

// ─── Extracted structure ────────────────────────────────────────────────

/// `(compressed, structure, symbol_scores)` — the result of an AST pass.
type AstCompression = (String, CodeStructure, Vec<(String, f64)>);

#[derive(Default)]
struct CodeStructure {
    /// Uncaptured top-level nodes that precede the first captured one
    /// (license banners, module comments): emitted first, in place.
    header_code: Vec<String>,
    imports: Vec<String>,
    type_definitions: Vec<String>,
    class_definitions: Vec<String>,
    function_signatures: Vec<String>,
    /// (signature, body, line) — never populated by the current paths, so
    /// `compressed_bodies` is always 0 (mirrors the reference).
    function_bodies: Vec<(String, String, i64)>,
    top_level_code: Vec<String>,
    other: Vec<String>,
    /// Set when the fixed assembly order (declarations before top-level
    /// code) would move a Python definition across executable code.
    reorder_unsafe: bool,
}

// ─── Symbol analysis ────────────────────────────────────────────────────

#[derive(Default)]
struct SymbolAnalysis {
    /// qname → normalized score (round-3), insertion order preserved.
    scores: Vec<(String, f64)>,
    /// qname → set of short names it calls, insertion order preserved
    /// (matters for `make_omitted_comment` first-match selection).
    calls: Vec<(String, BTreeSet<String>)>,
    /// qname → short name.
    bare_names: HashMap<String, String>,
    /// qname → body line count.
    body_line_counts: HashMap<String, i64>,
}

impl SymbolAnalysis {
    fn calls_of(&self, qname: &str) -> Option<&BTreeSet<String>> {
        self.calls.iter().find(|(k, _)| k == qname).map(|(_, v)| v)
    }
}

// ─── Module helpers (stateless) ─────────────────────────────────────────

/// `code[node.start_byte:node.end_byte]` — correct UTF-8 byte slice.
fn node_text<'a>(node: Node, code: &'a str) -> &'a str {
    &code[node.start_byte()..node.end_byte()]
}

/// First child whose kind is a name token; returns its (real) text. Mirrors
/// `_get_definition_name`.
fn get_definition_name(node: Node, code: &str) -> Option<String> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        let k = child.kind();
        if k == "identifier" || k == "name" || k == "type_identifier" || k == "property_identifier"
        {
            return Some(node_text(child, code).to_string());
        }
    }
    None
}

/// Tokenize a relevance query for symbol-name matching (CJK-aware).
/// Mirrors `_query_context_tokens`: returns (word set, lowercased query,
/// has_cjk). Symbol names are ASCII identifiers; CJK relevance queries have
/// no spaces and use CJK/full-width punctuation, so an ASCII-only delimiter
/// class would collapse the whole query into one blob and never isolate an
/// ASCII name the user asked to keep. CJK/full-width punctuation and the
/// ideographic space are therefore delimiters too.
fn query_context_tokens(context: &str) -> (BTreeSet<String>, String, bool) {
    if context.is_empty() {
        return (BTreeSet::new(), String::new(), false);
    }
    static DELIMS: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let delims = DELIMS.get_or_init(|| {
        // Same class as Python `_CONTEXT_DELIMS`.
        regex::Regex::new(r#"[\s,;:.()\[\]{}"'，、；：。．！？（）【】「」『』《》〈〉·…—　]+"#)
            .unwrap()
    });
    static CJK: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let cjk = CJK.get_or_init(|| {
        // Same class as Python `_CJK_CHARS`:
        // U+3000-U+9FFF, U+AC00-U+D7AF (Hangul), U+FF00-U+FFEF (full-width).
        regex::Regex::new(r"[\u{3000}-\u{9FFF}\u{AC00}-\u{D7AF}\u{FF00}-\u{FFEF}]").unwrap()
    });
    let lowered = context.to_lowercase();
    let words: BTreeSet<String> = delims
        .split(&lowered)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    let has_cjk = cjk.is_match(&lowered);
    (words, lowered, has_cjk)
}

/// Whether the relevance query names this symbol. Mirrors `_symbol_in_context`:
/// exact token match, or a substring fallback gated by len>3 (in characters,
/// like Python's `len`) for ASCII queries but relaxed for CJK queries — a
/// short ASCII name glued to CJK has no delimiter to isolate it, so the
/// exact match can't fire and the guard would wrongly drop it.
fn symbol_in_context(
    name_lower: &str,
    words: &BTreeSet<String>,
    context_lower: &str,
    has_cjk: bool,
) -> bool {
    if words.is_empty() || name_lower.is_empty() {
        return false;
    }
    if words.contains(name_lower) {
        return true;
    }
    context_lower.contains(name_lower) && (name_lower.chars().count() > 3 || has_cjk)
}

fn is_public_symbol(name: &str, language: CodeLanguage) -> bool {
    if name.is_empty() {
        return false;
    }
    if language == CodeLanguage::Go {
        return name.chars().next().is_some_and(|c| c.is_uppercase());
    }
    !name.starts_with('_')
}

/// Look up the allocated body-line limit for a function. `max_body_lines`
/// always acts as a hard cap. Mirrors `_get_body_limit`.
fn get_body_limit(
    func_name: Option<&str>,
    body_limits: &HashMap<String, i64>,
    max_body_lines: i64,
) -> i64 {
    if let Some(name) = func_name {
        if !body_limits.is_empty() {
            if let Some(&v) = body_limits.get(name) {
                return v.min(max_body_lines);
            }
        }
    }
    max_body_lines
}

/// Detect the indentation used in a list of code lines. Mirrors `_detect_indent`.
fn detect_indent(lines: &[&str]) -> String {
    for line in lines {
        if !line.trim().is_empty() {
            return leading_ws(line).to_string();
        }
    }
    "    ".to_string()
}

/// Leading-whitespace prefix of a line (`line[:len-len(lstrip)]`).
fn leading_ws(line: &str) -> &str {
    &line[..line.len() - line.trim_start().len()]
}

/// Build the omitted-body comment with call info. Mirrors `_make_omitted_comment`.
fn make_omitted_comment(
    func_name: Option<&str>,
    omitted_count: i64,
    indent: &str,
    comment_prefix: &str,
    analysis: &SymbolAnalysis,
) -> String {
    let mut calls_info = String::new();
    if let Some(func_name) = func_name {
        // Candidate keys: the bare name first, then every qname ending in
        // `.func_name` (insertion order). Pick the first present in `calls`.
        let suffix = format!(".{func_name}");
        let mut candidates: Vec<&str> = vec![func_name];
        for (k, _) in &analysis.calls {
            if k.ends_with(&suffix) {
                candidates.push(k.as_str());
            }
        }
        for key in candidates {
            if let Some(called) = analysis.calls_of(key) {
                if !called.is_empty() {
                    // BTreeSet iterates sorted == Python sorted(called).
                    let sorted_calls: Vec<&str> =
                        called.iter().take(5).map(|s| s.as_str()).collect();
                    calls_info = format!("; calls: {}", sorted_calls.join(", "));
                    if called.len() > 5 {
                        calls_info.push_str(&format!(" +{} more", called.len() - 5));
                    }
                }
                break;
            }
        }
    }
    format!("{indent}{comment_prefix} [{omitted_count} lines omitted{calls_info}]")
}

/// Count ERROR + MISSING nodes (recursive). Mirrors `_count_error_nodes`.
fn count_error_nodes(node: Node) -> i64 {
    let mut count = 0;
    if node.kind() == "ERROR" || node.is_missing() {
        count += 1;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        count += count_error_nodes(child);
    }
    count
}

/// True if the tree contains an ERROR or MISSING node. Mirrors `_has_syntax_issues`.
fn has_syntax_issues(node: Node) -> bool {
    if node.kind() == "ERROR" || node.is_missing() {
        return true;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if has_syntax_issues(child) {
            return true;
        }
    }
    false
}

/// CPython `round(x)` (ndigits=None): nearest int, ties to even.
fn py_round_int(x: f64) -> i64 {
    let r = x.round(); // half away from zero == C round()
    if (x - r).abs() == 0.5 {
        // Halfway case: round to even.
        (2.0 * (x / 2.0).round()) as i64
    } else {
        r as i64
    }
}

/// CPython `round(x, 3)`: correctly-rounded to 3 decimals, ties to even.
/// Rust's `{:.3}` formatter is correctly rounded half-to-even, so format +
/// re-parse yields the same f64 CPython's dtoa-based rounding produces.
fn py_round3(x: f64) -> f64 {
    format!("{x:.3}").parse::<f64>().unwrap()
}

/// `len(text) // 4` over Unicode code points, min 1. Mirrors
/// `_estimate_tokens` with `tokenizer=None`.
fn estimate_tokens(text: &str) -> i64 {
    ((text.chars().count() / 4).max(1)) as i64
}

/// Parse `code` with the grammar for `language`. `None` for `Unknown` or on
/// parse failure.
fn parse_code(code: &str, language: CodeLanguage) -> Option<Tree> {
    let grammar = language.grammar()?;
    let mut parser = Parser::new();
    parser.set_language(&grammar).ok()?;
    parser.parse(code.as_bytes(), None)
}

/// First `n` Unicode code points of `s` (Python `s[:n]` for a `str`).
fn char_prefix(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ─── Language detection ─────────────────────────────────────────────────

mod prefilter {
    use std::sync::OnceLock;

    use regex::Regex;

    use super::CodeLanguage;

    /// (language, patterns) in the Python `_LANGUAGE_PREFILTER` insertion
    /// order — that order is the stable tie-break for detection. Leading
    /// indentation is `[^\S\n]*` (whitespace except newline), as in the
    /// reference, so a line-anchored match never spans blank lines.
    pub fn patterns() -> &'static [(CodeLanguage, Vec<Regex>)] {
        static P: OnceLock<Vec<(CodeLanguage, Vec<Regex>)>> = OnceLock::new();
        P.get_or_init(|| {
            let c = |s: &str| Regex::new(s).unwrap();
            vec![
                (
                    CodeLanguage::Python,
                    vec![
                        c(r"(?m)^[^\S\n]*(def|class|import|from|async def)\s+\w+"),
                        c(r"(?m)^[^\S\n]*@\w+"),
                        c(r#"(?m)^[^\S\n]*""""#),
                        c(r"(?m)^[^\S\n]*if __name__\s*=="),
                    ],
                ),
                (
                    CodeLanguage::Javascript,
                    vec![
                        c(r"(?m)^[^\S\n]*(function|const|let|var|class|export)\s+\w+"),
                        c(r"(?m)^[^\S\n]*async\s+(function|=>)"),
                        c(r"(?m)^[^\S\n]*module\.exports"),
                        c(r#"(?m)^[^\S\n]*(import|export)\s+.*\s+from\s+['"]"#),
                    ],
                ),
                (
                    CodeLanguage::Typescript,
                    vec![
                        c(r"(?m)^[^\S\n]*(interface|type|enum|namespace)\s+\w+"),
                        c(r"(?m):\s*(string|number|boolean|any|void|Promise)\b"),
                    ],
                ),
                (
                    CodeLanguage::Go,
                    vec![
                        c(r"(?m)^[^\S\n]*(func|type|package|import)\s+"),
                        c(r"(?m)^[^\S\n]*func\s+\([^)]+\)\s+\w+"),
                        c(r"(?m)\bstruct\s*\{"),
                    ],
                ),
                (
                    CodeLanguage::Rust,
                    vec![
                        c(r"(?m)^[^\S\n]*(fn|struct|enum|impl|mod|use|pub)\s+"),
                        c(r"(?m)^[^\S\n]*#\["),
                    ],
                ),
                (
                    CodeLanguage::Java,
                    vec![
                        c(r"(?m)^[^\S\n]*(public|private|protected)\s+(class|interface|enum)"),
                        c(r"(?m)^[^\S\n]*package\s+[\w.]+;"),
                    ],
                ),
                (
                    CodeLanguage::C,
                    vec![
                        c(r#"(?m)^[^\S\n]*#include\s*[<"]"#),
                        c(r"(?m)^[^\S\n]*(int|void|char|float|double)\s+\w+\s*\("),
                        c(r"(?m)^[^\S\n]*typedef\s+"),
                    ],
                ),
                (
                    CodeLanguage::Cpp,
                    vec![
                        c(r#"(?m)^[^\S\n]*#include\s*[<"]"#),
                        c(r"(?m)\bnamespace\s+\w+"),
                        c(r"(?m)::\w+"),
                    ],
                ),
                (
                    CodeLanguage::Perl,
                    vec![
                        c(r"(?m)^[^\S\n]*(sub|package|use|require)\s+[\w:]+"),
                        c(r"(?m)^[^\S\n]*(my|our|local)\s+[\$@%]"),
                        c(r"(?m)[\$@%]\w+"),
                    ],
                ),
                (
                    CodeLanguage::Csharp,
                    vec![
                        c(r"(?m)^[^\S\n]*using\s+[\w.]+\s*;"),
                        c(r"(?m)^[^\S\n]*namespace\s+[\w.]+"),
                        c(concat!(
                            r"(?m)^[^\S\n]*(public|private|protected|internal|sealed|static|abstract|partial)\s+",
                            r"(class|struct|record|interface|enum)\b"
                        )),
                        c(r"(?m)\bget;\s*set;"),
                    ],
                ),
                (
                    CodeLanguage::Php,
                    vec![
                        c(r"<\?php\b"),
                        c(r"(?m)^[^\S\n]*namespace\s+[\w\\]+\s*;"),
                        c(r"(?m)^[^\S\n]*use\s+[\w\\]+(\s+as\s+\w+)?\s*;"),
                        c(concat!(
                            r"(?m)^[^\S\n]*(?:(public|private|protected|static|abstract|final)[^\S\n]*)?",
                            r"function\s+\w+\s*\("
                        )),
                        c(r"(?m)\$this->|->\w+\s*\("),
                    ],
                ),
                (
                    CodeLanguage::Bash,
                    vec![
                        c(r"(?m)^[^\S\n]*#!.*\b(?:bash|sh|zsh)\b"),
                        c(r"(?m)^[^\S\n]*(?:if|then|elif|else|fi|for|while|until|do|done|case|esac|select)\b"),
                        c(r"(?m)^[^\S\n]*(?:export|source|shopt|declare|local|alias|set|readonly|typeset)\b"),
                        c(r"(?m)\[\[.*\]\]|\$\{[^}]+\}|\$\([^)]+\)"),
                    ],
                ),
            ]
        })
    }
}

/// A recognized language without a linked grammar whose marker settles the
/// question: a `<?php` open tag, a C# `using X;` directive or auto-property
/// (`get; set;`), or a bash/sh/zsh shebang.
fn unambiguous_unlinked_language(
    sample: &str,
    candidates: &[(CodeLanguage, i64)],
) -> Option<CodeLanguage> {
    let pattern = |lang: CodeLanguage, i: usize| {
        prefilter::patterns()
            .iter()
            .find(|(l, _)| *l == lang)
            .map(|(_, p)| &p[i])
            .expect("prefilter table covers every unlinked language")
    };
    let has = |lang: CodeLanguage| candidates.iter().any(|(l, s)| *l == lang && *s > 0);
    if has(CodeLanguage::Php) && sample.contains("<?php") {
        return Some(CodeLanguage::Php);
    }
    if has(CodeLanguage::Csharp)
        && (pattern(CodeLanguage::Csharp, 0).is_match(sample)
            || pattern(CodeLanguage::Csharp, 3).is_match(sample))
    {
        return Some(CodeLanguage::Csharp);
    }
    if has(CodeLanguage::Bash) && pattern(CodeLanguage::Bash, 0).is_match(sample) {
        return Some(CodeLanguage::Bash);
    }
    None
}

/// Detect the language of `code`. Mirrors `detect_language`: regex prefilter
/// → tree-sitter fewest-errors → regex-only fallback.
pub fn detect_language(code: &str) -> (CodeLanguage, f64) {
    if code.trim().is_empty() {
        return (CodeLanguage::Unknown, 0.0);
    }

    let sample = char_prefix(code, 5000);

    // Phase 1: prefilter scores, in fixed enum order.
    let mut candidates: Vec<(CodeLanguage, i64)> = Vec::new();
    for (lang, pats) in prefilter::patterns() {
        let mut score = 0i64;
        for pat in pats {
            score += pat.find_iter(&sample).count() as i64;
        }
        if score > 0 {
            candidates.push((*lang, score));
        }
    }

    if candidates.is_empty() {
        return (CodeLanguage::Unknown, 0.0);
    }

    // Disambiguation: TS superset of JS; C++ superset of C.
    let get = |cs: &[(CodeLanguage, i64)], l: CodeLanguage| {
        cs.iter().find(|(x, _)| *x == l).map(|(_, s)| *s)
    };
    if let (Some(ts), Some(_js)) = (
        get(&candidates, CodeLanguage::Typescript),
        get(&candidates, CodeLanguage::Javascript),
    ) {
        if ts >= 2 {
            if let Some(e) = candidates
                .iter_mut()
                .find(|(x, _)| *x == CodeLanguage::Javascript)
            {
                e.1 = 0;
            }
        }
    }
    if let (Some(cpp), Some(_c)) = (
        get(&candidates, CodeLanguage::Cpp),
        get(&candidates, CodeLanguage::C),
    ) {
        if cpp >= 2 {
            if let Some(e) = candidates.iter_mut().find(|(x, _)| *x == CodeLanguage::C) {
                e.1 = 0;
            }
        }
    }

    // Disambiguation: PHP's sigil variables overlap Perl's prefilter; an
    // explicit `<?php` open tag is unambiguous.
    if get(&candidates, CodeLanguage::Php).is_some() && sample.contains("<?php") {
        candidates.retain(|(l, _)| *l != CodeLanguage::Perl);
    }

    // Perl dominance guard: Perl is not compressed, so a Perl-looking input
    // is Unknown rather than mis-detected as something that would be.
    if let Some(perl_score) = get(&candidates, CodeLanguage::Perl) {
        let best_non_perl = candidates
            .iter()
            .filter(|(l, _)| *l != CodeLanguage::Perl)
            .map(|(_, s)| *s)
            .max()
            .unwrap_or(0);
        if perl_score > best_non_perl {
            return (CodeLanguage::Unknown, 0.0);
        }
        candidates.retain(|(l, _)| *l != CodeLanguage::Perl);
    }

    // C#, PHP and Bash have no linked grammar, so the parse phase below
    // cannot weigh them and a competing grammar would win instead (PHP read
    // as JavaScript, C# as Java). Where their own marker is unambiguous they
    // win outright, as they do in the reference, whose grammars parse them.
    if let Some(lang) = unambiguous_unlinked_language(&sample, &candidates) {
        return (lang, 1.0);
    }

    // Phase 2: tree-sitter, fewest errors then most top-level children.
    // The remaining grammar-less candidates are skipped, as the reference
    // skips a grammar its parser cannot load.
    let code_bytes_src = char_prefix(code, 10000);
    let mut best_lang = CodeLanguage::Unknown;
    let mut min_errors = i64::MAX;
    let mut best_node_count: i64 = 0;

    // Sort candidates by score desc, stable (preserves enum order on ties).
    let mut sorted_candidates = candidates.clone();
    sorted_candidates.sort_by_key(|&(_, s)| std::cmp::Reverse(s));

    for (lang, _score) in &sorted_candidates {
        if *lang == CodeLanguage::Unknown || get(&candidates, *lang) == Some(0) {
            continue;
        }
        let Some(tree) = parse_code(&code_bytes_src, *lang) else {
            continue;
        };
        let root = tree.root_node();
        let error_count = count_error_nodes(root);
        let node_count = root.child_count() as i64;
        if error_count < min_errors || (error_count == min_errors && node_count > best_node_count) {
            min_errors = error_count;
            best_lang = *lang;
            best_node_count = node_count;
        }
    }

    if best_lang != CodeLanguage::Unknown {
        let total_lines = (code.trim().split('\n').count() as i64).max(1);
        let error_ratio = min_errors as f64 / total_lines as f64;
        // Python: max(0.3, min(1.0, 1.0 - error_ratio)) == clamp(0.3, 1.0).
        let confidence = (1.0 - error_ratio).clamp(0.3, 1.0);
        return (best_lang, confidence);
    }

    // Phase 3: regex-only fallback (first max in insertion order).
    let mut best = candidates[0];
    for &cand in &candidates[1..] {
        if cand.1 > best.1 {
            best = cand;
        }
    }
    if best.1 == 0 {
        return (CodeLanguage::Unknown, 0.0);
    }
    let confidence = (0.3 + best.1 as f64 * 0.1).min(1.0);
    (best.0, confidence)
}

// ─── Syntax breaker ─────────────────────────────────────────────────────

/// Per-language invalid-syntax circuit breaker. Mirrors the Python
/// reference's process-wide breaker: when 10 of a language's last 20
/// compressions produced output that failed validation (and was discarded),
/// pause AST compression for that language for 30 minutes instead of paying
/// the parse/compress latency for work that is thrown away.
/// `HEADROOM_CODE_SYNTAX_BREAKER=0|false|off` disables it.
mod syntax_breaker {
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use super::CodeLanguage;

    const WINDOW: usize = 20;
    const MIN_FAILURES: usize = 10;
    pub(super) const COOLDOWN: Duration = Duration::from_secs(1800);

    #[derive(Default)]
    pub(super) struct Breaker {
        outcomes: HashMap<CodeLanguage, VecDeque<bool>>,
        open_until: HashMap<CodeLanguage, Instant>,
    }

    impl Breaker {
        pub(super) fn is_open(&self, language: CodeLanguage, now: Instant) -> bool {
            self.open_until.get(&language).is_some_and(|t| *t > now)
        }

        /// Record one validation outcome; returns the failure count when
        /// this outcome tripped the breaker.
        pub(super) fn record(
            &mut self,
            language: CodeLanguage,
            valid: bool,
            now: Instant,
        ) -> Option<usize> {
            // An outcome from a compression that started before the trip
            // must not refill the window cleared for the next cooldown.
            if self.is_open(language, now) {
                return None;
            }
            let window = self.outcomes.entry(language).or_default();
            if window.len() == WINDOW {
                window.pop_front();
            }
            window.push_back(valid);
            let failures = window.iter().filter(|ok| !**ok).count();
            if failures < MIN_FAILURES {
                return None;
            }
            self.open_until.insert(language, now + COOLDOWN);
            // A fresh window after the cooldown must re-earn the trip.
            window.clear();
            Some(failures)
        }
    }

    fn enabled() -> bool {
        let v = std::env::var("HEADROOM_CODE_SYNTAX_BREAKER").unwrap_or_default();
        !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "off")
    }

    fn global() -> &'static Mutex<Breaker> {
        static BREAKER: OnceLock<Mutex<Breaker>> = OnceLock::new();
        BREAKER.get_or_init(Mutex::default)
    }

    pub(super) fn is_open(language: CodeLanguage) -> bool {
        if !enabled() {
            return false;
        }
        let breaker = global().lock().unwrap_or_else(|e| e.into_inner());
        let open = breaker.is_open(language, Instant::now());
        if open {
            tracing::debug!(
                language = language.value(),
                "code compression skipped: syntax breaker open"
            );
        }
        open
    }

    pub(super) fn record(language: CodeLanguage, valid: bool) {
        if !enabled() {
            return;
        }
        let tripped = global().lock().unwrap_or_else(|e| e.into_inner()).record(
            language,
            valid,
            Instant::now(),
        );
        if let Some(failures) = tripped {
            tracing::warn!(
                language = language.value(),
                failures,
                window = WINDOW,
                "code compression paused for 30 min: repeated invalid-syntax output was \
                 discarded (HEADROOM_CODE_SYNTAX_BREAKER=0 disables this breaker)"
            );
        }
    }
}

/// Test-only validation-failure seam: lets a test make every rewrite in a
/// language fail validation, to drive the syntax breaker through the real
/// compressor and live-zone route. Compiled out of non-test builds.
mod test_seam {
    use super::CodeLanguage;

    #[cfg(test)]
    static FORCED: std::sync::Mutex<Vec<CodeLanguage>> = std::sync::Mutex::new(Vec::new());

    #[cfg(test)]
    pub(super) fn force_invalid_output(language: CodeLanguage, on: bool) {
        let mut forced = FORCED.lock().unwrap_or_else(|e| e.into_inner());
        forced.retain(|l| *l != language);
        if on {
            forced.push(language);
        }
    }

    #[cfg(test)]
    pub(super) fn output_forced_invalid(language: CodeLanguage) -> bool {
        FORCED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&language)
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn output_forced_invalid(_language: CodeLanguage) -> bool {
        false
    }
}

// ─── Compressor ─────────────────────────────────────────────────────────

/// AST-preserving code compressor. Construct with a config and call
/// [`CodeAwareCompressor::compress`].
#[derive(Debug, Clone)]
pub struct CodeAwareCompressor {
    pub config: CodeCompressorConfig,
}

/// Shared per-compression context (source + parsed tables), to keep the
/// traversal methods' signatures small.
struct Ctx<'a> {
    code: &'a str,
    code_lines: Vec<&'a str>,
    language: CodeLanguage,
    lang: &'a LangConfig,
    body_limits: &'a HashMap<String, i64>,
    analysis: &'a SymbolAnalysis,
    config: &'a CodeCompressorConfig,
    /// Python recovery pass: keep a definition's original text wherever its
    /// rewrite alone breaks the module.
    recover: bool,
    /// Module re-parses the recovery pass may still spend; once spent, a
    /// changed definition keeps its original text (always valid in place).
    recovery_parses_left: std::cell::Cell<usize>,
}

/// Upper bound on whole-module re-parses in one recovery pass, so a large
/// module with many definitions cannot stall the request path.
const MAX_RECOVERY_PARSES: usize = 32;

impl CodeAwareCompressor {
    pub fn new(config: CodeCompressorConfig) -> Self {
        Self { config }
    }

    /// Compress with all defaults (language auto-detect, no context). This
    /// is the path the parity recorder exercises (`compress(code)`).
    pub fn compress(&self, code: &str) -> CodeCompressionResult {
        self.compress_with(code, None, "")
    }

    /// Full compression entry point. `language` overrides detection (an
    /// alias or fence tag is coerced; an unknown hint falls back to
    /// detection); `context` boosts symbol importance for matching names.
    /// Mirrors `CodeAwareCompressor.compress` (with `tokenizer=None`).
    pub fn compress_with(
        &self,
        code: &str,
        language: Option<&str>,
        context: &str,
    ) -> CodeCompressionResult {
        if code.trim().is_empty() {
            return passthrough_result(code, 0, CodeLanguage::Unknown, 0.0);
        }

        let original_tokens = estimate_tokens(code);

        if original_tokens < self.config.min_tokens_for_compression {
            return passthrough_result(code, original_tokens, CodeLanguage::Unknown, 0.0);
        }

        // Detect or use the specified language. A hint may be an alias or
        // unrecognized; unknown hints fall back to content detection.
        let hint = language.filter(|l| !l.is_empty()).or(self
            .config
            .language_hint
            .as_deref()
            .filter(|l| !l.is_empty()));
        let (detected_lang, confidence) = match hint.map(coerce_language) {
            Some(lang) if lang != CodeLanguage::Unknown => (lang, 1.0),
            _ => detect_language(code),
        };
        let passthrough = |syntax_valid: bool| CodeCompressionResult {
            syntax_valid,
            ..passthrough_result(code, original_tokens, detected_lang, confidence)
        };

        match detected_lang {
            // Unknown → fallback (Kompress) or passthrough. The Rust engine
            // does not own the Kompress model, and the live-zone dispatcher
            // leaves a declined block unchanged: code is never handed to the
            // prose model, which drops keywords (#4214).
            CodeLanguage::Unknown => {
                return passthrough_result(code, original_tokens, CodeLanguage::Unknown, 0.0)
            }
            // Perl's parser is quarantined; Perl is never rewritten.
            CodeLanguage::Perl => return passthrough(true),
            // Bash control flow uses anonymous delimiters (`then`/`fi`,
            // `do`/`done`) a generic reassembler cannot preserve, so shell is
            // returned byte-for-byte. The reference validates it first; with
            // no Bash grammar linked there is nothing to validate against,
            // which it reports as valid too.
            CodeLanguage::Bash => return passthrough(true),
            _ => {}
        }

        // A language that keeps failing its own output validation is paused.
        if syntax_breaker::is_open(detected_lang) {
            return passthrough(true);
        }

        // Python rejects `cat -n`-style line-numbered text (a Read tool
        // result) at `ast.parse`; tree-sitter recovers from it and would let
        // a rewrite through, so detect it and treat it as invalid input.
        if detected_lang == CodeLanguage::Python && is_line_numbered(code) {
            return passthrough(false);
        }

        // Parse + compress. `None` mirrors the reference's
        // `except Exception` path (no grammar, parse failure).
        let Some((mut compressed, mut structure, mut symbol_scores)) =
            self.compress_with_ast(code, detected_lang, context, false)
        else {
            return passthrough(true);
        };

        let mut syntax_valid = verify_syntax(&compressed, detected_lang)
            && !test_seam::output_forced_invalid(detected_lang);
        if !syntax_valid {
            // Blame the compressor only for input that parsed: fragments
            // (an offset Read, a file cut mid-function) were invalid before
            // compression and must not trip the breaker.
            if !verify_syntax(code, detected_lang) {
                return passthrough(false);
            }
            if detected_lang == CodeLanguage::Python {
                // Retry keeping, per definition, the original text wherever
                // the rewrite alone breaks the module.
                if let Some(retry) = self.compress_with_ast(code, detected_lang, context, true) {
                    (compressed, structure, symbol_scores) = retry;
                    syntax_valid = verify_syntax(&compressed, detected_lang);
                }
            }
        }

        syntax_breaker::record(detected_lang, syntax_valid);

        // Never serve broken code.
        if !syntax_valid {
            return passthrough(true);
        }

        let compressed_tokens = estimate_tokens(&compressed);
        let ratio = compressed_tokens as f64 / original_tokens.max(1) as f64;

        // Guard against over-aggressive compression (data loss).
        if ratio < 0.05 {
            return passthrough(true);
        }

        // Never grow the input: a rewrite ships only when strictly shorter.
        if compressed != code && compressed.chars().count() >= code.chars().count() {
            return passthrough(true);
        }

        // CCR offload (enable_ccr && ratio < 0.8) is owned by the dispatcher
        // in the Rust port; fixtures record with enable_ccr=False so
        // `cache_key` stays None and no marker is appended.

        CodeCompressionResult {
            compressed,
            original: code.to_string(),
            original_tokens,
            compressed_tokens,
            compression_ratio: ratio,
            language: detected_lang,
            language_confidence: confidence,
            preserved_imports: structure.imports.len() as i64,
            preserved_signatures: structure.function_signatures.len() as i64,
            compressed_bodies: structure.function_bodies.len() as i64,
            syntax_valid,
            cache_key: None,
            symbol_scores,
        }
    }

    /// Parse + analyze + extract + assemble. Returns
    /// `(compressed, structure, symbol_scores)`; `compressed` is the input
    /// unchanged when assembly would reorder Python definitions across
    /// executable code. `recover` keeps, per definition, the original text
    /// wherever the rewritten one alone fails to parse (Python only).
    /// `None` mirrors the Python `except Exception` fallback (no grammar or
    /// a parse miss).
    fn compress_with_ast(
        &self,
        code: &str,
        language: CodeLanguage,
        context: &str,
        recover: bool,
    ) -> Option<AstCompression> {
        let tree = parse_code(code, language)?;
        let root = tree.root_node();

        let analysis = self.analyze_symbol_importance(root, code, language, context);
        let body_limits = self.allocate_body_budget(&analysis, code);

        let Some(lang) = lang_config(language) else {
            let structure = extract_generic_structure(code);
            return Some((assemble_compressed(&structure), structure, Vec::new()));
        };
        let ctx = Ctx {
            code,
            code_lines: code.split('\n').collect(),
            language,
            lang: &lang,
            body_limits: &body_limits,
            analysis: &analysis,
            config: &self.config,
            recover: recover && language == CodeLanguage::Python,
            recovery_parses_left: std::cell::Cell::new(MAX_RECOVERY_PARSES),
        };
        let structure = ctx.extract_structure(root);
        if structure.reorder_unsafe {
            return Some((code.to_string(), structure, Vec::new()));
        }

        // Expose scores under short names (max per short name).
        let mut symbol_scores: Vec<(String, f64)> = Vec::new();
        for (qname, score) in &analysis.scores {
            let short = analysis
                .bare_names
                .get(qname)
                .cloned()
                .unwrap_or_else(|| qname.clone());
            if let Some(existing) = symbol_scores.iter_mut().find(|(k, _)| *k == short) {
                if *score > existing.1 {
                    existing.1 = *score;
                }
            } else {
                symbol_scores.push((short, *score));
            }
        }
        Some((assemble_compressed(&structure), structure, symbol_scores))
    }
}

/// Verify that `code` re-parses without ERROR/MISSING. Mirrors
/// `_verify_syntax` minus its CPython `compile()` step for Python.
fn verify_syntax(code: &str, language: CodeLanguage) -> bool {
    match parse_code(code, language) {
        Some(tree) => !has_syntax_issues(tree.root_node()),
        None => false,
    }
}

/// True when `code` is `cat -n`-style line-numbered text (`  12\tline` or
/// `12→line`), as a Read tool result is: the first non-blank line and at
/// least half of all non-blank lines carry a line-number prefix.
fn is_line_numbered(code: &str) -> bool {
    fn numbered(line: &str) -> bool {
        let rest = line.trim_start_matches([' ', '\t']);
        let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        digits > 0 && (rest[digits..].starts_with('\t') || rest[digits..].starts_with('→'))
    }
    let mut lines = code.lines().filter(|l| !l.trim().is_empty());
    let Some(first) = lines.next() else {
        return false;
    };
    if !numbered(first) {
        return false;
    }
    let (mut total, mut hits) = (1usize, 1usize);
    for line in lines {
        total += 1;
        hits += usize::from(numbered(line));
    }
    hits * 2 >= total
}

/// The serialized result the Rust port must produce for a result recorded
/// from the Python reference. The port never ships a rewrite that is not
/// strictly shorter than its input; where the reference grows the input
/// (e.g. a C++ namespace re-emitted next to its extracted members), the
/// expected result is the passthrough. Used by the parity comparators.
pub fn expected_parity_output(recorded: &serde_json::Value) -> serde_json::Value {
    let (Some(original), Some(compressed)) = (
        recorded["original"].as_str(),
        recorded["compressed"].as_str(),
    ) else {
        return recorded.clone();
    };
    if compressed == original || compressed.chars().count() < original.chars().count() {
        return recorded.clone();
    }
    let mut passthrough = recorded.clone();
    passthrough["compressed"] = serde_json::json!(original);
    passthrough["compressed_tokens"] = recorded["original_tokens"].clone();
    passthrough["compression_ratio"] = serde_json::json!(1.0);
    passthrough["preserved_imports"] = serde_json::json!(0);
    passthrough["preserved_signatures"] = serde_json::json!(0);
    passthrough["compressed_bodies"] = serde_json::json!(0);
    passthrough["symbol_scores"] = serde_json::json!({});
    passthrough["syntax_valid"] = serde_json::json!(true);
    passthrough
}

/// Build a passthrough result (compressed == original). Used for every
/// short-circuit / fallback branch.
fn passthrough_result(
    code: &str,
    original_tokens: i64,
    language: CodeLanguage,
    confidence: f64,
) -> CodeCompressionResult {
    CodeCompressionResult {
        compressed: code.to_string(),
        original: code.to_string(),
        original_tokens,
        compressed_tokens: original_tokens,
        compression_ratio: 1.0,
        language,
        language_confidence: confidence,
        preserved_imports: 0,
        preserved_signatures: 0,
        compressed_bodies: 0,
        syntax_valid: true,
        cache_key: None,
        symbol_scores: Vec::new(),
    }
}

fn extract_generic_structure(code: &str) -> CodeStructure {
    CodeStructure {
        other: code.split('\n').map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

/// Assemble compressed code from structure. Mirrors `_assemble_compressed`.
fn assemble_compressed(structure: &CodeStructure) -> String {
    let mut parts: Vec<String> = Vec::new();
    let push_section = |parts: &mut Vec<String>, section: &[String]| {
        if !section.is_empty() {
            parts.extend(section.iter().cloned());
            parts.push(String::new());
        }
    };
    push_section(&mut parts, &structure.header_code);
    push_section(&mut parts, &structure.imports);
    push_section(&mut parts, &structure.type_definitions);
    push_section(&mut parts, &structure.class_definitions);
    push_section(&mut parts, &structure.function_signatures);
    push_section(&mut parts, &structure.top_level_code);
    if !structure.other.is_empty() {
        parts.extend(structure.other.iter().cloned());
    }
    // Remove trailing blank lines.
    while let Some(last) = parts.last() {
        if last.trim().is_empty() {
            parts.pop();
        } else {
            break;
        }
    }
    parts.join("\n")
}

// ─── Symbol importance + body budget (impl CodeAwareCompressor) ─────────

/// Insertion-ordered put: update value if key present (keeps position),
/// else append. Mirrors Python dict assignment semantics.
fn ordered_put<V>(v: &mut Vec<(String, V)>, key: String, val: V) {
    if let Some(e) = v.iter_mut().find(|(k, _)| *k == key) {
        e.1 = val;
    } else {
        v.push((key, val));
    }
}

impl CodeAwareCompressor {
    /// Distribution-based symbol importance. Mirrors `_analyze_symbol_importance`.
    fn analyze_symbol_importance(
        &self,
        root: Node,
        code: &str,
        language: CodeLanguage,
        context: &str,
    ) -> SymbolAnalysis {
        if !self.config.semantic_analysis {
            return SymbolAnalysis::default();
        }
        let Some(lang) = lang_config(language) else {
            return SymbolAnalysis::default();
        };

        let is_def = |k: &str| lang.is_function(k) || lang.is_class(k);

        // Pass 1: collect definitions with qualified names (DFS, ordered).
        let mut definitions: Vec<(String, Node)> = Vec::new();
        let mut bare_names: HashMap<String, String> = HashMap::new();
        collect_definitions(
            root,
            "",
            code,
            &is_def,
            lang.decorator_node,
            &mut definitions,
            &mut bare_names,
        );
        if definitions.is_empty() {
            return SymbolAnalysis::default();
        }

        // Pass 2: collect all identifiers (short name → count).
        let mut all_identifiers: HashMap<String, i64> = HashMap::new();
        collect_identifiers(root, code, &mut all_identifiers);

        // Pass 3: call relationships + body sizes.
        let defined_short_names: BTreeSet<String> = bare_names.values().cloned().collect();
        let mut function_calls: Vec<(String, BTreeSet<String>)> = Vec::new();
        let mut body_line_counts: HashMap<String, i64> = HashMap::new();
        for (qname, node) in &definitions {
            let func_short = bare_names.get(qname).cloned().unwrap_or_default();
            let mut calls: BTreeSet<String> = BTreeSet::new();
            collect_calls(*node, code, &defined_short_names, &func_short, &mut calls);
            function_calls.push((qname.clone(), calls));
            let text = node_text(*node, code);
            let line_count = text.split('\n').count() as i64;
            body_line_counts.insert(qname.clone(), (line_count - 2).max(1));
        }

        // Reference counts: subtract definition occurrences.
        let mut short_name_def_count: HashMap<String, i64> = HashMap::new();
        for short in bare_names.values() {
            *short_name_def_count.entry(short.clone()).or_insert(0) += 1;
        }
        let mut ref_counts: HashMap<String, i64> = HashMap::new();
        for (qname, _) in &definitions {
            let short = &bare_names[qname];
            let count = *all_identifiers.get(short).unwrap_or(&0);
            let def_count = *short_name_def_count.get(short).unwrap_or(&1);
            ref_counts.insert(qname.clone(), (count - def_count).max(0));
        }

        // Context words (empty when context is ""). Mirrors `_query_context_tokens`.
        let (context_words, context_lower, context_has_cjk) = query_context_tokens(context);

        // Raw importance signals per symbol.
        let mut raw_signals: Vec<(String, f64)> = Vec::new();
        for (qname, _) in &definitions {
            let short = bare_names[qname].clone();
            let refs = *ref_counts.get(qname).unwrap_or(&0);
            let fan_out = function_calls
                .iter()
                .find(|(k, _)| k == qname)
                .map(|(_, s)| s.len())
                .unwrap_or(0) as f64;
            let is_public = is_public_symbol(&short, language);

            let mut raw = refs as f64;
            raw += if is_public { 1.0 } else { 0.0 };
            raw += fan_out * 0.5;

            // Language conventions are mutually exclusive, so collapsing the
            // nested guards preserves the reference's branch behavior.
            if language == CodeLanguage::Python && short.starts_with("__") && short.ends_with("__")
            {
                raw += 2.0;
            } else if language == CodeLanguage::Go
                && short.chars().next().is_some_and(|c| c.is_uppercase())
            {
                raw += 1.0;
            }

            // Context boost: the relevance query named this symbol.
            if symbol_in_context(
                &short.to_lowercase(),
                &context_words,
                &context_lower,
                context_has_cjk,
            ) {
                raw += 3.0;
            }
            raw_signals.push((qname.clone(), raw));
        }

        // Min-max normalization to [0, 1], round-3.
        let values: Vec<f64> = raw_signals.iter().map(|(_, v)| *v).collect();
        let min_val = values.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_val = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let range_val = max_val - min_val;

        let mut scores: Vec<(String, f64)> = Vec::new();
        if range_val > 0.0 {
            for (name, v) in &raw_signals {
                scores.push((name.clone(), py_round3((v - min_val) / range_val)));
            }
        } else {
            for (name, _) in &raw_signals {
                scores.push((name.clone(), 0.5));
            }
        }

        SymbolAnalysis {
            scores,
            calls: function_calls,
            bare_names,
            body_line_counts,
        }
    }

    /// Allocate per-symbol body-line budgets. Mirrors `_allocate_body_budget`.
    fn allocate_body_budget(&self, analysis: &SymbolAnalysis, code: &str) -> HashMap<String, i64> {
        if analysis.scores.is_empty() || analysis.body_line_counts.is_empty() {
            return HashMap::new();
        }
        let target_rate = self.config.target_compression_rate;
        let total_lines = code.trim().split('\n').count() as i64;
        let total_body_lines: i64 = analysis.body_line_counts.values().sum();
        let fixed_lines = (total_lines - total_body_lines).max(0);
        let target_total = total_lines as f64 * target_rate;
        let body_budget = (target_total - fixed_lines as f64).max(0.0);

        if total_body_lines == 0 {
            return HashMap::new();
        }

        let score_floor = 0.05;
        // weights keyed by qname, in scores order.
        let mut weights: Vec<(String, f64)> = Vec::new();
        for (name, score) in &analysis.scores {
            let s = score.max(score_floor);
            let size = *analysis.body_line_counts.get(name).unwrap_or(&0);
            weights.push((name.clone(), s * size as f64));
        }
        let total_weight: f64 = weights.iter().map(|(_, w)| *w).sum();

        let mut limits: HashMap<String, i64> = HashMap::new();
        if total_weight == 0.0 {
            let per_func = (body_budget / (analysis.scores.len().max(1) as f64))
                .trunc()
                .max(0.0) as i64;
            for (name, _) in &analysis.scores {
                let size = *analysis.body_line_counts.get(name).unwrap_or(&0);
                limits.insert(name.clone(), per_func.min(size));
            }
            return limits;
        }

        for (qname, _) in &analysis.scores {
            let weight = weights
                .iter()
                .find(|(k, _)| k == qname)
                .map(|(_, w)| *w)
                .unwrap_or(0.0);
            let allocation = body_budget * weight / total_weight;
            let max_lines = *analysis.body_line_counts.get(qname).unwrap_or(&0);
            let limit = py_round_int(allocation).min(max_lines);
            limits.insert(qname.clone(), limit);
            let short = analysis
                .bare_names
                .get(qname)
                .cloned()
                .unwrap_or_else(|| qname.clone());
            match limits.get(&short) {
                Some(&existing) if limit <= existing => {}
                _ => {
                    limits.insert(short, limit);
                }
            }
        }
        limits
    }
}

/// DFS collect of qualified definition names → node. Mirrors the nested
/// `collect_definitions` closure.
fn collect_definitions<'t>(
    node: Node<'t>,
    parent_name: &str,
    code: &str,
    is_def: &dyn Fn(&str) -> bool,
    decorator_node: Option<&str>,
    definitions: &mut Vec<(String, Node<'t>)>,
    bare_names: &mut HashMap<String, String>,
) {
    let nt = node.kind();
    if is_def(nt) {
        if let Some(short) = get_definition_name(node, code) {
            let qualified = if parent_name.is_empty() {
                short.clone()
            } else {
                format!("{parent_name}.{short}")
            };
            ordered_put(definitions, qualified.clone(), node);
            bare_names.insert(qualified.clone(), short);
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                collect_definitions(
                    child,
                    &qualified,
                    code,
                    is_def,
                    decorator_node,
                    definitions,
                    bare_names,
                );
            }
            return;
        }
    }
    if let Some(dn) = decorator_node {
        if nt == dn {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                if is_def(child.kind()) {
                    if let Some(short) = get_definition_name(child, code) {
                        let qualified = if parent_name.is_empty() {
                            short.clone()
                        } else {
                            format!("{parent_name}.{short}")
                        };
                        ordered_put(definitions, qualified.clone(), child);
                        bare_names.insert(qualified.clone(), short);
                        let mut gc = child.walk();
                        for grandchild in child.children(&mut gc) {
                            collect_definitions(
                                grandchild,
                                &qualified,
                                code,
                                is_def,
                                decorator_node,
                                definitions,
                                bare_names,
                            );
                        }
                        return;
                    }
                }
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_definitions(
            child,
            parent_name,
            code,
            is_def,
            decorator_node,
            definitions,
            bare_names,
        );
    }
}

/// DFS count of identifier-like nodes by (real) text. Mirrors `collect_identifiers`.
fn collect_identifiers(node: Node, code: &str, out: &mut HashMap<String, i64>) {
    let k = node.kind();
    if k == "identifier" || k == "property_identifier" || k == "type_identifier" {
        let name = node_text(node, code).to_string();
        *out.entry(name).or_insert(0) += 1;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_identifiers(child, code, out);
    }
}

/// DFS collect of calls within a function. Mirrors `collect_calls_in_function`.
fn collect_calls(
    node: Node,
    code: &str,
    defined_short_names: &BTreeSet<String>,
    func_short: &str,
    calls: &mut BTreeSet<String>,
) {
    let k = node.kind();
    if k == "identifier" || k == "property_identifier" {
        let name = node_text(node, code);
        if defined_short_names.contains(name) && name != func_short {
            calls.insert(name.to_string());
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_calls(child, code, defined_short_names, func_short, calls);
    }
}

// ─── Structure extraction (impl Ctx) ────────────────────────────────────

/// Comment node kinds across the supported grammars.
const COMMENT_KINDS: &[&str] = &["comment", "line_comment", "block_comment"];
/// Siblings that decorate the following declaration instead of standing
/// alone (Rust outer attributes: `#[derive(...)]`, `#[cfg(...)]`).
const ATTACHED_KINDS: &[&str] = &["attribute_item"];

/// Byte offset of a tree-sitter column (a UTF-8 byte count) within `s`,
/// clamped to the line and floored to a char boundary. The Python reference
/// slices its `str` by this byte column as if it counted characters, which
/// cuts into the declaration after a multibyte character on the same row.
fn column_cut(s: &str, column: usize) -> usize {
    let mut cut = column.min(s.len());
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

/// Whether `line` (the body's first row) holds only the opening brace,
/// possibly after the signature's tail (Go's `) error {`) or before a
/// trailing comment (`{ // init`): then the whole row is kept as the brace
/// line and no statement on it is lost.
fn opens_body(line: &str, body: Node) -> bool {
    if line.trim().ends_with('{') {
        return true;
    }
    let col = body.start_position().column;
    if line.as_bytes().get(col) != Some(&b'{') {
        return false;
    }
    let rest = line[col + 1..].trim();
    // A `\`-continued line comment runs onto the next row, which the
    // statement walker (skipping comments) would not emit.
    (rest.starts_with("//") && !rest.ends_with('\\'))
        || (rest.starts_with("/*") && rest.ends_with("*/") && rest.matches("*/").count() == 1)
}

/// A `;` sibling on the declaration's last row (C++ `class A {...};`).
fn same_line_trailing_semicolon(node: Node) -> Option<Node> {
    node.next_sibling()
        .filter(|n| n.kind() == ";" && n.start_position().row == node.end_position().row)
}

/// Mutable state of one structure extraction.
#[derive(Default)]
struct Extraction {
    structure: CodeStructure,
    captured: std::collections::HashSet<(usize, usize)>,
    /// Import text keyed by start byte, in visit order, so a Python import
    /// that follows executable code can be moved back in place.
    import_entries: Vec<(usize, String)>,
}

impl<'a> Ctx<'a> {
    fn node_text(&self, node: Node) -> &'a str {
        &self.code[node.start_byte()..node.end_byte()]
    }

    /// Lines `code_lines[start..=end]` joined with `\n`.
    fn lines_joined(&self, start: usize, end_inclusive: usize) -> String {
        self.code_lines[start..=end_inclusive].join("\n")
    }

    /// Line-based slice of a node's source, preserving indentation. When the
    /// node shares its first line with a preceding sibling (`export function
    /// f() {`), that sibling's text is trimmed off. Mirrors `_get_node_lines`.
    fn node_lines(&self, node: Node) -> Vec<&'a str> {
        let start = node.start_position();
        let mut lines = self.code_lines[start.row..=node.end_position().row].to_vec();
        let cut = column_cut(lines[0], start.column);
        if !lines[0][..cut].trim().is_empty() {
            lines[0] = &lines[0][cut..];
        }
        lines
    }

    /// Recovery pass: keep `candidate` only if splicing it in place of the
    /// node's original text still parses. Mirrors `candidate_validator`, but
    /// spends at most `MAX_RECOVERY_PARSES` module parses.
    fn validated(&self, node: Node, candidate: String) -> String {
        if !self.recover {
            return candidate;
        }
        let original = self.node_text(node);
        if candidate == original {
            return candidate;
        }
        let left = self.recovery_parses_left.get();
        if left == 0 {
            return original.to_string();
        }
        self.recovery_parses_left.set(left - 1);
        let module = format!(
            "{}{}{}",
            &self.code[..node.start_byte()],
            candidate,
            &self.code[node.end_byte()..]
        );
        if verify_syntax(&module, self.language) {
            candidate
        } else {
            original.to_string()
        }
    }

    /// Contiguous comment and attribute siblings preceding `node`, captured
    /// so they stay attached to it. Comments attach only without a blank
    /// line in between; attributes always attach (Rust allows a gap), and a
    /// detached comment is skipped so an attribute behind it is still
    /// reached. Mirrors `_get_leading_comment_text`.
    fn leading_comment_text(&self, node: Node, ex: &mut Extraction) -> String {
        let mut preamble: Vec<Node> = Vec::new();
        let mut anchor_row = node.start_position().row;
        let mut sibling = node.prev_sibling();
        while let Some(sib) = sibling {
            let attached = ATTACHED_KINDS.contains(&sib.kind());
            if !attached && !COMMENT_KINDS.contains(&sib.kind()) {
                break;
            }
            if attached || anchor_row.saturating_sub(sib.end_position().row) <= 1 {
                preamble.push(sib);
                anchor_row = sib.start_position().row;
            }
            sibling = sib.prev_sibling();
        }
        if preamble.is_empty() {
            return String::new();
        }
        preamble.reverse();
        let texts: Vec<&str> = preamble
            .iter()
            .map(|c| {
                ex.captured.insert((c.start_byte(), c.end_byte()));
                // Rust line comments include their trailing newline.
                self.node_text(*c).trim_end_matches('\n')
            })
            .collect();
        format!("{}\n", texts.join("\n"))
    }

    /// Python root `child` (a definition, possibly decorated): records a
    /// function's name, and for a class reports whether it names an earlier
    /// root function at definition time, or rebinds one's name.
    fn class_needs_earlier_function(
        &self,
        child: Node,
        root_functions: &mut std::collections::HashSet<&'a str>,
    ) -> bool {
        let definition = if self.lang.decorator_node == Some(child.kind()) {
            child.child_by_field_name("definition")
        } else {
            Some(child)
        };
        let Some(definition) = definition else {
            return false;
        };
        let name = definition
            .child_by_field_name("name")
            .map(|n| self.node_text(n));
        if self.lang.is_function(definition.kind()) {
            root_functions.extend(name);
            return false;
        }
        if !self.lang.is_class(definition.kind()) || root_functions.is_empty() {
            return false;
        }
        if name.is_some_and(|n| root_functions.contains(n)) {
            return true;
        }
        let mut names = std::collections::HashSet::new();
        self.definition_time_names(child, &mut names);
        names.iter().any(|n| root_functions.contains(n))
    }

    /// Identifiers *used* when `node` is defined: decorators, bases and
    /// keywords, class-body statements (including every assignment's value,
    /// and augmented assignments, which read their target), parameter
    /// defaults and annotations. Function bodies (run when called) and names
    /// being bound (a def or class name, a parameter, plain and unpacking
    /// assignment targets, all of which live in the class namespace) are
    /// not uses.
    fn definition_time_names(&self, node: Node, out: &mut std::collections::HashSet<&'a str>) {
        let kind = node.kind();
        if kind == "identifier" {
            out.insert(self.node_text(node));
            return;
        }
        let field = |name: &str| node.child_by_field_name(name).map(|n| n.id());
        let (targets, skipped): (Vec<usize>, Vec<usize>) = match kind {
            "function_definition" => (
                Vec::new(),
                [field("name"), field("body")]
                    .into_iter()
                    .flatten()
                    .collect(),
            ),
            "class_definition" => (Vec::new(), field("name").into_iter().collect()),
            "default_parameter" | "typed_default_parameter" => {
                (field("name").into_iter().collect(), Vec::new())
            }
            "assignment" => (field("left").into_iter().collect(), Vec::new()),
            _ => (Vec::new(), Vec::new()),
        };
        let mut cursor = node.walk();
        for (i, c) in node.children(&mut cursor).enumerate() {
            if skipped.contains(&c.id()) {
                continue;
            }
            // Parameter names (bare, `*args`/`**kw`, or a typed parameter's
            // name) are bindings too.
            let parameter = (kind == "parameters"
                && matches!(
                    c.kind(),
                    "identifier" | "list_splat_pattern" | "dictionary_splat_pattern"
                ))
                || (kind == "typed_parameter" && i == 0);
            if parameter || targets.contains(&c.id()) {
                self.target_names(c, out);
            } else {
                self.definition_time_names(c, out);
            }
        }
    }

    /// An assignment or parameter target: bare names (also inside tuple,
    /// list and starred patterns) are bindings; anything else in it, such as
    /// `obj.attr` or `table[key]`, evaluates `obj` / `table` / `key`.
    fn target_names(&self, node: Node, out: &mut std::collections::HashSet<&'a str>) {
        match node.kind() {
            "identifier" => {}
            "pattern_list"
            | "tuple_pattern"
            | "list_pattern"
            | "list_splat_pattern"
            | "dictionary_splat_pattern"
            | "parenthesized_expression"
            | "("
            | ")"
            | "["
            | "]"
            | ","
            | "*"
            | "**" => {
                let mut cursor = node.walk();
                for c in node.children(&mut cursor) {
                    self.target_names(c, out);
                }
            }
            _ => self.definition_time_names(node, out),
        }
    }

    fn is_declaration(&self, kind: &str) -> bool {
        self.lang.is_function(kind)
            || self.lang.is_class(kind)
            || self.lang.is_type(kind)
            || self.lang.decorator_node == Some(kind)
    }

    /// Extract structure from the AST. Mirrors `_extract_structure`.
    fn extract_structure(&self, root: Node) -> CodeStructure {
        let mut ex = Extraction::default();
        self.visit(root, &mut ex);
        let Extraction {
            mut structure,
            captured,
            import_entries,
        } = ex;
        let is_python = self.language == CodeLanguage::Python;

        // Top-level children not captured → top_level_code, except those
        // before the first captured node: file headers stay on top.
        let first_captured = captured.iter().map(|r| r.0).min();
        let mut saw_top_level_code = false;
        let mut demoted: Vec<usize> = Vec::new();
        // Python functions seen so far at the root. Classes are assembled
        // before functions, so a class that uses one of them while it is
        // being defined (decorator, base, class attribute, default) would
        // run before the function exists.
        let mut root_functions: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut cursor = root.walk();
        for child in root.children(&mut cursor) {
            if captured.contains(&(child.start_byte(), child.end_byte())) {
                if is_python && self.class_needs_earlier_function(child, &mut root_functions) {
                    structure.reorder_unsafe = true;
                }
                if is_python && saw_top_level_code {
                    // Python runs top-level statements in order: an import
                    // after executable code stays in place, not hoisted.
                    if self.lang.is_import(child.kind()) {
                        if let Some((start, entry)) = import_entries
                            .iter()
                            .find(|(start, _)| *start == child.start_byte())
                        {
                            structure.top_level_code.push(entry.clone());
                            demoted.push(*start);
                        }
                    }
                    // Declarations are emitted before top-level code, so a
                    // definition after executable code would run before it.
                    if self.is_declaration(child.kind()) {
                        structure.reorder_unsafe = true;
                    }
                }
                continue;
            }
            // A root-level `;` between statements on one line would become a
            // bare `;` line and invalidate the output.
            if !child.is_named() && matches!(child.kind(), ";" | ",") {
                continue;
            }
            let text = self.node_text(child).trim();
            if text.is_empty() {
                continue;
            }
            if first_captured.is_some_and(|first| child.end_byte() <= first) {
                structure.header_code.push(text.to_string());
            } else {
                structure.top_level_code.push(text.to_string());
                // A detached comment moves nothing that runs.
                saw_top_level_code |= !COMMENT_KINDS.contains(&child.kind());
            }
        }
        if !demoted.is_empty() {
            // Python only: the import branch is the sole producer of imports.
            structure.imports = import_entries
                .into_iter()
                .filter(|(start, _)| !demoted.contains(start))
                .map(|(_, entry)| entry)
                .collect();
        }
        structure
    }

    fn visit(&self, node: Node, ex: &mut Extraction) {
        let nt = node.kind();
        let range = (node.start_byte(), node.end_byte());

        // Package declarations (Go, Java).
        if self.lang.package_node == Some(nt) {
            let leading = self.leading_comment_text(node, ex);
            ex.structure
                .imports
                .insert(0, format!("{leading}{}", self.node_text(node)));
            ex.captured.insert(range);
            return;
        }
        // Import statements.
        if self.lang.is_import(nt) {
            let leading = self.leading_comment_text(node, ex);
            let entry = format!("{leading}{}", self.node_text(node));
            ex.structure.imports.push(entry.clone());
            ex.import_entries.push((range.0, entry));
            ex.captured.insert(range);
            return;
        }
        // Export statements (JS/TS) — may wrap a function or class.
        if nt == "export_statement" {
            let leading = self.leading_comment_text(node, ex);
            let mut has_func_or_class = false;
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                if self.lang.is_function(child.kind()) || self.lang.is_class(child.kind()) {
                    has_func_or_class = true;
                    let compressed = self.compress_function_ast(child);
                    let export_prefix = &self.code[node.start_byte()..child.start_byte()];
                    let export_suffix = &self.code[child.end_byte()..node.end_byte()];
                    let candidate = format!("{export_prefix}{compressed}{export_suffix}");
                    let full = self.validated(node, candidate);
                    ex.structure
                        .function_signatures
                        .push(format!("{leading}{full}"));
                    break;
                }
            }
            if !has_func_or_class {
                ex.structure
                    .imports
                    .push(format!("{leading}{}", self.node_text(node)));
            }
            ex.captured.insert(range);
            return;
        }
        // Decorated definitions (Python).
        if self.lang.decorator_node == Some(nt) {
            let leading = self.leading_comment_text(node, ex);
            let mut decorator_text: Vec<&str> = Vec::new();
            let mut definition_compressed: Option<String> = None;
            let mut has_class_child = false;
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                let ck = child.kind();
                if ck == "decorator" {
                    decorator_text.push(self.node_text(child));
                } else if self.lang.is_function(ck) {
                    definition_compressed = Some(self.compress_function_ast(child));
                } else if self.lang.is_class(ck) {
                    definition_compressed = Some(self.compress_class_ast(child));
                }
                has_class_child |= self.lang.is_class(ck);
            }
            match definition_compressed {
                Some(def) if !decorator_text.is_empty() => {
                    let full =
                        self.validated(node, format!("{}\n{def}", decorator_text.join("\n")));
                    let full = format!("{leading}{full}");
                    if has_class_child {
                        ex.structure.class_definitions.push(full);
                    } else {
                        ex.structure.function_signatures.push(full);
                    }
                }
                Some(def) => {
                    let full = self.validated(node, def);
                    ex.structure
                        .function_signatures
                        .push(format!("{leading}{full}"));
                }
                None => {}
            }
            ex.captured.insert(range);
            return;
        }
        // Function/method definitions.
        if self.lang.is_function(nt) {
            let leading = self.leading_comment_text(node, ex);
            let compressed = self.validated(node, self.compress_function_ast(node));
            ex.structure
                .function_signatures
                .push(format!("{leading}{compressed}"));
            ex.captured.insert(range);
            return;
        }
        // Class definitions — compress each method individually.
        if self.lang.is_class(nt) {
            let leading = self.leading_comment_text(node, ex);
            let compressed = self.validated(node, self.compress_class_ast(node));
            ex.structure
                .class_definitions
                .push(format!("{leading}{compressed}"));
            ex.captured.insert(range);
            if let Some(semi) = same_line_trailing_semicolon(node) {
                ex.captured.insert((semi.start_byte(), semi.end_byte()));
            }
            return;
        }
        // Type definitions.
        if self.lang.is_type(nt) {
            let leading = self.leading_comment_text(node, ex);
            ex.structure
                .type_definitions
                .push(format!("{leading}{}", self.node_text(node)));
            ex.captured.insert(range);
            return;
        }
        // Recurse.
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.visit(child, ex);
        }
    }

    /// Compress a function/method body. Mirrors `_compress_function_ast`.
    fn compress_function_ast(&self, node: Node) -> String {
        let start_row = node.start_position().row;
        let node_lines = self.node_lines(node);
        let node_text = node_lines.join("\n");

        let func_name = get_definition_name(node, self.code);
        let body_limit = get_body_limit(
            func_name.as_deref(),
            self.body_limits,
            self.config.max_body_lines,
        );

        if node_lines.len() as i64 <= body_limit + 2 {
            return node_text;
        }

        // Find the body node.
        let mut body_node: Option<Node> = None;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if self.lang.is_body(child.kind()) {
                body_node = Some(child);
                break;
            }
        }
        let Some(body_node) = body_node else {
            return node_text;
        };

        let node_start_line = start_row;
        let body_start_line = body_node.start_position().row;
        let body_end_line = body_node.end_position().row;
        let sig_end = body_start_line - node_start_line; // exclusive
        let body_end_rel = body_end_line - node_start_line + 1; // inclusive

        let signature_lines: Vec<&str>;
        let mut body_lines: Vec<&str>;
        let after_lines: Vec<&str>;
        let brace_in_signature: bool;

        if sig_end == 0 && !self.lang.uses_colon_after_signature {
            let first_line = node_lines[0];
            signature_lines = vec![first_line.trim_end()];
            body_lines = node_lines[1..body_end_rel].to_vec();
            after_lines = node_lines[body_end_rel..].to_vec();
            brace_in_signature = true;
        } else {
            signature_lines = node_lines[..sig_end].to_vec();
            body_lines = node_lines[sig_end..body_end_rel].to_vec();
            after_lines = node_lines[body_end_rel..].to_vec();
            brace_in_signature = false;
        }

        // Brace detection for non-colon languages. The opening-brace line
        // may also close a multi-line signature (Go's `) error {`).
        let mut opening_brace_line: Option<&str> = None;
        let mut closing_brace_line: Option<&str> = None;
        if !self.lang.uses_colon_after_signature {
            if !brace_in_signature && body_lines.first().is_some_and(|l| opens_body(l, body_node)) {
                opening_brace_line = Some(body_lines[0]);
                body_lines = body_lines[1..].to_vec();
            }
            if body_lines.last().is_some_and(|l| l.trim().ends_with('}')) {
                closing_brace_line = Some(body_lines[body_lines.len() - 1]);
                body_lines = body_lines[..body_lines.len() - 1].to_vec();
            }
        }

        // Python docstring handling via AST.
        let mut docstring_text = String::new();
        let mut ds_skip_lines: usize = 0;
        if self.language == CodeLanguage::Python && body_node.child_count() > 0 {
            let first_child = body_node.child(0).unwrap();
            // tree-sitter Python represents a docstring either as a bare
            // `string` node in the block or as an `expression_statement`
            // wrapping a `string`. Both map to the same docstring node.
            let mut ds_node: Option<Node> = None;
            if first_child.kind() == "string"
                || (first_child.kind() == "expression_statement"
                    && first_child.child_count() > 0
                    && first_child.child(0).unwrap().kind() == "string")
            {
                ds_node = Some(first_child);
            }
            if let Some(ds_node) = ds_node {
                let ds_lines_count = ds_node.end_position().row - ds_node.start_position().row + 1;
                let ds_start_rel = ds_node.start_position().row - body_node.start_position().row;

                match self.config.docstring_mode {
                    DocstringMode::Full => {
                        let endi = (ds_start_rel + ds_lines_count).min(body_lines.len());
                        if ds_start_rel < body_lines.len() {
                            docstring_text = body_lines[ds_start_rel..endi].join("\n");
                        }
                    }
                    DocstringMode::FirstLine => {
                        if ds_lines_count == 1 {
                            if let Some(l) = body_lines.get(ds_start_rel) {
                                docstring_text = (*l).to_string();
                            }
                        } else if let Some(first_ds_line) = body_lines.get(ds_start_rel).copied() {
                            docstring_text =
                                first_line_docstring(first_ds_line, &body_lines, ds_start_rel);
                        }
                    }
                    DocstringMode::Remove | DocstringMode::None => {}
                }
                ds_skip_lines = ds_start_rel + ds_lines_count;
            }
        }

        // Statement-based body truncation.
        let indent = if !body_lines.is_empty() {
            detect_indent(&body_lines)
        } else {
            "    ".to_string()
        };

        let mut ds_end_row: i64 = -1;
        if ds_skip_lines > 0 && body_node.child_count() > 0 {
            ds_end_row = (body_node.start_position().row + ds_skip_lines) as i64 - 1;
        }

        let skip =
            |kind: &str| matches!(kind, "{" | "}" | ";" | ",") || COMMENT_KINDS.contains(&kind);

        let mut raw_stmts: Vec<(usize, usize)> = Vec::new();
        let mut bcursor = body_node.walk();
        for child in body_node.children(&mut bcursor) {
            if (child.start_position().row as i64) <= ds_end_row
                || skip(child.kind())
                || !child.is_named()
            {
                continue;
            }
            // Go wraps body statements in one `statement_list`; treating it
            // as a single statement would swallow the closing-brace row.
            if child.kind() == "statement_list" {
                let mut icursor = child.walk();
                for inner in child.children(&mut icursor) {
                    if skip(inner.kind()) || !inner.is_named() {
                        continue;
                    }
                    raw_stmts.push((inner.start_position().row, inner.end_position().row));
                }
                continue;
            }
            raw_stmts.push((child.start_position().row, child.end_position().row));
        }
        // Statements can share a physical row (`a = 1; b = 2`). Rows are
        // kept whole, so merge overlapping ranges into one entry: keeping
        // both would emit the shared row twice, and dropping the later range
        // would lose continuation rows of a statement after the `;`.
        let mut body_stmts: Vec<(usize, usize)> = Vec::new();
        for (s_row, e_row) in raw_stmts {
            match body_stmts.last_mut() {
                Some(last) if s_row <= last.1 => last.1 = last.1.max(e_row),
                _ => body_stmts.push((s_row, e_row)),
            }
        }

        let total_body_lines_count: i64 =
            body_stmts.iter().map(|(s, e)| (*e - *s + 1) as i64).sum();

        let mut kept_lines: Vec<&str> = Vec::new();
        let mut kept_line_count: i64 = 0;
        for (s_row, e_row) in &body_stmts {
            let stmt_lines: Vec<&str> = self.code_lines[*s_row..=*e_row].to_vec();
            let stmt_line_count = stmt_lines.len() as i64;
            // `!kept_lines.is_empty()` == Python's `stmts_kept > 0` guard:
            // always keep at least the first statement.
            if kept_line_count + stmt_line_count > body_limit && !kept_lines.is_empty() {
                break;
            }
            kept_lines.extend(stmt_lines);
            kept_line_count += stmt_line_count;
        }

        let omitted_lines = total_body_lines_count - kept_line_count;

        // Assemble.
        let mut result_parts: Vec<String> = Vec::new();
        if !signature_lines.is_empty() {
            result_parts.extend(signature_lines.iter().map(|s| s.to_string()));
        } else {
            let sig_text = self.code[node.start_byte()..body_node.start_byte()].trim_end();
            result_parts.push(sig_text.to_string());
        }
        if let Some(ob) = opening_brace_line {
            result_parts.push(ob.to_string());
        }
        if !docstring_text.is_empty()
            && self.config.docstring_mode != DocstringMode::None
            && self.config.docstring_mode != DocstringMode::Remove
        {
            result_parts.push(docstring_text);
        }
        if !kept_lines.is_empty() {
            result_parts.extend(kept_lines.iter().map(|s| s.to_string()));
        }
        if omitted_lines > 0 {
            result_parts.push(make_omitted_comment(
                func_name.as_deref(),
                omitted_lines,
                &indent,
                self.lang.comment_prefix,
                self.analysis,
            ));
            if self.lang.uses_colon_after_signature {
                result_parts.push(format!("{indent}pass"));
            }
        }
        if let Some(cb) = closing_brace_line {
            result_parts.push(cb.to_string());
        } else if !after_lines.is_empty() {
            result_parts.extend(after_lines.iter().map(|s| s.to_string()));
        }

        result_parts.join("\n")
    }

    /// Compress a class by compressing each method individually. Mirrors
    /// `_compress_class_ast`.
    fn compress_class_ast(&self, node: Node) -> String {
        let start_row = node.start_position().row;
        let node_lines = self.node_lines(node);

        let mut body_node: Option<Node> = None;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if self.lang.is_class_body(child.kind()) {
                body_node = Some(child);
                break;
            }
        }
        let Some(body_node) = body_node else {
            return node_lines.join("\n");
        };

        let body_start_line = body_node.start_position().row;
        let sig_end = body_start_line - start_row;
        let mut header_lines: Vec<&str> = if sig_end > 0 {
            node_lines[..sig_end].to_vec()
        } else {
            vec![node_lines[0]]
        };
        if sig_end > 0 {
            // Brace languages open the member container on its start line,
            // which a multi-line header can share with its last fragment
            // (`impl<T> Foo<T> where T: Debug {`): keep that line whenever the
            // container starts with the brace, not only when it opens the line.
            let brace_line = node_lines[sig_end];
            let body_starts_with_brace = !self.lang.uses_colon_after_signature
                && self.code.as_bytes().get(body_node.start_byte()) == Some(&b'{');
            if brace_line.trim().starts_with('{') || body_starts_with_brace {
                header_lines.push(brace_line);
            }
        }

        let mut body_parts: Vec<String> = Vec::new();
        // Members on a header row (`class Marker { value = 1; }`) are already
        // emitted with it; re-reading their rows would duplicate the class.
        let mut last_processed_end = (start_row + header_lines.len()) as i64 - 1;
        let mut bcursor = body_node.walk();
        for child in body_node.children(&mut bcursor) {
            if !child.is_named() {
                continue;
            }
            let mut child_start = child.start_position().row;
            let mut child_end = child.end_position().row;
            if child.end_position().column == 0 && child_end > child_start {
                child_end -= 1;
            }
            // Statements can share a physical row (`x = 1; y = 2`): skip only
            // rows already emitted, keeping this node's continuation rows.
            if child_start as i64 <= last_processed_end {
                child_start = (last_processed_end + 1) as usize;
                if child_start > child_end {
                    continue;
                }
            }
            last_processed_end = child_end as i64;
            let child_text = self.lines_joined(child_start, child_end);

            let ck = child.kind();
            if self.lang.is_function(ck) {
                body_parts.push(self.compress_function_ast(child));
            } else if self.lang.decorator_node == Some(ck) {
                let mut decorator_lines: Vec<String> = Vec::new();
                let mut method_compressed: Option<String> = None;
                let mut dc = child.walk();
                for deco_child in child.children(&mut dc) {
                    if deco_child.kind() == "decorator" {
                        decorator_lines.push(self.lines_joined(
                            deco_child.start_position().row,
                            deco_child.end_position().row,
                        ));
                    } else if self.lang.is_function(deco_child.kind()) {
                        method_compressed = Some(self.compress_function_ast(deco_child));
                    }
                }
                match method_compressed {
                    Some(m) if !decorator_lines.is_empty() => {
                        body_parts.push(format!("{}\n{}", decorator_lines.join("\n"), m));
                    }
                    Some(m) => body_parts.push(m),
                    None => body_parts.push(child_text),
                }
            } else if self.lang.is_class(ck) {
                body_parts.push(self.compress_class_ast(child));
            } else if !child_text.trim().is_empty() {
                body_parts.push(child_text);
            }
        }

        let mut result_parts: Vec<String> = header_lines.iter().map(|s| s.to_string()).collect();
        result_parts.extend(body_parts);

        // Closing brace for brace languages: the container ends at the brace
        // (C++ `class_specifier` excludes the trailing `;`, re-added here so
        // it is not emitted again as top-level code).
        let body_end_line = body_node.end_position().row;
        if !self.lang.uses_colon_after_signature {
            if body_end_line != start_row {
                let closing_line = self.code_lines[body_end_line];
                let cut = column_cut(closing_line, body_node.end_position().column);
                let mut closing_text = closing_line[..cut].to_string();
                if same_line_trailing_semicolon(node).is_some() {
                    closing_text.push(';');
                }
                if !closing_text.trim().is_empty() {
                    result_parts.push(closing_text);
                }
            }
        } else {
            let body_end_rel = body_end_line - start_row + 1;
            result_parts.extend(node_lines[body_end_rel..].iter().map(|s| s.to_string()));
        }

        result_parts.join("\n")
    }
}

/// FIRST_LINE multi-line docstring reconstruction. Mirrors the inner block
/// of `_compress_function_ast` (DocstringMode.FIRST_LINE, multi-line).
fn first_line_docstring(first_ds_line: &str, body_lines: &[&str], ds_start_rel: usize) -> String {
    let ds_indent = leading_ws(first_ds_line);
    let stripped = first_ds_line.trim();

    const OPENERS: &[&str] = &["r\"\"\"", "r'''", "\"\"\"", "'''"];
    let mut quote = "\"\"\"";
    let mut content_start = 0usize;
    for opener in OPENERS {
        if stripped.starts_with(opener) {
            quote = &opener[opener.len() - 3..];
            content_start = opener.len();
            break;
        }
    }

    let mut first_content = stripped[content_start..].trim().to_string();
    for q in ["\"\"\"", "'''"] {
        if first_content.ends_with(q) {
            first_content = first_content[..first_content.len() - q.len()]
                .trim()
                .to_string();
        }
    }

    if !first_content.is_empty() {
        let prefix_part = &stripped[..content_start];
        format!("{ds_indent}{prefix_part}{first_content}{quote}")
    } else if ds_start_rel + 1 < body_lines.len() {
        let mut second_line = body_lines[ds_start_rel + 1].trim().to_string();
        for q in ["\"\"\"", "'''"] {
            if second_line.ends_with(q) {
                second_line = second_line[..second_line.len() - q.len()]
                    .trim()
                    .to_string();
            }
        }
        if !second_line.is_empty() {
            format!("{ds_indent}{quote}{second_line}{quote}")
        } else {
            first_ds_line.to_string()
        }
    } else {
        first_ds_line.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_round_int_is_half_to_even() {
        // Reference: CPython round(x) — ties to even.
        assert_eq!(py_round_int(0.5), 0);
        assert_eq!(py_round_int(1.5), 2);
        assert_eq!(py_round_int(2.5), 2);
        assert_eq!(py_round_int(3.5), 4);
        assert_eq!(py_round_int(-2.5), -2);
        assert_eq!(py_round_int(2.4), 2);
        assert_eq!(py_round_int(2.6), 3);
        assert_eq!(py_round_int(0.0), 0);
        assert_eq!(py_round_int(4.5), 4);
    }

    #[test]
    fn py_round3_matches_cpython() {
        // Reference: CPython round(x, 3) — correctly rounded, ties to even.
        assert_eq!(py_round3(1.0 / 3.0), 0.333);
        assert_eq!(py_round3(2.0 / 3.0), 0.667);
        assert_eq!(py_round3(0.0625), 0.062); // half-even (not 0.063)
        assert_eq!(py_round3(0.1235), 0.123);
        assert_eq!(py_round3(0.5005), 0.5);
        assert_eq!(py_round3(0.12345), 0.123);
        assert_eq!(py_round3(1.0), 1.0);
        assert_eq!(py_round3(0.524822695035461), 0.525);
    }

    #[test]
    fn estimate_tokens_uses_chars_div_4_min_1() {
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcdefgh"), 2);
        assert_eq!(estimate_tokens("a"), 1); // max(1, 0)
    }

    #[test]
    fn detect_language_basic() {
        let (lang, conf) = detect_language("import os\n\ndef f(x):\n    return x + 1\n");
        assert_eq!(lang, CodeLanguage::Python);
        assert!((0.3..=1.0).contains(&conf));

        let (lang, _) = detect_language("package main\n\nfunc main() {}\n");
        assert_eq!(lang, CodeLanguage::Go);

        let (lang, conf) = detect_language("");
        assert_eq!(lang, CodeLanguage::Unknown);
        assert_eq!(conf, 0.0);

        let (lang, _) = detect_language("just plain english prose with no code here at all");
        assert_eq!(lang, CodeLanguage::Unknown);
    }

    // CJK-aware relevance-query matching. Mirrors
    // tests/test_transforms/test_code_compressor_cjk.py (Python reference).

    #[test]
    fn cjk_query_isolates_wrapped_ascii_symbol() {
        // Full-width parens around the name must still tokenize parse_config out.
        let (words, lowered, has_cjk) =
            query_context_tokens("请重点保留（parse_config）的解析配置");
        assert!(has_cjk);
        assert!(words.contains("parse_config"));
        assert!(symbol_in_context("parse_config", &words, &lowered, has_cjk));
    }

    #[test]
    fn cjk_query_matches_short_ascii_name_glued_to_cjk() {
        // 'db' (len 2) glued to CJK has no delimiter to isolate it; the len>3
        // guard is relaxed for CJK so the substring fallback still matches.
        let (words, lowered, has_cjk) = query_context_tokens("请保留db相关的逻辑");
        assert!(has_cjk);
        assert!(symbol_in_context("db", &words, &lowered, has_cjk));
    }

    #[test]
    fn english_short_name_substring_still_gated() {
        // ASCII query unchanged: a short name that is only a substring (not a
        // token) of an English query must NOT match (avoids spurious boosts).
        let (words, lowered, has_cjk) = query_context_tokens("keep the database helper");
        assert!(!has_cjk);
        assert!(!symbol_in_context("db", &words, &lowered, has_cjk));
    }

    #[test]
    fn english_exact_token_match_unchanged() {
        let (words, lowered, has_cjk) = query_context_tokens("keep parse_config and helper");
        assert!(!has_cjk);
        assert!(symbol_in_context("parse_config", &words, &lowered, has_cjk));
        assert!(symbol_in_context("helper", &words, &lowered, has_cjk));
    }

    #[test]
    fn english_long_name_substring_fallback_unchanged() {
        // ASCII path, len>3 substring fallback: 'parse_config' is not a
        // standalone token but is a substring of 'parse_configs' -> must match.
        let (words, lowered, has_cjk) = query_context_tokens("parse_configs and related helpers");
        assert!(!has_cjk);
        assert!(!words.contains("parse_config"));
        assert!(symbol_in_context("parse_config", &words, &lowered, has_cjk));
    }

    #[test]
    fn empty_context_matches_nothing() {
        let (words, lowered, has_cjk) = query_context_tokens("");
        assert!(words.is_empty());
        assert_eq!(lowered, "");
        assert!(!has_cjk);
        assert!(!symbol_in_context("foo", &words, &lowered, has_cjk));
    }

    #[test]
    fn guard_counts_chars_not_bytes() {
        // Python's len() counts characters. A 4-char name that is >3 in chars
        // must take the substring fallback on an ASCII query even though a
        // byte-length comparison would agree here; conversely a 3-char name
        // must not, even when it is many bytes away from any CJK.
        let (words, lowered, has_cjk) = query_context_tokens("prefer the runs_fast variant");
        assert!(!has_cjk);
        assert!(symbol_in_context("runs", &words, &lowered, has_cjk));
        assert!(!symbol_in_context("run", &words, &lowered, has_cjk));
    }

    /// Symmetric pair of Python functions: identical raw importance signals,
    /// so any score difference comes only from the context boost.
    const CJK_BOOST_CODE: &str = "import os\n\n\
def run(config):\n    value = config.get(\"alpha\")\n    result = value + 1\n    total = result * 2\n    scaled = total - value\n    merged = scaled + result\n    print(merged)\n    print(scaled)\n    print(total)\n    return merged\n\n\
def keep(config):\n    value = config.get(\"beta\")\n    result = value + 2\n    total = result * 3\n    scaled = total - value\n    merged = scaled + result\n    print(merged)\n    print(scaled)\n    print(total)\n    return merged\n";

    fn score_of(result: &CodeCompressionResult, name: &str) -> f64 {
        result
            .symbol_scores
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
            .unwrap_or_else(|| panic!("no score for {name}: {:?}", result.symbol_scores))
    }

    #[test]
    fn cjk_context_boosts_named_symbol_end_to_end() {
        // Python reference: a CJK query with no spaces still boosts the ASCII
        // symbol it names ("run" glued to CJK, len 3 <= guard, has_cjk relaxes it).
        let c = CodeAwareCompressor::new(CodeCompressorConfig::default());
        let r = c.compress_with(CJK_BOOST_CODE, Some("python"), "修复run函数的报错");
        assert_eq!(score_of(&r, "run"), 1.0, "run must get the context boost");
        assert_eq!(score_of(&r, "keep"), 0.0);

        // ASCII query unchanged: "run" is only a substring of "runner" and the
        // len>3 guard is NOT relaxed without CJK -> no boost, symmetric scores.
        let r = c.compress_with(CJK_BOOST_CODE, Some("python"), "fix the runner");
        assert_eq!(score_of(&r, "run"), 0.5);
        assert_eq!(score_of(&r, "keep"), 0.5);
    }

    /// A function body whose first row holds two statements, followed by
    /// enough single-statement rows that the body is truncated.
    fn shared_line_body(first_line: &str, step: &str, indent: &str) -> String {
        (0..30)
            .map(|i| format!("{indent}{}", step.replace("{i}", &i.to_string())))
            .fold(format!("{indent}{first_line}"), |acc, line| {
                acc + "\n" + &line
            })
    }

    fn assert_emitted_once(compressed: &str, original: &str, needle: &str) {
        assert_ne!(compressed, original, "body must be truncated");
        assert_eq!(
            compressed.matches(needle).count(),
            1,
            "{needle:?} not emitted exactly once:\n{compressed}"
        );
    }

    #[test]
    fn statements_sharing_a_line_are_emitted_once() {
        // `count += 1; total += x` is two statements on one row. Emitting
        // that row once per statement runs both increments twice in the
        // compressed function. Rust twin of the Python fix in #4630.
        let c = CodeAwareCompressor::new(CodeCompressorConfig::default());
        let body = shared_line_body("count += 1; total += x", "step_{i} = do_{i}(x)", "    ");
        let code = format!("def process(x):\n{body}\n    return total\n");
        let r = c.compress_with(&code, Some("python"), "");
        assert_emitted_once(&r.compressed, &code, "count += 1; total += x");
    }

    #[test]
    fn continuation_after_a_shared_line_is_emitted_once() {
        // The statement after `;` continues onto the next row. Merging the
        // two ranges must keep that row exactly once: duplicating it breaks
        // the syntax, dropping it leaves an unclosed parenthesis.
        let c = CodeAwareCompressor::new(CodeCompressorConfig::default());
        let body = shared_line_body(
            "x = 1; y = (2 +\n               3)",
            "step_{i} = do_{i}(x)",
            "    ",
        );
        let code = format!("def process(x):\n{body}\n    return x + y\n");
        let r = c.compress_with(&code, Some("python"), "");
        assert_emitted_once(&r.compressed, &code, "x = 1; y = (2 +");
        assert_emitted_once(&r.compressed, &code, "               3)");
    }

    #[test]
    fn javascript_shared_declarations_are_emitted_once() {
        // In JavaScript the duplicate is a `let` redeclaration: a SyntaxError
        // at load time that tree-sitter still parses without ERROR nodes, so
        // `verify_syntax` cannot catch it.
        let c = CodeAwareCompressor::new(CodeCompressorConfig::default());
        let body = shared_line_body("let count = 0; let total = 0;", "step{i}(x);", "  ");
        let code = format!("function process(x) {{\n{body}\n  return total;\n}}\n");
        let r = c.compress_with(&code, Some("javascript"), "");
        assert_emitted_once(&r.compressed, &code, "let count = 0; let total = 0;");
    }

    #[test]
    fn empty_and_short_passthrough() {
        let c = CodeAwareCompressor::new(CodeCompressorConfig::default());
        let r = c.compress("");
        assert_eq!(r.compressed, "");
        assert_eq!(r.original_tokens, 0);
        assert_eq!(r.language, CodeLanguage::Unknown);

        let r = c.compress("def f(): pass");
        assert_eq!(r.compressed, "def f(): pass"); // < min_tokens → passthrough
        assert_eq!(r.compression_ratio, 1.0);
        assert_eq!(r.language, CodeLanguage::Unknown);
    }

    // ─── Safety checks ported from the Python reference ─────────────────

    fn eager() -> CodeAwareCompressor {
        CodeAwareCompressor::new(CodeCompressorConfig {
            min_tokens_for_compression: 1,
            enable_ccr: false,
            fallback_to_kompress: false,
            ..CodeCompressorConfig::default()
        })
    }

    /// A function long enough to be truncated at the default 5-line budget.
    fn long_python_fn(name: &str) -> String {
        let body: String = (0..12).map(|i| format!("    v{i} = {i} * 2\n")).collect();
        format!("def {name}(x):\n{body}    return x\n")
    }

    #[test]
    fn python_definition_after_top_level_code_is_returned_unchanged() {
        // #4630: declarations are assembled before top-level code, so the
        // class would be defined before `marker = 1` runs.
        // The long function makes the reordered rewrite shorter, so only the
        // ordering check (not the size guard) can return the input.
        let code = format!(
            "import decimal\nmarker = 1\nclass Money(decimal.Decimal):\n    pass\n\n{}",
            long_python_fn("convert")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
    }

    #[test]
    fn python_import_after_code_keeps_source_order() {
        // #4630: hoisting `import plugin` above the path update breaks it.
        let code = "import sys; sys.path.insert(0, 'vendor'); import plugin\n";
        let r = eager().compress_with(code, Some("python"), "");
        let out = &r.compressed;
        assert_ne!(out, code);
        assert!(out.lines().all(|l| l.trim() != ";"), "{out}");
        let (a, b, c) = (
            out.find("import sys").unwrap(),
            out.find("sys.path.insert").unwrap(),
            out.find("import plugin").unwrap(),
        );
        assert!(a < b && b < c, "{out}");
    }

    #[test]
    fn invalid_input_is_returned_unchanged_and_flagged_invalid() {
        // #4975: a fragment (file cut mid-function) was invalid before
        // compression; it goes back unchanged and reports invalid syntax.
        let code = format!("{}def cut(y):\n    return (y +\n", long_python_fn("whole"));
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
        assert!(!r.syntax_valid);
    }

    #[test]
    fn rust_attributes_stay_attached_to_their_items() {
        // #4624: outer attributes are siblings of the item they decorate.
        let body: String = (0..10)
            .map(|i| format!("        let v{i} = {i};\n"))
            .collect();
        let code = format!(
            "use std::fmt;\n\n#[derive(Debug, Clone)]\npub struct Point {{\n    x: i32,\n}}\n\n\
             impl Point {{\n    #[inline]\n    pub fn new() -> Self {{\n{body}        Point {{ x: 0 }}\n    }}\n}}\n\n\
             /// Doc comment.\n#[must_use]\npub fn helper() -> i32 {{\n{body}        0\n}}\n"
        );
        let r = eager().compress_with(&code, Some("rust"), "");
        assert_ne!(r.compressed, code);
        assert!(
            r.compressed
                .contains("#[derive(Debug, Clone)]\npub struct Point {"),
            "{}",
            r.compressed
        );
        assert!(
            r.compressed
                .contains("/// Doc comment.\n#[must_use]\npub fn helper()"),
            "{}",
            r.compressed
        );
        assert!(
            r.compressed.contains("    #[inline]\n    pub fn new()"),
            "{}",
            r.compressed
        );
    }

    #[test]
    fn multi_line_class_header_keeps_its_opening_brace() {
        // #4623: the member list's `{` shares a line with the header's tail.
        let body: String = (0..10)
            .map(|i| format!("        let v{i} = {i};\n"))
            .collect();
        let code = format!(
            "impl<T> Wrapper<T>\nwhere T: std::fmt::Debug {{\n    fn show(&self) -> usize {{\n{body}        0\n    }}\n}}\n"
        );
        let r = eager().compress_with(&code, Some("rust"), "");
        assert_ne!(r.compressed, code);
        assert!(
            r.compressed
                .starts_with("impl<T> Wrapper<T>\nwhere T: std::fmt::Debug {\n"),
            "{}",
            r.compressed
        );
        assert!(r.compressed.contains("lines omitted"), "{}", r.compressed);
        assert!(r.syntax_valid);
    }

    #[test]
    fn line_numbered_python_is_returned_unchanged() {
        // A Read tool result (`cat -n` style) is not Python source.
        let source = format!(
            "import os\n\n{}\n\n{}",
            long_python_fn("f"),
            long_python_fn("g")
        );
        let code: String = source
            .lines()
            .enumerate()
            .map(|(i, l)| format!("{}\t{l}\n", i + 1))
            .collect();
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
        // Declined as invalid input, not merely by the size guard.
        assert!(!r.syntax_valid);
    }

    #[test]
    fn a_rewrite_that_is_not_shorter_is_not_shipped() {
        // The `use` inside the uncaptured `mod` is hoisted while the module is
        // also kept verbatim, so the rewrite is longer than the input.
        let body: String = (0..10)
            .map(|i| format!("        let v{i} = {i};\n"))
            .collect();
        let code = format!(
            "#[cfg(test)]\nmod tests {{\n    use super::*;\n    use std::collections::HashMap;\n\n\
             fn check() {{\n{body}    }}\n}}\n"
        );
        let r = eager().compress_with(&code, Some("rust"), "");
        assert_eq!(r.compressed, code);
    }

    #[test]
    fn language_aliases_and_unknown_hints() {
        let code = long_python_fn("f");
        let r = eager().compress_with(&code, Some("py"), "");
        assert_eq!(r.language, CodeLanguage::Python);
        assert_ne!(r.compressed, code);
        // An unrecognized hint falls back to detection instead of Unknown.
        let r = eager().compress_with(&code, Some("text"), "");
        assert_eq!(r.language, CodeLanguage::Python);
        assert_ne!(r.compressed, code);
    }

    #[test]
    fn shell_and_perl_are_returned_unchanged() {
        let sh = "#!/bin/bash\nset -euo pipefail\nfor f in *.txt; do\n  if [ -s \"$f\" ]; then\n    echo \"$f\"\n  fi\ndone\n";
        let r = eager().compress_with(sh, Some("sh"), "");
        assert_eq!(
            (r.language, r.compressed.as_str()),
            (CodeLanguage::Bash, sh)
        );
        let pl = "use strict;\nmy $x = 1;\nsub add {\n  my ($a, $b) = @_;\n  return $a + $b;\n}\n";
        let r = eager().compress_with(pl, Some("perl"), "");
        assert_eq!(
            (r.language, r.compressed.as_str()),
            (CodeLanguage::Perl, pl)
        );
    }

    #[test]
    fn syntax_breaker_trips_after_ten_failures_and_reopens_after_cooldown() {
        use std::time::Instant;
        let mut b = syntax_breaker::Breaker::default();
        let t0 = Instant::now();
        let lang = CodeLanguage::Typescript;
        for _ in 0..10 {
            assert_eq!(b.record(lang, true, t0), None);
        }
        for i in 0..9 {
            assert_eq!(b.record(lang, false, t0), None, "failure {i}");
        }
        assert!(!b.is_open(lang, t0));
        assert_eq!(b.record(lang, false, t0), Some(10));
        assert!(b.is_open(lang, t0));
        assert!(!b.is_open(CodeLanguage::Python, t0));
        let later = t0 + syntax_breaker::COOLDOWN;
        assert!(!b.is_open(lang, later));
        // The window was cleared: one more failure does not re-trip it.
        assert_eq!(b.record(lang, false, later), None);
    }

    #[test]
    fn outcomes_recorded_while_open_do_not_carry_into_the_next_window() {
        use std::time::Instant;
        let mut b = syntax_breaker::Breaker::default();
        let t0 = Instant::now();
        let lang = CodeLanguage::Go;
        for _ in 0..10 {
            b.record(lang, false, t0);
        }
        assert!(b.is_open(lang, t0));
        // Late failures from compressions already in flight when it opened.
        for _ in 0..9 {
            assert_eq!(b.record(lang, false, t0), None);
        }
        let later = t0 + syntax_breaker::COOLDOWN;
        // After the cooldown a single failure must not re-trip it.
        assert_eq!(b.record(lang, false, later), None);
        assert!(!b.is_open(lang, later));
    }

    #[test]
    fn an_open_breaker_returns_the_input_unchanged() {
        // Another test toggles HEADROOM_CODE_SYNTAX_BREAKER.
        let _env = crate::test_support::env_lock();
        // Java is not compressed by any other test in this binary, so
        // tripping its process-wide breaker here affects no other test.
        let methods: String = (0..3)
            .map(|i| {
                let body: String = (0..10)
                    .map(|j| format!("        int v{j} = {j};\n"))
                    .collect();
                format!("    public int m{i}() {{\n{body}        return {i};\n    }}\n")
            })
            .collect();
        let code = format!("public class Box {{\n{methods}}}\n");
        assert_ne!(
            eager().compress_with(&code, Some("java"), "").compressed,
            code
        );
        for _ in 0..10 {
            syntax_breaker::record(CodeLanguage::Java, false);
        }
        let r = eager().compress_with(&code, Some("java"), "");
        assert_eq!(r.compressed, code);
    }

    fn perl_script() -> String {
        let subs: String = (0..6)
            .map(|i| {
                format!(
                    "sub handler_{i} {{\n    my ($path, $opts) = @_;\n    my $count = 0;\n    \
                     for my $line (split /\\n/, $path) {{\n        $count++ if $line =~ /x{i}/;\n    }}\n    \
                     return $count;\n}}\n\n"
                )
            })
            .collect();
        format!("#!/usr/bin/perl\nuse strict;\nuse warnings;\n\nmy %seen;\n\n{subs}")
    }

    fn bash_script() -> String {
        let fns: String = (0..6)
            .map(|i| {
                format!(
                    "deploy_{i}() {{\n  local target=\"${{1:-prod}}\"\n  if [[ -z \"$target\" ]]; then\n    \
                     return 1\n  fi\n  for f in ./build/{i}/*; do\n    cp \"$f\" \"/srv/$target/\"\n  \
                     done\n}}\n\n"
                )
            })
            .collect();
        format!("#!/bin/bash\nset -euo pipefail\n\n{fns}")
    }

    #[test]
    fn undetected_perl_and_detected_bash_are_returned_unchanged() {
        // No hint: the live-zone dispatcher calls `compress` without one.
        let perl = perl_script();
        let r = eager().compress(&perl);
        assert_eq!(
            (r.language, r.compressed.as_str()),
            (CodeLanguage::Unknown, perl.as_str())
        );
        let sh = bash_script();
        let r = eager().compress(&sh);
        assert_eq!(
            (r.language, r.compressed.as_str()),
            (CodeLanguage::Bash, sh.as_str())
        );
    }

    // ─── Review fixes ────────────────────────────────────────────────────

    #[test]
    fn one_line_class_is_emitted_once() {
        let body: String = (0..10).map(|i| format!("  const v{i} = {i};\n")).collect();
        let code =
            format!("class Marker {{ value = 1; }}\n\nfunction run(x) {{\n{body}  return x;\n}}\n");
        let r = eager().compress_with(&code, Some("javascript"), "");
        assert_ne!(r.compressed, code);
        assert_eq!(
            r.compressed.matches("class Marker").count(),
            1,
            "{}",
            r.compressed
        );
    }

    #[test]
    fn multibyte_comment_before_a_declaration_keeps_its_modifiers() {
        let body: String = (0..10).map(|i| format!("  const v{i} = {i};\n")).collect();
        let code = format!("export /* 日本語 */ async function f(x) {{\n{body}  return x;\n}}\n");
        let r = eager().compress_with(&code, Some("javascript"), "");
        assert_ne!(r.compressed, code);
        assert!(
            r.compressed
                .starts_with("export /* 日本語 */ async function f(x) {"),
            "{}",
            r.compressed
        );
    }

    #[test]
    fn opening_brace_followed_by_a_comment_is_kept() {
        let body: String = (0..10).map(|i| format!("    int v{i} = {i};\n")).collect();
        let code = format!("int run(int x)\n{{ // initialise the state\n{body}    return x;\n}}\n");
        let r = eager().compress_with(&code, Some("c"), "");
        assert_ne!(r.compressed, code);
        assert!(
            r.compressed.contains("{ // initialise the state\n"),
            "{}",
            r.compressed
        );
        assert!(r.syntax_valid);
    }

    #[test]
    fn detached_python_comment_does_not_block_compression() {
        let code = format!(
            "import json\n\n# Public handlers\n\n{}",
            long_python_fn("handle")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_ne!(r.compressed, code);
        assert!(
            r.compressed.contains("# Public handlers"),
            "{}",
            r.compressed
        );
        // A real statement in the same place still keeps the order.
        let code = format!(
            "import json\n\nREADY = json.dumps(1)\n\n{}",
            long_python_fn("handle")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
    }

    #[test]
    fn python_class_using_an_earlier_function_is_returned_unchanged() {
        // Classes are assembled before functions; `@register` would run
        // before `register` exists.
        let code = format!(
            "def register(cls):\n    return cls\n\n# Public handlers\n\n@register\nclass Handler:\n    pass\n\n{}",
            long_python_fn("helper")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
        // A method, parameter or class attribute that merely shares an
        // earlier function's name is a binding in the class namespace, not
        // a use, so the module still compresses.
        let code = format!(
            "def register(cls):\n    return cls\n\nclass Handler:\n    register = 1\n\n    \
             def register(self, register=None):\n        return register\n\n{}",
            long_python_fn("helper")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_ne!(r.compressed, code);
        // Starred, tuple and augmented assignments use their values.
        for statement in [
            "*rest, last = register(1, 2)",
            "first, second = register, 2",
            "count = 0\n    count += register(1)",
            "slots = {}\n    slots[register] = 1",
            "slots = {}\n    *slots[register], tail = (1, 2)",
            "first, *register.handlers = ('a', 'b')",
        ] {
            let code = format!(
                "def register(cls):\n    return cls\n\nclass Handler:\n    {statement}\n\n{}",
                long_python_fn("helper")
            );
            let r = eager().compress_with(&code, Some("python"), "");
            assert_eq!(r.compressed, code, "{statement}");
        }
        // A starred or unpacked target named like it is only a binding.
        let code = format!(
            "def register(cls):\n    return cls\n\nclass Handler:\n    *register, other = (1, 2)\n\n{}",
            long_python_fn("helper")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_ne!(r.compressed, code);
        // A default value naming it is a use.
        let code = format!(
            "def register(cls):\n    return cls\n\nclass Handler:\n    \
             def run(self, hook=register):\n        return hook\n\n{}",
            long_python_fn("helper")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
        // A class that uses no earlier function still compresses.
        let code = format!(
            "def register(cls):\n    return cls\n\nclass Handler:\n    pass\n\n{}",
            long_python_fn("helper")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_ne!(r.compressed, code);
    }

    #[test]
    fn continued_comment_on_the_brace_row_keeps_statements_executable() {
        let body: String = (0..10).map(|i| format!("    out[{i}] = {i};\n")).collect();
        let code = format!(
            "void run(int *out)\n{{ // setup \\\n   continues here\n    *out = 1;\n{body}}}\n"
        );
        let r = eager().compress_with(&code, Some("c"), "");
        // Either unchanged, or `*out = 1;` is still on a code row.
        if r.compressed != code {
            assert!(
                r.compressed.contains("continues here\n    *out = 1;"),
                "{}",
                r.compressed
            );
        }
    }

    #[test]
    fn python_recovery_spends_at_most_its_parse_budget() {
        // In the recovery pass every changed definition costs one module
        // parse; past the budget a definition keeps its original text.
        for (n, compressed) in [
            (MAX_RECOVERY_PARSES, MAX_RECOVERY_PARSES),
            (MAX_RECOVERY_PARSES + 1, MAX_RECOVERY_PARSES),
        ] {
            let code: String = (0..n)
                .map(|i| format!("{}\n", long_python_fn(&format!("f{i}"))))
                .collect();
            let (out, _, _) = eager()
                .compress_with_ast(&code, CodeLanguage::Python, "", true)
                .expect("parses");
            assert_eq!(out.matches("lines omitted").count(), compressed, "n={n}");
            if n > MAX_RECOVERY_PARSES {
                // The last definition is past the budget and stays whole.
                assert!(out.contains(
                    &long_python_fn(&format!("f{}", n - 1))
                        .trim_end()
                        .to_string()
                ));
            }
        }
    }

    #[test]
    fn unambiguous_unlinked_languages_win_detection_and_pass_through() {
        // PHP and C# have no linked grammar; a competing grammar
        // (JavaScript, Java) must not be selected over their own markers.
        let php = "<?php\nfunction greet() { return \"hello\"; }\n";
        let cs = "using System;\nnamespace Example {\n    public class Greeter {\n        \
                  public int Value { get; set; }\n    }\n}\n";
        for (code, lang) in [(php, CodeLanguage::Php), (cs, CodeLanguage::Csharp)] {
            assert_eq!(detect_language(code), (lang, 1.0));
            let r = eager().compress(code);
            assert_eq!((r.language, r.compressed.as_str()), (lang, code));
        }
    }

    /// Send `code` as a tool_result through the real live-zone dispatcher
    /// (the route the proxy uses).
    fn live_zone_outcome(code: &str) -> crate::transforms::live_zone::LiveZoneOutcome {
        use crate::transforms::live_zone::{compress_anthropic_live_zone, AuthMode};
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "toolu_live", "content": code,
            }]}],
        }))
        .unwrap();
        compress_anthropic_live_zone(&body, 0, AuthMode::Payg, "claude-sonnet-4-6")
            .expect("dispatcher accepts the body")
    }

    #[test]
    fn php_and_csharp_reach_the_code_compressor_and_pass_through_on_the_live_route() {
        use crate::transforms::live_zone::{BlockAction, LiveZoneOutcome};
        let php: String = std::iter::once("<?php\n".to_string())
            .chain((0..30).map(|i| {
                format!("function greet{i}($name) {{\n    $greeting = \"hello \" . $name;\n    return $greeting;\n}}\n\n")
            }))
            .collect();
        let classes: String = (0..20)
            .map(|i| {
                format!(
                    "    public class Greeter{i} {{\n        public int Value {{ get; set; }}\n        \
                     public string Name {{ get; set; }}\n    }}\n"
                )
            })
            .collect();
        let cs = format!("using System;\nnamespace Example {{\n{classes}}}\n");
        for (code, lang) in [(&php, CodeLanguage::Php), (&cs, CodeLanguage::Csharp)] {
            assert_eq!(detect_language(code).0, lang);
            match live_zone_outcome(code) {
                LiveZoneOutcome::NoChange { manifest } => assert!(
                    matches!(
                        manifest.block_outcomes[0].action,
                        BlockAction::NoCompressionApplied { ref content_type } if content_type == "source_code"
                    ),
                    "{lang:?}: {:?}",
                    manifest.block_outcomes[0].action
                ),
                other => panic!("{lang:?} block was rewritten: {other:?}"),
            }
        }
    }

    /// True when the live-zone route rewrote `code`.
    fn live_zone_rewrites(code: &str) -> bool {
        matches!(
            live_zone_outcome(code),
            crate::transforms::live_zone::LiveZoneOutcome::Modified { .. }
        )
    }

    fn long_typescript() -> String {
        (0..8)
            .map(|i| {
                let body: String = (0..12).map(|j| format!("  const v{j} = {j} * 2;\n")).collect();
                format!("function handler{i}(input: string): number {{\n{body}  return input.length;\n}}\n\n")
            })
            .collect()
    }

    #[test]
    fn breaker_pauses_a_failing_language_on_the_live_zone_route() {
        // No other test in this binary compresses TypeScript, so this test
        // owns its process-wide breaker state; Python is only compressed
        // here, never paused.
        let _env = crate::test_support::env_lock();
        std::env::remove_var("HEADROOM_CODE_SYNTAX_BREAKER");
        let ts = long_typescript();
        let py: String = (0..16)
            .map(|i| long_python_fn(&format!("handler{i}")))
            .collect();
        assert!(
            live_zone_rewrites(&ts),
            "TypeScript block must be compressible"
        );
        assert!(live_zone_rewrites(&py), "Python block must be compressible");

        // Every TypeScript rewrite now fails validation: ten of them open
        // the breaker (each is discarded, so the block passes through).
        test_seam::force_invalid_output(CodeLanguage::Typescript, true);
        for _ in 0..10 {
            assert!(!live_zone_rewrites(&ts));
        }
        test_seam::force_invalid_output(CodeLanguage::Typescript, false);

        // (a) The breaker is open: TypeScript passes through even though its
        // rewrites would validate again.
        assert!(!live_zone_rewrites(&ts));
        // (b) Another language still compresses.
        assert!(live_zone_rewrites(&py));
        // (c) The opt-out restores compression for the paused language.
        std::env::set_var("HEADROOM_CODE_SYNTAX_BREAKER", "0");
        assert!(live_zone_rewrites(&ts));
        std::env::remove_var("HEADROOM_CODE_SYNTAX_BREAKER");
    }
}
