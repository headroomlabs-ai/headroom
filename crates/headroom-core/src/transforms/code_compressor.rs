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

use std::collections::{BTreeSet, HashMap, HashSet};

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
    /// Member-list node types of classes; empty means `body_node_types`.
    class_body_node_types: &'static [&'static str],
    /// Wrappers whose member list is compressed like a class body (C++
    /// namespaces and `extern "C"` blocks, Rust inline modules).
    container_node_types: &'static [&'static str],
    /// Wrappers that prefix exactly one declaration (C++ `template <...>`):
    /// the prefix is kept and the declaration it wraps is compressed.
    prefix_wrapper_node_types: &'static [&'static str],
    /// Emit the output in source order instead of grouped by kind. C and C++
    /// declare before use: grouping moved a namespace above the `#define` or
    /// `constexpr` it uses. JavaScript and TypeScript evaluate top-level code
    /// in order: grouping put `export const name = Base.name;` above
    /// `export class Base`. Mirrors `LangConfig.source_ordered`.
    source_ordered: bool,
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
    fn is_container(&self, k: &str) -> bool {
        self.container_node_types.contains(&k)
    }
    fn is_prefix_wrapper(&self, k: &str) -> bool {
        self.prefix_wrapper_node_types.contains(&k)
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
            container_node_types: &[],
            prefix_wrapper_node_types: &[],
            source_ordered: false,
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
            container_node_types: &[],
            prefix_wrapper_node_types: &[],
            source_ordered: true,
        },
        CodeLanguage::Typescript => LangConfig {
            import_nodes: &["import_statement", "import_declaration"],
            function_nodes: &["function_declaration", "method_definition"],
            class_nodes: &["class_declaration", "abstract_class_declaration"],
            type_nodes: &["interface_declaration", "type_alias_declaration"],
            body_node_types: &["statement_block"],
            decorator_node: None,
            comment_prefix: "//",
            uses_colon_after_signature: false,
            package_node: None,
            class_body_node_types: &["class_body"],
            container_node_types: &[],
            prefix_wrapper_node_types: &[],
            source_ordered: true,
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
            container_node_types: &[],
            prefix_wrapper_node_types: &[],
            source_ordered: false,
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
            // Inline modules (`mod tests { ... }`); `mod name;` has no body.
            container_node_types: &["mod_item"],
            prefix_wrapper_node_types: &[],
            // `macro_rules!` is textually scoped: grouping moved a function or
            // module above the macro it invokes.
            source_ordered: true,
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
            container_node_types: &[],
            prefix_wrapper_node_types: &[],
            source_ordered: false,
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
            container_node_types: &[],
            prefix_wrapper_node_types: &[],
            source_ordered: true,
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
            // `declaration_list` is the member list of namespaces and
            // `extern "C" { ... }` blocks; classes use `field_declaration_list`.
            class_body_node_types: &["field_declaration_list", "declaration_list"],
            container_node_types: &["namespace_definition", "linkage_specification"],
            prefix_wrapper_node_types: &["template_declaration"],
            source_ordered: true,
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

#[derive(Default, Clone)]
struct CodeStructure {
    /// Uncaptured top-level nodes before the first captured one (license
    /// banners, module comments): emitted first, in original order.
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
    /// Set when grouping by kind would move a Python definition or import
    /// above an earlier definition: assemble in source order instead.
    keep_source_order: bool,
    /// `(start_byte, end_byte, text)` per emitted top-level fragment, filled
    /// for languages with `LangConfig::source_ordered` and for Python.
    source_order: Vec<(usize, usize, String)>,
}

/// Bucket lengths of a [`CodeStructure`], taken before a root node is
/// visited so the visit can be undone by truncation.
struct StructureLengths {
    header_code: usize,
    imports: usize,
    type_definitions: usize,
    class_definitions: usize,
    function_signatures: usize,
    function_bodies: usize,
    top_level_code: usize,
    other: usize,
    reorder_unsafe: bool,
    source_order: usize,
}

impl CodeStructure {
    fn lengths(&self) -> StructureLengths {
        StructureLengths {
            header_code: self.header_code.len(),
            imports: self.imports.len(),
            type_definitions: self.type_definitions.len(),
            class_definitions: self.class_definitions.len(),
            function_signatures: self.function_signatures.len(),
            function_bodies: self.function_bodies.len(),
            top_level_code: self.top_level_code.len(),
            other: self.other.len(),
            reorder_unsafe: self.reorder_unsafe,
            source_order: self.source_order.len(),
        }
    }

    fn truncate_to(&mut self, lengths: &StructureLengths) {
        self.header_code.truncate(lengths.header_code);
        self.imports.truncate(lengths.imports);
        self.type_definitions.truncate(lengths.type_definitions);
        self.class_definitions.truncate(lengths.class_definitions);
        self.function_signatures
            .truncate(lengths.function_signatures);
        self.function_bodies.truncate(lengths.function_bodies);
        self.top_level_code.truncate(lengths.top_level_code);
        self.other.truncate(lengths.other);
        self.reorder_unsafe = lengths.reorder_unsafe;
        self.source_order.truncate(lengths.source_order);
    }
}

/// Mutable state of one structure extraction: the structure being built,
/// the captured byte ranges in capture order (rollback truncates them), and
/// import entries keyed by start byte in insertion order.
#[derive(Default)]
struct ExtractState {
    structure: CodeStructure,
    captured: Vec<(usize, usize)>,
    import_entries: Vec<(usize, String)>,
}

const COMMENT_NODE_TYPES: &[&str] = &["comment", "line_comment", "block_comment"];
/// Grammar siblings that decorate the following declaration (Rust outer
/// attributes: `#[derive(...)]`, `#[cfg(...)]`).
const ATTACHED_NODE_TYPES: &[&str] = &["attribute_item"];

/// Whether a body's last token, ignoring trailing comments, is `}`.
/// Mirrors `_ends_with_closing_brace`.
fn ends_with_closing_brace(body_node: Node) -> bool {
    let mut cursor = body_node.walk();
    let children: Vec<Node> = body_node.children(&mut cursor).collect();
    children
        .iter()
        .rev()
        .find(|c| !COMMENT_NODE_TYPES.contains(&c.kind()))
        .is_some_and(|c| c.kind() == "}")
}

fn is_comment(node: Node) -> bool {
    COMMENT_NODE_TYPES.contains(&node.kind())
}

/// A trailing `;` sibling on the declaration's last line (C++ `class X {};`).
/// Same-row block comments in between are stepped over: in
/// `class S {} /* note */;` the `;` still ends the class declaration.
/// Mirrors `_get_same_line_trailing_semicolon`.
fn same_line_trailing_semicolon(node: Node) -> Option<Node> {
    let row = node.end_position().row;
    let mut sibling = node.next_sibling();
    while let Some(s) = sibling {
        if !(is_comment(s) && s.start_position().row == row && s.end_position().row == row) {
            break;
        }
        sibling = s.next_sibling();
    }
    sibling.filter(|n| n.kind() == ";" && n.start_position().row == row)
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
    /// qname → position in `calls`.
    call_index: HashMap<String, usize>,
    /// Short name → position of the first qualified key in `calls` ending in
    /// `.short_name` (insertion order).
    calls_by_short_name: HashMap<String, usize>,
}

impl SymbolAnalysis {
    fn new(
        scores: Vec<(String, f64)>,
        calls: Vec<(String, BTreeSet<String>)>,
        bare_names: HashMap<String, String>,
        body_line_counts: HashMap<String, i64>,
    ) -> Self {
        let mut call_index = HashMap::with_capacity(calls.len());
        let mut calls_by_short_name = HashMap::new();
        for (i, (key, _)) in calls.iter().enumerate() {
            call_index.entry(key.clone()).or_insert(i);
            if let Some((_, short)) = key.rsplit_once('.') {
                calls_by_short_name.entry(short.to_string()).or_insert(i);
            }
        }
        Self {
            scores,
            calls,
            bare_names,
            body_line_counts,
            call_index,
            calls_by_short_name,
        }
    }

    /// The `calls` entry for a function: its own name, else the first
    /// qualified key ending in `.func_name` (insertion order). Mirrors
    /// `_SymbolAnalysis.call_key`; the indexes replace a scan of every key
    /// per compressed body, which was quadratic in the number of functions.
    fn call_entry(&self, func_name: &str) -> Option<&BTreeSet<String>> {
        let i = if let Some(&i) = self.call_index.get(func_name) {
            Some(i)
        } else if func_name.contains('.') {
            // Not a bare identifier: keep the plain suffix scan.
            let suffix = format!(".{func_name}");
            self.calls.iter().position(|(k, _)| k.ends_with(&suffix))
        } else {
            self.calls_by_short_name.get(func_name).copied()
        };
        i.map(|i| &self.calls[i].1)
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
    if let Some(called) = func_name
        .filter(|f| !f.is_empty())
        .and_then(|f| analysis.call_entry(f))
    {
        if !called.is_empty() {
            // BTreeSet iterates sorted == Python sorted(called).
            let sorted_calls: Vec<&str> = called.iter().take(5).map(|s| s.as_str()).collect();
            calls_info = format!("; calls: {}", sorted_calls.join(", "));
            if called.len() > 5 {
                calls_info.push_str(&format!(" +{} more", called.len() - 5));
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

fn php_open_tag() -> &'static regex::Regex {
    static TAG: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    TAG.get_or_init(|| regex::Regex::new(r"(?m)^\x{feff}?<\?php(?:\s|$)").expect("valid regex"))
}

/// A recognized language without a linked grammar whose own marker is in
/// `sample`, with the byte offsets of each marker occurrence: a `<?php` open
/// tag opening the file or a line, or a C# `using X;` directive or
/// auto-property (`get; set;`). Bash is decided earlier, by its shebang.
fn unlinked_language_marker(
    sample: &str,
    candidates: &[(CodeLanguage, i64)],
) -> Option<(CodeLanguage, Vec<usize>)> {
    let has = |lang: CodeLanguage| candidates.iter().any(|(l, s)| *l == lang && *s > 0);
    // Offset of the first non-blank character of each match.
    let starts = |re: &regex::Regex| -> Vec<usize> {
        re.find_iter(sample)
            .map(|m| m.start() + (m.as_str().len() - m.as_str().trim_start().len()))
            .collect()
    };
    if has(CodeLanguage::Php) {
        let at = starts(php_open_tag());
        if !at.is_empty() {
            return Some((CodeLanguage::Php, at));
        }
    }
    if has(CodeLanguage::Csharp) {
        let csharp = prefilter::patterns()
            .iter()
            .find(|(l, _)| *l == CodeLanguage::Csharp)
            .map(|(_, p)| p)
            .expect("prefilter table covers C#");
        let mut at = starts(&csharp[0]);
        at.extend(starts(&csharp[3]));
        if !at.is_empty() {
            return Some((CodeLanguage::Csharp, at));
        }
    }
    None
}

/// What a shebang opening the input says about its interpreter.
#[derive(Debug, PartialEq, Eq)]
enum Shebang {
    /// No `#!` line.
    Absent,
    /// The basename of the program it runs (`bash`, `deno`, `python3`).
    Program(String),
    /// A form whose program cannot be read with confidence: it may neither
    /// label the input nor let another grammar rewrite it.
    Ambiguous,
}

/// The bytes newer GNU env `-S` splits on: space, tab, newline, vertical
/// tab, form feed and carriage return. coreutils 8.32 splits only on space,
/// tab and newline and keeps the other three inside a word, so a `-S`
/// string holding one reads differently by version.
const ENV_SPLIT_SEPARATORS: [char; 6] = [' ', '\t', '\n', '\u{b}', '\u{c}', '\r'];

/// Split an `env -S` string as GNU env does, conservatively: space, tab and
/// newline separate, `'...'` and `"..."` quote. A vertical tab, form feed or
/// carriage return anywhere (the splitting depends on the coreutils
/// version), escapes, `$` expansion and unbalanced quotes yield `None`.
/// The flag records whether an unquoted comment ended the argument list.
fn split_env_string(s: &str) -> Option<(Vec<String>, bool)> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote: Option<char> = None;
    for c in s.chars() {
        match (quote, c) {
            (_, '\u{b}' | '\u{c}' | '\r') => return None,
            (Some(q), c) if c == q => quote = None,
            (Some('"'), '\\' | '$') => return None,
            (Some(_), c) => word.get_or_insert_with(String::new).push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                word.get_or_insert_with(String::new);
            }
            (None, '\\' | '$') => return None,
            (None, '#') if word.is_none() => return Some((words, true)),
            (None, ' ' | '\t' | '\n') => words.extend(word.take()),
            (None, c) => word.get_or_insert_with(String::new).push(c),
        }
    }
    if quote.is_some() {
        return None;
    }
    words.extend(word);
    Some((words, false))
}

/// Read the shebang opening `sample`. A direct interpreter path names its
/// basename. For `env`, options are parsed as GNU env does: `-S` /
/// `--split-string` splits the rest with quotes, `-i`/`-0`/`-v` flags are
/// skipped, `-u NAME`, `-C DIR`, `--unset=NAME` and `--chdir=DIR` take a
/// value, and `VAR=value` assignments precede the program. Anything else
/// makes the shebang ambiguous.
fn read_shebang(sample: &str) -> Shebang {
    fn base(path: &str) -> &str {
        path.rsplit('/').next().unwrap_or_default()
    }

    let Some(rest) = sample
        .trim_start_matches('\u{feff}')
        .lines()
        .next()
        .and_then(|l| l.strip_prefix("#!"))
    else {
        return Shebang::Absent;
    };
    let rest = rest.trim();
    let (path, args) = rest.split_once([' ', '\t']).unwrap_or((rest, ""));
    // A word outside `-S` holding a quote, escape, `$` or a byte only `-S`
    // would split on (vertical tab, form feed, carriage return) cannot be
    // read with confidence.
    let unquoted =
        |w: &str| !w.contains(['\'', '"', '\\', '$']) && !w.contains(ENV_SPLIT_SEPARATORS);
    if path.is_empty() || !unquoted(path) {
        return Shebang::Ambiguous;
    }
    if base(path) != "env" {
        return Shebang::Program(base(path).to_string());
    }
    // Tokens before `-S` are plain words; `-S` splits everything after it.
    let mut tokens: Vec<String> = Vec::new();
    let mut has_comment = false;
    let mut remaining = args.trim_start();
    while !remaining.is_empty() {
        let (word, tail) = remaining.split_once([' ', '\t']).unwrap_or((remaining, ""));
        let split = word
            .strip_prefix("--split-string=")
            .or_else(|| (word == "--split-string").then_some(""))
            .or_else(|| word.strip_prefix("-S"));
        if let Some(attached) = split {
            let Some((words, comment)) = split_env_string(&format!("{attached} {tail}")) else {
                return Shebang::Ambiguous;
            };
            has_comment = comment;
            tokens.extend(words);
            break;
        }
        if !unquoted(word) {
            return Shebang::Ambiguous;
        }
        tokens.push(word.to_string());
        remaining = tail.trim_start();
    }
    let mut tokens = tokens.into_iter();
    let mut options = true;
    while let Some(token) = tokens.next() {
        match token.as_str() {
            "--" if options => options = false,
            t if !options && t.starts_with('-') => return Shebang::Ambiguous,
            "-i" | "-" | "--ignore-environment" | "-0" | "--null" | "-v" | "--debug" => {}
            "-u" | "--unset" | "-C" | "--chdir" => {
                if tokens.next().is_none() {
                    return Shebang::Ambiguous;
                }
            }
            t if t.starts_with("--unset=") || t.starts_with("--chdir=") => {}
            t if t.len() > 2 && (t.starts_with("-u") || t.starts_with("-C")) => {}
            t if t.starts_with('-') => return Shebang::Ambiguous,
            t if t.contains('=') => options = false,
            t => {
                let program = base(t);
                // BusyBox selects an applet from its arguments. For other
                // launchers, only relax the comment and path rules when
                // the interpreter itself is a supported shell.
                if program.is_empty()
                    || program == "busybox"
                    || (!is_shell(program) && (has_comment || t.contains(ENV_SPLIT_SEPARATORS)))
                {
                    return Shebang::Ambiguous;
                }
                return Shebang::Program(program.to_string());
            }
        }
    }
    Shebang::Ambiguous
}

fn is_shell(program: &str) -> bool {
    matches!(program, "bash" | "sh" | "zsh" | "dash" | "ksh")
}

pub(super) fn has_shell_shebang(line: &str) -> bool {
    matches!(read_shebang(line), Shebang::Program(program) if is_shell(&program))
}

/// True when the shebang forbids rewriting `code` as `language`: it is
/// ambiguous, or it names a shell and `language` is not Bash. Shell bytes
/// rewritten by another grammar lose commands.
fn shebang_blocks_rewrite(code: &str, language: CodeLanguage) -> bool {
    match read_shebang(code) {
        Shebang::Absent => false,
        Shebang::Ambiguous => true,
        Shebang::Program(p) => is_shell(&p) && language != CodeLanguage::Bash,
    }
}

/// True when `code` holds a PHP open tag anywhere: `<?php` followed by an
/// ASCII space, tab, CR or LF (the only separators PHP's lexer accepts; a
/// no-break space is not one) or the end of the input, or the echo tag `<?=` (always on
/// since PHP 5.4). PHP processes these before any other language sees the
/// text, even inside that language's strings. `<?php-stylesheet` is an XML
/// processing instruction, not a tag: PHP's lexer requires the whitespace,
/// and with `short_open_tag` off (the recommended php.ini setting) `<?`
/// alone opens nothing.
fn contains_php_tag(code: &str) -> bool {
    code.contains("<?=")
        || code.match_indices("<?php").any(|(i, tag)| {
            code[i + tag.len()..]
                .chars()
                .next()
                .map_or(true, |c| matches!(c, ' ' | '\t' | '\r' | '\n'))
        })
}

/// True when byte `pos` lies in literal text of `root`'s parse: a string,
/// comment, regex literal or JSX text, where another language's keywords are
/// data rather than code.
fn inside_literal_text(root: Node, pos: usize) -> bool {
    let mut node = root.descendant_for_byte_range(pos, pos + 1);
    while let Some(n) = node {
        let kind = n.kind();
        if kind.contains("string")
            || kind.contains("comment")
            || kind.contains("regex")
            || kind == "jsx_text"
        {
            return true;
        }
        node = n.parent();
    }
    false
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

    // Bash has no linked grammar; a shebang naming it decides, even when
    // the body also parses as another language (bare commands are valid
    // JavaScript statements).
    match read_shebang(&sample) {
        Shebang::Program(p) if is_shell(&p) => return (CodeLanguage::Bash, 1.0),
        // The label cannot come from it, and nothing may rewrite it.
        Shebang::Ambiguous => return (CodeLanguage::Unknown, 0.0),
        _ => {}
    }
    // Checked against the parse phase below (see the marker check there).
    let marker = unlinked_language_marker(&sample, &candidates);

    // Phase 2: tree-sitter, fewest errors then most top-level children.
    // The remaining grammar-less candidates are skipped, as the reference
    // skips a grammar its parser cannot load.
    let code_bytes_src = char_prefix(code, 10000);
    let mut best_lang = CodeLanguage::Unknown;
    let mut min_errors = i64::MAX;
    let mut best_node_count: i64 = 0;
    let mut best_tree = None;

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
            best_tree = Some(tree);
        }
    }

    // C# and PHP have no linked grammar, so the race above cannot weigh
    // them and a competing grammar would win (PHP read as JavaScript, C# as
    // Java, which also accepts `using System;`). Their marker wins unless
    // every occurrence is literal text (a string, comment, regex or JSX
    // text) in the winning grammar's parse. A clean parse alone does not identify the language.
    if let Some((lang, at)) = marker {
        let quoted = best_tree.as_ref().is_some_and(|t: &Tree| {
            at.iter()
                .all(|&pos| inside_literal_text(t.root_node(), pos))
        });
        if !quoted {
            return (lang, 1.0);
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

    /// The process-wide breaker shared by every proxy worker thread.
    fn with_process_breaker<R>(f: impl FnOnce(&mut Breaker) -> R) -> R {
        static BREAKER: std::sync::Mutex<Option<Breaker>> = std::sync::Mutex::new(None);
        let mut guard = BREAKER.lock().unwrap_or_else(|e| e.into_inner());
        f(guard.get_or_insert_with(Breaker::default))
    }

    #[cfg(not(test))]
    fn with_breaker<R>(f: impl FnOnce(&mut Breaker) -> R) -> R {
        with_process_breaker(f)
    }

    // Under `cargo test` each test thread gets its own breaker, so a test
    // that trips a language cannot pause it for the tests beside it (the
    // live-zone route runs on the caller's thread). A thread holding a
    // `ProcessBreaker` guard uses the release-build process-wide one.
    #[cfg(test)]
    thread_local! {
        static LOCAL: std::cell::RefCell<Breaker> = std::cell::RefCell::default();
        static USE_PROCESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[cfg(test)]
    fn with_breaker<R>(f: impl FnOnce(&mut Breaker) -> R) -> R {
        if USE_PROCESS.with(std::cell::Cell::get) {
            with_process_breaker(f)
        } else {
            LOCAL.with(|b| f(&mut b.borrow_mut()))
        }
    }

    /// While the returned guard lives, this thread uses the process-wide
    /// breaker that release builds use.
    #[cfg(test)]
    #[must_use = "the thread reverts to its own breaker when the guard is dropped"]
    pub(super) fn use_process_breaker() -> ProcessBreaker {
        USE_PROCESS.with(|u| u.set(true));
        ProcessBreaker
    }

    #[cfg(test)]
    pub(super) struct ProcessBreaker;

    #[cfg(test)]
    impl Drop for ProcessBreaker {
        fn drop(&mut self) {
            USE_PROCESS.with(|u| u.set(false));
        }
    }

    pub(super) fn is_open(language: CodeLanguage) -> bool {
        if !enabled() {
            return false;
        }
        let open = with_breaker(|b| b.is_open(language, Instant::now()));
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
        let tripped = with_breaker(|b| b.record(language, valid, Instant::now()));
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
    thread_local! {
        static FORCED: std::cell::RefCell<Vec<CodeLanguage>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// While the returned guard lives, every rewrite in `language` on this
    /// thread fails validation; dropping it (also on panic) lifts that.
    #[cfg(test)]
    #[must_use = "the forcing ends when the guard is dropped"]
    pub(super) fn force_invalid_output(language: CodeLanguage) -> ForcedInvalid {
        FORCED.with(|f| f.borrow_mut().push(language));
        ForcedInvalid(language)
    }

    #[cfg(test)]
    pub(super) struct ForcedInvalid(CodeLanguage);

    #[cfg(test)]
    impl Drop for ForcedInvalid {
        fn drop(&mut self) {
            FORCED.with(|f| f.borrow_mut().retain(|l| *l != self.0));
        }
    }

    #[cfg(test)]
    pub(super) fn output_forced_invalid(language: CodeLanguage) -> bool {
        FORCED.with(|f| f.borrow().contains(&language))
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
    /// rewrite alone breaks the module (`recover_invalid_python_nodes`).
    recover: bool,
    /// Module re-parses the recovery pass may still spend; once spent, a
    /// changed definition keeps its original text.
    recovery_parses_left: std::cell::Cell<usize>,
}

/// Upper bound on whole-module re-parses in one recovery pass, so a large
/// file with many definitions cannot turn one request into hundreds of
/// parses. The reference re-parses once per changed definition.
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

    /// Full compression entry point. `language` overrides detection;
    /// `context` boosts symbol importance for matching names. Mirrors
    /// `CodeAwareCompressor.compress` (with `tokenizer=None`).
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

        match detected_lang {
            // Unknown → fallback (Kompress) or passthrough. The Rust engine
            // does not own the Kompress model, and the live-zone dispatcher
            // leaves a declined block unchanged: code is never handed to the
            // prose model, which drops keywords (#4214).
            CodeLanguage::Unknown => {
                return passthrough_result(code, original_tokens, CodeLanguage::Unknown, 0.0)
            }
            // Perl's parser is quarantined; Perl is never rewritten.
            // Bash control flow uses anonymous delimiters (`then`/`fi`,
            // `do`/`done`) a generic reassembler cannot preserve, so shell is
            // returned byte-for-byte. The reference validates it first; with
            // no Bash grammar linked there is nothing to validate against,
            // which it reports as valid too.
            CodeLanguage::Perl | CodeLanguage::Bash => {
                return passthrough_result(code, original_tokens, detected_lang, confidence)
            }
            _ => {}
        }

        // A rewrite must not drop or alter bytes of a language its grammar
        // does not understand. PHP processes its tags before any other
        // language sees the text (inside that language's strings too), so
        // with a PHP tag present no other grammar may rewrite the input,
        // whatever the hint or detection says. Likewise a shebang naming a
        // shell (when the grammar is not Bash) or one that cannot be read
        // with confidence: when signals conflict, pass through.
        if contains_php_tag(code) || shebang_blocks_rewrite(code, detected_lang) {
            return passthrough_result(code, original_tokens, detected_lang, confidence);
        }

        // A language that keeps failing its own output validation is paused.
        if syntax_breaker::is_open(detected_lang) {
            return passthrough_result(code, original_tokens, detected_lang, confidence);
        }

        // Python rejects `cat -n`-style line-numbered text (a Read tool
        // result) at `ast.parse`; tree-sitter recovers from it and would let
        // a rewrite through, so detect it and treat it as invalid input.
        if detected_lang == CodeLanguage::Python && is_line_numbered(code) {
            return CodeCompressionResult {
                syntax_valid: false,
                ..passthrough_result(code, original_tokens, detected_lang, confidence)
            };
        }

        // Parse + compress. `None` mirrors the reference's
        // `except Exception` path (no grammar, parse failure).
        let Some((mut compressed, mut structure, mut symbol_scores)) =
            self.compress_with_ast(code, detected_lang, context, false)
        else {
            return passthrough_result(code, original_tokens, detected_lang, confidence);
        };

        // Verify syntax validity (ERROR + MISSING). The test seam applies to
        // every validation, the recovery retry's included.
        let output_valid = |out: &str| {
            self.verify_syntax(out, detected_lang)
                && !test_seam::output_forced_invalid(detected_lang)
        };
        let mut syntax_valid = output_valid(&compressed);
        if !syntax_valid {
            // Blame the compressor only for input that parsed: fragments
            // (an offset Read, a file cut mid-function) were invalid before
            // compression; they go back unchanged and must not trip the
            // breaker.
            if !self.verify_syntax(code, detected_lang) {
                return CodeCompressionResult {
                    syntax_valid: false,
                    ..passthrough_result(code, original_tokens, detected_lang, confidence)
                };
            }
            if detected_lang == CodeLanguage::Python {
                // Retry keeping, per definition, the original text wherever
                // the rewrite alone breaks the module.
                if let Some(retry) = self.compress_with_ast(code, detected_lang, context, true) {
                    (compressed, structure, symbol_scores) = retry;
                    syntax_valid = output_valid(&compressed);
                }
            }
        }
        let compressed_tokens = estimate_tokens(&compressed);
        syntax_breaker::record(detected_lang, syntax_valid);
        // Never serve broken code.
        if !syntax_valid {
            return passthrough_result(code, original_tokens, detected_lang, confidence);
        }

        let ratio = compressed_tokens as f64 / original_tokens.max(1) as f64;

        // Guard against over-aggressive compression (data loss).
        if ratio < 0.05 {
            return passthrough_result(code, original_tokens, detected_lang, confidence);
        }

        // Never grow the input: a rewrite ships only when strictly shorter.
        if compressed != code && compressed.chars().count() >= code.chars().count() {
            return passthrough_result(code, original_tokens, detected_lang, confidence);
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
    /// `(compressed, structure, symbol_scores)`. `None` mirrors the Python
    /// `except Exception` fallback (here only reachable on a parse miss).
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

        let lang = lang_config(language);
        let source_ordered = lang.as_ref().is_some_and(|l| l.source_ordered);
        let (structure, symbol_scores) = if let Some(lang) = lang {
            let code_lines: Vec<&str> = code.split('\n').collect();
            let ctx = Ctx {
                code,
                code_lines,
                language,
                lang: &lang,
                body_limits: &body_limits,
                analysis: &analysis,
                config: &self.config,
                recover: recover && language == CodeLanguage::Python,
                recovery_parses_left: std::cell::Cell::new(MAX_RECOVERY_PARSES),
            };
            let structure = ctx.extract_structure(root);
            // Expose scores under short names (max per short name).
            let mut symbol_scores: OrderedMap<f64> = OrderedMap::default();
            for (qname, score) in &analysis.scores {
                let short = analysis
                    .bare_names
                    .get(qname)
                    .cloned()
                    .unwrap_or_else(|| qname.clone());
                if let Some(existing) = symbol_scores.get_mut(&short) {
                    if *score > *existing {
                        *existing = *score;
                    }
                } else {
                    symbol_scores.put(short, *score);
                }
            }
            (structure, symbol_scores.into_vec())
        } else {
            (extract_generic_structure(code), Vec::new())
        };

        // Declarations are assembled before the top-level code bucket, so
        // executable code that precedes a definition would be moved after it.
        // That changes definition-time behavior, so keep the original.
        if structure.reorder_unsafe {
            return Some((code.to_string(), structure, Vec::new()));
        }

        let compressed = if source_ordered || structure.keep_source_order {
            assemble_in_source_order(&structure, code)
        } else {
            assemble_compressed(&structure)
        };
        Some((compressed, structure, symbol_scores))
    }

    /// Verify that `code` re-parses without ERROR/MISSING. Mirrors `_verify_syntax`.
    fn verify_syntax(&self, code: &str, language: CodeLanguage) -> bool {
        match parse_code(code, language) {
            Some(tree) => !has_syntax_issues(tree.root_node()),
            None => false,
        }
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

/// Join top-level fragments in their original order, with a blank line
/// between two fragments where the source had one. Mirrors
/// `_assemble_in_source_order`.
fn assemble_in_source_order(structure: &CodeStructure, code: &str) -> String {
    let mut entries: Vec<&(usize, usize, String)> = structure.source_order.iter().collect();
    // Stable, like Python's `sorted`: fragments of one node keep their order.
    entries.sort_by_key(|entry| entry.0);
    let mut parts: Vec<&str> = Vec::new();
    let mut previous: Option<(usize, usize)> = None;
    for (start, end, text) in entries {
        if let Some((prev_start, prev_end)) = previous {
            // Some nodes (C `#include`, `#define`) end after their newline.
            let mut gap_start = prev_end;
            if code[prev_start..prev_end].ends_with('\n') {
                gap_start -= 1;
            }
            if has_blank_line(&code[gap_start..*start]) {
                parts.push("");
            }
        }
        parts.push(text.trim_end_matches('\n'));
        previous = Some((*start, *end));
    }
    parts.join("\n")
}

/// True when `gap` has a line holding only spaces, tabs or a CR between two
/// line breaks (Python's `\n[ \t\r]*\n`; a CRLF blank line is `\r\n\r\n`).
fn has_blank_line(gap: &str) -> bool {
    let lines: Vec<&str> = gap.split('\n').collect();
    lines.len() > 2
        && lines[1..lines.len() - 1]
            .iter()
            .any(|line| line.chars().all(|c| c == ' ' || c == '\t' || c == '\r'))
}

/// Convert a tree-sitter column (a UTF-8 byte offset) to a char index, for
/// slicing with `chars()`. Mirrors `_char_col`.
fn char_col(line: &str, byte_col: usize) -> usize {
    if line.is_ascii() {
        return byte_col;
    }
    let mut end = byte_col.min(line.len());
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    line[..end].chars().count()
}

/// Whether a node is, or ends together with, a child of the root
/// (`export function f() {}` ends where its `export_statement` does).
/// Mirrors `_is_top_level`.
fn is_top_level(node: Node) -> bool {
    let mut parent = node.parent();
    while let Some(p) = parent {
        let Some(grandparent) = p.parent() else {
            return true;
        };
        if p.end_byte() != node.end_byte() {
            return false;
        }
        parent = Some(grandparent);
    }
    false
}

/// The sibling after `node`, or after the wrapper that ends with it
/// (`template <class T> void f();` ends where its `template_declaration`
/// does). Mirrors `_next_sibling_after`.
fn next_sibling_after(node: Node) -> Option<Node> {
    let mut current = node;
    loop {
        if let Some(sibling) = current.next_sibling() {
            return Some(sibling);
        }
        let parent = current.parent()?;
        if parent.end_byte() != current.end_byte() {
            return None;
        }
        current = parent;
    }
}

/// Char column in `last_line` just past the comments that follow `node` on
/// it. Uses the parsed comment nodes, not a scan for `*/`: Rust block
/// comments nest (`/* outer /* nested */ tail */`), so the first `*/` is not
/// always the end. A comment that runs past the line (a line comment, or a
/// block comment closed on a later row) keeps the rest of the line.
/// Mirrors `_trailing_comment_end`.
fn trailing_comment_end(node: Node, last_line: &str, mut end_col: usize) -> usize {
    let row = node.end_position().row;
    let mut sibling = next_sibling_after(node);
    while let Some(s) = sibling {
        if !is_comment(s) || s.start_position().row != row {
            break;
        }
        if s.end_position().row != row {
            return last_line.chars().count();
        }
        end_col = char_col(last_line, s.end_position().column);
        sibling = s.next_sibling();
    }
    end_col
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

/// Insertion-ordered map with hashed lookups. Putting a key again keeps its
/// first position and takes the new value, like Python dict assignment.
/// Replaces a `Vec` searched linearly per put, which was quadratic.
struct OrderedMap<V> {
    entries: Vec<(String, V)>,
    index: HashMap<String, usize>,
}

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }
}

impl<V> OrderedMap<V> {
    fn put(&mut self, key: String, val: V) {
        if let Some(&i) = self.index.get(&key) {
            self.entries[i].1 = val;
        } else {
            self.index.insert(key.clone(), self.entries.len());
            self.entries.push((key, val));
        }
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        let i = *self.index.get(key)?;
        Some(&mut self.entries[i].1)
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn iter(&self) -> std::slice::Iter<'_, (String, V)> {
        self.entries.iter()
    }

    fn into_vec(self) -> Vec<(String, V)> {
        self.entries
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
        let mut definitions: OrderedMap<Node> = OrderedMap::default();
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
        for (qname, node) in definitions.iter() {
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
        for (qname, _) in definitions.iter() {
            let short = &bare_names[qname];
            let count = *all_identifiers.get(short).unwrap_or(&0);
            let def_count = *short_name_def_count.get(short).unwrap_or(&1);
            ref_counts.insert(qname.clone(), (count - def_count).max(0));
        }

        // Context words (empty when context is ""). Mirrors `_query_context_tokens`.
        let (context_words, context_lower, context_has_cjk) = query_context_tokens(context);

        // Raw importance signals per symbol.
        let mut raw_signals: Vec<(String, f64)> = Vec::new();
        // `function_calls` was filled in `definitions` order, one entry per
        // (unique) key, so entry `i` belongs to definition `i`.
        for (i, (qname, _)) in definitions.iter().enumerate() {
            let short = bare_names[qname].clone();
            let refs = *ref_counts.get(qname).unwrap_or(&0);
            debug_assert_eq!(&function_calls[i].0, qname);
            let fan_out = function_calls[i].1.len() as f64;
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

        SymbolAnalysis::new(scores, function_calls, bare_names, body_line_counts)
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
    definitions: &mut OrderedMap<Node<'t>>,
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
            definitions.put(qualified.clone(), node);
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
                        definitions.put(qualified.clone(), child);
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

impl<'a> Ctx<'a> {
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
        if parse_code(&module, self.language).is_some_and(|t| !has_syntax_issues(t.root_node())) {
            candidate
        } else {
            original.to_string()
        }
    }

    /// Position of a captured root `child` (possibly decorated) in the
    /// grouped assembly order (`assemble_compressed`): imports, then type
    /// aliases, then classes, then functions. `None` for anything else.
    fn grouped_rank(&self, child: Node) -> Option<u8> {
        let definition = if self.lang.decorator_node == Some(child.kind()) {
            child.child_by_field_name("definition")?
        } else {
            child
        };
        let kind = definition.kind();
        if self.lang.is_import(kind) {
            Some(0)
        } else if self.lang.is_type(kind) {
            Some(1)
        } else if self.lang.is_class(kind) {
            Some(2)
        } else if self.lang.is_function(kind) {
            Some(3)
        } else {
            None
        }
    }

    fn node_text(&self, node: Node) -> &'a str {
        &self.code[node.start_byte()..node.end_byte()]
    }

    /// Lines `code_lines[start..=end]` joined with `\n`.
    fn lines_joined(&self, start: usize, end_inclusive: usize) -> String {
        self.code_lines[start..=end_inclusive].join("\n")
    }

    /// Line-based slice of a node's source, preserving indentation. When the
    /// node shares its first line with a preceding sibling (`export function`),
    /// the sibling's text is trimmed off. Mirrors `_get_node_lines`, which
    /// slices the first line by character index at the node's column.
    fn node_lines(&self, node: Node) -> Vec<String> {
        let start_row = node.start_position().row;
        let start_col = node.start_position().column;
        let end_row = node.end_position().row;
        let mut lines: Vec<String> = self.code_lines[start_row..=end_row]
            .iter()
            .map(|s| s.to_string())
            .collect();
        if let Some(first) = lines.first_mut() {
            let start_col = char_col(first, start_col);
            let prefix: String = first.chars().take(start_col).collect();
            if !prefix.trim().is_empty() {
                *first = first.chars().skip(start_col).collect();
            }
        }
        lines
    }

    /// Like `node_lines`, but also drops code after the node's end, so a
    /// declaration kept as written does not carry a sibling sharing its last
    /// line (`mod a; mod b;`, `mod a; /* note */ mod b;`). At the top level
    /// every sibling is emitted on its own, comments included, so the line is
    /// cut at the node's end; inside a class or module body a trailing
    /// comment stays, up to its own end. Mirrors `_get_exact_node_lines`.
    ///
    /// `end_node` (a sibling on the node's last row, such as the `;` after a
    /// C++ class) moves the cut past that sibling, and `trailing_comments:
    /// false` cuts at the end exactly, for a caller that emits what follows
    /// itself.
    fn exact_node_lines_with(
        &self,
        node: Node,
        end_node: Option<Node>,
        trailing_comments: bool,
    ) -> Vec<String> {
        let mut lines = self.node_lines(node);
        let end_node = end_node.unwrap_or(node);
        let end = end_node.end_position();
        let last_line = self.code_lines[end.row];
        let mut end_col = char_col(last_line, end.column);
        if trailing_comments && !is_top_level(end_node) {
            end_col = trailing_comment_end(end_node, last_line, end_col);
        }
        let rest: Vec<char> = last_line.chars().skip(end_col).collect();
        if rest.iter().any(|c| !c.is_whitespace()) {
            if let Some(last) = lines.last_mut() {
                // The first line may already be trimmed at the node's start.
                let keep = last.chars().count() - rest.len();
                let kept: String = last.chars().take(keep).collect();
                *last = kept.trim_end().to_string();
            }
        }
        lines
    }

    /// Contiguous comment and attribute siblings preceding `node`, captured so
    /// they stay attached to it. Mirrors `_get_leading_comment_text`.
    fn leading_comment_text(&self, node: Node, captured: &mut Vec<(usize, usize)>) -> String {
        let mut preamble: Vec<Node> = Vec::new();
        let mut sibling = node.prev_sibling();
        let mut anchor_row = node.start_position().row as i64;
        while let Some(s) = sibling {
            let k = s.kind();
            let attached = ATTACHED_NODE_TYPES.contains(&k);
            if !attached && !COMMENT_NODE_TYPES.contains(&k) {
                break;
            }
            if attached || anchor_row - s.end_position().row as i64 <= 1 {
                preamble.push(s);
                anchor_row = s.start_position().row as i64;
            }
            // A detached comment is skipped, not fatal: an outer attribute
            // behind it still decorates this node.
            sibling = s.prev_sibling();
        }
        if preamble.is_empty() {
            return String::new();
        }
        preamble.reverse();
        captured.extend(preamble.iter().map(|c| (c.start_byte(), c.end_byte())));
        let texts: Vec<&str> = preamble
            .iter()
            .map(|c| self.node_text(*c).trim_end_matches('\n'))
            .collect();
        format!("{}\n", texts.join("\n"))
    }

    /// Extract structure from the AST. Mirrors `_extract_structure`.
    fn extract_structure(&self, root: Node) -> CodeStructure {
        let mut st = ExtractState::default();
        let mut cursor = root.walk();
        let root_children: Vec<Node> = root.children(&mut cursor).collect();
        let python = self.language == CodeLanguage::Python;
        // Python falls back to source order when grouping would reorder
        // definitions, so it records the fragments too.
        let record_order = self.lang.source_ordered || python;

        // Visit each top-level node with a rollback point. A wrapper no
        // handler recognizes (an include guard, `#ifdef`, a TypeScript
        // `namespace`) is recursed into, so declarations inside it get
        // captured and compressed on their own while the sweep below
        // re-emits the uncaptured wrapper verbatim: its content would appear
        // twice. Undo the nested captures so the wrapper goes out once.
        for child in &root_children {
            // Lengths, not a clone: buckets only grow while a root node is
            // visited, so truncating undoes it. Cloning every bucket per root
            // node made a 16,000-line barrel file take seconds.
            let snapshot = st.structure.lengths();
            let captured_before = st.captured.len();
            let imports_before = st.import_entries.len();
            self.visit(*child, &mut st);
            let child_range = (child.start_byte(), child.end_byte());
            let nested_captures = st.captured[captured_before..]
                .iter()
                .any(|(s, e)| child.start_byte() <= *s && *e <= child.end_byte());
            // Only this visit can have captured the root node's own range, so
            // look in its additions: a lookup in the whole list was quadratic.
            if nested_captures && !st.captured[captured_before..].contains(&child_range) {
                st.structure.truncate_to(&snapshot);
                st.captured.truncate(captured_before);
                st.import_entries.truncate(imports_before);
            } else if record_order {
                // Whatever this root node added to the buckets is its text.
                let st_ref = &st.structure;
                let added: Vec<String> = [
                    (snapshot.header_code, &st_ref.header_code),
                    (snapshot.imports, &st_ref.imports),
                    (snapshot.type_definitions, &st_ref.type_definitions),
                    (snapshot.class_definitions, &st_ref.class_definitions),
                    (snapshot.function_signatures, &st_ref.function_signatures),
                    (snapshot.top_level_code, &st_ref.top_level_code),
                    (snapshot.other, &st_ref.other),
                ]
                .into_iter()
                .flat_map(|(before, after)| after[before..].iter().cloned())
                .collect();
                for text in added {
                    st.structure
                        .source_order
                        .push((child.start_byte(), child.end_byte(), text));
                }
            }
        }

        // Top-level code no handler captured. Uncaptured nodes before the
        // first captured one are file headers, emitted first in order.
        let first_captured = st.captured.iter().map(|r| r.0).min();
        let is_declaration = |k: &str| {
            self.lang.is_function(k)
                || self.lang.is_class(k)
                || self.lang.is_type(k)
                || self.lang.is_container(k)
                || self.lang.decorator_node == Some(k)
        };
        let mut saw_top_level_code = false;
        let mut demoted_import_starts: HashSet<usize> = HashSet::new();
        // Highest grouped-assembly rank seen so far at the Python root.
        let mut max_rank: Option<u8> = None;
        for child in &root_children {
            let range = (child.start_byte(), child.end_byte());
            if st.captured.contains(&range) {
                // Grouping would move this definition above an earlier one;
                // Python evaluates decorators, defaults and class bodies as
                // each definition runs, so keep the source order instead.
                if python {
                    let rank = self.grouped_rank(*child);
                    if rank.is_some_and(|r| max_rank.is_some_and(|m| r < m)) {
                        st.structure.keep_source_order = true;
                    }
                    max_rank = max_rank.max(rank);
                }
                // Python runs top-level statements in source order: an import
                // after executable code stays in place with that code.
                if python && saw_top_level_code && self.lang.is_import(child.kind()) {
                    if let Some((_, entry)) = st
                        .import_entries
                        .iter()
                        .find(|(start, _)| *start == child.start_byte())
                    {
                        st.structure.top_level_code.push(entry.clone());
                        demoted_import_starts.insert(child.start_byte());
                    }
                }
                // A definition after executable code would run before it.
                if python && saw_top_level_code && is_declaration(child.kind()) {
                    st.structure.reorder_unsafe = true;
                }
                continue;
            }
            // A root-level `;` between two statements on one line would
            // become a bare `;` line.
            if !child.is_named() && (child.kind() == ";" || child.kind() == ",") {
                continue;
            }
            let text = self.node_text(*child).trim();
            if !text.is_empty() {
                if first_captured.is_some_and(|fc| child.end_byte() <= fc) {
                    st.structure.header_code.push(text.to_string());
                } else {
                    st.structure.top_level_code.push(text.to_string());
                    saw_top_level_code = true;
                }
                if record_order {
                    st.structure.source_order.push((
                        child.start_byte(),
                        child.end_byte(),
                        text.to_string(),
                    ));
                }
            }
        }
        if !demoted_import_starts.is_empty() {
            st.structure.imports = st
                .import_entries
                .iter()
                .filter(|(start, _)| !demoted_import_starts.contains(start))
                .map(|(_, entry)| entry.clone())
                .collect();
        }
        st.structure
    }

    fn visit(&self, node: Node, st: &mut ExtractState) {
        let nt = node.kind();
        let range = (node.start_byte(), node.end_byte());

        // Package declarations (Go, Java).
        if self.lang.package_node == Some(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            st.structure
                .imports
                .insert(0, format!("{leading}{}", self.node_text(node)));
            st.captured.push(range);
            return;
        }
        // Import statements.
        if self.lang.is_import(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            let entry = format!("{leading}{}", self.node_text(node));
            st.structure.imports.push(entry.clone());
            st.import_entries.push((node.start_byte(), entry));
            st.captured.push(range);
            return;
        }
        // Export statements (JS/TS).
        if nt == "export_statement" {
            let leading = self.leading_comment_text(node, &mut st.captured);
            let text = self.node_text(node).to_string();
            let mut has_func_or_class = false;
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                // A class goes through the class path so its methods
                // compress; `export default class {}` is an anonymous
                // `class` node. A one-line class has nothing to compress and
                // stays on the function path. Mirrors the Python branch.
                let is_class = self.lang.is_class(child.kind()) || child.kind() == "class";
                if self.lang.is_function(child.kind()) || is_class {
                    has_func_or_class = true;
                    let multi_line = child.start_position().row != child.end_position().row;
                    let compressed = if is_class && multi_line {
                        // The export owns what follows the class (a comment,
                        // a `;`): `export_suffix` below copies it once, as
                        // `compress_prefix_wrapper` does.
                        self.compress_class_ast_with(child, false)
                    } else {
                        // The export owns what follows the definition here
                        // too (`export default class {} // note`).
                        self.compress_function_ast_with(child, false)
                    };
                    let export_prefix = &self.code[node.start_byte()..child.start_byte()];
                    let export_suffix = &self.code[child.end_byte()..node.end_byte()];
                    let full =
                        self.validated(node, format!("{export_prefix}{compressed}{export_suffix}"));
                    st.structure
                        .function_signatures
                        .push(format!("{leading}{full}"));
                    break;
                }
            }
            if !has_func_or_class {
                st.structure.imports.push(format!("{leading}{text}"));
            }
            st.captured.push(range);
            return;
        }
        // Decorated definitions (Python).
        if self.lang.decorator_node == Some(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            let mut decorator_text: Vec<String> = Vec::new();
            let mut definition_compressed: Option<String> = None;
            let mut has_class_child = false;
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                let ck = child.kind();
                if ck == "decorator" {
                    decorator_text.push(self.node_text(child).to_string());
                } else if self.lang.is_function(ck) {
                    definition_compressed = Some(self.compress_function_ast(child));
                } else if self.lang.is_class(ck) {
                    definition_compressed = Some(self.compress_class_ast(child));
                }
                if self.lang.is_class(ck) {
                    has_class_child = true;
                }
            }
            match definition_compressed {
                Some(def) if !decorator_text.is_empty() => {
                    let full_def = format!(
                        "{leading}{}",
                        self.validated(node, format!("{}\n{def}", decorator_text.join("\n")))
                    );
                    if has_class_child {
                        st.structure.class_definitions.push(full_def);
                    } else {
                        st.structure.function_signatures.push(full_def);
                    }
                }
                Some(def) => st
                    .structure
                    .function_signatures
                    .push(format!("{leading}{}", self.validated(node, def))),
                None => {}
            }
            st.captured.push(range);
            return;
        }
        // Function/method definitions.
        if self.lang.is_function(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            let compressed = self.validated(node, self.compress_function_ast(node));
            st.structure
                .function_signatures
                .push(format!("{leading}{compressed}"));
            st.captured.push(range);
            return;
        }
        // Prefix wrappers (C++ `template <...>`).
        if self.lang.is_prefix_wrapper(nt) {
            let Some((compressed, wraps_class)) = self.compress_prefix_wrapper(node) else {
                // Nothing compressible inside (an alias or prototype): leave
                // it uncaptured and unvisited, so the sweep keeps it verbatim.
                return;
            };
            let leading = self.leading_comment_text(node, &mut st.captured);
            let compressed = self.validated(node, compressed);
            let target = if wraps_class {
                &mut st.structure.class_definitions
            } else {
                &mut st.structure.function_signatures
            };
            target.push(format!("{leading}{compressed}"));
            st.captured.push(range);
            return;
        }
        // Containers (C++ namespaces, Rust inline modules): attributes and
        // doc comments stay attached (`#[cfg(test)]` on `mod tests`).
        if self.lang.is_container(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            let compressed = self.validated(node, self.compress_class_ast(node));
            st.structure
                .class_definitions
                .push(format!("{leading}{compressed}"));
            st.captured.push(range);
            return;
        }
        // Class definitions.
        if self.lang.is_class(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            let compressed = self.validated(node, self.compress_class_ast(node));
            st.structure
                .class_definitions
                .push(format!("{leading}{compressed}"));
            st.captured.push(range);
            if let Some(semi) = same_line_trailing_semicolon(node) {
                st.captured.push((semi.start_byte(), semi.end_byte()));
            }
            return;
        }
        // Type definitions.
        if self.lang.is_type(nt) {
            let leading = self.leading_comment_text(node, &mut st.captured);
            st.structure
                .type_definitions
                .push(format!("{leading}{}", self.node_text(node)));
            st.captured.push(range);
            return;
        }
        // Recurse.
        let mut cursor = node.walk();
        let children: Vec<Node> = node.children(&mut cursor).collect();
        for child in children {
            self.visit(child, st);
        }
    }

    /// Compress a function/method body. Mirrors `_compress_function_ast`.
    fn compress_function_ast(&self, node: Node) -> String {
        self.compress_function_ast_with(node, true)
    }

    /// `compress_function_ast` with `trailing_comments: false` stopping the
    /// output at the node's own end, for a caller that copies what follows it
    /// (`export default class {} // c` holds the comment as a child of the
    /// export, not of the class). Mirrors the Python keyword.
    fn compress_function_ast_with(&self, node: Node, trailing_comments: bool) -> String {
        let start_row = node.start_position().row;
        let node_lines_owned = self.exact_node_lines_with(node, None, trailing_comments);
        let node_lines: Vec<&str> = node_lines_owned.iter().map(|s| s.as_str()).collect();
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

        // Brace detection for non-colon languages.
        let mut opening_brace_line: Option<&str> = None;
        let mut closing_brace_line: Option<&str> = None;
        if !self.lang.uses_colon_after_signature {
            if brace_in_signature {
                // opening brace already in signature line.
            } else if body_lines.first().is_some_and(|l| l.trim().ends_with('{')) {
                // A bare `{` line or a multi-line signature's closing line
                // (Go's `) error {`), where the brace shares the line.
                opening_brace_line = Some(body_lines[0]);
                body_lines = body_lines[1..].to_vec();
            }
            // The parsed `}` also finds the closer when a comment follows it
            // on its row (`} // end work`, `return t; } // done`); the grammar
            // puts such a comment inside the body, after the `}`.
            if body_lines
                .last()
                .is_some_and(|l| l.trim_end().ends_with('}'))
                || (!body_lines.is_empty() && ends_with_closing_brace(body_node))
            {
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

        const SKIP_TYPES: &[&str] = &[
            "{",
            "}",
            ";",
            ",",
            "comment",
            "line_comment",
            "block_comment",
        ];

        let mut body_stmts: Vec<(usize, usize)> = Vec::new();
        let mut bcursor = body_node.walk();
        for child in body_node.children(&mut bcursor) {
            if (child.start_position().row as i64) <= ds_end_row {
                continue;
            }
            if SKIP_TYPES.contains(&child.kind()) {
                continue;
            }
            if !child.is_named() {
                continue;
            }
            // Some grammars (Go) wrap all body statements in one list node;
            // as a single statement its rows would swallow the closing brace.
            if child.kind() == "statement_list" {
                let mut icursor = child.walk();
                for inner in child.children(&mut icursor) {
                    if SKIP_TYPES.contains(&inner.kind()) || !inner.is_named() {
                        continue;
                    }
                    body_stmts.push((inner.start_position().row, inner.end_position().row));
                }
                continue;
            }
            body_stmts.push((child.start_position().row, child.end_position().row));
        }

        // A statement on the signature row (`work() { this.start();`) is
        // already in the signature line, and one on the closing-brace row
        // (`return t; }`) in the closing line: keep only their other rows.
        // Mirrors the Python clipping.
        if brace_in_signature || closing_brace_line.is_some() {
            let first_free = if brace_in_signature {
                body_start_line + 1
            } else {
                0
            };
            let last_free = if closing_brace_line.is_some() {
                body_end_line.checked_sub(1)
            } else {
                Some(body_end_line)
            };
            body_stmts = body_stmts
                .into_iter()
                .filter_map(|(s_row, e_row)| {
                    let s_row = s_row.max(first_free);
                    let e_row = e_row.min(last_free?);
                    (s_row <= e_row).then_some((s_row, e_row))
                })
                .collect();
        }

        // Statements can share a physical line (`a = 1; b = 2`): merge
        // overlapping row ranges so the shared line is kept once.
        let mut merged_stmts: Vec<(usize, usize)> = Vec::new();
        for (s_row, e_row) in body_stmts {
            match merged_stmts.last_mut() {
                Some(last) if s_row <= last.1 => last.1 = last.1.max(e_row),
                _ => merged_stmts.push((s_row, e_row)),
            }
        }
        let body_stmts = merged_stmts;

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
        self.compress_class_ast_with(node, true)
    }

    /// `owns_terminator: false` stops the output at the class's own end: a
    /// prefix wrapper (`template <class T> class A {...} /* note */;`) holds
    /// the comment and `;` as its children and emits them itself.
    fn compress_class_ast_with(&self, node: Node, owns_terminator: bool) -> String {
        let start_row = node.start_position().row;
        let node_lines_owned = self.node_lines(node);
        let node_lines: Vec<&str> = node_lines_owned.iter().map(|s| s.as_str()).collect();

        // The class/member container: not always a function body's node type.
        let mut body_node: Option<Node> = None;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if self.lang.is_class_body(child.kind()) {
                body_node = Some(child);
                break;
            }
        }
        // Bodiless declarations (`mod a;`, `extern "C" int f();`) and one-line
        // ones (`mod ffi { pub struct Handle; }`) keep exactly their own text:
        // the line-based rebuild below would repeat a one-line body after its
        // header, and take in any sibling on the same line.
        // C++ `class S {};`: the `;` is a sibling of the class node, and the
        // extractor marks it captured with the class, so it must be emitted
        // here or the output loses it and fails validation.
        // A body that opens and closes on the class's first row has nothing
        // to compress either, even when the node runs on past it (C++
        // `class S {} __attribute__((` / `aligned(32)));`): the rebuild below
        // renders the rows after the body only when the body closes on a
        // later row, so it would keep the first row and drop the rest.
        let semicolon = if owns_terminator {
            same_line_trailing_semicolon(node)
        } else {
            None
        };
        let Some(body_node) = body_node.filter(|body| {
            start_row != node.end_position().row && body.end_position().row != start_row
        }) else {
            if let Some(semicolon) = semicolon.filter(|_| !is_top_level(node)) {
                // In a body the comments stay with the class, on both sides
                // of the `;`: `class S {} /* note */; ///< docs`.
                return self
                    .exact_node_lines_with(node, Some(semicolon), true)
                    .join("\n");
            }
            let mut text = self
                .exact_node_lines_with(node, None, owns_terminator)
                .join("\n");
            if semicolon.is_some() {
                text.push(';');
            }
            return text;
        };

        let node_start_line = start_row;
        let body_start_line = body_node.start_position().row;
        let sig_end = body_start_line - node_start_line;
        let header_lines: Vec<&str> = if sig_end > 0 {
            let mut header = node_lines[..sig_end].to_vec();
            let brace_line = node_lines[sig_end];
            // A multi-line signature can share the brace line with its last
            // fragment (`class Foo implements Bar {`): keep the line whenever
            // the container starts with the brace.
            let brace_starts_line = brace_line.trim().starts_with('{');
            let body_starts_with_brace = !self.lang.uses_colon_after_signature
                && self.code.as_bytes().get(body_node.start_byte()) == Some(&b'{');
            if brace_starts_line || body_starts_with_brace {
                header.push(brace_line);
            }
            header
        } else {
            vec![node_lines[0]]
        };

        let mut body_parts: Vec<String> = Vec::new();
        // Rows the header already emitted: a member on the brace line
        // (`namespace a { int x;`) must not be emitted again.
        let mut last_processed_end: i64 = (node_start_line + header_lines.len()) as i64 - 1;
        // The closing-brace row is emitted whole after the members, so a member
        // that ends on it (`int f() { return 1; } }`) must not be emitted again.
        let closing_row: Option<usize> = (!self.lang.uses_colon_after_signature
            && body_node.end_position().row != start_row)
            .then(|| body_node.end_position().row);

        let rows = |member: Node| -> (usize, usize) {
            let first = member.start_position().row;
            let mut last = member.end_position().row;
            if member.end_position().column == 0 && last > first {
                last -= 1;
            }
            (first, last)
        };

        // Rows are emitted whole and each row at most once. Members that share
        // a row (`void ping() {} int version = 1;`, `x = 1; y = 2`) form one
        // group: compressing one of them on its own would cut its siblings out
        // of the shared row, so the group's rows are kept verbatim instead. A
        // trailing comment on a member's last row stays with that member.
        let mut groups: Vec<(Vec<Node>, usize, usize)> = Vec::new();
        let mut bcursor = body_node.walk();
        for child in body_node.children(&mut bcursor) {
            // A `;` on a row of its own separates members (`x = 1` / `;` /
            // `["y"] = 2;`): dropping its row joins the next member onto the
            // previous initializer. A `;` on a member's row is emitted with it.
            if !child.is_named()
                && (child.kind() != ";"
                    || groups
                        .last()
                        .is_some_and(|g| child.start_position().row <= g.2))
            {
                continue;
            }
            let (first, last) = rows(child);
            match groups.last_mut() {
                Some((members, _, group_last)) if first <= *group_last => {
                    members.push(child);
                    *group_last = (*group_last).max(last);
                }
                _ => groups.push((vec![child], first, last)),
            }
        }

        for (members, group_first, group_last) in groups {
            let is_comment = |member: &Node| COMMENT_NODE_TYPES.contains(&member.kind());
            let owns_rows = !is_comment(&members[0])
                && members[1..].iter().all(is_comment)
                // A trailing comment that runs past the member's last row
                // (`int x = 1; /* a` ... `b */`) is cut if the member is
                // rendered alone, and a later `*/` would then close it.
                && rows(members[0]).1 == group_last
                && group_first as i64 > last_processed_end
                && !matches!(closing_row, Some(closing) if group_last >= closing);
            if !owns_rows {
                let verbatim_first = (last_processed_end + 1).max(group_first as i64);
                let mut verbatim_last = group_last as i64;
                if let Some(closing) = closing_row {
                    if verbatim_last >= closing as i64 {
                        verbatim_last = closing as i64 - 1;
                    }
                }
                if verbatim_first <= verbatim_last {
                    body_parts
                        .push(self.lines_joined(verbatim_first as usize, verbatim_last as usize));
                }
                last_processed_end = last_processed_end.max(group_last as i64);
                continue;
            }

            let child = members[0];
            let ck = child.kind();
            let (child_start, child_end) = rows(child);
            last_processed_end = group_last as i64;
            let child_text = self.lines_joined(child_start, child_end);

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
            } else if self.lang.is_prefix_wrapper(ck) {
                match self.compress_prefix_wrapper(child) {
                    Some((text, _)) => body_parts.push(text),
                    None => body_parts.push(child_text),
                }
            } else if self.lang.is_class(ck) || self.lang.is_container(ck) {
                body_parts.push(self.compress_class_ast(child));
            } else if !child_text.trim().is_empty() {
                body_parts.push(child_text);
            }
        }

        let mut result_parts: Vec<String> = header_lines.iter().map(|s| s.to_string()).collect();
        result_parts.extend(body_parts);

        // Closing brace: the body node ends at the brace, while a C++
        // class_specifier excludes its trailing `;`, which is re-added here.
        let body_end_line = body_node.end_position().row;
        let body_end_rel = body_end_line - node_start_line + 1;
        if !self.lang.uses_colon_after_signature {
            if body_end_line != start_row {
                let closing_line = self.code_lines[body_end_line];
                let mut closing_text: String = closing_line
                    .chars()
                    .take(char_col(closing_line, body_node.end_position().column))
                    .collect();
                if node.end_byte() > body_node.end_byte()
                    && node.end_position().row == body_end_line
                {
                    // The TS/JS grammars put a same-row comment after the body
                    // inside the class node (`class C {...} // note`). It is
                    // the class's own text, so nothing else emits it.
                    closing_text = closing_line
                        .chars()
                        .take(char_col(closing_line, node.end_position().column))
                        .collect();
                }
                // A comment (`} /* note` / `continued */`) or a C++ attribute
                // (`} __attribute__((` / `aligned(32)))`) that starts there
                // and ends on a later row is inside the class node too: keep
                // its rows, cut at the node's end.
                let mut tail_rows: Vec<String> = Vec::new();
                if node.end_byte() > body_node.end_byte() && node.end_position().row > body_end_line
                {
                    closing_text = closing_line.to_string();
                    let end_row = node.end_position().row;
                    tail_rows.extend(
                        self.code_lines[body_end_line + 1..end_row]
                            .iter()
                            .map(|s| s.to_string()),
                    );
                    let last_row = self.code_lines[end_row];
                    let mut last_text: String = last_row
                        .chars()
                        .take(char_col(last_row, node.end_position().column))
                        .collect();
                    if let Some(semicolon) = semicolon {
                        // The `;` sits on the node's last row, so the
                        // terminator rules below apply to that row.
                        if is_top_level(node) {
                            last_text.push(';');
                        } else {
                            let end_col = trailing_comment_end(
                                semicolon,
                                last_row,
                                char_col(last_row, semicolon.end_position().column),
                            );
                            last_text = last_row.chars().take(end_col).collect();
                        }
                    }
                    tail_rows.push(last_text);
                } else if let Some(semicolon) = semicolon {
                    if is_top_level(node) {
                        // A comment before the `;` is emitted on its own.
                        closing_text.push(';');
                    } else {
                        // In a body the comments stay with the class, on
                        // both sides of the `;`: `} /* note */; // why`.
                        let end_col = trailing_comment_end(
                            semicolon,
                            closing_line,
                            char_col(closing_line, semicolon.end_position().column),
                        );
                        closing_text = closing_line.chars().take(end_col).collect();
                    }
                } else if owns_terminator
                    && !is_top_level(node)
                    && node.end_position().row == body_end_line
                {
                    // No `;`: in a body the comments after the `}` still stay
                    // with the member (`} // inner namespace`); nothing else
                    // emits them. A wrapper that holds this class owns them
                    // instead (`owns_terminator: false`).
                    let end_col = trailing_comment_end(
                        node,
                        closing_line,
                        char_col(closing_line, node.end_position().column),
                    );
                    closing_text = closing_line.chars().take(end_col).collect();
                }
                let header_row = body_end_line - node_start_line;
                if header_row < header_lines.len() {
                    // The body closes on a header row (`@sealed` / `class C {}
                    // // note`): the header already holds that row whole, so
                    // it gets the closing text in place and is emitted once.
                    result_parts[header_row] = closing_text;
                } else if !closing_text.trim().is_empty() {
                    result_parts.push(closing_text);
                }
                result_parts.extend(tail_rows);
            }
        } else if body_end_rel < node_lines.len() {
            result_parts.extend(node_lines[body_end_rel..].iter().map(|s| s.to_string()));
        }

        result_parts.join("\n")
    }

    /// Compress the declaration a prefix wrapper holds, keeping the prefix.
    /// Returns `(text, wraps_class)`, or `None` when it holds no function,
    /// class or container. Mirrors `_compress_prefix_wrapper`.
    fn compress_prefix_wrapper(&self, node: Node) -> Option<(String, bool)> {
        let mut cursor = node.walk();
        let inner = node.named_children(&mut cursor).find(|c| {
            let k = c.kind();
            self.lang.is_function(k) || self.lang.is_class(k) || self.lang.is_container(k)
        })?;
        let wraps_class = !self.lang.is_function(inner.kind());
        let compressed = if wraps_class {
            // The wrapper owns what follows the class (`/* note */;`): it is
            // copied once, as the suffix below.
            self.compress_class_ast_with(inner, false)
        } else {
            self.compress_function_ast(inner)
        };
        let mut prefix = self.code[node.start_byte()..inner.start_byte()].to_string();
        if prefix.contains('\n') {
            // The compressed declaration starts with its whole first line,
            // indentation included; keep that indentation once.
            prefix = prefix.trim_end_matches([' ', '\t']).to_string();
        }
        let mut suffix = self.code[inner.end_byte()..node.end_byte()].to_string();
        if wraps_class && !is_top_level(node) {
            // In a body the comments after the wrapper stay with it, as they
            // do for any member (`} /* note */; // why`). Only a held class
            // leaves them to the wrapper: a held function keeps its own
            // trailing comments (`exact_node_lines_with`), so appending them
            // here would repeat them.
            let last_line = self.code_lines[node.end_position().row];
            let end_col = char_col(last_line, node.end_position().column);
            let comments_end = trailing_comment_end(node, last_line, end_col);
            suffix.extend(last_line.chars().skip(end_col).take(comments_end - end_col));
        }
        let first_line = self.code_lines[node.start_position().row];
        let mut indent: String = first_line
            .chars()
            .take(char_col(first_line, node.start_position().column))
            .collect();
        if !indent.trim().is_empty() {
            indent.clear();
        }
        Some((format!("{indent}{prefix}{compressed}{suffix}"), wraps_class))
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

    // ─── Language hints and detection ported from the Python reference ──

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
    fn invalid_input_is_returned_unchanged_and_flagged_invalid() {
        // #4975: a fragment (file cut mid-function) was invalid before
        // compression; it goes back unchanged and reports invalid syntax.
        let code = format!("{}def cut(y):\n    return (y +\n", long_python_fn("whole"));
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
        assert!(!r.syntax_valid);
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
        // Two-statement bodies: the omission marker is longer than the line
        // it replaces, so the valid rewrite is longer than the input.
        let code: String = (0..6)
            .map(|i| format!("def f{i}():\n    a()\n    b()\n"))
            .collect();
        let rewrite = eager()
            .compress_with_ast(&code, CodeLanguage::Python, "", false)
            .expect("parses")
            .0;
        assert!(rewrite.chars().count() >= code.chars().count());
        let r = eager().compress_with(&code, Some("python"), "");
        assert_eq!(r.compressed, code);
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
        // Breaker state is per test thread under `cargo test`; the env var
        // is process-wide, so hold the env lock and pin it to enabled.
        let _env = crate::test_support::env_lock();
        let _breaker = ScopedEnv::unset("HEADROOM_CODE_SYNTAX_BREAKER");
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

    #[test]
    fn markers_inside_well_parsed_code_do_not_override_its_grammar() {
        // A PHP tag, shell shebang or C# accessor quoted inside a file that a
        // linked grammar parses cleanly must not label it PHP/Bash/C# (which
        // would pass the whole file through uncompressed).
        let funcs: String = (0..4)
            .map(|i| long_python_fn(&format!("render{i}")))
            .collect();
        for (embedded, label) in [
            ("<?php\necho 'hi';\n", "php tag"),
            ("#!/bin/bash\nset -e\necho ok\n", "shebang"),
            ("public int Value { get; set; }\n", "c# accessor"),
            ("using System;\nnamespace Example {\n}\n", "c# using"),
        ] {
            let py = format!("\"\"\"Template:\n{embedded}\"\"\"\n\n{funcs}");
            assert_eq!(detect_language(&py).0, CodeLanguage::Python, "{label}");
            let r = eager().compress(&py);
            if label == "php tag" {
                // Labelled Python, but a PHP tag is never rewritten around.
                assert_eq!(r.compressed, py, "{label}");
            } else {
                assert_ne!(r.compressed, py, "{label}: Python file must still compress");
            }
        }
        let js_fns: String = (0..4)
            .map(|i| format!("function render{i}(name) {{\n  return tag + name;\n}}\n\n"))
            .collect();
        let js = format!("const tag = `\n<?php echo 1; ?>\n`;\n\n{js_fns}");
        assert_eq!(detect_language(&js).0, CodeLanguage::Javascript);
        // A shebang only counts at the very start of the input.
        let sh = "#!/bin/bash\nset -e\nif [ -n \"$1\" ]; then\n  echo \"$1\"\nfi\n";
        assert_eq!(detect_language(sh), (CodeLanguage::Bash, 1.0));
    }

    #[test]
    fn unlinked_languages_that_also_parse_cleanly_elsewhere_pass_through() {
        // Bare shell commands are valid JavaScript expression statements and
        // `using System;` is a valid Java declaration, but a JavaScript or
        // Java rewrite would corrupt them (a `//` marker is not a Bash
        // comment). The reference labels both bash / csharp too.
        let words = [
            "pwd", "hostname", "uptime", "whoami", "date", "id", "groups", "env",
        ];
        let cmds: String = words.iter().map(|w| format!("  {w};\n")).collect();
        let sh = format!(
            "#!/bin/bash\nfunction diagnostics() {{\n{cmds}{cmds}}}\n\nfunction report() {{\n{cmds}{cmds}}}\n"
        );
        let calls: String = (0..12)
            .map(|i| format!("        Console.WriteLine(\"line {i}\");\n"))
            .collect();
        let cs = format!(
            "using System;\n\npublic class Greeter {{\n    public void Run() {{\n{calls}    }}\n}}\n"
        );
        for (code, lang) in [(&sh, CodeLanguage::Bash), (&cs, CodeLanguage::Csharp)] {
            assert_eq!(detect_language(code), (lang, 1.0));
            let r = eager().compress(code);
            assert_eq!((r.language, r.compressed.as_str()), (lang, code.as_str()));
        }
    }

    #[test]
    fn bash_without_a_shebang_and_c_follow_the_reference() {
        // Shell functions without a shebang are not rewritten; the
        // reference (which labels this PHP) is no guide here, so the Rust
        // port must at least not corrupt it.
        let cmds: String = (0..12).map(|i| format!("  echo step{i};\n")).collect();
        let sh = format!(
            "function diagnostics() {{\n  pwd;\n{cmds}}}\n\nfunction report() {{\n{cmds}}}\n"
        );
        assert_eq!(eager().compress(&sh).compressed, sh);
        // C is compressed by a C-family grammar (the reference may pick
        // C++, which accepts it), never by an unrelated one.
        let body: String = (0..12)
            .map(|i| format!("    total += values[{i}] * {i};\n"))
            .collect();
        let c: String = std::iter::once("#include <stdio.h>\n\n".to_string())
            .chain((0..3).map(|k| {
                format!("static int sum{k}(const int *values) {{\n    int total = 0;\n{body}    return total;\n}}\n\n")
            }))
            .collect();
        assert!(matches!(
            detect_language(&c).0,
            CodeLanguage::C | CodeLanguage::Cpp
        ));
        let r = eager().compress(&c);
        assert!(r.syntax_valid && r.compressed != c);
    }

    fn long_js_helpers() -> String {
        (0..3)
            .map(|k| {
                let body: String = (0..12)
                    .map(|i| format!("  const w{i} = x + {i};\n"))
                    .collect();
                format!("function helper{k}(x) {{\n{body}  return x;\n}}\n\n")
            })
            .collect()
    }

    #[test]
    fn php_tags_are_never_rewritten_by_another_grammar() {
        // PHP processes `<?php` / `<?=` before the JavaScript engine sees the
        // text, even inside a JavaScript string. A JavaScript rewrite that
        // omits statements could drop them, so the input passes through,
        // with or without a hint. The reference labels this PHP.
        let stmts: String = (0..8)
            .map(|i| format!("  const v{i} = {i} * 2;\n"))
            .collect();
        let code = format!(
            "function renderLabels() {{\n{stmts}  const tpl = `\n<?php foreach ($labels as $l): ?>\n`;\n  \
             return <?= json_encode($labels) ?>;\n}}\n\n{}",
            long_js_helpers()
        );
        for hint in [None, Some("javascript")] {
            assert_eq!(
                eager().compress_with(&code, hint, "").compressed,
                code,
                "{hint:?}"
            );
        }
        // `"<?php"` is not a tag (PHP needs whitespace after it), so plain
        // JavaScript quoting it still compresses, as in the reference.
        let quoted = format!("const tag = \"<?php\";\n\n{}", long_js_helpers());
        assert_ne!(eager().compress(&quoted).compressed, quoted);
    }

    #[test]
    fn only_real_php_open_tags_block_a_rewrite() {
        // `<?php` opens a tag only when followed by whitespace or the end of
        // the input; `<?php-stylesheet` is an XML processing instruction.
        let pi = format!(
            "const header = `<?php-stylesheet href=\"a.css\"?>`;\n\n{}",
            long_js_helpers()
        );
        assert_ne!(eager().compress(&pi).compressed, pi);
        for tag in ["<?php ", "<?php\n", "<?php\t", "<?= "] {
            let js = format!("const t = `{tag}x`;\n\n{}", long_js_helpers());
            assert_eq!(eager().compress(&js).compressed, js, "{tag:?}");
        }
        let at_end = format!("{}const t = `\n<?php", long_js_helpers());
        assert!(contains_php_tag(&at_end));
        // Only ASCII space, tab, CR and LF end the tag; a no-break space
        // (U+00A0) does not.
        assert!(!contains_php_tag("const t = `<?php\u{a0}x`;"));
        assert!(contains_php_tag("const t = `<?php\rx`;"));
    }

    /// Shell functions of bare commands: valid JavaScript too, so a wrong
    /// label would let the JavaScript compressor drop commands and insert a
    /// `//` marker Bash does not treat as a comment.
    fn js_parseable_shell_body() -> String {
        let words = [
            "pwd", "hostname", "uptime", "whoami", "date", "id", "groups", "env",
        ];
        let cmds: String = words.iter().map(|w| format!("  {w};\n")).collect();
        format!(
            "function diagnostics() {{\n{cmds}{cmds}}}\n\nfunction report() {{\n{cmds}{cmds}}}\n"
        )
    }

    #[test]
    fn env_shebangs_are_split_like_gnu_env() {
        let body = js_parseable_shell_body();
        // Without a shebang the body really is rewritten as JavaScript.
        assert_ne!(
            eager()
                .compress_with(&body, Some("javascript"), "")
                .compressed,
            body
        );
        for shebang in [
            "#!/usr/bin/env -S \"bash\"",
            "#!/usr/bin/env -S 'bash' -e",
            "#!/usr/bin/env -S -C /tmp bash",
            "#!/usr/bin/env -S --chdir=/tmp bash",
            "#!/usr/bin/env -S -u X bash",
            "#!/usr/bin/env -S -i FOO=\"a b\" bash",
        ] {
            let sh = format!("{shebang}\n{body}");
            assert_eq!(detect_language(&sh), (CodeLanguage::Bash, 1.0), "{shebang}");
            assert_eq!(eager().compress(&sh).compressed, sh, "{shebang}");
        }
        // Quoted arguments after the program do not change it.
        let deno = format!(
            "#!/usr/bin/env -S \"deno\" run --allow-run=\"sh\"\n{}",
            long_js_helpers()
        );
        assert_eq!(detect_language(&deno).0, CodeLanguage::Javascript);
        assert_ne!(eager().compress(&deno).compressed, deno);
    }

    #[test]
    fn env_split_string_separators_depend_on_the_coreutils_version() {
        // coreutils 8.32 keeps vertical tab, form feed and carriage return
        // inside a word; newer GNU env splits on them. A `-S` string holding
        // one has no single reading, so the shebang is ambiguous and the
        // input passes through byte for byte, with no hint or a JavaScript
        // hint, as does a word outside -S holding one. Space, tab and
        // newline still separate.
        let body = js_parseable_shell_body();
        for shebang in [
            "#!/usr/bin/env -S bash\u{b}-e",
            "#!/usr/bin/env -S bash\u{c}-e",
            "#!/usr/bin/env -S bash\r-e",
            "#!/usr/bin/env -S\u{b}bash",
            "#!/usr/bin/env -S X=a\u{b}node bash",
            "#!/usr/bin/env -S X=a\u{c}node bash",
            "#!/usr/bin/env -S X=a\rnode bash",
            "#!/usr/bin/env -S \"X=a\u{b}node\" bash",
            "#!/usr/bin/env bash\u{b}-e",
            "#!/bin/bash\u{b}-e",
        ] {
            let code = format!("{shebang}\n{body}");
            for hint in [None, Some("javascript")] {
                assert_eq!(
                    eager().compress_with(&code, hint, "").compressed,
                    code,
                    "{shebang:?} {hint:?}"
                );
            }
        }
        let tab = format!("#!/usr/bin/env -S X=a\tbash -e\n{body}");
        assert_eq!(detect_language(&tab), (CodeLanguage::Bash, 1.0));
    }

    #[test]
    fn an_ambiguous_shebang_passes_the_input_through() {
        // Forms whose interpreter cannot be read with confidence: an
        // unknown env option, an unbalanced quote, a variable, a program
        // name with a space (`-S "deno run"` looks for a program called
        // `deno run`). None may label the input, and no grammar rewrites
        // it, even with a hint.
        let body = js_parseable_shell_body();
        for shebang in [
            "#!/usr/bin/env -S busybox sh # use the bundled shell",
            "#!/usr/bin/env -S \"/opt/my bin/busybox\" sh",
            "#!/usr/bin/env -S busybox sh",
            "#!/usr/bin/env -S launcher sh # shell",
            "#!/usr/bin/env -S \"/opt/my bin/launcher\" sh",
            "#!/usr/bin/env --frobnicate bash",
            "#!/usr/bin/env -S \"bash",
            "#!/usr/bin/env -S ${SHELL}",
            "#!/usr/bin/env -S \"deno run\"",
        ] {
            let code = format!("{shebang}\n{body}");
            for hint in [None, Some("javascript")] {
                assert_eq!(
                    eager().compress_with(&code, hint, "").compressed,
                    code,
                    "{shebang} {hint:?}"
                );
            }
        }
    }

    #[test]
    fn a_shebang_names_bash_only_through_its_interpreter() {
        // `sh` here is a Deno permission argument, not the interpreter.
        let deno = format!(
            "#!/usr/bin/env -S deno run --allow-run=sh\n{}",
            long_js_helpers()
        );
        assert_eq!(detect_language(&deno).0, CodeLanguage::Javascript);
        assert_ne!(eager().compress(&deno).compressed, deno);
        for shebang in [
            "#!/bin/bash",
            "#!/usr/bin/env bash",
            "#!/usr/bin/env -S bash -e",
            "#!/bin/sh -eu",
            "#!/usr/bin/env FOO=1 zsh",
        ] {
            let sh = format!("{shebang}\nset -e\nif [ -n \"$1\" ]; then\n  echo \"$1\"\nfi\n");
            assert_eq!(detect_language(&sh), (CodeLanguage::Bash, 1.0), "{shebang}");
        }
    }

    #[test]
    fn csharp_markers_in_javascript_literals_do_not_count() {
        // A regex literal and JSX text are literal context, like strings.
        for prefix in [
            "const accessor = /get; set;/;\n\n",
            "const snippet = (\n  <pre>\nusing System;\n  </pre>\n);\n\n",
        ] {
            let js = format!("{prefix}{}", long_js_helpers());
            assert_eq!(detect_language(&js).0, CodeLanguage::Javascript, "{prefix}");
            assert_ne!(eager().compress(&js).compressed, js, "{prefix}");
        }
    }

    #[test]
    fn only_a_real_php_open_tag_settles_detection() {
        let js_fns: String = (0..4)
            .map(|i| format!("function render{i}(name) {{\n  return tag + name;\n}}\n\n"))
            .collect();
        // `<?php` quoted inside JavaScript is not an open tag.
        for prefix in ["const tag = \"<?php\";\n\n", "const tag = '<?php ';\n\n"] {
            let js = format!("{prefix}{js_fns}");
            assert_eq!(detect_language(&js).0, CodeLanguage::Javascript, "{prefix}");
        }
        // A tag opening the file, or a line after a shebang, is.
        for prefix in ["<?php\n", "#!/usr/bin/env php\n<?php\n"] {
            let php = format!("{prefix}{js_fns}");
            assert_eq!(detect_language(&php), (CodeLanguage::Php, 1.0), "{prefix}");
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
        // Breaker and seam state are per test thread; the env var is
        // process-wide, so hold the env lock and restore it on exit.
        let _env = crate::test_support::env_lock();
        let _breaker = ScopedEnv::unset("HEADROOM_CODE_SYNTAX_BREAKER");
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
        {
            let _forced = test_seam::force_invalid_output(CodeLanguage::Typescript);
            for _ in 0..10 {
                assert!(!live_zone_rewrites(&ts));
            }
        }

        // (a) The breaker is open: TypeScript passes through even though its
        // rewrites would validate again.
        assert!(!live_zone_rewrites(&ts));
        // (b) Another language still compresses.
        assert!(live_zone_rewrites(&py));
        // (c) The opt-out restores compression for the paused language.
        let _opt_out = ScopedEnv::set("HEADROOM_CODE_SYNTAX_BREAKER", "0");
        assert!(live_zone_rewrites(&ts));
    }

    #[test]
    fn a_trip_on_one_worker_thread_pauses_the_language_on_another() {
        // Release builds share one breaker across the proxy's worker
        // threads. Worker A trips TypeScript through the live-zone route;
        // worker B, a different thread, then sees TypeScript paused while
        // Python still compresses. A thread on its own (test-local) breaker
        // is unaffected. No other test uses the process-wide breaker.
        let _env = crate::test_support::env_lock();
        let _breaker = ScopedEnv::unset("HEADROOM_CODE_SYNTAX_BREAKER");
        let ts = long_typescript();
        let py: String = (0..16)
            .map(|i| long_python_fn(&format!("handler{i}")))
            .collect();
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _shared = syntax_breaker::use_process_breaker();
                    assert!(live_zone_rewrites(&ts), "TypeScript must be compressible");
                    let _forced = test_seam::force_invalid_output(CodeLanguage::Typescript);
                    for _ in 0..10 {
                        assert!(!live_zone_rewrites(&ts));
                    }
                })
                .join()
                .expect("worker A");
            scope
                .spawn(|| {
                    let _shared = syntax_breaker::use_process_breaker();
                    assert!(!live_zone_rewrites(&ts), "paused on another worker");
                    assert!(live_zone_rewrites(&py), "other languages still compress");
                })
                .join()
                .expect("worker B");
            scope
                .spawn(|| assert!(live_zone_rewrites(&ts)))
                .join()
                .expect("test-local thread");
        });
    }

    /// Sets or clears an env var for a scope and restores its previous
    /// value (or absence) on drop, including on panic. Hold
    /// `test_support::env_lock()` for as long as it lives.
    struct ScopedEnv {
        key: &'static str,
        previous: Option<std::ffi::OsString>,
    }

    impl ScopedEnv {
        fn set(key: &'static str, value: &str) -> Self {
            let previous = std::env::var_os(key);
            std::env::set_var(key, value);
            Self { key, previous }
        }

        fn unset(key: &'static str) -> Self {
            let previous = std::env::var_os(key);
            std::env::remove_var(key);
            Self { key, previous }
        }
    }

    impl Drop for ScopedEnv {
        fn drop(&mut self) {
            match &self.previous {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    // ─── Wrapper nodes (mirrors tests/test_code_compressor_wrapper_nodes.py) ──
    //
    // A wrapper no handler knows was recursed into: its declarations were
    // captured on their own and the top-level sweep re-emitted the whole
    // wrapper, so the output held the code twice.

    fn body(template: &str, n: usize) -> String {
        (0..n)
            .map(|i| template.replace("{i}", &i.to_string()))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn compress_as(code: &str, language: &str) -> CodeCompressionResult {
        let config = CodeCompressorConfig {
            min_tokens_for_compression: 1,
            enable_ccr: false,
            ..CodeCompressorConfig::default()
        };
        CodeAwareCompressor::new(config).compress_with(code, Some(language), "")
    }

    fn parses(code: &str, language: &str) -> bool {
        let lang = CodeLanguage::from_name(language).unwrap();
        parse_code(code, lang).is_some_and(|t| !has_syntax_issues(t.root_node()))
    }

    fn cpp_class_in_namespace() -> String {
        format!(
            "#include <vector>\nnamespace app {{\nclass Cache {{\n public:\n  int lookup(int x) {{\n    int t = 0;\n{}\n    return t;\n  }}\n}};\n}}\n",
            body("    t += step(x, {i});", 30)
        )
    }
    fn cpp_function_in_namespace() -> String {
        format!(
            "#include <vector>\nnamespace app {{\nint lookup(int x) {{\n  int t = 0;\n{}\n  return t;\n}}\n}}\n",
            body("  t += step(x, {i});", 30)
        )
    }
    fn cpp_template_class() -> String {
        format!(
            "#include <vector>\ntemplate <typename T>\nclass Cache {{\n public:\n  int lookup(int x) {{\n    int t = 0;\n{}\n    return t;\n  }}\n}};\n",
            body("    t += step(x, {i});", 30)
        )
    }
    fn cpp_template_class_in_namespace() -> String {
        format!(
            "#include <vector>\nnamespace app {{\ntemplate <typename T>\nclass Cache {{\n public:\n  int lookup(int x) {{\n    int t = 0;\n{}\n    return t;\n  }}\n  std::vector<T> items_;\n}};\n}}  // namespace app\n",
            body("    t += step(x, {i});", 30)
        )
    }
    fn cpp_extern_c() -> String {
        format!(
            "#include <vector>\nextern \"C\" {{\nint lookup(int x) {{\n  int t = 0;\n{}\n  return t;\n}}\n}}\n",
            body("  t += step(x, {i});", 30)
        )
    }
    fn rust_impl_in_mod() -> String {
        format!(
            "use std::fmt;\nmod store {{\n    pub struct Cache;\n    impl Cache {{\n        pub fn lookup(&self, x: i32) -> i32 {{\n            let mut t = 0;\n{}\n            t\n        }}\n    }}\n}}\n",
            body("            t += step(x, {i});", 30)
        )
    }
    fn rust_fn_and_test_mod() -> String {
        format!(
            "use std::fmt;\npub fn lookup(x: i32) -> i32 {{\n    let mut t = 0;\n{}\n    t\n}}\n\n#[cfg(test)]\nmod tests {{\n    use super::*;\n\n    #[test]\n    fn lookup_is_stable() {{\n{}\n    }}\n}}\n",
            body("    t += step(x, {i});", 30),
            body("        assert_eq!(lookup({i}), lookup({i}));", 15)
        )
    }
    fn c_function() -> String {
        format!(
            "int lookup(int x) {{\n  int t = 0;\n{}\n  return t;\n}}\n",
            body("  t += step(x, {i});", 30)
        )
    }

    #[test]
    fn wrapped_declarations_are_not_emitted_twice() {
        let cases: Vec<(&str, &str, String, &str)> = vec![
            ("cpp-class-in-namespace", "cpp", cpp_class_in_namespace(), "int lookup(int x) {"),
            ("cpp-function-in-namespace", "cpp", cpp_function_in_namespace(), "int lookup(int x) {"),
            ("cpp-template-class", "cpp", cpp_template_class(), "int lookup(int x) {"),
            ("cpp-extern-c", "cpp", cpp_extern_c(), "int lookup(int x) {"),
            ("rust-impl-in-mod", "rust", rust_impl_in_mod(), "pub fn lookup(&self, x: i32) -> i32 {"),
            ("rust-fn-and-test-mod", "rust", rust_fn_and_test_mod(), "fn lookup_is_stable() {"),
            // Wrappers no config lists stay verbatim, but only once.
            (
                "c-include-guard",
                "c",
                format!("#ifndef CACHE_H\n#define CACHE_H\n#include <stdio.h>\n{}#endif\n", c_function()),
                "int lookup(int x) {",
            ),
            (
                "c-ifdef-block",
                "c",
                format!("#include <stdio.h>\n#ifdef DEBUG\n{}#endif\n", c_function()),
                "int lookup(int x) {",
            ),
            (
                "typescript-namespace",
                "typescript",
                format!(
                    "import {{ x }} from 'y';\nnamespace App {{\n  export function lookup(x: number): number {{\n    let t = 0;\n{}\n    return t;\n  }}\n}}\n",
                    body("    t += step(x, {i});", 30)
                ),
                "function lookup(x: number): number {",
            ),
        ];
        for (name, lang, code, kept_line) in cases {
            let r = compress_as(&code, lang);
            assert_eq!(
                r.compressed.matches(kept_line).count(),
                1,
                "[{name}]\n{}",
                r.compressed
            );
            assert!(
                parses(&r.compressed, lang),
                "[{name}] output does not parse"
            );
        }
    }

    #[test]
    fn rust_test_module_items_stay_inside_the_module() {
        let r = compress_as(&rust_fn_and_test_mod(), "rust");
        assert!(
            !r.compressed.lines().any(|l| l == "use super::*;"),
            "use super::*; hoisted to crate root:\n{}",
            r.compressed
        );
    }

    #[test]
    fn known_wrappers_compress_inside_and_keep_their_shape() {
        let cases: Vec<(&str, &str, String, &str)> = vec![
            ("cpp-class-in-namespace", "cpp", cpp_class_in_namespace(), "namespace app {\nclass Cache {"),
            ("cpp-function-in-namespace", "cpp", cpp_function_in_namespace(), "namespace app {\nint lookup(int x) {"),
            ("cpp-template-class", "cpp", cpp_template_class(), "template <typename T>\nclass Cache {"),
            (
                "cpp-template-class-in-namespace",
                "cpp",
                cpp_template_class_in_namespace(),
                "namespace app {\ntemplate <typename T>\nclass Cache {",
            ),
            ("cpp-extern-c", "cpp", cpp_extern_c(), "extern \"C\" {\nint lookup(int x) {"),
            ("rust-impl-in-mod", "rust", rust_impl_in_mod(), "mod store {\n    pub struct Cache;\n    impl Cache {"),
            (
                "rust-fn-and-test-mod",
                "rust",
                rust_fn_and_test_mod(),
                "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn lookup_is_stable() {",
            ),
        ];
        for (name, lang, code, wrapper) in cases {
            let deep_line = if code.contains("mod tests") {
                "assert_eq!(lookup(14), lookup(14));"
            } else {
                "t += step(x, 29);"
            };
            assert!(
                code.contains(deep_line),
                "[{name}] fixture lacks {deep_line}"
            );
            let r = compress_as(&code, lang);
            assert!(
                !r.compressed.contains(deep_line),
                "[{name}] not compressed inside:\n{}",
                r.compressed
            );
            assert!(
                r.compressed_tokens < r.original_tokens,
                "[{name}] did not shrink"
            );
            assert!(
                r.compressed.contains(wrapper),
                "[{name}] wrapper lost:\n{}",
                r.compressed
            );
            assert!(
                parses(&r.compressed, lang),
                "[{name}] output does not parse"
            );
        }
    }

    #[test]
    fn bodiless_wrappers_are_kept_once() {
        for (lang, code) in [
            (
                "cpp",
                format!(
                    "extern \"C\" int lookup(int x);\n{}",
                    cpp_function_in_namespace()
                ),
            ),
            ("rust", format!("mod store;\n{}", rust_impl_in_mod())),
        ] {
            let first_line = code.lines().next().unwrap();
            let r = compress_as(&code, lang);
            assert_eq!(
                r.compressed.matches(first_line).count(),
                1,
                "{}",
                r.compressed
            );
            assert!(parses(&r.compressed, lang));
        }
    }

    // ─── Mixed files (mirrors the mixed-file tests in
    // tests/test_code_compressor_wrapper_nodes.py) ──
    //
    // A wrapper or declaration next to a function long enough to compress.
    // Each compressed output here also passed syntax validation before the
    // fix, so the tests check the text itself.

    fn rust_work() -> String {
        format!("fn work() {{\n{}\n}}\n", body("    step({i});", 60))
    }

    fn cpp_work() -> String {
        format!("void work() {{\n{}\n}}\n", body("    step({i});", 60))
    }

    #[test]
    fn mixed_file_declarations_appear_once() {
        for (lang, code, declaration) in [
            (
                "rust",
                format!("mod a; mod b;\n\n{}", rust_work()),
                "mod b;",
            ),
            (
                "cpp",
                format!(
                    "extern \"C\" int f(); extern \"C\" int g();\n\n{}",
                    cpp_work()
                ),
                "extern \"C\" int g();",
            ),
            (
                "rust",
                format!(
                    "#[cfg(feature = \"ffi\")]\nmod ffi {{ pub struct Handle; }}\n\n{}",
                    rust_work()
                ),
                "mod ffi { pub struct Handle; }",
            ),
            // A block comment between two declarations on one line ends where
            // its `*/` does; the declaration after it is still a sibling.
            (
                "rust",
                format!("mod a; /* comment */ mod b;\n\n{}", rust_work()),
                "mod b;",
            ),
            (
                "cpp",
                format!(
                    "extern \"C\" int f(); /* comment */ extern \"C\" int g();\n\n{}",
                    cpp_work()
                ),
                "extern \"C\" int g();",
            ),
            (
                "cpp",
                format!(
                    "extern \"C\" int f(); /* note */ namespace ns {{ int value = 1; }}\n\n{}",
                    cpp_work()
                ),
                "int value = 1;",
            ),
        ] {
            let r = compress_as(&code, lang);
            assert!(r.compressed.contains("// ["), "{}", r.compressed);
            assert_eq!(
                r.compressed.matches(declaration).count(),
                1,
                "{}",
                r.compressed
            );
            assert!(parses(&r.compressed, lang));
        }
    }

    /// At the top level the comment after a declaration is emitted on its
    /// own, so it must appear once (mirrors `TOP_LEVEL_TRAILING_COMMENTS`).
    #[test]
    fn top_level_trailing_comment_appears_once() {
        for (lang, code, comment) in [
            (
                "rust",
                format!("mod a; // note\n\n{}", rust_work()),
                "// note",
            ),
            (
                "rust",
                format!("mod a; /* note */ mod b;\n\n{}", rust_work()),
                "/* note */",
            ),
            (
                "cpp",
                format!(
                    "extern \"C\" int f(); /* note */ namespace ns {{ int value = 1; }}\n\n{}",
                    cpp_work()
                ),
                "/* note */",
            ),
            (
                "cpp",
                format!("int a() {{ return 1; }} /* note */\n\n{}", cpp_work()),
                "/* note */",
            ),
        ] {
            let r = compress_as(&code, lang);
            assert!(r.compressed.contains("// ["), "{}", r.compressed);
            assert_eq!(r.compressed.matches(comment).count(), 1, "{}", r.compressed);
            assert!(parses(&r.compressed, lang));
        }
    }

    #[test]
    fn rust_attribute_after_a_declaration_on_its_line_is_kept_once() {
        let code = format!("mod a; #[cfg(test)] mod b;\n\n{}", rust_work());
        let r = compress_as(&code, "rust");
        assert!(r.compressed.contains("// ["), "{}", r.compressed);
        assert_eq!(
            r.compressed.matches("#[cfg(test)]").count(),
            1,
            "{}",
            r.compressed
        );
        assert_eq!(
            r.compressed.matches("mod b;").count(),
            1,
            "{}",
            r.compressed
        );
        assert!(parses(&r.compressed, "rust"));
    }

    fn java_work() -> String {
        format!(
            "    void work() {{\n        int n = 0;\n{}\n    }}\n",
            body("        n += 1;", 100)
        )
    }

    /// Members that share a physical row with a sibling, the container's
    /// header or its closing brace (mirrors `SHARED_ROW_MEMBERS` in
    /// tests/test_code_compressor_wrapper_nodes.py). Compressing one such
    /// member on its own used to drop the sibling from the shared row or
    /// repeat the member before the closing brace.
    #[test]
    fn members_sharing_a_row_appear_once() {
        let cases: Vec<(&str, &str, String, Vec<&str>)> = vec![
            (
                "rust-fn-and-const-in-mod",
                "rust",
                format!(
                    "mod n {{\n    fn f() {{}} pub const X: i32 = 2;\n}}\n\n{}",
                    rust_work()
                ),
                vec!["fn f() {}", "pub const X: i32 = 2;"],
            ),
            (
                "rust-fn-on-mod-closing-row",
                "rust",
                format!("mod n {{\n    fn f() {{}} }}\n\n{}", rust_work()),
                vec!["fn f() {}"],
            ),
            (
                "rust-two-methods-in-impl",
                "rust",
                format!(
                    "struct S;\nimpl S {{\n    fn a(&self) {{}} fn b(&self) {{}}\n}}\n\n{}",
                    rust_work()
                ),
                vec!["fn a(&self) {}", "fn b(&self) {}"],
            ),
            (
                "java-method-and-field",
                "java",
                format!(
                    "class C {{\n    void ping() {{}} int version = 1;\n{}}}\n",
                    java_work()
                ),
                vec!["void ping() {}", "int version = 1;"],
            ),
            (
                "java-two-methods",
                "java",
                format!(
                    "class C {{\n    void a() {{}} void b() {{}}\n{}}}\n",
                    java_work()
                ),
                vec!["void a() {}", "void b() {}"],
            ),
            (
                "cpp-function-on-namespace-closing-row",
                "cpp",
                format!(
                    "namespace n {{\nint f() {{ return 1; }} }}\n\n{}",
                    cpp_work()
                ),
                vec!["int f() { return 1; }"],
            ),
            (
                "cpp-comment-before-namespace-closing-brace",
                "cpp",
                format!(
                    "namespace n {{ // c\nint f() {{ return 1; }} /* x */ }}\n\n{}",
                    cpp_work()
                ),
                vec!["int f() { return 1; }", "/* x */"],
            ),
            (
                "cpp-one-line-class",
                "cpp",
                format!("class S {{}};\n\n{}", cpp_work()),
                vec!["class S {};"],
            ),
            (
                "cpp-two-one-line-classes",
                "cpp",
                format!("class A {{}}; class B {{}};\n\n{}", cpp_work()),
                vec!["class A {};", "class B {};"],
            ),
            (
                "cpp-one-line-class-in-namespace",
                "cpp",
                format!("namespace n {{\nclass S {{}};\n}}\n\n{}", cpp_work()),
                vec!["class S {};"],
            ),
        ];
        for (name, lang, code, declarations) in cases {
            let r = compress_as(&code, lang);
            assert!(
                r.compressed.contains("// ["),
                "[{name}] the separate long function should compress:\n{}",
                r.compressed
            );
            assert!(
                r.compressed_tokens * 2 < r.original_tokens,
                "[{name}] did not shrink enough:\n{}",
                r.compressed
            );
            for declaration in declarations {
                assert_eq!(
                    r.compressed.matches(declaration).count(),
                    1,
                    "[{name}] {declaration}:\n{}",
                    r.compressed
                );
            }
            assert!(
                parses(&r.compressed, lang),
                "[{name}] output does not parse"
            );
        }
    }

    /// `macro_rules!` is textually scoped (mirrors `RUST_MACRO_BEFORE_USE`
    /// in tests/test_code_compressor_wrapper_nodes.py): an item invoking a
    /// macro must stay below its definition.
    #[test]
    fn rust_macro_stays_above_its_use() {
        for code in [
            format!(
                "use std::fmt;\nmacro_rules! make {{ () => {{ 1 }} }}\n\nfn v() -> i32 {{ make!() }}\n\n{}",
                rust_work()
            ),
            format!(
                "fn a() {{}}\nmacro_rules! make {{ () => {{ 1 }} }}\nmod m {{\n    pub fn v() -> i32 {{ make!() }}\n}}\n\n{}",
                rust_work()
            ),
        ] {
            let out = compress_as(&code, "rust").compressed;
            assert!(out.contains("// ["), "{out}");
            assert_eq!(out.matches("macro_rules! make").count(), 1, "{out}");
            assert!(
                out.find("macro_rules! make") < out.find("make!()"),
                "macro moved below its use:\n{out}"
            );
        }
    }

    /// Mirrors `COMMENT_TAIL_MEMBERS` in
    /// tests/test_code_compressor_wrapper_nodes.py: a block comment that starts
    /// after a member and ends on a later row keeps its terminator, so the
    /// declaration after it is still code.
    #[test]
    fn comment_after_a_member_keeps_its_terminator() {
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "cpp",
                format!(
                    "namespace n {{\nint limit = 42; /* Maximum\nrequest size. */\nint timeout = 30;\n/* Defaults for retries. */\n}}\n\n{}",
                    cpp_work()
                ),
                "int timeout = 30;",
            ),
            (
                "java",
                format!(
                    "class C {{\n    int limit = 42; /* Maximum\n       request size. */\n    int timeout = 30;\n{}}}\n",
                    java_work()
                ),
                "int timeout = 30;",
            ),
            (
                "rust",
                format!(
                    "mod n {{\n    pub const LIMIT: i32 = 42; /* Maximum\n       request size. */\n    pub const TIMEOUT: i32 = 30;\n}}\n\n{}",
                    rust_work()
                ),
                "pub const TIMEOUT: i32 = 30;",
            ),
        ];
        for (lang, code, declaration) in cases {
            let out = compress_as(&code, lang).compressed;
            assert!(out.contains("// ["), "[{lang}] {out}");
            assert_eq!(out.matches("request size. */").count(), 1, "[{lang}] {out}");
            let terminator = out.find("request size. */").unwrap();
            let decl = out.find(declaration).expect("declaration kept");
            assert!(
                terminator < decl,
                "[{lang}] comment not closed first:\n{out}"
            );
            assert!(parses(&out, lang), "[{lang}] output does not parse");
        }
    }

    /// Mirrors `NESTED_RUST_COMMENTS` in
    /// tests/test_code_compressor_wrapper_nodes.py: Rust block comments nest,
    /// so a member's trailing comment ends at its parsed node, not at the
    /// first `*/`.
    #[test]
    fn nested_rust_block_comment_stays_whole() {
        for (code, comment) in [
            (
                format!(
                    "mod m {{\n    fn f() {{}} /* outer /* nested */ tail */\n    pub const X: i32 = 2;\n}}\n\n{}",
                    rust_work()
                ),
                "/* outer /* nested */ tail */",
            ),
            (
                format!(
                    "mod m {{\n    fn f() {{}} /* a /* b /* c */ */ d */ /* e */\n    pub const X: i32 = 2;\n}}\n\n{}",
                    rust_work()
                ),
                "/* a /* b /* c */ */ d */ /* e */",
            ),
            (
                format!(
                    "fn f() {{}} /* outer /* nested */ tail */\npub const X: i32 = 2;\n\n{}",
                    rust_work()
                ),
                "/* outer /* nested */ tail */",
            ),
        ] {
            let out = compress_as(&code, "rust").compressed;
            assert!(out.contains("// ["), "{out}");
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(out.contains("pub const X: i32 = 2;"), "{out}");
            assert!(parses(&out, "rust"), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `SEMICOLON_AFTER_COMMENT` in
    /// tests/test_code_compressor_wrapper_nodes.py: a block comment between a
    /// C++ class and its `;` no longer drops the `;`.
    #[test]
    fn cpp_class_keeps_its_semicolon_after_a_comment() {
        let class_with_method = format!(
            "class S {{\n public:\n  int a() {{\n    int t = 0;\n{}\n    return t;\n  }}\n}} /* note */;\n",
            body("    t += step({i});", 40)
        );
        for code in [
            format!("class S {{}} /* note */;\n\n{}", cpp_work()),
            format!(
                "namespace n {{\nclass S {{}} /* note */;\nint v = 1;\n}}\n\n{}",
                cpp_work()
            ),
            class_with_method.clone(),
            format!("namespace n {{\n{class_with_method}int v = 1;\n}}\n"),
        ] {
            let out = compress_as(&code, "cpp").compressed;
            assert!(out.contains("// ["), "{out}");
            assert_eq!(out.matches("/* note */").count(), 1, "{out}");
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    // ─── Exported JS/TS classes (mirrors
    // tests/test_code_compressor_export_class.py, #5087) ──

    fn export_steps() -> String {
        body("    t += step({i});", 40)
    }

    fn ts_method() -> String {
        format!(
            "  a(x: number): number {{\n    let t = 0;\n{}\n    return t;\n  }}\n",
            export_steps()
        )
    }

    fn js_method() -> String {
        format!(
            "  a(x) {{\n    let t = 0;\n{}\n    return t;\n  }}\n",
            export_steps()
        )
    }

    #[test]
    fn exported_class_methods_compress() {
        for (lang, header) in [
            ("typescript", "export class C {"),
            ("typescript", "export default class C {"),
            ("typescript", "export default class {"),
            ("typescript", "export abstract class C {"),
            ("typescript", "abstract class C {"),
            (
                "typescript",
                "export class C<T> extends B<T> implements I {",
            ),
            ("typescript", "export @sealed class C {"),
            ("javascript", "export class C {"),
            ("javascript", "export default class C {"),
        ] {
            let method = if lang == "typescript" {
                ts_method()
            } else {
                js_method()
            };
            let code = format!("{header}\n{method}}}\n");
            let r = compress_as(&code, lang);
            let out = &r.compressed;
            assert!(out.contains("// ["), "[{header}] {out}");
            assert!(!out.contains("step(30)"), "[{header}] {out}");
            assert_eq!(out.matches(header).count(), 1, "[{header}] {out}");
            assert!(
                r.compression_ratio < 0.5,
                "[{header}] {}",
                r.compression_ratio
            );
            assert!(
                parses(out, lang),
                "[{header}] output does not parse:\n{out}"
            );
        }
    }

    #[test]
    fn decorator_before_export_stays_on_the_class() {
        let code = format!("@sealed\nexport class C {{\n{}}}\n", ts_method());
        let out = compress_as(&code, "typescript").compressed;
        assert!(out.contains("// ["), "{out}");
        assert!(out.starts_with("@sealed\nexport class C {\n"), "{out}");
        assert!(parses(&out, "typescript"));
    }

    #[test]
    fn one_line_exported_class_is_kept_once() {
        let one_line = "export class A { run(): void { go(); } }";
        let code = format!(
            "{one_line}\n\nexport function work(): number {{\n  let t = 0;\n{}\n}}\n",
            export_steps()
        );
        let out = compress_as(&code, "typescript").compressed;
        assert!(out.contains("// ["), "{out}");
        assert_eq!(out.matches(one_line).count(), 1, "{out}");
        assert!(parses(&out, "typescript"));
    }

    #[test]
    fn exported_class_next_to_exported_function_and_imports() {
        let code = format!(
            "import {{ step }} from './step';\nexport function f(): number {{\n  let t = 0;\n{}\n  return t;\n}}\nexport class C {{\n{}}}\n",
            export_steps(),
            ts_method()
        );
        let out = compress_as(&code, "typescript").compressed;
        assert_eq!(out.matches("// [").count(), 2, "{out}");
        assert_eq!(out.matches("export class C {").count(), 1, "{out}");
        let import = out.find("import { step }").unwrap();
        let function = out.find("export function f").unwrap();
        let class = out.find("export class C").unwrap();
        assert!(import < function && function < class, "{out}");
        assert!(parses(&out, "typescript"));
    }

    /// Mirrors `METHOD_EDGE_ROWS` in
    /// tests/test_code_compressor_export_class.py: rows a method shares with
    /// its braces are emitted once and the closer is found behind a comment.
    #[test]
    fn method_rows_shared_with_braces_compress() {
        let other = format!(
            "\nexport function other(): number {{\n  let t = 0;\n{}\n  return t;\n}}\n",
            export_steps()
        );
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "typescript",
                format!(
                    "export class C {{\n{} // end work\n}}\n{other}",
                    ts_method().trim_end()
                ),
                "  } // end work",
            ),
            (
                "typescript",
                format!(
                    "export class C {{\n  a(): number {{ this.start();\n    let t = 0;\n{}\n    return t;\n  }}\n}}\n{other}",
                    export_steps()
                ),
                "  a(): number { this.start();",
            ),
            (
                "typescript",
                format!(
                    "export class C {{\n  a(): number {{\n    let t = 0;\n{}\n    return t; }}\n}}\n",
                    export_steps()
                ),
                "    return t; }",
            ),
            (
                "java",
                format!(
                    "public class A {{\n  int f() {{ int t = 0;\n{}\n    return t; }} // done\n}}\n",
                    export_steps()
                ),
                "    return t; } // done",
            ),
        ];
        for (lang, code, line) in cases {
            let r = compress_as(&code, lang);
            let out = &r.compressed;
            assert!(out.contains("// ["), "[{line}] {out}");
            assert_eq!(
                out.lines().filter(|l| *l == line).count(),
                1,
                "[{line}] {out}"
            );
            assert!(
                r.compression_ratio < 0.5,
                "[{line}] {}",
                r.compression_ratio
            );
            assert!(parses(out, lang), "[{line}] output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_standalone_semicolon_between_fields_is_kept`.
    #[test]
    fn standalone_semicolon_between_fields_is_kept() {
        let code = format!(
            "export class C {{\n  x = 1\n  ;\n  [\"y\"] = 2;\n{}}}\n",
            ts_method()
        );
        let out = compress_as(&code, "typescript").compressed;
        assert!(out.contains("// ["), "{out}");
        assert!(out.contains("  x = 1\n  ;\n  [\"y\"] = 2;"), "{out}");
        assert!(parses(&out, "typescript"));
    }

    /// Mirrors `test_call_key_matches_the_suffix_scan_it_replaces`: the
    /// indexes pick the key the old scan did, the bare name first, else the
    /// first qualified key (insertion order) ending in `.name`.
    #[test]
    fn call_entry_matches_the_suffix_scan_it_replaces() {
        let set =
            |names: &[&str]| -> BTreeSet<String> { names.iter().map(|s| s.to_string()).collect() };
        let calls = vec![
            ("A.go".to_string(), set(&["load"])),
            ("B.go".to_string(), set(&["save"])),
            ("A.B.stop".to_string(), set(&[])),
        ];
        let with_bare = {
            let mut c = calls.clone();
            c.push(("go".to_string(), set(&["run"])));
            SymbolAnalysis::new(Vec::new(), c, HashMap::new(), HashMap::new())
        };
        assert_eq!(with_bare.call_entry("go"), Some(&set(&["run"])));
        let a = SymbolAnalysis::new(Vec::new(), calls, HashMap::new(), HashMap::new());
        assert_eq!(a.call_entry("go"), Some(&set(&["load"])));
        assert_eq!(a.call_entry("stop"), Some(&set(&[])));
        assert_eq!(a.call_entry("B.stop"), Some(&set(&[])));
        assert_eq!(a.call_entry("missing"), None);
        assert_eq!(
            make_omitted_comment(Some("go"), 3, "  ", "#", &a),
            "  # [3 lines omitted; calls: load]"
        );
    }

    /// Mirrors `test_cpp_class_terminator_and_its_comments_appear_once`: what
    /// follows a C++ class on its closing row has one owner (the template
    /// wrapper when it holds the class, else the class) and appears once.
    #[test]
    fn cpp_class_terminator_and_its_comments_appear_once() {
        let template = "template <class T> class A {\n    int x;\n} /* note */;\n";
        let work = cpp_work();
        for (code, closing_line) in [
            (format!("{template}\n{work}"), "} /* note */;"),
            (
                format!("namespace n {{\n{template}}}\n\n{work}"),
                "} /* note */;",
            ),
            (
                format!(
                    "namespace n {{\ntemplate <class T> class A {{}} /* note */; // why\n}}\n\n{work}"
                ),
                "template <class T> class A {} /* note */; // why",
            ),
            (
                format!(
                    "namespace n {{\ntemplate <class T> class A {{\n    int x;\n}} /* note */; // why\n}}\n\n{work}"
                ),
                "} /* note */; // why",
            ),
            (
                format!(
                    "namespace n {{\nclass S {{\n    int x;\n}} /* note */; // why\n}}\n\n{work}"
                ),
                "} /* note */; // why",
            ),
            (
                format!(
                    "namespace n {{\nclass S {{}} /* note */; ///< Stores the cache index\n}}\n\n{work}"
                ),
                "class S {} /* note */; ///< Stores the cache index",
            ),
            (
                format!(
                    "namespace n {{\nclass S {{\n    int x;\n}} /* note */; ///< Stores the cache index\n}}\n\n{work}"
                ),
                "} /* note */; ///< Stores the cache index",
            ),
        ] {
            let out = compress_as(&code, "cpp").compressed;
            assert!(out.contains("// ["), "a function body should compress:\n{out}");
            assert!(out.lines().any(|l| l == closing_line), "{out}");
            assert_eq!(out.matches("/* note */").count(), 1, "{out}");
            assert_eq!(out.matches("/* note */;").count(), 1, "{out}");
            for comment in ["// why", "///< Stores the cache index"] {
                assert_eq!(
                    out.matches(comment).count(),
                    code.matches(comment).count(),
                    "{out}"
                );
            }
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    /// Mirrors tests/test_code_compressor_js_source_order.py: JavaScript and
    /// TypeScript output keeps the source's top-level order, so a value that
    /// reads a class stays below it.
    #[test]
    fn js_ts_top_level_order_is_kept() {
        let ts = ts_method().replace("  a(x: number)", "  work(x: number)");
        let js = js_method().replace("  a(x)", "  work(x)");
        let cases: Vec<(&str, String, Vec<&str>)> = vec![
            (
                "typescript",
                format!("export class Base {{\n{ts}}}\nexport const baseName = Base.name;\n"),
                vec!["export class Base {", "export const baseName = Base.name;"],
            ),
            (
                "typescript",
                format!(
                    "export abstract class Base {{\n{ts}}}\nexport const baseName = Base.name;\n"
                ),
                vec![
                    "export abstract class Base {",
                    "export const baseName = Base.name;",
                ],
            ),
            (
                "typescript",
                format!("export class Base {{}}\nabstract class Child extends Base {{\n{ts}}}\n"),
                vec!["export class Base {}", "abstract class Child extends Base {"],
            ),
            (
                "typescript",
                format!(
                    "function helper(): number {{ return 1; }}\nabstract class Base {{\n{ts}}}\n"
                ),
                vec!["function helper(): number", "abstract class Base {"],
            ),
            (
                "typescript",
                format!("export const Mixin = make();\nexport class C extends Mixin {{\n{ts}}}\n"),
                vec!["export const Mixin = make();", "export class C extends Mixin {"],
            ),
            (
                "javascript",
                format!(
                    "class Widget {{\n{js}}}\nconst widget = new Widget();\nexport default widget;\n"
                ),
                vec![
                    "class Widget {",
                    "const widget = new Widget();",
                    "export default widget;",
                ],
            ),
            (
                "javascript",
                format!(
                    "const LIMIT = 10;\nexport function run() {{\n  let t = 0;\n{}\n  return t;\n}}\nexport const result = run();\n",
                    export_steps()
                ),
                vec![
                    "const LIMIT = 10;",
                    "export function run() {",
                    "export const result = run();",
                ],
            ),
        ];
        for (lang, code, fragments) in cases {
            let out = compress_as(&code, lang).compressed;
            assert!(out.contains("// ["), "{out}");
            let positions: Vec<usize> = fragments
                .iter()
                .map(|f| out.find(f).unwrap_or_else(|| panic!("{f} missing:\n{out}")))
                .collect();
            assert!(positions.windows(2).all(|w| w[0] < w[1]), "order:\n{out}");
            for f in &fragments {
                assert_eq!(out.matches(f).count(), 1, "{out}");
            }
            assert!(parses(&out, lang), "output does not parse:\n{out}");
        }
    }

    #[test]
    fn js_ts_doc_comment_and_blank_lines_stay_with_their_declarations() {
        let code = format!(
            "import {{ step }} from './step';\n\n/** The base. */\nexport class Base {{\n{}}}\n\nexport const baseName = Base.name;\n",
            ts_method()
        );
        let out = compress_as(&code, "typescript").compressed;
        assert!(
            out.starts_with(
                "import { step } from './step';\n\n/** The base. */\nexport class Base {\n"
            ),
            "{out}"
        );
        assert!(
            out.ends_with("}\n\nexport const baseName = Base.name;"),
            "{out}"
        );
        assert!(parses(&out, "typescript"));
    }

    /// Mirrors `test_crlf_blank_lines_between_declarations_are_kept`: a CRLF
    /// file's blank line (`\r\n\r\n`) is kept between fragments.
    #[test]
    fn crlf_blank_lines_between_declarations_are_kept() {
        let code = format!(
            "import {{ step }} from './step';\n\nexport class Base {{\n{}}}\n\nexport const baseName = Base.name;\n",
            ts_method()
        );
        let lf = compress_as(&code, "typescript").compressed;
        let crlf = compress_as(&code.replace('\n', "\r\n"), "typescript").compressed;
        // The input already has two blank lines, so also check that the
        // method body was compressed: returning the input must fail.
        assert!(lf.len() < code.len() / 2, "{lf}");
        assert_eq!(lf.matches("\n\n").count(), 2, "{lf}");
        assert_eq!(crlf.replace('\r', ""), lf, "{crlf}");
    }

    /// Mirrors `test_function_template_trailing_comment_appears_once`: a
    /// held function keeps its own trailing comments, so the template wrapper
    /// does not append them again.
    #[test]
    fn function_template_trailing_comment_appears_once() {
        for (template, comment) in [
            (
                "template <class T> int size() { return sizeof(T); } /* Size in bytes. */",
                "/* Size in bytes. */",
            ),
            (
                "template <class T> T id(T v) { return v; } // identity",
                "// identity",
            ),
        ] {
            let code = format!("namespace n {{\n{template}\n}}\n\n{}", cpp_work());
            let out = compress_as(&code, "cpp").compressed;
            assert!(
                out.contains("// ["),
                "a function body should compress:\n{out}"
            );
            assert!(out.lines().any(|l| l == template), "{out}");
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_long_function_template_with_comment_after_brace_compresses_once`:
    /// the template's own body is truncated, the comment after its `}` stays
    /// once and the namespace keeps its closing brace.
    #[test]
    fn long_function_template_with_comment_after_brace_compresses_once() {
        let code = format!(
            "namespace n {{\ntemplate <class T> int big(T v) {{\n{}\n    return 1;\n}} // done\n}}\n",
            body("    step({i});", 40)
        );
        let r = compress_as(&code, "cpp");
        let out = &r.compressed;
        assert!(r.compression_ratio < 0.5, "{out}");
        assert!(out.contains("// ["), "{out}");
        assert!(!out.contains("step(30);"), "{out}");
        assert!(out.lines().any(|l| l == "} // done"), "{out}");
        assert_eq!(out.matches("// done").count(), 1, "{out}");
        assert!(out.trim_end().ends_with('}'), "{out}");
        assert!(parses(out, "cpp"), "output does not parse:\n{out}");
    }

    /// Mirrors `test_nested_closing_comment_without_semicolon_is_kept_once`:
    /// a nested container or class that ends without a `;` keeps the
    /// comments on its closing row, once.
    #[test]
    fn nested_closing_comment_without_semicolon_is_kept_once() {
        let java_method = format!(
            "    int work() {{\n        int n = 0;\n{}\n        return n;\n    }}\n",
            body("        n += {i};", 60)
        );
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "cpp",
                format!(
                    "namespace outer {{\nnamespace inner {{\n  int value = 1;\n}} // important cache namespace\n}}\n\n{}",
                    cpp_work()
                ),
                "} // important cache namespace",
            ),
            (
                "cpp",
                format!(
                    "namespace outer {{\nnamespace inner {{\n  int value = 1;\n}} /* inner */\n}}\n\n{}",
                    cpp_work()
                ),
                "} /* inner */",
            ),
            (
                "cpp",
                format!(
                    "namespace outer {{\nnamespace inner {{\n  int value = 1;\n}} // inner\n  int other = 2;\n}}\n\n{}",
                    cpp_work()
                ),
                "} // inner",
            ),
            (
                "cpp",
                format!(
                    "namespace outer {{\nextern \"C\" {{\n  int g();\n}} // C linkage\n}}\n\n{}",
                    cpp_work()
                ),
                "} // C linkage",
            ),
            (
                "rust",
                format!(
                    "mod outer {{\n    mod inner {{\n        pub fn g() {{}}\n    }} // inner module\n}}\n\n{}",
                    rust_work()
                ),
                "    } // inner module",
            ),
            (
                "java",
                format!(
                    "class Outer {{\n    static class Inner {{\n        int x = 1;\n    }} // inner class\n{java_method}}}\n"
                ),
                "    } // inner class",
            ),
        ];
        for (lang, code, closing_line) in cases {
            let out = compress_as(&code, lang).compressed;
            let comment = closing_line.split_once('}').unwrap().1.trim();
            assert!(
                out.contains("// ["),
                "a function body should compress:\n{out}"
            );
            assert!(out.lines().any(|l| l == closing_line), "{out}");
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(parses(&out, lang), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_default_export_closing_comment_appears_once`: the
    /// export owns what follows an exported class, so a comment or `;` after
    /// the class's `}` is emitted once.
    #[test]
    fn default_export_closing_comment_appears_once() {
        let ts = ts_method();
        let js = js_method();
        let cases: Vec<(&str, String, &str, &str)> = vec![
            (
                "typescript",
                format!("export default class {{\n{ts}}} // Default handler\nexport const enabled = true;\n"),
                "// Default handler",
                "} // Default handler",
            ),
            (
                "typescript",
                format!("export default class {{\n{ts}}} /* marker */\n"),
                "/* marker */",
                "} /* marker */",
            ),
            (
                "javascript",
                format!("export default class {{\n{js}}} // marker\n"),
                "// marker",
                "} // marker",
            ),
            (
                "typescript",
                format!("export default class {{\n{ts}}}; // after the semicolon\n"),
                "// after the semicolon",
                "};",
            ),
        ];
        for (lang, code, comment, closing_line) in cases {
            let out = compress_as(&code, lang).compressed;
            assert!(out.contains("// ["), "{out}");
            assert!(!out.contains("step(30)"), "{out}");
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(out.lines().any(|l| l == closing_line), "{out}");
            assert!(parses(&out, lang), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_nested_closing_comment_spanning_rows_is_kept_once`: a
    /// comment that starts after a nested `}` and ends on a later row keeps
    /// its `*/`, and a declaration after it stays outside the comment.
    #[test]
    fn nested_closing_comment_spanning_rows_is_kept_once() {
        let comment = "/* the inner namespace,\n   continued */";
        for tail in ["", " int after = 2;"] {
            let code = format!(
                "namespace outer {{\nnamespace inner {{\n  int value = 1;\n}} {comment}{tail}\n}}\n\n{}",
                cpp_work()
            );
            let out = compress_as(&code, "cpp").compressed;
            assert!(
                out.contains("// ["),
                "a function body should compress:\n{out}"
            );
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(out.contains(&format!("}} {comment}{tail}")), "{out}");
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_class_closing_comment_inside_the_class_node_is_kept`:
    /// the TS/JS grammars put `} // note` inside the class node, and the
    /// class keeps it once.
    #[test]
    fn class_closing_comment_inside_the_class_node_is_kept() {
        let ts = ts_method();
        let js = js_method();
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "typescript",
                format!("export class C {{\n{ts}}} // exported\nexport const x = 1;\n"),
                "} // exported",
            ),
            (
                "typescript",
                format!("export default class Named {{\n{ts}}} // named\n"),
                "} // named",
            ),
            (
                "typescript",
                format!("@sealed\nexport class D {{\n{ts}}} // decorated\n"),
                "} // decorated",
            ),
            (
                "typescript",
                format!("class P {{\n{ts}}} // plain\nconst y = 2;\n"),
                "} // plain",
            ),
            (
                "javascript",
                format!("class P {{\n{js}}} // plain js\n"),
                "} // plain js",
            ),
        ];
        for (lang, code, closing_line) in cases {
            let out = compress_as(&code, lang).compressed;
            let comment = closing_line.split_once('}').unwrap().1.trim();
            assert!(out.contains("// ["), "{out}");
            assert!(!out.contains("step(30)"), "{out}");
            assert!(out.lines().any(|l| l == closing_line), "{out}");
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(parses(&out, lang), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_class_multiline_comment_inside_the_class_node_is_kept`:
    /// a block comment after the `}` that ends on a later row is kept once.
    #[test]
    fn class_multiline_comment_inside_the_class_node_is_kept() {
        let ts = ts_method();
        let comment = "/* multi\n   line */";
        for code in [
            format!("export class C {{\n{ts}}} {comment}\n"),
            format!("class C {{\n{ts}}} {comment}\n"),
            format!("export default class Named {{\n{ts}}} {comment}\n"),
            format!("export default class {{\n{ts}}} {comment}\n"),
            format!("export class C {{\n{ts}}} {comment}\nexport const y = 2;\n"),
        ] {
            let out = compress_as(&code, "typescript").compressed;
            assert!(out.contains("// ["), "{out}");
            assert!(!out.contains("step(30)"), "{out}");
            assert_eq!(out.matches(comment).count(), 1, "{out}");
            assert!(out.contains(&format!("}} {comment}")), "{out}");
            assert!(parses(&out, "typescript"), "output does not parse:\n{out}");
        }
    }

    fn ts_js_work(lang: &str) -> String {
        let ret = if lang == "typescript" { ": void" } else { "" };
        format!(
            "export function run(){ret} {{\n{}\n}}\n",
            body("    t += step({i});", 40)
        )
    }

    /// Mirrors `test_decorated_class_closing_on_its_header_row_is_kept_once`:
    /// a decorated class whose body opens and closes on one row; the header
    /// already holds that row, so it is emitted once.
    #[test]
    fn decorated_class_closing_on_its_header_row_is_kept_once() {
        let cases = [
            (
                "typescript",
                "@sealed\nclass C {} /* deployment notes:\nno side effects */\n",
                "class C {} /* deployment notes:\nno side effects */",
            ),
            (
                "typescript",
                "@sealed\nclass C {} // note\n",
                "class C {} // note",
            ),
            (
                "typescript",
                "@sealed\nclass C { x = 1; }\n",
                "class C { x = 1; }",
            ),
            (
                "typescript",
                "@sealed\nclass C { x = 1; } /* a\n   b */\n",
                "class C { x = 1; } /* a\n   b */",
            ),
            (
                "javascript",
                "@sealed\nclass C {} // note\n",
                "class C {} // note",
            ),
        ];
        for (lang, code, kept) in cases {
            let code = format!("{code}{}", ts_js_work(lang));
            let out = compress_as(&code, lang).compressed;
            assert!(out.contains("// ["), "{out}");
            assert!(!out.contains("step(30)"), "{out}");
            assert_eq!(out.matches(kept).count(), 1, "{out}");
            assert_eq!(out.matches("class C").count(), 1, "{out}");
            assert!(parses(&out, lang), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_one_line_anonymous_default_export_comment_is_kept_once`:
    /// the comment after `export default class {}` is a child of the export,
    /// so the export suffix is its only owner.
    #[test]
    fn one_line_anonymous_default_export_comment_is_kept_once() {
        let cases = [
            ("typescript", "export default class {} // note"),
            ("typescript", "export default class {} /* a */ /* b */"),
            ("typescript", "export default class {} /* a\n   b */"),
            ("typescript", "export default class { x = 1; } // note"),
            ("javascript", "export default class {} // note"),
        ];
        for (lang, kept) in cases {
            let code = format!("{kept}\n{}", ts_js_work(lang));
            let out = compress_as(&code, lang).compressed;
            assert!(out.contains("// ["), "{out}");
            assert!(!out.contains("step(30)"), "{out}");
            assert_eq!(out.matches(kept).count(), 1, "{out}");
            assert_eq!(
                out.matches("/*").count(),
                kept.matches("/*").count(),
                "{out}"
            );
            assert_eq!(
                out.matches("note").count(),
                kept.matches("note").count(),
                "{out}"
            );
            assert!(parses(&out, lang), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_cpp_class_attribute_after_the_body_is_kept`: a GNU
    /// attribute after a C++ class body is part of the class node and stays.
    #[test]
    fn cpp_class_attribute_after_the_body_is_kept() {
        let method = format!(
            "  int a() {{\n    int t = 0;\n{}\n    return t;\n  }}\n",
            body("    t += step({i});", 40)
        );
        let closing = "} __attribute__((aligned(32)));";
        for code in [
            format!("class S {{\n{method}{closing}\n\n{}", cpp_work()),
            format!(
                "namespace n {{\nclass S {{\n{method}{closing}\n}}\n\n{}",
                cpp_work()
            ),
        ] {
            let out = compress_as(&code, "cpp").compressed;
            assert!(!out.contains("step(30)"), "{out}");
            assert!(out.lines().any(|l| l == closing), "{out}");
            assert_eq!(out.matches("__attribute__").count(), 1, "{out}");
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_cpp_class_multiline_attribute_after_the_body_is_kept`:
    /// an attribute that spans rows after the `}` keeps all its rows, once,
    /// with the `;`, at the top level and in a namespace.
    #[test]
    fn cpp_class_multiline_attribute_after_the_body_is_kept() {
        let method = format!(
            "  int a() {{\n    int t = 0;\n{}\n    return t;\n  }}\n",
            body("    t += step({i});", 40)
        );
        let closing = "} __attribute__((\n    aligned(32)));";
        for code in [
            format!("class S {{\n{method}{closing}\n\n{}", cpp_work()),
            format!(
                "namespace n {{\nclass S {{\n{method}{closing}\n}}\n\n{}",
                cpp_work()
            ),
        ] {
            let out = compress_as(&code, "cpp").compressed;
            assert!(!out.contains("step(30)"), "{out}");
            assert!(out.contains(closing), "{out}");
            assert_eq!(out.matches("__attribute__").count(), 1, "{out}");
            assert_eq!(out.matches("aligned(32)").count(), 1, "{out}");
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    /// Mirrors `test_cpp_one_row_class_multiline_attribute_is_kept`: a class
    /// whose body opens and closes on its first row, with an attribute that
    /// runs onto the next row, is kept as written, and the rest of the file
    /// still compresses.
    #[test]
    fn cpp_one_row_class_multiline_attribute_is_kept() {
        let cls = "class S {} __attribute__((\n    aligned(32)));";
        for code in [
            format!("{cls}\n\n{}", cpp_work()),
            format!("namespace n {{\n{cls}\n}}\n\n{}", cpp_work()),
        ] {
            let out = compress_as(&code, "cpp").compressed;
            assert!(out.contains(cls), "{out}");
            assert_eq!(out.matches("__attribute__").count(), 1, "{out}");
            assert_eq!(out.matches("aligned(32)").count(), 1, "{out}");
            assert!(!out.contains("step(30)"), "{out}");
            assert!(parses(&out, "cpp"), "output does not parse:\n{out}");
        }
    }

    #[test]
    fn rust_attribute_stays_on_its_one_line_module() {
        let code = format!(
            "#[cfg(feature = \"ffi\")]\nmod ffi {{ pub struct Handle; }}\n\n{}",
            rust_work()
        );
        let r = compress_as(&code, "rust");
        let lines: Vec<&str> = r.compressed.lines().collect();
        let module = lines
            .iter()
            .position(|l| *l == "mod ffi { pub struct Handle; }")
            .unwrap();
        assert_eq!(lines[module - 1], "#[cfg(feature = \"ffi\")]", "{lines:?}");
    }

    #[test]
    fn cpp_definitions_stay_above_their_use() {
        for (code, definition, usage) in [
            (
                format!(
                    "#include <cstdint>\n#define API_TYPE int\nnamespace api {{\nAPI_TYPE query();\n}}\n\n{}",
                    cpp_work()
                ),
                "#define API_TYPE int",
                "API_TYPE query();",
            ),
            (
                format!(
                    "#include <cstdint>\nconstexpr int Seed = 7;\nnamespace ns {{\nconstexpr int value = Seed;\n}}\n\n{}",
                    cpp_work()
                ),
                "constexpr int Seed = 7;",
                "constexpr int value = Seed;",
            ),
            (
                format!(
                    "static int counter = 0;\n\nvoid work() {{\n{}\n}}\n",
                    body("    counter += {i};", 60)
                ),
                "static int counter = 0;",
                "void work() {",
            ),
        ] {
            let out = compress_as(&code, "cpp").compressed;
            assert!(out.contains("// ["), "{out}");
            assert_eq!(out.matches(definition).count(), 1, "{out}");
            assert!(
                out.find(definition).unwrap() < out.find(usage).unwrap(),
                "{out}"
            );
        }
    }

    #[test]
    fn c_global_stays_above_the_function_that_uses_it() {
        let code = format!(
            "#include <stdio.h>\n\nstatic int counter = 0;\n\nint work(void) {{\n{}\n    return counter;\n}}\n",
            body("    counter += {i};", 60)
        );
        let out = compress_as(&code, "c").compressed;
        assert!(out.contains("// ["), "{out}");
        assert!(
            out.find("static int counter = 0;").unwrap() < out.find("int work(void) {").unwrap(),
            "{out}"
        );
    }

    #[test]
    fn cpp_compressed_output_keeps_the_source_layout() {
        let code = format!(
            "#include <cstdint>\n#define API_TYPE int\nnamespace api {{\nAPI_TYPE query();\n}}\n\n{}",
            cpp_work()
        );
        let out = compress_as(&code, "cpp").compressed;
        assert!(
            out.starts_with(
                "#include <cstdint>\n#define API_TYPE int\nnamespace api {\nAPI_TYPE query();\n}\n\nvoid work() {\n"
            ),
            "{out}"
        );
    }

    #[test]
    fn template_signature_keeps_non_ascii_spelling() {
        // Tree-sitter columns are UTF-8 byte offsets, not char indexes.
        let code = format!(
            "template <typename Größe> bool valid(Größe x) {{\n{}\n    return true;\n}}\n",
            body("    step({i});", 60)
        );
        let out = compress_as(&code, "cpp").compressed;
        assert!(out.contains("// ["), "{out}");
        assert_eq!(
            out.lines().next(),
            Some("template <typename Größe> bool valid(Größe x) {"),
            "{out}"
        );
    }

    #[test]
    fn class_member_on_the_brace_line_is_not_repeated() {
        let code = format!(
            "namespace app {{ int first = 1;\nint second = 2;\n}}\n\n{}",
            cpp_work()
        );
        let out = compress_as(&code, "cpp").compressed;
        assert_eq!(out.matches("int first = 1;").count(), 1, "{out}");
    }

    // ─── Layer 4 safety (ported) ───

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

    /// Byte offsets of each needle in `out`, panicking when one is missing.
    fn positions(out: &str, needles: &[&str]) -> Vec<usize> {
        needles
            .iter()
            .map(|n| out.find(n).unwrap_or_else(|| panic!("{n} missing:\n{out}")))
            .collect()
    }

    #[test]
    fn python_definitions_keep_their_order_when_grouping_would_move_them() {
        // Grouping emits classes before functions. A class after a function
        // could then run before it: `@register` before `register` exists, or
        // a class body changing state a default reads. Such modules are
        // assembled in source order and still compress.
        for (prefix, class) in [
            ("", "@register\nclass Handler:\n    pass"),
            (
                "",
                "class Handler:\n    def run(self, hook=register):\n        return hook",
            ),
            (
                "import os\n\n",
                "class Config:\n    timeout = os.environ.get('TIMEOUT', default=get)",
            ),
            ("", "class Handler:\n    pass"),
        ] {
            let code = format!(
                "{prefix}def register(cls):\n    return cls\n\ndef get():\n    return 1\n\n\
                 {class}\n\n{}",
                long_python_fn("helper")
            );
            let r = eager().compress_with(&code, Some("python"), "");
            assert_ne!(r.compressed, code, "{class}");
            assert!(r.syntax_valid);
            let at = positions(&r.compressed, &["def register", "def get", class]);
            assert!(at[0] < at[1] && at[1] < at[2], "{}", r.compressed);
        }
        // An import after a definition stays after it too.
        let code = format!(
            "def register(cls):\n    return cls\n\nimport plugin\n\n{}",
            long_python_fn("helper")
        );
        let r = eager().compress_with(&code, Some("python"), "");
        assert_ne!(r.compressed, code);
        let at = positions(&r.compressed, &["def register", "import plugin"]);
        assert!(at[0] < at[1], "{}", r.compressed);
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
    fn forced_python_failures_also_fail_the_recovery_retry() {
        // An invalid Python rewrite is retried with per-definition recovery.
        // The validation-failure seam must apply to that retry as well, or
        // a forced failure would be "recovered" and shipped instead of
        // passing through and counting toward the breaker.
        let _env = crate::test_support::env_lock();
        let _breaker = ScopedEnv::unset("HEADROOM_CODE_SYNTAX_BREAKER");
        let code: String = (0..4)
            .map(|i| format!("{}\n", long_python_fn(&format!("f{i}"))))
            .collect();
        assert_ne!(
            eager().compress_with(&code, Some("python"), "").compressed,
            code
        );
        let _forced = test_seam::force_invalid_output(CodeLanguage::Python);
        for _ in 0..10 {
            let r = eager().compress_with(&code, Some("python"), "");
            assert_eq!(r.compressed, code);
        }
        assert!(syntax_breaker::is_open(CodeLanguage::Python));
    }

    #[test]
    fn python_recovery_keeps_a_broken_definition_and_compresses_the_rest() {
        // First-line docstring extraction turns `"""Say "hi"` into
        // `"""Say "hi""""`, which does not parse. The recovery retry keeps
        // that definition's original text and still compresses the other.
        let body: String = (0..12).map(|i| format!("    v{i} = {i} * 2\n")).collect();
        let quoted = format!(
            "def quoted(x):\n    \"\"\"Say \"hi\"\n    more text\n    \"\"\"\n{body}    return x\n"
        );
        let code = format!("{quoted}\n\ndef plain(x):\n{body}    return x\n");
        let (first_pass, _, _) = eager()
            .compress_with_ast(&code, CodeLanguage::Python, "", false)
            .expect("parses");
        assert!(
            !eager().verify_syntax(&first_pass, CodeLanguage::Python),
            "{first_pass}"
        );

        let r = eager().compress_with(&code, Some("python"), "");
        assert!(r.syntax_valid);
        assert!(r.compressed.contains(quoted.trim_end()), "{}", r.compressed);
        assert_eq!(
            r.compressed.matches("lines omitted").count(),
            1,
            "{}",
            r.compressed
        );
    }

    #[test]
    fn python_recovery_keeps_definition_order() {
        // The recovery retry keeps `connect` whole; grouping would still
        // emit `Backend` first, so `connect`'s default would read
        // 'backend' instead of None.
        let body: String = (0..12).map(|i| format!("    v{i} = {i} * 2\n")).collect();
        let connect = format!(
            "def connect(backend=registry['default']):\n    \"\"\"Say \"hi\"\n    more text\n    \"\"\"\n\
             {body}    return backend\n"
        );
        let backend = "class Backend:\n    registry['default'] = 'backend'\n";
        let code = format!(
            "registry = {{'default': None}}\n\n{connect}\n\n{backend}\n\n{}",
            long_python_fn("helper")
        );
        let (first_pass, _, _) = eager()
            .compress_with_ast(&code, CodeLanguage::Python, "", false)
            .expect("parses");
        assert!(
            !eager().verify_syntax(&first_pass, CodeLanguage::Python),
            "{first_pass}"
        );

        let r = eager().compress_with(&code, Some("python"), "");
        assert!(r.syntax_valid);
        assert_ne!(r.compressed, code);
        assert!(r.compressed.contains("lines omitted"), "{}", r.compressed);
        let at = positions(
            &r.compressed,
            &["registry = {", connect.trim_end(), backend.trim_end()],
        );
        assert!(at[0] < at[1] && at[1] < at[2], "{}", r.compressed);
    }

    #[test]
    fn python_recovery_keeps_a_type_alias_after_the_function_it_rebinds() {
        // Type aliases are assembled before functions; emitting
        // `type Alias = int` first would leave `Alias` bound to the function.
        let body: String = (0..12).map(|i| format!("    v{i} = {i} * 2\n")).collect();
        let alias_fn = format!(
            "def Alias(x):\n    \"\"\"Say \"hi\"\n    more text\n    \"\"\"\n{body}    return x\n"
        );
        let code = format!(
            "{alias_fn}\n\ntype Alias = int\n\n\n{}",
            long_python_fn("helper")
        );
        let (first_pass, _, _) = eager()
            .compress_with_ast(&code, CodeLanguage::Python, "", false)
            .expect("parses");
        assert!(
            !eager().verify_syntax(&first_pass, CodeLanguage::Python),
            "{first_pass}"
        );

        let r = eager().compress_with(&code, Some("python"), "");
        assert!(r.syntax_valid);
        assert!(r.compressed.contains("lines omitted"), "{}", r.compressed);
        let at = positions(&r.compressed, &[alias_fn.trim_end(), "type Alias = int"]);
        assert!(at[0] < at[1], "{}", r.compressed);
    }
}
