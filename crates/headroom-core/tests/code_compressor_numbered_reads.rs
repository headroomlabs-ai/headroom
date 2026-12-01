//! Line-numbered (`cat -n`-style) Read outputs of Python source are not
//! Python: CPython rejects them, so the Python reference returns them
//! unchanged. The Rust port must do the same instead of rewriting (and
//! growing) them. Fixtures are synthetic, in the three numbering styles a
//! Read tool emits (`N\t`, right-aligned `N\t`, `N→`), shared with
//! `tests/test_code_compressor_numbered_reads.py`.
//!
//! Run: `cargo test -p headroom-core --test code_compressor_numbered_reads`.

use std::fs;
use std::path::Path;

use headroom_core::transforms::code_compressor::{CodeAwareCompressor, CodeCompressorConfig};

#[test]
fn numbered_python_reads_are_returned_unchanged() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/code_compressor_numbered_reads");
    let mut paths: Vec<_> = fs::read_dir(&dir)
        .expect("fixture dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 9,
        "expected the numbered-read fixtures in {}",
        dir.display()
    );

    let compressor = CodeAwareCompressor::new(CodeCompressorConfig::default());
    for path in &paths {
        let text = fs::read_to_string(path).unwrap();
        for hint in [Some("python"), None] {
            let r = compressor.compress_with(&text, hint, "");
            assert_eq!(
                r.compressed,
                text,
                "{} (hint {hint:?}) was rewritten",
                path.display()
            );
            if hint.is_some() {
                assert!(
                    !r.syntax_valid,
                    "{} must be declined as invalid input",
                    path.display()
                );
            }
        }
    }
}
