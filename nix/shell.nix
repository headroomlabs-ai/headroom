# Development shell: the tools CONTRIBUTING.md asks for. Python packages still
# come from `uv sync --extra dev`, exactly as on any other system.
{
  lib,
  stdenv,
  mkShell,
  gnumake,
  nodejs,
  python313,
  rustup,
  uv,
  zlib,
}:
mkShell {
  packages = [
    gnumake
    nodejs
    python313
    # rustup reads rust-toolchain.toml, which keeps clippy and rustfmt on the
    # version CI uses.
    rustup
    uv
  ];

  env = {
    # Use the interpreter above; uv's own downloads do not run on NixOS.
    UV_PYTHON_DOWNLOADS = "never";
  }
  // lib.optionalAttrs stdenv.hostPlatform.isLinux {
    # PyPI wheels expect these in a system library directory, which NixOS
    # does not have.
    LD_LIBRARY_PATH = lib.makeLibraryPath [
      stdenv.cc.cc.lib
      zlib
    ];
  };
}
