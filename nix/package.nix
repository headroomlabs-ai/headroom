# The `headroom` CLI with its Python dependencies, built from uv.lock and
# Cargo.lock. Both lock files carry their own hashes, so a dependency bump
# needs no edit here.
{
  lib,
  callPackage,
  callPackages,
  cargo,
  oniguruma,
  pkg-config,
  python313,
  rustPlatform,
  rustc,
  sqlite,

  pyproject-nix,
  uv2nix,
  pyproject-build-systems,

  # Extras from [project.optional-dependencies] in pyproject.toml, e.g.
  # `headroom-ai.override { extras = [ "all" "bedrock" ]; }`.
  extras ? [ "all" ],
}:
let
  root = ../.;

  # Only what maturin packages. Anything more would rebuild the Rust extension
  # on every docs or test change.
  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      ../Cargo.lock
      ../Cargo.toml
      ../LICENSE
      ../NOTICE
      ../README-pypi.md
      ../crates
      ../headroom
      ../pyproject.toml
      ../uv.lock
    ];
  };

  workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = root; };

  buildFixes = final: prev: {
    headroom-ai = prev.headroom-ai.overrideAttrs (old: {
      inherit src;
      cargoDeps = rustPlatform.importCargoLock { lockFile = ../Cargo.lock; };
      nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [
        cargo
        pkg-config
        rustPlatform.cargoSetupHook
        rustc
      ];
      # rustPlatform makes the *-sys crates link these from nixpkgs instead of
      # compiling their bundled copies.
      buildInputs = (old.buildInputs or [ ]) ++ [
        oniguruma
        sqlite
      ];
    });

    # The only locked dependency published without a wheel. Its sdist does not
    # declare a build system.
    antlr4-python3-runtime = prev.antlr4-python3-runtime.overrideAttrs (old: {
      nativeBuildInputs =
        (old.nativeBuildInputs or [ ]) ++ final.resolveBuildSystem { setuptools = [ ]; };
    });
  };

  pythonSet = (callPackage pyproject-nix.build.packages { python = python313; }).overrideScope (
    lib.composeManyExtensions [
      pyproject-build-systems.overlays.wheel
      (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
      buildFixes
    ]
  );

  venv = pythonSet.mkVirtualEnv "headroom-ai-env" { headroom-ai = extras; };

  inherit (callPackages pyproject-nix.build.util { }) mkApplication;
in
# mkApplication links only headroom's own files, so installing this does not
# also put the dependencies' commands (uvicorn, litellm, ...) on PATH.
(mkApplication {
  inherit venv;
  package = pythonSet.headroom-ai;
}).overrideAttrs
  (old: {
    passthru = (old.passthru or { }) // {
      inherit pythonSet venv;
    };
    meta = (old.meta or { }) // {
      description = "Compress tool outputs, logs, JSON and chat history before each LLM call";
      homepage = "https://github.com/headroomlabs-ai/headroom";
      license = lib.licenses.asl20;
      mainProgram = "headroom";
      platforms = lib.platforms.linux ++ lib.platforms.darwin;
    };
  })
