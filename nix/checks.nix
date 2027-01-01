# Behaviour checks for the packaged CLI, run by `nix flake check`. The build
# sandbox has no network, so none of these may need a download.
{ pkgs, headroom-ai }:
let
  inherit (headroom-ai) version;

  check =
    name: script:
    pkgs.runCommand "headroom-${name}"
      {
        nativeBuildInputs = [
          headroom-ai
          pkgs.curl
        ];
        env.HEADROOM_OFFLINE = "1";
      }
      ''
        export HOME="$TMPDIR/home"
        mkdir -p "$HOME"
        ${script}
        touch "$out"
      '';
in
{
  version = check "version" ''
    headroom --version | tee version.txt
    grep -F "${version}" version.txt
  '';

  # Goes through headroom._core, so a broken Rust build fails here.
  compress = check "compress" ''
    ${headroom-ai.venv}/bin/python ${./check_compress.py}
  '';

  proxy = check "proxy" ''
    headroom proxy --host 127.0.0.1 --port 8787 > proxy.log 2>&1 &
    proxy=$!
    trap 'kill "$proxy" 2>/dev/null || true' EXIT
    for _ in $(seq 60); do
      if curl --fail --silent http://127.0.0.1:8787/livez; then
        alive=1
        break
      fi
      if ! kill -0 "$proxy" 2>/dev/null; then break; fi
      sleep 1
    done
    if [ -z "''${alive:-}" ]; then
      cat proxy.log
      exit 1
    fi
  '';

  # The store is read-only, so self-update has to refuse instead of running pip.
  update = check "update" ''
    ${headroom-ai.venv}/bin/python - <<'EOF'
    from headroom.cli.update import detect_install_method

    method = detect_install_method()
    print(method)
    assert method.kind == "nix" and not method.can_self_update
    EOF
  '';
}
