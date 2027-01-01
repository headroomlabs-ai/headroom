{
  description = "Headroom: compress tool outputs, logs, JSON and chat history before each LLM call";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    # Turns uv.lock into Nix packages, so the flake installs the versions the
    # rest of the project is tested with and keeps no second dependency list.
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
    }:
    let
      inherit (nixpkgs) lib;

      # Intel macOS is left out: nixpkgs no longer supports it, and current
      # ONNX Runtime releases have no wheels for it.
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      mkHeadroom =
        pkgs:
        pkgs.callPackage ./nix/package.nix {
          inherit pyproject-nix uv2nix pyproject-build-systems;
        };
    in
    {
      packages = forAllSystems (pkgs: rec {
        headroom-ai = mkHeadroom pkgs;
        default = headroom-ai;
      });

      apps = forAllSystems (pkgs: rec {
        headroom = {
          type = "app";
          program = lib.getExe self.packages.${pkgs.stdenv.hostPlatform.system}.default;
          meta.description = "Run the headroom CLI";
        };
        default = headroom;
      });

      overlays.default = final: _prev: { headroom-ai = mkHeadroom final; };

      checks = forAllSystems (
        pkgs:
        import ./nix/checks.nix {
          inherit pkgs;
          headroom-ai = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        }
      );

      devShells = forAllSystems (pkgs: {
        default = pkgs.callPackage ./nix/shell.nix { };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt-tree);
    };
}
