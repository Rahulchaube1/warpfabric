{
  description = "WarpFabric — zero-copy Rust tensor fabric, multi-tier KV-cache, Safetensors inspector & Zero-OOM GPU planner";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        warpfabric-cli = pkgs.rustPlatform.buildRustPackage {
          pname = "warpfabric-cli";
          version = "0.1.0";
          src = ./.;
          cargoLock = {
            lockFile = ./Cargo.lock;
          };
          buildAndTestSubdir = "crates/warpfabric-cli";
          cargoBuildFlags = [ "-p" "warpfabric-cli" ];
          cargoTestFlags = [ "-p" "warpfabric-core" "-p" "warpfabric-cli" ];

          meta = with pkgs.lib; {
            description = "Fast single-binary CLI for WarpFabric: Zero-OOM 5D planner, Safetensors inspector, hardware cluster doctor, DualPath analyzer & micro-benchmarks";
            homepage = "https://github.com/Rahulchaube1/warpfabric";
            license = with licenses; [ mit asl20 ];
            mainProgram = "warpfabric";
          };
        };
      in
      {
        packages = {
          default = warpfabric-cli;
          warpfabric = warpfabric-cli;
        };

        apps.default = flake-utils.lib.mkApp {
          drv = warpfabric-cli;
        };

        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            cargo
            rustc
            rustfmt
            clippy
            python3
            maturin
          ];
        };
      }
    );
}
