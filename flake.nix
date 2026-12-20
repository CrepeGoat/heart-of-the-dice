{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    bun2nix_overlay.url = "github:nix-community/bun2nix";
    bun2nix_overlay.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      bun2nix_overlay,
    }:

    let
      forEachSystem =
        makeFlakeWithSystem:
        nixpkgs.lib.genAttrs [
          "aarch64-darwin"
          "aarch64-linux"
          "x86_64-darwin"
          "x86_64-linux"
        ] makeFlakeWithSystem;
    in
    {
      packages = forEachSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          bun2nix = bun2nix_overlay.packages.${system}.default;
          packageJson = builtins.fromJSON (builtins.readFile ./package.json);
        in
        {
          default = pkgs.stdenv.mkDerivation {
            nativeBuildInputs = [
              bun2nix.hook
            ]
            ++ (with pkgs; [
              zig
            ]);

            src = ./.;
            inherit (packageJson) name version;
            bunDeps = bun2nix.fetchBunDeps {
              bunNix = ./bun.nix;
            };

            buildPhase = ''
              bun run build \
                --minify
            '';

            installPhase = ''
              mkdir -p $out/dist

              cp -R ./dist $out
            '';
          };
        }
      );

      devShells = forEachSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          bun2nix = bun2nix_overlay.packages.${system}.default;
        in
        {
          default = pkgs.mkShell {
            buildInputs =
              with pkgs;
              [
                zig
                bun
              ]
              ++ [
                bun2nix
              ];
          };
        }
      );
    };
}
