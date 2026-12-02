{
  nixpkgs,
  overlay,
  sourceRoot,
  version,
  mkCraneLib,
}: let
  mkTarget = {
    pkgs,
    target,
    rustFlags ? null,
    nativeBuildInputs ? [],
    extraArgs ? {},
    extraFeatures ? [],
  }: let
    craneLib = mkCraneLib pkgs target;
    src = import ./source.nix {
      lib = nixpkgs.lib;
      inherit craneLib sourceRoot;
    };
    workspace = import ./workspace.nix {lib = nixpkgs.lib;};
    commonArgs =
      {
        inherit src version nativeBuildInputs;
        pname = "zerogravity";
        strictDeps = true;
        doCheck = false;
        cargoExtraArgs = workspace.cliArgs + nixpkgs.lib.optionalString (extraFeatures != []) " --features ${nixpkgs.lib.concatStringsSep "," extraFeatures}";
        CARGO_NET_OFFLINE = "true";
        CARGO_BUILD_TARGET = target;
      }
      // nixpkgs.lib.optionalAttrs (rustFlags != null) {CARGO_BUILD_RUSTFLAGS = rustFlags;}
      // extraArgs;
    cargoArtifacts =
      import ./dependencies.nix {
        lib = nixpkgs.lib;
        inherit craneLib sourceRoot;
      }
      commonArgs;
    package = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        doCheck = false;
        meta = {
          description = "Cross-compiled Zerogravity frontend";
          mainProgram = "zerogravity";
        };
      });
  in {
    inherit pkgs craneLib src commonArgs cargoArtifacts package;
  };

  mkCross = {
    localSystem,
    crossSystem,
    target,
    rustFlags ? null,
    extraFeatures ? [],
  }: let
    pkgs = import nixpkgs {
      inherit localSystem crossSystem;
      overlays = [overlay];
    };
  in
    mkTarget {
      inherit pkgs target rustFlags extraFeatures;
      # Some Windows dependencies invoke windres without the cross prefix.
      nativeBuildInputs = nixpkgs.lib.optional pkgs.stdenv.hostPlatform.isWindows (
        pkgs.buildPackages.writeShellScriptBin "windres" ''
          exec ${pkgs.stdenv.cc.bintools}/bin/${pkgs.stdenv.cc.bintools.targetPrefix}windres "$@"
        ''
      );
    };
in {
  inherit mkTarget mkCross;
}
