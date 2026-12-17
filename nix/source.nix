{
  lib,
  sourceRoot,
}: let
  inherit (lib.fileset) difference maybeMissing toSource unions;

  fromRoot = relative: sourceRoot + "/${relative}";
  optionalFiles = root: map (relative: maybeMissing (root + "/${relative}"));
  cargo = builtins.fromTOML (builtins.readFile (fromRoot "Cargo.toml"));
  members = cargo.workspace.members;
  patches = map (patch: patch.path) (builtins.filter (patch: patch ? path) (builtins.attrValues (cargo.patch.crates-io or {})));
  cargoConfig = [".cargo/config" ".cargo/config.toml"];
  notices = ["README.md" "LICENSE" "LICENSE-MIT" "LICENSE-APACHE" "LICENSE-ARM-MATH" "NOTICE"];

  # Whole source/test trees include native kernels and non-Rust fixtures.
  workspaceFiles =
    lib.concatMap (
      member:
        [(fromRoot "${member}/Cargo.toml")]
        ++ optionalFiles (fromRoot member) (["src" "examples" "tests" "benches" "build.rs"] ++ cargoConfig ++ notices)
    )
    members;
  localDirs =
    lib.concatMap (root: optionalFiles root ["target" ".git" ".direnv"])
    ([sourceRoot] ++ map fromRoot (members ++ patches ++ (cargo.workspace.exclude or [])));

  files = unions (workspaceFiles
    ++ optionalFiles sourceRoot (cargoConfig ++ ["LICENSE-MIT" "LICENSE-APACHE"])
    ++ map fromRoot patches
    ++ map fromRoot [
      "Cargo.toml"
      "Cargo.lock"
      "rust-toolchain.toml"
      "README.md"
      "LICENSE"

      # Reviewed vendor trees, including top-level provenance and licenses.
      "crates/zerogravity-gpu/vendor"
      "crates/zerogravity-serving/vendor"

      # Checked-in frontend assets (not the frontend toolchain or its cache).
      "crates/zerogravity-cli/web/dist"
      "crates/zerogravity-cli/web/README.md"

      # Shared and embedded inputs outside Cargo package source trees.
      "tests/support"
      "examples/pipelines"
      "examples/serving"
      "tools/serve-workloads/engineering.md"
      "tools/gemma4-e2b-ordinary-reference/README.md"
      "tools/gemma4-e2b-ordinary-reference/request.json"
      "tools/gemma4-e2b-ordinary-reference/source-pin.json"
      "tools/gemma4-e2b-reference/README.md"
      "tools/gemma4-e2b-reference/derived-model.safetensors.index.json"
      "tools/gemma4-e2b-reference/request.json"
      "tools/gemma4-e2b-reference/source-pin.json"
      "tools/gemma4-tokenizer-reference/cases.json"
      "tools/gemma4-tokenizer-reference/source-pin.json"
    ]);
in
  # Rename without materializing: dependencies.nix filters against origSrc.
  lib.cleanSourceWith {
    name = "zerogravity-workspace-source";
    src = toSource {
      root = sourceRoot;
      fileset = difference files (unions localDirs);
    };
  }
