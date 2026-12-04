{
  pkgs,
  sourceRoot,
  version,
  mkCraneLib,
  runtime ? null,
}: let
  craneLib = mkCraneLib pkgs null;
  src = import ./source.nix {
    inherit (pkgs) lib;
    inherit craneLib sourceRoot;
  };
  workspace = import ./workspace.nix {inherit (pkgs) lib;};
  commonArgs =
    {
      inherit src version;
      pname = "zerogravity";
      strictDeps = true;
      cargoExtraArgs =
        if runtime == null
        then workspace.cliArgs
        else "--locked --offline -p zerogravity-cli --bin zerogravity";
      CARGO_NET_OFFLINE = "true";
    }
    // pkgs.lib.optionalAttrs (runtime != null) {
      CUDARC_CUDA_VERSION = runtime.cudaBuildVersion;
      ZEROGRAVITY_RUNTIME_MANIFEST = toString runtime.runtimeManifest;
    };

  # Crane caches dependency artifacts across source-only changes.
  cargoArtifacts =
    import ./dependencies.nix {
      lib = pkgs.lib;
      inherit craneLib sourceRoot;
    }
    commonArgs;
  package = craneLib.buildPackage (commonArgs
    // {
      inherit cargoArtifacts;
      doCheck = false;
      meta = {
        description =
          if runtime == null
          then "ZeroGravity portable CPU text frontend"
          else "ZeroGravity native CPU, CUDA, ROCm and Vulkan runtime";
        mainProgram = "zerogravity";
        platforms = pkgs.lib.platforms.unix;
      };
    }
    // pkgs.lib.optionalAttrs (runtime != null) {
      nativeBuildInputs = [pkgs.makeWrapper];
      passthru.gpuRuntime = runtime;
      postInstall = ''
        wrapProgram "$out/bin/zerogravity" ${runtime.wrapperArgs}
        # Native package: verify that the wrapped executable itself starts
        # without a dev shell, attached device or caller SDK environment.
        env -u CUDA_PATH -u HIP_PATH -u ROCM_PATH -u ROCM_HOME \
          -u HIP_DEVICE_LIB_PATH -u LD_LIBRARY_PATH "$out/bin/zerogravity" --version
      '';
    });

  # Linux builders omit /sys/fs/cgroup. Supply a complete observation only to
  # synthetic run_unified CLI children, including their fresh admission reads.
  runUnifiedHost = pkgs.runCommand "zerogravity-run-unified-host" {} ''
    mkdir -p "$out/cgroup/job"
    printf 'MemTotal: 8388608 kB\nMemAvailable: 6291456 kB\n' > "$out/meminfo"
    echo '1 2 0:3 / /sys/fs/cgroup ro - cgroup2 cgroup2 rw' > "$out/mountinfo"
    echo '0::/job' > "$out/membership"
    echo 4294967296 > "$out/cgroup/job/memory.max"
    echo 536870912 > "$out/cgroup/job/memory.current"
  '';
  tests = craneLib.cargoTest (commonArgs
    // {
      inherit cargoArtifacts;
      cargoExtraArgs = workspace.qualityArgs;
    }
    // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
      ZG_TEST_RUN_UNIFIED_WRAPPER = pkgs.writeShellScript "zerogravity-run-unified" ''
        export LD_PRELOAD=${pkgs.libredirect}/lib/libredirect.so
        host=${runUnifiedHost}
        export NIX_REDIRECTS="/proc/meminfo=$host/meminfo:/proc/self/mountinfo=$host/mountinfo:/proc/self/cgroup=$host/membership:/sys/fs/cgroup=$host/cgroup"
        exec "$@"
      '';
    });
  clippy = craneLib.cargoClippy (commonArgs
    // {
      inherit cargoArtifacts;
      cargoExtraArgs = workspace.qualityArgs;
      cargoClippyExtraArgs = "--all-targets -- -D warnings";
    });
  fmt = craneLib.cargoFmt {
    inherit src version;
    pname = "zerogravity";
    cargoExtraArgs = "--all";
  };
in {
  inherit pkgs craneLib src commonArgs cargoArtifacts package tests clippy fmt;
}
