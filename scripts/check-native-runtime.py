#!/usr/bin/env python3
"""Validate a realized Nix GPU package without a dev shell or GPU contexts.

The installed wrapper and the actual ELF must both use the packaged SDK
closure. Host hardware/driver availability is independent of this gate.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

SDK_ENV = (
    "ZEROGRAVITY_RUNTIME_MANIFEST", "CUDA_PATH", "CUDA_HOME",
    "ZEROGRAVITY_CUDA_CCCL_INCLUDE", "HIP_PATH", "ROCM_PATH", "ROCM_HOME",
    "HIP_DEVICE_LIB_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD",
    "NIX_PROFILES", "NIX_LD", "NIX_LD_LIBRARY_PATH",
)
ROOTS = ("cuda_root", "cuda_cccl_include", "hip_root", "hip_device_lib_path")
FAMILIES = ("cuda_libraries", "hip_libraries", "vulkan_libraries")
REQUIRED = {
    "cuda": ("NVRTC",),
    "rocm": ("HIP runtime + RTC", "rocBLAS"),
    "vulkan": ("Vulkan loader",),
}


def check(binary, manifest, version, environment, require_cuda_driver):
    def run(*args):
        result = subprocess.run(
            [str(binary), *args], env=environment, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=60, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"{binary.name} {args}: {result.stderr}\n{result.stdout}")
        return result.stdout

    assert run("--version").strip() == f"zerogravity v{version}"
    report = json.loads(run("doctor", "--format", "json"))
    assert report["schema"] == "zerogravity.doctor.v1"
    assert report["execution_qualified"] is False
    rows = {row["component"]: row for row in report["checks"]}
    discovery = rows["runtime discovery"]["details"]
    assert not discovery["issues"], discovery["issues"]
    for key in ROOTS:
        assert Path(discovery[key]).resolve(strict=True) == Path(manifest[key]).resolve(strict=True), key
    for key in FAMILIES:
        selected = {Path(path).resolve(strict=True) for path in discovery[key]}
        expected = {Path(path).resolve(strict=True) for path in manifest[key]}
        assert expected and expected <= selected, (key, expected, selected)
    for backend, required in REQUIRED.items():
        details = rows[backend]["details"]
        assert details["compiled"], backend
        components = {row["name"]: row for row in details["runtime_components"]}
        if backend == "cuda" and require_cuda_driver:
            required += ("CUDA driver",)
        for name in required:
            row = components[name]
            assert row["available"] and row["diagnostic"] is None, (backend, row)
    print(f"{binary.name}: packaged CUDA NVRTC, HIP/RTC, rocBLAS and Vulkan loadable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--require-cuda-driver", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    with tempfile.TemporaryDirectory(prefix="zg-native-runtime-") as root:
        environment = {key: value for key, value in os.environ.items() if key not in SDK_ENV}
        environment.update(HOME=root, XDG_CONFIG_HOME=root, XDG_CACHE_HOME=root,
                           XDG_DATA_HOME=root, XDG_STATE_HOME=root)
        for name in ("zerogravity", ".zerogravity-wrapped"):
            binary = args.package.resolve() / "bin" / name
            check(binary, manifest, args.version, environment, args.require_cuda_driver)


if __name__ == "__main__":
    main()
