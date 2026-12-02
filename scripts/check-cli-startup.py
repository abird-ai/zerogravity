#!/usr/bin/env python3
"""Cold startup and compiled-backend contract for a Linux release asset.

This is separate from ELF ABI validation and physical GPU qualification.
Absent vendor runtimes must be reported, not abort the entire executable.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import tomllib

SDK_ENV = (
    "ZEROGRAVITY_RUNTIME_MANIFEST", "CUDA_PATH", "CUDA_HOME",
    "ZEROGRAVITY_CUDA_CCCL_INCLUDE", "HIP_PATH", "ROCM_PATH", "ROCM_HOME",
    "HIP_DEVICE_LIB_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD",
    "NIX_PROFILES", "NIX_LD", "NIX_LD_LIBRARY_PATH",
)
GPU_COMPONENTS = {
    "cuda": {"CUDA driver", "NVRTC"},
    "rocm": {"HIP runtime + RTC", "rocBLAS"},
    "vulkan": {"Vulkan loader"},
}


def validate_report(report, arch):
    assert report["schema"] == "zerogravity.doctor.v1"
    assert report["status"] == "ok", report["status"]
    assert report["execution_qualified"] is False
    rows = {row["component"]: row for row in report["checks"]}
    cpu = rows["cpu"]
    assert cpu["status"] == "ok" and cpu["details"]["compiled"], cpu
    assert "cpu:0" in cpu["details"]["physical_candidates"], cpu
    for backend, required in GPU_COMPONENTS.items():
        row = rows[backend]
        details = row["details"]
        expected = arch == "x86_64"
        assert details["compiled"] is expected, (arch, backend, details)
        components = details["runtime_components"]
        if not expected:
            assert row["status"] == "unavailable", row
            assert not components and details["runtime_libraries_available"] is None, row
            continue
        assert {item["name"] for item in components} == required, row
        for item in components:
            assert isinstance(item["available"], bool), item
            if item["available"]:
                assert item["diagnostic"] is None, item
            else:
                assert item["diagnostic"], item
        assert details["runtime_libraries_available"] is all(
            item["available"] for item in components
        ), row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    with args.workspace.open("rb") as file:
        version = tomllib.load(file)["workspace"]["package"]["version"]
    with tempfile.TemporaryDirectory(prefix="zg-release-startup-") as scratch:
        root = Path(scratch)
        environment = {key: value for key, value in os.environ.items() if key not in SDK_ENV}
        environment.update(
            HOME=str(root), XDG_CONFIG_HOME=str(root / "config"),
            XDG_CACHE_HOME=str(root / "cache"), XDG_DATA_HOME=str(root / "data"),
            XDG_STATE_HOME=str(root / "state"),
        )

        def run(*command):
            result = subprocess.run(
                [str(binary), *command], env=environment, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=60, check=False,
            )
            if result.returncode:
                raise RuntimeError(f"{binary.name} {command}: {result.stderr}\n{result.stdout}")
            return result.stdout

        assert run("--version").strip() == f"zerogravity v{version}"
        assert "doctor" in run("--help")
        report = json.loads(run("--offline", "--interactive", "never", "doctor", "--format", "json"))
        validate_report(report, args.arch)
        assert not (root / "cache").exists(), "cold diagnostics created model cache"
    print(f"{binary.name}: {args.arch} compiled-backend and cold startup contract passed")


if __name__ == "__main__":
    main()
