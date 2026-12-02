#!/usr/bin/env python3
"""Cold startup and compiled-backend contract for a native release asset.

This is separate from ELF ABI validation and physical GPU qualification.
Absent vendor runtimes must be reported, not abort the entire executable.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import tempfile
import tomllib
import unicodedata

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


def executable_target(binary):
    """Read the native header, not the architecture of the test runner."""
    with binary.open("rb") as file:
        header = file.read(64)
        if len(header) == 64:
            if header[:6] == b"\x7fELF\x02\x01":
                arch = {62: "x86_64", 183: "aarch64"}.get(
                    int.from_bytes(header[18:20], "little")
                )
                if arch:
                    return "Linux", arch
            elif header[:2] == b"MZ":
                file.seek(int.from_bytes(header[60:64], "little"))
                pe = file.read(6)
                if len(pe) == 6 and pe[:4] == b"PE\0\0":
                    arch = {0x8664: "x86_64", 0xAA64: "aarch64"}.get(
                        int.from_bytes(pe[4:6], "little")
                    )
                    if arch:
                        return "Windows", arch
            elif header[:4] == b"\xcf\xfa\xed\xfe":
                arch = {0x01000007: "x86_64", 0x0100000C: "aarch64"}.get(
                    int.from_bytes(header[4:8], "little")
                )
                if arch:
                    return "Darwin", arch
    raise ValueError(f"Unsupported executable header: {binary}")


def validate_report(report, gpu_backends):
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
        gpu_enabled = backend in gpu_backends
        assert details["compiled"] is gpu_enabled, (backend, details)
        components = details["runtime_components"]
        if not gpu_enabled:
            assert row["status"] == "unavailable", row
            assert not components and details["runtime_libraries_available"] is None, row
            continue
        if backend == "rocm" and platform.system() != "Linux":
            required = required - {"rocBLAS"}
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


def validate_cache(root, run):
    """Publish real local bytes, then refuse case/normalization aliases."""
    name = "Café.txt"
    data = b"release-cache-smoke"
    digest = hashlib.sha256(data).hexdigest()
    commit = "1" * 40
    source = root / "models--release--fixture"
    selected = source / "snapshots" / commit
    selected.mkdir(parents=True)
    (source / "blobs").mkdir()
    (source / "blobs" / digest).write_bytes(data)
    (selected / name).symlink_to("../../blobs/" + digest)
    cache = root / "model-cache"
    cache.mkdir(mode=0o700)
    prefix = (
        "--offline", "--interactive", "never", "--color", "never",
        "cache", "import-hf", "--source", str(source), "--repository", "release/fixture",
        "--commit", commit, "--cache", str(cache),
    )
    report = run(*prefix, "--file", "auxiliary:" + name,
                 "--sha256", name + "=" + digest, "--apply")
    snapshot = next(line.removeprefix("Snapshot: ") for line in report.splitlines()
                    if line.startswith("Snapshot: "))
    files = cache / "snapshots" / snapshot / "files"
    assert {p.name for p in files.iterdir()} == {name}
    assert (files / name).read_bytes() == data
    for alias in (name.lower(), unicodedata.normalize("NFD", name)):
        run(*prefix, "--file", "auxiliary:" + alias, "--apply", success=False)
    assert {p.name for p in (cache / "snapshots").iterdir()} == {snapshot}
    assert (files / name).read_bytes() == data
    # Auxiliary-only data is deliberately not a runnable model.
    assert isinstance(json.loads(run("--offline", "model", "list", "--partial",
                                     "--format=json", "--cache", str(cache))), list)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--gpu-backends", default="",
                        help="comma-separated expected compiled GPU backends")
    parser.add_argument("--verify-checksum", action="store_true",
                        help="verify the downloaded binary's SHA-256 sidecar before execution")
    parser.add_argument("--cache-smoke", action="store_true",
                        help="exercise local import and exact cache names on product builds")
    args = parser.parse_args()
    gpu_backends = set(filter(None, args.gpu_backends.split(",")))
    if not gpu_backends <= GPU_COMPONENTS.keys():
        parser.error("unknown GPU backend")
    binary = args.binary.resolve(strict=True)
    machine = platform.machine().lower()
    native_arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    assert native_arch == args.arch, (native_arch, args.arch)
    expected_target = (platform.system(), args.arch)
    actual_target = executable_target(binary)
    assert actual_target == expected_target, (binary.name, actual_target, expected_target)
    if args.verify_checksum:
        with binary.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        assert binary.with_name(binary.name + ".sha256").read_text().split() == [
            digest, binary.name
        ], f"invalid checksum: {binary.name}"
        # GitHub artifact transport does not retain executable permissions.
        if os.name != "nt" and not os.access(binary, os.X_OK):
            binary.chmod(binary.stat().st_mode | 0o100)
    with args.workspace.open("rb") as file:
        version = tomllib.load(file)["workspace"]["package"]["version"]
    with tempfile.TemporaryDirectory(prefix="zg-release-startup-") as scratch:
        root = Path(scratch).resolve()
        environment = {key: value for key, value in os.environ.items() if key not in SDK_ENV}
        environment.update(
            HOME=str(root), XDG_CONFIG_HOME=str(root / "config"),
            XDG_CACHE_HOME=str(root / "cache"), XDG_DATA_HOME=str(root / "data"),
            XDG_STATE_HOME=str(root / "state"),
        )

        def run(*command, success=True):
            result = subprocess.run(
                [str(binary), *command], env=environment, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=60, check=False,
            )
            if result.returncode != (0 if success else 2):
                raise RuntimeError(f"{binary.name} {command}: {result.stderr}\n{result.stdout}")
            return result.stdout

        assert run("--version").strip() == f"zerogravity v{version}"
        assert "doctor" in run("--help")
        report = json.loads(run("--offline", "--interactive", "never", "doctor", "--format", "json"))
        validate_report(report, gpu_backends)
        assert not (root / "cache").exists(), "cold diagnostics created model cache"
        if args.cache_smoke:
            validate_cache(root, run)
    print(f"{binary.name}: {args.arch} compiled-backend and cold startup contract passed")


if __name__ == "__main__":
    main()
