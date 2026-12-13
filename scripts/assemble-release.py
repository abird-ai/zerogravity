#!/usr/bin/env python3
"""Assemble the tested GitHub Actions artifacts without rebuilding any binaries."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tomllib
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
WEB_LOCK = ROOT / "crates/zerogravity-cli/web/package-lock.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sbom(version, commit):
    """Locked source inventory, not a claim about libraries linked on every target."""
    components = []
    for package in tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]:
        name, ver = package["name"], package["version"]
        component = {"type": "library", "name": name, "version": ver}
        if "checksum" in package:
            component["purl"] = f"pkg:cargo/{name}@{quote(ver, safe='')}"
            component["hashes"] = [{"alg": "SHA-256", "content": package["checksum"]}]
        else:
            # Do not identify local workspace crates or patched vendors as registry bytes.
            component["properties"] = [{"name": "cargo:source", "value": package.get("source", "path")}]
        components.append(component)

    for path, package in json.loads(WEB_LOCK.read_text())["packages"].items():
        if not path.startswith("node_modules/"):
            continue
        name = package.get("name", path.rsplit("node_modules/", 1)[1])
        ver = package["version"]
        components.append({
            "type": "library", "name": name, "version": ver,
            "purl": f"pkg:npm/{quote(name)}@{quote(ver, safe='')}",
            "properties": [{"name": "npm:integrity", "value": package["integrity"]}],
        })
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
        "metadata": {
            "component": {"type": "application", "name": "zerogravity", "version": version},
            "properties": [
                {"name": "abird:git_commit", "value": commit},
                {"name": "abird:inventory_scope", "value": "Cargo.lock and CLI web package-lock.json; not linked-binary reachability"},
            ],
        },
        "components": components,
    }


def release_targets():
    # Keep job directories separate: a duplicate basename must never win a merge.
    for arch in ("x86_64", "aarch64"):
        yield f"gnu-{arch}", f"zerogravity-linux-{arch}"
        yield f"cross-linux-{arch}", f"zerogravity-linux-{arch}-musl"
        yield f"cross-linux-{arch}-musl-vulkan", f"zerogravity-linux-{arch}-musl-vulkan"
        yield f"cross-windows-{arch}", f"zerogravity-windows-{arch}.exe"
        yield f"cross-macos-{arch}", f"zerogravity-macos-{arch}"


def assemble(inputs, output, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected a full Git commit")
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    targets = {f"zerogravity-release-{job}": name for job, name in release_targets()}
    if {path.name for path in inputs.iterdir()} != targets.keys():
        raise ValueError(f"unexpected or missing release jobs in {inputs}")

    metadata = inputs / "zerogravity-release-cross-linux-x86_64"
    for job, name in targets.items():
        folder = inputs / job
        expected = {name, name + ".sha256"}
        if folder == metadata:
            expected.update(("VERSION", "PLATFORMS.txt"))
        if folder.is_symlink() or {p.name for p in folder.iterdir()} != expected:
            raise ValueError(f"unexpected or missing files in {job}")
        for filename in expected:
            path = folder / filename
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"invalid release input: {path}")

    if (metadata / "VERSION").read_bytes() != f"{version}\n".encode():
        raise ValueError("built VERSION differs from Cargo.toml")
    platforms = (metadata / "PLATFORMS.txt").read_text()
    for arch in ("x86_64", "aarch64"):
        platforms += f"zerogravity-linux-{arch}: Linux {arch} (glibc >= 2.36, CPU/CUDA/ROCm/Vulkan compiled; runtime SDK and driver external)\n"
    descriptions = dict(line.split(": ", 1) for line in platforms.splitlines() if line.startswith("zerogravity-"))
    if descriptions.keys() != set(targets.values()):
        raise ValueError("PLATFORMS.txt differs from the release targets")

    output.mkdir()  # Never mix files from different builds.
    binaries = []
    for job, name in targets.items():
        binary = output / name
        shutil.copyfile(inputs / job / name, binary)
        binary.chmod(0o755)
        digest = sha256(binary)
        sidecar = name + ".sha256"
        record = (inputs / job / sidecar).read_bytes()
        if record != f"{digest}  {name}\n".encode():
            raise ValueError(f"checksum or filename mismatch: {sidecar}")
        (output / sidecar).write_bytes(record)
        binaries.append({"name": name, "platform": descriptions[name], "bytes": binary.stat().st_size, "sha256": digest})

    for name in ("LICENSE", "install.sh", "install.ps1"):
        shutil.copy(ROOT / name, output)
    shutil.copyfile(metadata / "VERSION", output / "VERSION")
    (output / "PLATFORMS.txt").write_text(platforms)
    sbom = output / "source-sbom.cdx.json"
    sbom.write_text(json.dumps(source_sbom(version, commit), sort_keys=True) + "\n")
    (output / f"{sbom.name}.sha256").write_text(f"{sha256(sbom)}  {sbom.name}\n")
    manifest = {"name": "zerogravity", "version": version, "git_commit": commit, "assets": binaries}
    (output / "release-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sums = (f"{sha256(path)}  {path.name}\n" for path in sorted(output.iterdir()))
    (output / "SHA256SUMS").write_text("".join(sums))
    print(f"zerogravity v{version} ({commit}): {len(binaries)} binaries in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="per-job artifact directories from one workflow run")
    parser.add_argument("output", type=Path, help="new directory for the complete release")
    parser.add_argument("--commit", required=True, help="source commit of the run")
    args = parser.parse_args()
    assemble(args.inputs, args.output, args.commit)
