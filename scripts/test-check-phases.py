#!/usr/bin/env python3
"""Exercise the gate dispatcher with inert commands, never host/GPU effects."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("check.sh")
PHASES = (
    "source", "gpu", "cpu", "sdk", "cache", "references", "cpu-product",
    "serving", "native-protocol", "native-ui", "acquisition",
    "portable-release", "tooling",
)
LINUX_ONLY = set(PHASES[5:11])

STUB = """#!/usr/bin/env bash
set -eu
name="${0##*/}"
if [[ "$name" == uname ]]; then
  printf '%s\n' "$ZG_CHECK_TEST_OS"
  exit 0
fi
{
  printf '%s' "$name"
  for arg in "$@"; do printf ' <%s>' "$arg"; done
  printf '\n'
  if [[ "$name" == python3 && "${1:-}" == - ]]; then
    # Preserve the identity of the inline Python checks, including loopback.
    cat
  fi
} >> "$ZG_CHECK_LOG"
if [[ "${ZG_CHECK_FAIL:-}" == "$name" ]]; then exit 7; fi
"""


class Fixture:
    def __init__(self, root):
        self.root = root
        self.tools = root / "bin"
        self.tools.mkdir()
        for name in ("cargo", "python3", "shellcheck", "alejandra", "uname"):
            self.stub(self.tools / name)
        for name in ("scripts/check-gpu-feature-boundaries.sh",
                     "scripts/test-install.sh", "target/release/zerogravity"):
            self.stub(root / name)

    @staticmethod
    def stub(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STUB)
        path.chmod(0o755)

    def run(self, *args, script=SCRIPT, system="Linux", fail=""):
        gate = self.root / "scripts/check.sh"
        shutil.copyfile(script, gate)
        log = self.root / "invocations"
        log.write_text("")
        env = dict(os.environ, PATH=str(self.tools) + os.pathsep + os.environ["PATH"],
                   ZG_CHECK_LOG=str(log), ZG_CHECK_TEST_OS=system,
                   ZG_CHECK_FAIL=fail, ZG_NATIVE_GPU_ISOLATION="")
        result = subprocess.run(["bash", str(gate), *args], cwd=self.root,
                                env=env, capture_output=True, text=True,
                                timeout=20, check=False)
        return result, log.read_text()


class DispatchTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="zg-gate-dispatch-")
        self.addCleanup(scratch.cleanup)
        self.fixture = Fixture(Path(scratch.name))

    def test_default_and_explicit_all_have_identical_work(self):
        full, full_log = self.fixture.run()
        args = [arg for phase in reversed(PHASES) for arg in ("--phase", phase)]
        selected, selected_log = self.fixture.run(*args)
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertEqual(selected.returncode, 0, selected.stderr)
        self.assertEqual(full_log, selected_log)
        for phase in PHASES:
            self.assertIn(f"== {phase}: passed ==", full.stdout)
        self.assertIn("workspace quality gates passed", full.stdout)
        self.assertNotIn("workspace quality gates passed", selected.stdout)
        self.assertIn("Selected validation phases passed:", selected.stdout)

    def test_selection_and_failure_are_not_full_passes(self):
        result, log = self.fixture.run("--phase", "gpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(log, "check-gpu-feature-boundaries.sh\n")
        self.assertNotIn("workspace quality gates passed", result.stdout)
        result, log = self.fixture.run("--phase", "source", "--phase", "gpu", fail="cargo")
        self.assertEqual(result.returncode, 7)
        self.assertIn("cargo <fmt>", log)
        self.assertNotIn("check-gpu-feature-boundaries.sh", log)
        self.assertNotIn(": passed ==", result.stdout)

    def test_invalid_selection_is_refused_before_commands(self):
        for args in (("--phase", "invalid"), ("--phase",), ("--phase", "source", "extra")):
            result, log = self.fixture.run(*args)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(log, "")

    def test_platform_and_phase_listing(self):
        result, log = self.fixture.run("--list-phases")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(log, "")
        self.assertEqual(result.stdout.splitlines(),
                         [phase + (" (Linux)" if phase in LINUX_ONLY else "") for phase in PHASES])
        result, log = self.fixture.run("--phase", "native-ui", system="Darwin")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(log, "")
        result, _ = self.fixture.run(system="Darwin")
        self.assertEqual(result.returncode, 0, result.stderr)
        for phase in LINUX_ONLY:
            self.assertIn(f"== {phase}: skipped (requires Linux) ==", result.stdout)
            self.assertNotIn(f"== {phase}: passed ==", result.stdout)


if __name__ == "__main__":
    unittest.main()
