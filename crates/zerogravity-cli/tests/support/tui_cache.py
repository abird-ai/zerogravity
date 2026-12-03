"""Actual PTY cache/device projection; Rust retains and inspects original owners."""
import os
import re
import signal
import sys
import time


def models(terminal, count):
    terminal.send(b"\x1b4", f" {count} cached snapshots".encode())


def details(terminal, digest, count, byte_count=None):
    terminal.send(b"D", ("Snapshot: sha256:" + digest).encode())
    if byte_count is not None:
        terminal.until(f"({byte_count} bytes)".encode())
    terminal.dismiss()
    terminal.until(f" {count} cached snapshots".encode())


def apply_removal(terminal, digest, expected):
    terminal.send(b"x", b"Remove exact host cached snapshot")
    terminal.until(digest.encode())
    terminal.send(b"y", expected, 30)


def exercise(Terminal, step, expected):
    digests = expected["digests"]
    with Terminal("--connect") as terminal:
        terminal.started()
        models(terminal, 32)
        details(terminal, digests[0], 32, expected["bytes"])
        terminal.send(b"\x1b[B" * 31, b"32 cached snapshots")
        details(terminal, digests[31], 32)
        terminal.send(b"\x1b[B", b"32 cached snapshots")
        details(terminal, digests[31], 32)
        terminal.send(b"]", b" 2 cached snapshots")
        details(terminal, digests[32], 2)
        terminal.send(b"\x1b[B", b" 2 cached snapshots")
        details(terminal, digests[33], 2)
        terminal.send(b"[", b"32 cached snapshots")
        details(terminal, digests[0], 32)
        for private in expected["private"]:
            assert private not in terminal.screen.text()
        # Observation/maintenance authority does not grant loading or execution.
        terminal.send(b"l", b"Action unavailable through this connection")
        terminal.send(b"p", b"attached TUI")
        step("cache_pages")

        terminal.send(b"i", b"Manifest identity checked; payloads not verified")
        terminal.until(b"32 cached snapshots")
        details(terminal, digests[0], 32)
        terminal.send(b"v", b"Payloads verified")
        terminal.until(b"32 cached snapshots")
        details(terminal, digests[0], 32)
        step("cache_verified")

        terminal.send(b"X", b"Removal preview; no mutation")
        terminal.until(b"32 cached snapshots")
        details(terminal, digests[0], 32)
        step("cache_preview")
        apply_removal(terminal, digests[0], b"Cache removal busy")
        step("cache_busy")
        terminal.until(b"32 cached snapshots")
        details(terminal, digests[0], 32)
        apply_removal(terminal, digests[0], b"Removal durable")
        step("cache_removed")

        terminal.send(b"r", b"32 cached snapshots")
        details(terminal, digests[1], 32)
        terminal.send(b"a", b"Create alias")
        terminal.until(b"New lowercase alias for this exact snapshot. No replacement.")
        step("cache_alias_form")
        os.write(terminal.master, expected["alias"].encode() + b"\r")
        step("cache_alias_submitted")
        # The original alias is accepted but blocked by a Rust-owned publication lock.
        started = time.monotonic()
        terminal.proc.send_signal(signal.SIGTERM)
        terminal.finish(seconds=2)
        assert time.monotonic() - started < 3
    step("cache_alias_detached")

    with Terminal("--connect") as terminal:
        terminal.started()
        models(terminal, 32)
        details(terminal, digests[1], 32)
        step("cache_reconnected")
        apply_removal(terminal, digests[1], b"Snapshot retained by")
        step("cache_referenced")

        terminal.send(b"\x1b6", b"Original host observations")
        if expected["cpu_index"]:
            terminal.send(b"\x1b[B" * expected["cpu_index"], b"Original host observations")
        terminal.send(b"D", ("Class: " + expected["device"]["class"]).encode())
        terminal.until(("Observation: " + expected["device"]["provenance"]).encode())
        terminal.until(("Backends: " + ", ".join(expected["device"]["backends"])).encode())
        terminal.until(expected["device"]["vendor"].encode())
        terminal.until(b"Observed:")
        terminal.until(b"Available:")
        observed = re.search(r"Observed: (\d+) \(Unix ms\)", terminal.screen.text())
        assert observed is not None and int(observed[1]) > 0
        assert re.search(r"Available: .*?(?:\(\d+ bytes\)|Not reported)", terminal.screen.text())
        terminal.until(expected["device"]["id"].encode())
        if expected["device"]["ceiling"] is not None:
            terminal.until(f'({expected["device"]["ceiling"]} bytes)'.encode())
        terminal.until(b"Read-only original host observation")
        terminal.dismiss()
        terminal.until(b"Original host observations")
        terminal.send(b"e", b"attached TUI")
        terminal.send(b"l", b"attached TUI")
        step("cache_devices")

        models(terminal, 32)
        details(terminal, digests[1], 32)
        step("cache_before_failure")
        terminal.send(b"r", b"Original host inventory unavailable")
        terminal.until(b"Host inventory not observed")
        terminal.send(b"i", b"Observe and select an exact host cache digest first")
        terminal.send(b"x", b"Observe and select an exact host cache digest first")
        assert digests[1] not in terminal.screen.text()
        step("cache_failed_blocked")
        terminal.send(b"r", b"32 cached snapshots")
        details(terminal, digests[1], 32)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("cache_restored", wait=False)


def stalled(Terminal, step, expected):
    with Terminal("--connect") as terminal:
        terminal.started()
        models(terminal, 1)
        details(terminal, expected["digests"][0], 1)
        step("cache_stalled_ready")
        os.write(terminal.master, b"r")
        # Rust withholds the complete original CacheInventory query before this acknowledgement.
        assert sys.stdin.readline().strip() == "continue"
        terminal.send(b"i", b"Observe and select an exact host cache digest first")
        terminal.send(b"x", b"Observe and select an exact host cache digest first")
        terminal.until(b"Awaiting host page")
        terminal.proc.send_signal(signal.SIGTERM)
        terminal.finish(seconds=2)
    step("cache_stalled_restored", wait=False)
