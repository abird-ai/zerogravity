"""One gated original operation across authorized, denied and reattached PTYs."""
import os
import signal
import time

TITLE = b"Original host download"


def owner(terminal, expected, status, count=None):
    terminal.until(TITLE)
    terminal.until(f'Download #{expected["id"]} · Service {expected["service_id"]}'.encode())
    terminal.until(("Status: " + status).encode())
    if count is not None:
        terminal.until(f"Total bytes: {count} / ".encode())
    terminal.until(b"Source: (not reported)")
    terminal.until(b"File: (not reported)")
    if status == "Paused":
        terminal.until(b"Last observed checkpoint: 256 bytes")


def safe(terminal, expected):
    text = terminal.transcript.decode("utf-8", "replace")
    for private in expected["private"]:
        assert private not in text, f"private transfer metadata exposed: {private}"


def detach(terminal):
    started = time.monotonic()
    terminal.proc.send_signal(signal.SIGTERM)
    terminal.finish(seconds=2)
    assert time.monotonic() - started < 3, "observer exit waited for transfer completion"


def exercise(Terminal, step, expected):
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b5", TITLE)
        owner(terminal, expected, "Running", 128)
        step("transfer_running")
        os.write(terminal.master, b"p")
        # Rust waits for the original PauseRequested, then releases the next chunk.
        step("transfer_pause_requested")
        owner(terminal, expected, "Paused", 256)
        safe(terminal, expected)
        detach(terminal)
    step("transfer_detached")

    with Terminal("--connect", at=expected["denied_endpoint"]) as terminal:
        terminal.started()
        terminal.send(b"\x1b5", TITLE)
        owner(terminal, expected, "Paused", 256)
        for key in (b"s", b"c"):
            terminal.send(key, TITLE)
            owner(terminal, expected, "Paused", 256)
            assert "Filter [s]" not in terminal.screen.text(), "Downloads s entered the top field"
        safe(terminal, expected)
        step("transfer_denied")
        detach(terminal)

    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b5", TITLE)
        owner(terminal, expected, "Paused", 256)
        step("transfer_reconnected")
        terminal.send(b"s", b"Status: Running")
        assert "Filter [s]" not in terminal.screen.text(), "Downloads s entered the top field"
        owner(terminal, expected, "Running", 256)
        step("transfer_resumed")
        os.write(terminal.master, b"c")
        # Rust confirms this exact owner's cancel request before unblocking its read.
        step("transfer_cancel_requested")
        owner(terminal, expected, "Cancelled")
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish(seconds=2)
    step("transfers_restored", wait=False)
