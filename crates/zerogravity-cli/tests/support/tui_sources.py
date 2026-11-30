"""One real PTY Discover journey; Rust checks the original retained outcomes."""
import os
import select
import time


def safe(terminal, expected):
    text = terminal.transcript.decode("utf-8", "replace")
    for private in expected["private"]:
        assert private not in text, f"private host/client path exposed: {private}"


def inventory(terminal):
    terminal.send(b"r", b"Original host sources and catalog")
    terminal.until(b"host-hf")
    terminal.until(b"host-local")


def idle(terminal):
    # Refresh while the injected request is held leaves the action visibly busy.
    assert "Inspect repository · Native · in progress" in terminal.screen.text()
    deadline = time.monotonic() + 10
    while "Inspect repository · Native · in progress" in terminal.screen.text():
        remaining = deadline - time.monotonic()
        assert remaining > 0, "late original repository result was not observed"
        if select.select([terminal.master], [], [], min(remaining, 0.1))[0]:
            terminal.consume(os.read(terminal.master, 65536))
        assert terminal.proc.poll() is None


def exercise(Terminal, step, expected):
    repository = b"fixture/blocked"
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b4", b"Local")
        terminal.send(b"m", b"Original host sources and catalog")
        terminal.until(b"host-hf")
        terminal.until(b"host-local")
        # Two configured source rows precede the original intent catalogue.
        terminal.send(b"\x1b[B" * 2, b"qwen3.5-plus")
        terminal.send(b"D", b"Execution status: NOT IMPLEMENTED")
        terminal.until(b"Catalog intent only")
        terminal.send(b"\x1b", b"Original host sources and catalog")
        terminal.send(b"\x1b[A" * 2, b"Open recommendations")
        inventory(terminal)

        terminal.send(b"o", b"Source observations ready")
        terminal.until(repository)
        terminal.send(b"D", b"hf:" + repository)
        terminal.send(b"\x1b", b"Source observations ready")
        step("sources_curated")

        if expected["metadata"]:
            terminal.send(b"o", b"model.safetensors")
            terminal.until(b"Source observations ready")
            terminal.until(b"Unknown size")
            terminal.send(b"\x1b[B", b"model.safetensors")
            terminal.send(b"D", b"Role: weights")
            terminal.until(b"9007199254741001 bytes")
            terminal.until(b"hf:" + repository + b"@" + b"a" * 40)
            terminal.send(b"\x1b", b"Source observations ready")

        inventory(terminal)
        terminal.send(b"\x1b[B", b"Host-local metadata only")
        terminal.send(b"f", b"Search source")
        terminal.until(b"without contacting a provider")
        terminal.send(b"model-\r", b"selector redacted")
        terminal.until(b"model-00")
        terminal.send(b"\x1b[B" * 30, b"> Next page")
        terminal.send(b"o", b"model-30")
        terminal.until(b"Source observations ready")
        terminal.send(b"D", b"selector redacted")
        terminal.send(b"\x1b", b"Source observations ready")
        for key in (b"o", b"l", b"p", b"d"):
            terminal.send(key, b"attached TUI")
            assert "Prompt" not in terminal.screen.text()
        step("sources_local_blocked")

        if expected["metadata"]:
            inventory(terminal)
            terminal.send(b"f", b"Search provider online")
            terminal.send(b"blocked\r", b"Source observations ready")
            terminal.until(repository)
            os.write(terminal.master, b"o")
            step("sources_late_submitted")
            inventory(terminal)
            step("sources_late_refreshed")
            idle(terminal)
            # A completed old request must not replace the refreshed inventory.
            terminal.send(b"D", b"Open recommendations")
            assert "model.safetensors" not in terminal.screen.text()
            assert "tokenizer.json" not in terminal.screen.text()
            terminal.send(b"\x1b", b"Original host sources and catalog")

        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("sources_restored", wait=False)
