"""One real attached PTY reads duplicate/wide checkpoint records; no recovery."""
import os

TITLE = "Models · Host transfers".encode()


def details(terminal, rows, position, count):
    row = rows[position]
    terminal.send(b"D", b"Esc close")
    terminal.until(f"Observation position: {position}".encode())
    terminal.until(row["key"].encode())
    terminal.until(f'({row["bytes"]} bytes)'.encode())
    terminal.until(f'({row["total"]} bytes)'.encode())
    terminal.dismiss()
    terminal.until(f" {count} partial checkpoints".encode())


def exercise(Terminal, step, expected):
    rows = expected["rows"]
    assert len(rows) == 35
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b4", b"Local")
        terminal.send(b"m", b"Discover")
        terminal.send(b"m", TITLE)
        terminal.until(b"32 partial checkpoints")
        details(terminal, rows, 0, 32)
        terminal.send(b"\x1b[B" * 31, b"32 partial checkpoints")
        details(terminal, rows, 31, 32)
        # Both same-key/same-count and same-key/different-count rows survive paging.
        terminal.send(b"]", b"3 partial checkpoints")
        for position in range(32, len(rows)):
            if position > 32:
                terminal.send(b"\x1b[B", b"3 partial checkpoints")
            details(terminal, rows, position, 3)
        terminal.send(b"[", b"32 partial checkpoints")
        details(terminal, rows, 0, 32)
        # Checkpoint keys never become cache digests or live download references.
        for key in (b"i", b"v", b"a", b"X", b"x", b"l", b"p", b"d"):
            terminal.send(key, TITLE)
            terminal.until(b"32 partial checkpoints")
        rendered = terminal.transcript.decode("utf-8", "replace")
        for private in expected["private"]:
            assert private not in rendered, f"private checkpoint metadata exposed: {private}"
        os.write(terminal.master, b"\x11")
        terminal.finish(seconds=2)
    step("partials_restored", wait=False)
