"""Two original host-policy load routes plus foreground/observer lifetimes."""
import json
import os
from pathlib import Path
import signal


def result(expected):
    return json.loads(Path(expected["result_file"]).read_text())


def completed(terminal, expected):
    message = (f'{expected["output_tokens"]} output tokens · '
               f'{expected["prompt_tokens"]} prompt tokens · {expected["finish"]}')
    terminal.until(message.encode(), 180)
    revision = terminal.revision
    terminal.resize(149 if terminal.width == 150 else 150)
    os.kill(terminal.proc.pid, signal.SIGWINCH)
    terminal.until(expected["text"].strip().encode(), after=revision)
    assert "Response" in terminal.screen.text()


def unload(terminal, expected, running):
    registration = expected["registration"].encode()
    running(terminal, registration)
    terminal.send(b"u", b"Retire " + expected["alias"].encode())
    terminal.until(b"registration " + registration)
    terminal.send(b"y", b"Registration " + registration + b" retired", 180)


def exercise(Terminal, step, expected, running, prompt):
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"l", b"Model route set loaded with host policy", 180)
        step("configured_loaded")
        original = result(expected)
        running(terminal, original["registration"].encode())
        prompt(terminal, expected["prompt"])
        completed(terminal, original)
        step("completed")

        prompt(terminal, expected["cancel_prompt"])
        step("cancel_submitted")
        terminal.send(b"\x11", b"Detach this TUI?")
        os.write(terminal.master, b"y")
        terminal.finish(seconds=180)
    step("cancel_restored")

    with Terminal("--connect") as terminal:
        terminal.started()
        unload(terminal, original, running)
        step("unloaded")
        terminal.until(b"0 registered model owners")
        terminal.send(b"\x1b4", b"1 cached snapshots")
        terminal.send(b"D", ("Snapshot: sha256:" + expected["digest"]).encode())
        terminal.send(b"\x1b", b"1 cached snapshots")
        # Exact selected digest is captured before prompting; no source/path is supplied.
        prompt(terminal, expected["prompt"])
        completed(terminal, original)
        step("cached_completed")
        cached = result(expected)
        unload(terminal, cached, running)
        step("cached_unloaded")
        terminal.until(b"0 registered model owners")
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("learned_restored", wait=False)
