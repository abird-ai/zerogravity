"""Two original host-policy load routes plus foreground/observer lifetimes."""
import json
import os
from pathlib import Path
import signal

from tui_profiles import idle, page, search, send


def result(expected):
    return json.loads(Path(expected["result_file"]).read_text())


def completed(terminal, expected, *, open_response=False):
    message = (f'{expected["output_tokens"]} output tokens · '
               f'{expected["prompt_tokens"]} prompt tokens · {expected["finish"]}')
    terminal.until(message.encode(), 180)
    if open_response:
        # The draft is submitted from Config. Read output from the original
        # owner's response pane, not from the prompt or the completion notice.
        heading = f'registration {expected["registration"]} · {expected["alias"]}'
        terminal.send(b"\x1b2", heading.encode())
    revision = terminal.revision
    terminal.resize(149 if terminal.width == 150 else 150)
    os.kill(terminal.proc.pid, signal.SIGWINCH)
    terminal.until(expected["text"].strip().encode(), after=revision)
    assert "Response" in terminal.screen.text()
    if open_response:
        rows = terminal.screen.text().splitlines()
        i = next(i for i, row in enumerate(rows) if heading in row)
        # Response starts one cell inside the owner heading. Keep the oracle's
        # leading whitespace; don't match a one-token substring elsewhere.
        start = rows[i].index(heading) + 1
        assert rows[i + 1][start:].rstrip(" │") == expected["text"], rows[i:i + 2]


def profile_run(terminal, step, expected, original):
    name = expected["profile"]
    terminal.send(b"\x1b7", b"Fresh host named-profile page")
    page(terminal, 3)
    search(terminal, name, name)
    terminal.send(b"\r", b"Named host document")

    def review():
        title = f"Run once with profile · {name} · Service"
        owner = f'{original["alias"]} #{original["registration"]} · raw · max tokens: 1.'
        send(terminal, b"p", lambda text: title in text and owner in text
             and "Enter send" in text and idle(text), "review one raw token on exact owner")
        text = expected["profile_prompt"]
        terminal.send(b"\x1b[200~" + text.encode() + b"\x1b[201~", text.encode())

    review()
    send(terminal, b"\x1b", lambda text: "Enter send" not in text
         and "Named host document" in text and idle(text), "discarded filled run draft")
    step("profile_draft_cancelled")
    review()
    step("profile_draft_reviewed")  # Original host changes only a comment.
    terminal.send(b"\r", b"refresh the selected host document")
    step("profile_stale_refused")
    send(terminal, b"r", lambda text: "Named host profile observed" in text and idle(text),
         "explicit fresh host read after stale refusal")
    review()
    os.write(terminal.master, b"\r")
    completed(terminal, original, open_response=True)
    assert b"PRIVATE_DRAFT" not in terminal.transcript
    step("profile_completed")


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
        profile_run(terminal, step, expected, original)
        original = result(expected)  # Separate original raw two-token oracle.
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
        terminal.dismiss()
        terminal.until(b"1 cached snapshots")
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
