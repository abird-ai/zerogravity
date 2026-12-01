"""One real PTY Discover/edit journey; Rust checks original retained outcomes."""
import os
import select
import time


def safe(terminal, expected):
    text = terminal.transcript.decode("utf-8", "replace")
    for private in expected["private"]:
        assert private not in text, f"private host/client path exposed: {private}"


def click_text(terminal, label):
    """SGR press/release on a rendered label (one-based terminal cells)."""
    terminal.until(label.encode())
    rows = terminal.screen.text().splitlines()
    row = next(i for i, line in enumerate(rows) if label in line)
    # These labels have no wide glyphs to their left in the fixture layout.
    cell = f"\x1b[<0;{rows[row].index(label) + 1};{row + 1}"
    return (cell + "M" + cell + "m").encode()


def top(terminal, query):
    assert query in terminal.screen.text().splitlines()[0], "query not in the top field"


def inventory(terminal):
    terminal.send(b"r", b"Original host sources and catalog")
    terminal.until(b"host-hf")
    terminal.until(b"host-local")


def wait_gone(terminal, text):
    deadline = time.monotonic() + 10
    while text in terminal.screen.text():
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"still visible: {text}"
        if select.select([terminal.master], [], [], min(remaining, 0.1))[0]:
            terminal.consume(os.read(terminal.master, 65536))
        assert terminal.proc.poll() is None


def dismiss_details(terminal):
    # The underlying row/notice is visible through the dialog. Wait for the
    # actual modal before Esc, and for its removal before sending any shortcut.
    terminal.until(b"Esc close")
    os.write(terminal.master, b"\x1b")
    wait_gone(terminal, "Esc close")


def idle(terminal):
    busy = "Inspect repository · Native · in progress"
    assert busy in terminal.screen.text()
    wait_gone(terminal, busy)


def replace_draft(terminal, value, visible):
    terminal.send(b"\x15\x1b[200~" + value.encode() + b"\x1b[201~", visible)
    terminal.until(b"Configure sources")


def exercise(Terminal, step, expected):
    repository = b"fixture/blocked"
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b4", b"Local")
        terminal.send(b"m", b"Original host sources and catalog")
        terminal.until(b"host-hf")
        terminal.until(b"host-local")
        if not expected["editable"]:
            terminal.send(b"sManage sources", b"No matches")
            terminal.send(b"\x1b", b"No matches")
            terminal.send(b"o", b"attached TUI")
            assert "Configure sources" not in terminal.screen.text()
            safe(terminal, expected)
            os.write(terminal.master, b"\x11")
            terminal.finish()
            step("sources_denied_restored", wait=False)
            return
        # Two configured source rows precede the original intent catalogue.
        terminal.send(b"\x1b[B" * 2, b"qwen3.5-plus")
        terminal.send(b"D", b"Execution status: NOT IMPLEMENTED")
        terminal.until(b"Catalog intent only")
        dismiss_details(terminal)
        terminal.send(b"\x1b[A" * 2, b"Open recommendations")
        inventory(terminal)

        # Mixed case makes the filter distinguishable from the source row. Back
        # must restore its bytes, not just a similar freshly browsed inventory.
        terminal.send(b"sHoSt-HF\r", b"HoSt-HF")
        terminal.until(b"> host-hf")
        terminal.send(b"o", b"Source observations ready")
        terminal.until(b"> " + repository)
        terminal.until("‹ Sources".encode())
        terminal.until(b"Publisher: fixture")  # already in the selected pane
        terminal.send(b"D", b"hf:" + repository)
        terminal.until(b"Esc close")
        terminal.until(b"Publisher: fixture")
        # The fixed-scope recommendation is not a provider search response.
        assert all(field not in terminal.screen.text() for field in
                   ("Downloads (30 days):", "Likes:", "Hub storage:"))
        dismiss_details(terminal)
        step("sources_curated")

        if expected["metadata"]:
            terminal.send(b"sbLOck\r", b"bLOck")
            terminal.until(b"Download original [d]")
            terminal.until(b"Choose GGUF [g]")
            terminal.send(click_text(terminal, "Inspect files [o]"), b"model.safetensors")
            terminal.until(b"Source observations ready")
            terminal.until(b"Unknown size")
            terminal.send(b"\x1b[B", b"model.safetensors")
            terminal.send(b"D", b"Role: weights")
            terminal.until(b"9007199254741001 bytes")
            terminal.until(b"hf:" + repository + b"@" + b"a" * 40)
            dismiss_details(terminal)
            # A single Back-row click from a non-Back file returns to the
            # observed result list, not the source root or a replayed query.
            terminal.send(click_text(terminal, "‹ Repositories"), b"> " + repository)
            top(terminal, "bLOck")
            assert "model.safetensors" not in terminal.screen.text()

            # The same row offers a separate download: inspect online, stage only
            # the unique original at the returned pin. No acquire grant or consent.
            terminal.send(click_text(terminal, "Download original [d]"), b"Stage host acquisition (YAML)")
            terminal.until(b"kind: files")
            terminal.until(b"revision: " + b"a" * 40)
            terminal.until(b"- model.safetensors")
            terminal.send(b"\x13", b"Acquisition is not granted")
            terminal.send(b"\x1b", "Original · repository root".encode())
            terminal.send(b"\x7f", b"> " + repository)
            top(terminal, "bLOck")
            terminal.send(click_text(terminal, "Choose GGUF [g]"), b"No selectable model at this revision")
            terminal.send(b"\x7f", b"> " + repository)
            top(terminal, "bLOck")

        terminal.send(b"\x7f", b"> host-hf")
        top(terminal, "HoSt-HF")
        assert "host-local" not in terminal.screen.text()
        terminal.send(b"s\x15\r", b"host-local")
        terminal.send(b"\x1b[B", b"Host-local metadata only")
        terminal.send(b"fmODeL-", b"mODeL-")
        top(terminal, "mODeL-")
        terminal.until(b"without contacting a provider")
        terminal.until(b"> host-local")  # typing is not a live provider/source query
        step("sources_local_draft")
        terminal.send(b"\r", b"selector redacted")
        terminal.until(b"model-00")
        terminal.send(b"\x1b[B" * 30, b"> Next page")
        terminal.send(b"o", b"model-30")
        terminal.until(b"Source observations ready")
        terminal.send(b"D", b"selector redacted")
        dismiss_details(terminal)
        for key in (b"o", b"l", b"p", b"d"):
            terminal.send(key, b"attached TUI")
            assert "Prompt" not in terminal.screen.text()
        step("sources_local_blocked")

        if expected["metadata"]:
            terminal.send(b"\x7f", b"> host-local")
            terminal.send(b"\x1b[A", b"> host-hf")
            # Click the field body, not a shortcut or a modal. Its selected
            # provider, typing, editing and discard must admit no Browse.
            terminal.until(b"Search host-hf [f]")
            terminal.send(click_text(terminal, "Click or f to search") + b"discard-me", b"discard-me")
            top(terminal, "discard-me")
            os.write(terminal.master, b"\x1b")
            wait_gone(terminal, "discard-me")
            terminal.send(b"fbLoCkeXd\x1b[D\x7f", b"bLoCked")
            top(terminal, "bLoCked")
            terminal.until(b"Enter submits metadata query")
            terminal.until(b"> host-hf")
            step("sources_online_draft")
            terminal.send(b"\r", b"> " + repository)
            terminal.until(b"Source observations ready")
            os.write(terminal.master, b"o")
            step("sources_late_submitted")
            inventory(terminal)
            step("sources_late_refreshed")
            idle(terminal)
            # A completed old request must not replace the refreshed inventory.
            terminal.send(b"D", b"Open recommendations")
            assert "model.safetensors" not in terminal.screen.text()
            assert "tokenizer.json" not in terminal.screen.text()
            dismiss_details(terminal)

        inventory(terminal)
        # Saturating Down must land on the manager after every host catalogue row.
        terminal.send(b"\x1b[B" * expected["root_rows"], "Manage sources…".encode())
        terminal.send(b"D", b"Edit the host source list")
        dismiss_details(terminal)
        terminal.send(b"o", b"Configure sources")
        terminal.until(repository)
        terminal.until(b"host-local")
        invalid = "- name: invalid-source-draft\n  kind: ["
        replace_draft(terminal, invalid, b"kind: [")
        terminal.send(b"\x13", b"Invalid source list")
        terminal.until(b"Configure sources")
        terminal.until(b"invalid-source-draft")
        terminal.until(b"kind: [")

        replace_draft(terminal, expected["draft"], b"fixture/updated")
        terminal.send(b"\x1b", b"Original host sources and catalog")
        assert "Configure sources" not in terminal.screen.text()
        step("sources_discarded")
        terminal.send(b"o", b"Configure sources")
        terminal.until(repository)
        assert "fixture/updated" not in terminal.screen.text()
        replace_draft(terminal, expected["draft"], b"fixture/updated")
        terminal.send(b"\x13", b"Discovery sources updated")
        assert "Configure sources" not in terminal.screen.text()
        step("sources_saved")

        # The refreshed inventory retains the manager selection at the far end.
        terminal.until(b"> Manage sources")
        terminal.send(b"o", b"Configure sources")
        terminal.until(b"fixture/updated")
        stale = expected["draft"].replace("fixture/updated", "fixture/stale-draft")
        replace_draft(terminal, stale, b"fixture/stale-draft")
        step("sources_conflict_ready")
        terminal.send(b"\x13", b"Save refused")
        terminal.until(b"reopen")
        terminal.until(b"Configure sources")
        for line in stale.splitlines():
            terminal.until(line.encode())
        terminal.send(b"\x1b", b"Original host sources and catalog")
        terminal.send(b"r", b"> Manage sources")
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("sources_restored", wait=False)
