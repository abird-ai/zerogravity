"""One real attached Profiles PTY; Rust checks original Settings and host bytes."""
import os
import re
import select
import time


def wait(terminal, predicate, description, *, after=None):
    terminal.waiting = description.encode()
    deadline = time.monotonic() + 10
    while True:
        # Consume complete available batches before inspecting a differential frame.
        while select.select([terminal.master], [], [], 0)[0]:
            terminal.consume(os.read(terminal.master, 65536))
        text = terminal.screen.text()
        if (after is None or terminal.revision > after) and predicate(text):
            return text
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"missing {description}"
        assert terminal.proc.poll() is None, f"TUI exited before {description}"
        if select.select([terminal.master], [], [], min(remaining, 0.1))[0]:
            terminal.consume(os.read(terminal.master, 65536))


def send(terminal, keys, predicate, description):
    while select.select([terminal.master], [], [], 0)[0]:
        terminal.consume(os.read(terminal.master, 65536))
    revision = terminal.revision
    os.write(terminal.master, keys)
    return wait(terminal, predicate, description, after=revision)


def idle(text):
    return ("Refreshing observations…" not in text
            and "· Native · in progress" not in text
            and "· Native · cancellation requested" not in text)


def no_modal(text):
    return all(label not in text for label in (
        "Enter accept", "Enter save", "y confirm", "Esc close",
    ))


def notice(terminal, message):
    wait(terminal, lambda text: message in text and idle(text) and no_modal(text), message)


def selected(text, name):
    return re.search(r">\s+" + re.escape(name) + r"(?:\s|$)", text) is not None


def page(terminal, count):
    return wait(terminal, lambda text: idle(text) and no_modal(text)
                and f"{count} profiles" in text
                and "Fresh host named-profile page" in text,
                f"ready {count}-profile page")


def profiles(terminal):
    send(terminal, b"\x1b7", lambda text: idle(text) and no_modal(text)
         and re.search(r"\b\d+ profiles\b", text) is not None
         and "Fresh host named-profile page" in text, "Profiles inventory")
    # Search is per view and survives navigation. Clear it before changing pages.
    send(terminal, b"s\x15\r", lambda text: idle(text) and no_modal(text)
         and re.search(r"\b\d+ profiles\b", text) is not None, "unfiltered Profiles")
    # Opening Profiles resets its cursor. Do not redundantly refresh page one:
    # the old 32-row frame can otherwise satisfy readiness before rows clear.
    page(terminal, 32)


def search(terminal, query, expected_row):
    send(terminal, b"s\x15" + query.encode() + b"\r",
         lambda text: selected(text, expected_row) and idle(text) and no_modal(text),
         f"selected {expected_row}")


def theme(terminal, value):
    search(terminal, "ui.theme", f"ui.theme = {value}")


def open_profile(terminal, name, count, value, *, inactive=True):
    profiles(terminal)
    send(terminal, b"]", lambda text: f"{count} profiles" in text
         and "Fresh host named-profile page" in text and idle(text), "next profile page")
    search(terminal, name, name)
    row = next(line for line in terminal.screen.text().splitlines() if selected(line, name))
    assert ("Active on original host" in row) == (not inactive), row
    send(terminal, b"\r", lambda text: "Named host document" in text
         and re.search(r"Config[^\n]*\b" + re.escape(name) + r"\b", text) is not None
         and idle(text) and no_modal(text), f"observed exact named profile {name}")
    theme(terminal, value)


def modal(terminal, key, title, control):
    send(terminal, key, lambda text: title in text and control in text and idle(text),
         f"{title} modal controls")


def submit_name(terminal, name, message):
    send(terminal, b"\x1b[200~" + name.encode() + b"\x1b[201~\r",
         lambda text: message in text and idle(text) and no_modal(text), message)


def draft(terminal, value):
    send(terminal, b"\x15\x1b[200~" + value.encode() + b"\x1b[201~",
         lambda text: "Edit setting" in text and "Enter save" in text
         and value in text and idle(text), "safe scalar draft, not yet submitted")


def safe(terminal, expected):
    text = terminal.transcript.decode("utf-8", "replace")
    for private in expected["private"]:
        assert private not in text, f"private profile detail exposed: {private}"


def denied(Terminal, step, expected):
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b7", b"Host inventory is not available to this connection")
        for key in (b"c", b"\r"):
            terminal.send(key, b"Host profiles unavailable in attached TUI")
            assert no_modal(terminal.screen.text())
        terminal.send(b"\x1b8", b"Direct Config navigation never reads the active configuration")
        for key in (b"\r", b"e", b"t", b"y", b"x", b"z"):
            terminal.send(key, b"Host profiles unavailable in attached TUI")
            assert no_modal(terminal.screen.text())
        terminal.send(b"r", b"unavailable in attached TUI")
        assert "Named host document" not in terminal.screen.text()
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
        safe(terminal, expected)
    step("profiles_denied_restored", wait=False)


def exercise(Terminal, step, expected):
    if expected.get("denied"):
        denied(Terminal, step, expected)
        return
    with Terminal("--connect") as terminal:
        terminal.started()
        profiles(terminal)
        terminal.until(b"000-page-00")
        terminal.until(b"000-page-31")
        text = terminal.screen.text()
        assert "32 profiles" in text
        assert "000-page-00" in text and "000-page-31" in text
        assert "000-page-32" not in text
        send(terminal, b"]", lambda text: "5 profiles" in text
             and "Fresh host named-profile page" in text and idle(text), "second profile page")
        terminal.until(b"000-page-32")
        terminal.until(b"000-page-33")
        terminal.until(b"default")
        terminal.until(b"Active on original host")
        terminal.until(b"seed")
        send(terminal, b"[", lambda text: "32 profiles" in text
             and "Fresh host named-profile page" in text and idle(text), "first profile page again")
        step("profiles_paged")

        # Default is protected even while inactive; active host is independently
        # protected although its name was absent from the first inventory page.
        open_profile(terminal, "default", 5, "light")
        terminal.send(b"x", b"Active/default/missing profile")
        assert "y confirm" not in terminal.screen.text()
        open_profile(terminal, "selected-runner", 5, "light", inactive=False)
        terminal.send(b"x", b"Active/default/missing profile")
        assert "y confirm" not in terminal.screen.text()
        safe(terminal, expected)
        step("profiles_protected")

        profiles(terminal)
        modal(terminal, b"c", "Create profile", "Enter accept")
        submit_name(terminal, "scratch", "Created host profile")
        open_profile(terminal, "scratch", 6, "auto")
        step("profiles_created")

        open_profile(terminal, "seed", 6, "light")
        modal(terminal, b"\r", "Edit setting", "Enter save")
        draft(terminal, "dark")
        send(terminal, b"\r", lambda text: "Saved host profile" in text
             and idle(text) and no_modal(text), "saved named host scalar")
        step("profiles_saved")

        # Mutations invalidate their document authority. Only explicit r obtains
        # a new original Settings observation; no auto-read/rebase is assumed.
        terminal.send(b"r", b"Named host document")
        theme(terminal, "dark")
        terminal.send(b"t", b"Valid configuration (cold policy only)")
        notice(terminal, "Valid configuration (cold policy only)")
        step("profiles_validated")
        modal(terminal, b"y", "Copy profile", "Enter accept")
        submit_name(terminal, "copied", "Copied host profile")
        open_profile(terminal, "copied", 7, "dark")
        step("profiles_copied")

        modal(terminal, b"z", "Unset ui.theme", "y confirm")
        send(terminal, b"y", lambda text: "Saved host profile" in text
             and idle(text) and no_modal(text), "unset named host scalar")
        terminal.send(b"r", b"Named host document")
        theme(terminal, "auto")
        step("profiles_unset")

        modal(terminal, b"e", "Edit setting", "Enter save")
        draft(terminal, "light")
        step("profiles_conflict_ready")
        send(terminal, b"\r", lambda text: "Profile action failed:" in text
             and "refresh the selected host document" in text
             and idle(text) and no_modal(text), "stale Settings observation refused")
        safe(terminal, expected)
        step("profiles_conflicted")
        terminal.send(b"r", b"Named host document")
        theme(terminal, "auto")
        step("profiles_reread")

        # The fixed host selection survives scalar edits and explicit rereads.
        modal(terminal, b"x", "Remove named host profile copied?", "y confirm")
        send(terminal, b"n", lambda text: no_modal(text) and idle(text)
             and "Named host document" in text, "cancelled named-profile removal")
        step("profiles_remove_cancelled")
        modal(terminal, b"x", "Remove named host profile copied?", "y confirm")
        send(terminal, b"y", lambda text: "Removed host profile" in text
             and idle(text) and no_modal(text), "confirmed named-profile removal")
        # The Profiles search intentionally survives the return from Config.
        # Its removed name has no matches until the user clears that filter.
        send(terminal, b"s\x15\r", lambda text: "6 profiles" in text
             and "Fresh host named-profile page" in text and idle(text), "unfiltered inventory after removal")
        step("profiles_removed")

        profiles(terminal)
        send(terminal, b"]", lambda text: "6 profiles" in text
             and "Fresh host named-profile page" in text and idle(text), "refreshed profile page")
        terminal.until(b"Active on original host")
        assert "copied" not in terminal.screen.text()
        safe(terminal, expected)
        step("profiles_detach_ready")
        os.write(terminal.master, b"\x11")
        terminal.finish()
        safe(terminal, expected)
    # A fresh frontend observes the same inventory, not an old editor or action.
    # Rust compares original retained IDs across both detach and this reconnect.
    with Terminal("--connect") as terminal:
        terminal.started()
        profiles(terminal)
        send(terminal, b"]", lambda text: "6 profiles" in text
             and "Fresh host named-profile page" in text and idle(text), "reconnected profile page")
        terminal.until(b"scratch")
        terminal.until(b"seed")
        terminal.until(b"Active on original host")
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("profiles_restored", wait=False)
