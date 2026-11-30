"""One floating YAML selection becomes the sole, explicitly consented host pull."""
import json
import os
from pathlib import Path
import signal

TITLE = b"Original host download"
EDITOR = b"Stage host acquisition (YAML)"
DENIED = b"This metadata preview is not granted by the host"
INVALID = b"Invalid acquisition source, revision or relative file selection"


def safe(terminal, expected):
    text = terminal.transcript.decode("utf-8", "replace")
    for private in expected["private"]:
        assert private not in text, f"private host/client detail exposed: {private}"


def downloads(terminal):
    terminal.send(b"\x1b5", TITLE)


def stage(terminal):
    terminal.send(b"d", EDITOR)
    for key in ("cache_root:", "configuration:", "transport:", "memory_bytes:"):
        assert key not in terminal.screen.text(), f"host policy in AcquisitionRequest: {key}"


def replace(terminal, value, repository):
    terminal.send(b"\x15\x1b[200~" + value.encode("utf-8") + b"\x1b[201~", repository.encode())
    terminal.until("UTF-8 acquisition — café 雪".encode())
    terminal.until(b"kind: files")
    terminal.until(b"provider: hugging_face")
    terminal.until(b"LICENSE")
    terminal.until(EDITOR)


def review(terminal, expected, repository):
    terminal.send(b"\x13", f'Pull this exact request on original Service {expected["service_id"]}?'.encode())
    terminal.until(f"repository: {repository}".encode())
    terminal.until(f'revision: {expected["pin"]}'.encode())


def exercise(Terminal, step, expected):
    # Preview, online metadata and pull grants are independent; none needs inventory.
    with Terminal("--connect", at=expected["offline_endpoint"]) as terminal:
        terminal.started()
        downloads(terminal)
        stage(terminal)
        replace(terminal, expected["pinned"], expected["repository"])
        terminal.send(b"\x10", DENIED)
        terminal.send(b"\x13", b"Acquisition is not granted; metadata preview remains available")
        terminal.send(b"\x1b", TITLE)
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    with Terminal("--connect", at=expected["pull_endpoint"]) as terminal:
        terminal.started()
        downloads(terminal)
        stage(terminal)
        replace(terminal, expected["pinned"], expected["repository"])
        terminal.send(b"\x0f", DENIED)
        # An immutable draft can be reviewed without any preview grant or receipt.
        review(terminal, expected, expected["repository"])
        terminal.send(b"n", TITLE)
        stage(terminal)
        replace(terminal, expected["preview"], expected["preview_repository"])
        terminal.send(b"\x10", DENIED)
        terminal.send(b"\x1b", TITLE)
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("acquisition_denied")

    with Terminal("--connect") as terminal:
        terminal.started()
        downloads(terminal)
        stage(terminal)
        # Real AcquisitionRequest YAML rejects host-root fields instead of saving them.
        invalid = expected["pinned"] + "cache_root: /forbidden-client-root\n"
        replace(terminal, invalid, expected["repository"])
        terminal.send(b"\x13", b"Invalid AcquisitionRequest YAML")
        terminal.until(b"cache_root: /forbidden-client-root")
        terminal.send(b"\x1b", TITLE)
        step("acquisition_drafts")

        stage(terminal)
        replace(terminal, expected["preview"], expected["preview_repository"])
        terminal.send(b"\x0f", b"Offline metadata unresolved; no usable revision pin, no pull.")
        terminal.send(b"\x13", INVALID)
        terminal.until(EDITOR)
        step("acquisition_offline")
        resolved = f'Resolved revision: {expected["pin"]}'.encode()
        terminal.send(b"\x10", resolved)
        step("acquisition_online")

        # Restore the exact original bytes: even an undone edit revokes the prior pin.
        marker = b"# edit-invalidates-pin"
        terminal.send(b"\x1b[200~" + marker + b"\x1b[201~", marker)
        terminal.send(b"\x7f" * len(marker), b"subfolder: null")
        terminal.send(b"\x13", INVALID)
        terminal.until(EDITOR)
        step("acquisition_invalidated")
        terminal.send(b"\x10", resolved)
        review(terminal, expected, expected["preview_repository"])
        step("acquisition_review")
        state = json.loads(Path(expected["state_file"]).read_text())
        provenance = (f'Revision from original Service {expected["service_id"]} '
                      f'operation {state["preview_operation"]}.').encode()
        # Wait for the target text itself, not a footer shared by every scroll position.
        terminal.send(b"\x1b[6~" * 4, b"Only lowercase y confirms.")
        terminal.until(provenance)
        # Enter and uppercase Y are not consent; observing the top proves input was processed.
        terminal.send(b"\rY" + b"\x1b[5~" * 4,
                      f'Pull this exact request on original Service {expected["service_id"]}?'.encode())
        step("acquisition_consent_ready")
        os.write(terminal.master, b"y")
        terminal.until(TITLE)
        terminal.until(b"Status: Running")
        terminal.until(b"Total bytes: 128 / ")
        step("acquisition_admitted")

        # Observe the initiating action's terminal native OperationId and selector.
        state = json.loads(Path(expected["state_file"]).read_text())
        terminal.until(b"Status: Durable")
        terminal.until("Acquisition · native action".encode())
        selector = f'Selector: sha256:{state["snapshot"]}'.encode()
        if selector.decode() not in terminal.screen.text():
            terminal.send(b"\x1b[F", selector)
        terminal.until(selector)
        terminal.until(f'Original Service {expected["service_id"]} · operation {state["operation"]}'.encode())
        terminal.until(f'Repository: {expected["preview_repository"]}'.encode())
        terminal.until(f'Revision: {expected["pin"]}'.encode())
        terminal.until(b"Total bytes: 1024")
        safe(terminal, expected)
        step("acquisition_published")
        terminal.proc.send_signal(signal.SIGTERM)
        terminal.finish(seconds=2)
    step("acquisition_detached")

    # Active detach/control is qualified in tui_transfers; here reconnect must not replay.
    with Terminal("--connect") as terminal:
        terminal.started()
        downloads(terminal)
        terminal.until(f'Download #{state["download_id"]} · Service {expected["service_id"]}'.encode())
        terminal.until(b"Status: Durable")
        terminal.until(f'Source: huggingface:{expected["preview_repository"]}@{expected["pin"]}'.encode())
        terminal.until(f'Snapshot: {state["snapshot"]}'.encode())
        safe(terminal, expected)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("acquisition_restored", wait=False)
