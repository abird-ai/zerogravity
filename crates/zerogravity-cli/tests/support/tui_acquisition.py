"""Attached Files and GGUF quant journeys: previews are not consent to pull."""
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


def quant(Terminal, step, expected):
    repository = expected["repository"]

    def paste(value):
        return b"\x15\x1b[200~" + value.encode() + b"\x1b[201~"

    with Terminal("--connect") as terminal:
        terminal.started()
        downloads(terminal)
        stage(terminal)
        terminal.until("F2 Files ↔ GGUF quant".encode())
        # Switch a populated Files draft in-place. F2 is not a preview and
        # cannot guess a quant tag from the discarded exact file selection.
        seed = (f"kind: files\nprovider: hugging_face\nrepository: {repository}\n"
                "revision: main\nsubfolder: q\npaths: [tiny-Q8_0.gguf]\n")
        terminal.send(paste(seed), b"tiny-Q8_0.gguf")
        terminal.send(b"\x1bOQ", b"kind: quant")
        for field in ("provider: hugging_face", f"repository: {repository}", "revision: main", "subfolder: q", "tag:"):
            terminal.until(field.encode())
        switched = terminal.screen.text()
        assert any(empty in switched for empty in ("tag: ''", 'tag: ""'))
        assert "Q8_0" not in switched and "paths:" not in switched

        terminal.send(b"Q5_1", b"Q5_1")  # F2 put the caret inside the empty tag
        terminal.send(b"\x10", b"Acquisition preview failed")
        step("quant_missing")
        terminal.send(paste(expected["quant"]), b"tag: Q4_K_M")
        terminal.send(b"\x10", f'Resolved revision: {expected["pin"]}'.encode())
        review(terminal, expected, repository)
        terminal.until(b"kind: quant")
        terminal.until(b"tag: Q4_K_M")
        terminal.until(b"subfolder: q")
        terminal.send(b"\x1b[6~" * 4, b"Only lowercase y confirms.")
        terminal.until(b"Files: 4")
        for path in expected["files"]:
            terminal.until(path.encode())
        assert all(path not in terminal.screen.text() for path in expected["decoys"])
        terminal.send(b"\rY" + b"\x1b[5~" * 4, b"Pull this exact request on original Service")
        step("quant_before_consent")
        terminal.send(b"y", b"Acquisition completed")
        terminal.until(b"Status: Durable")
        terminal.send(b"D", b"Selector: sha256:")
        terminal.until(f'Revision: {expected["pin"]}'.encode())
        terminal.until(b"Files: 4 (paths not reported)")
        safe(terminal, expected)
        terminal.dismiss()
        terminal.until(TITLE)
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("quant_published", wait=False)


def exercise(Terminal, step, expected):
    if "quant" in expected:
        return quant(Terminal, step, expected)
    # Preview, online metadata and pull grants are independent; none needs inventory.
    with Terminal("--connect", at=expected["offline_endpoint"]) as terminal:
        terminal.started()
        downloads(terminal)
        stage(terminal)
        replace(terminal, expected["pinned"], expected["repository"])
        terminal.send(b"\x10", DENIED)
        terminal.send(b"\x13", b"Acquisition is not granted; metadata preview remains available")
        terminal.dismiss(b"Esc cancel")
        terminal.until(TITLE)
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
        terminal.dismiss(b"y confirm", b"n")
        terminal.until(TITLE)
        stage(terminal)
        replace(terminal, expected["preview"], expected["preview_repository"])
        terminal.send(b"\x10", DENIED)
        terminal.dismiss(b"Esc cancel")
        terminal.until(TITLE)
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
        terminal.dismiss(b"Esc cancel")
        terminal.until(TITLE)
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
