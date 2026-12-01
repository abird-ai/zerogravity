"""Opt-in Serve button journey. Needs the authorized local GGUF, CPU and private loopback."""
import errno
import http.client
import json
import os
from pathlib import Path
import re
import socket
import time

from web_shell import Client


def exercise(root, Terminal, alt, click):
    start = time.monotonic()

    def record(message):
        print(f"{time.monotonic() - start:.3f}s {message}", flush=True)

    assert {name for _, name in socket.if_nameindex()} == {"lo"}, "private loopback required"
    gguf = Path(__file__).resolve().parents[4] / "target/models/qwen35-0.8b/model.gguf"
    assert gguf.is_file(), "existing authorized local Qwen GGUF required; never download"
    profiles = root / "config/abird/zerogravity/profiles"
    profiles.mkdir(parents=True)
    (profiles / "local.yaml").write_text(
        "schema: zerogravity.pipeline.v2\nmodel:\n  - id: configured\n    target: qwen3.5-0.8b\n"
        f"    source: {json.dumps(str(gguf))}\nrun:\n  backend: cpu\n  device: [cpu:0]\n"
        "  headroom: '0'\n  task: {context: 512, max_tokens: 2}\n"
        "serve:\n  workers: 1\n  active_per_worker: 1\n  max_pending_requests: 4\n  host_mib: 8192\n"
    )
    hints = dict(XDG_DATA_HOME=str(root / "data"), XDG_STATE_HOME=str(root / "state"),
                 XDG_RUNTIME_DIR=str(root), ZEROGRAVITY_LOG_FILE=str(root / "session.log"))
    with Terminal(root, ["tui", "--embedded", "--offline", "--profile", "local"],
                  width=150, height=40, hints=hints) as terminal:
        terminal.check_started()
        terminal.repaint_on_wait = True
        # Ratatui may move to the next cell rather than emit a literal space.
        def printed(phrase):
            return rb"(?: |\x1b\[\d+;\d+H)".join(re.escape(word) for word in phrase.split())

        def send(keys, phrase, seconds=10):
            terminal.send(keys, printed(phrase), seconds, pattern=True)

        send(b"l", b"ID=MODEL;")
        send(b"\r", b"Model route set loaded", 120)
        # Read-only observer of this embedded Service. All mutations stay on the PTY.
        observer = Client(terminal.private_web_url())
        os.write(terminal.master, b"\r")
        before = observer.snapshot()
        model, = before["runtime"]["models"]
        registration = model["registration_id"]
        assert model["aliases"] == ["configured"] and model["lifecycle"] == "ready"
        assert model["capabilities"]["provider"].lower() == "cpu", model["capabilities"]["provider"]
        assert before["configuration"]["offline"] and before["serving"]["state"] == "idle"
        record(f"embedded offline CPU configured Ready registration={registration}; listener idle")

        send(alt(b"3"), b"Start serving [s]")
        # Fixed fixture layout: first Serve body row, not the Actions button in the header.
        serve_button = click(30, 1)
        send(serve_button, b"Numeric loopback IP:PORT")
        terminal.send(b"127.0.0.1:0", b"127.0.0.1:0")
        assert observer.snapshot()["serving"]["state"] == "idle"
        record("SGR click Start serving [s]; 127.0.0.1:0 visible in address form; still idle")
        send(click(105, 24), b"Stop serving [t]", 30)
        listener = observer.observed(lambda s: s["serving"]["state"] == "listening")["serving"]
        address, generation = listener["address"], listener["generation"]
        host, port = address.split(":")
        assert host == "127.0.0.1" and int(port) > 0 and int(generation) > 0
        record(f"accepted form; original listener={address} generation={generation}")

        def models():
            connection = http.client.HTTPConnection(host, int(port), timeout=5)
            try:
                connection.request("GET", "/v1/models")
                response = connection.getresponse()
                assert response.status == 200
                assert [m["id"] for m in json.load(response)["data"]] == ["configured"]
            finally:
                connection.close()

        models()
        record('GET /v1/models -> 200 ["configured"]')
        send(serve_button, f"Stop and join listener at {address}?".encode())
        terminal.until(printed(b"y confirm"), pattern=True)
        reviewed = observer.snapshot()["serving"]
        assert (reviewed["state"], reviewed["address"], reviewed["generation"]) == (
            "listening", address, generation)
        models()
        record(f"SGR click Stop serving [t]; exact {address} reviewed; GET still 200 before confirm")
        send(click(112, 25), b"Listener stopped", 30)
        terminal.until(printed(b"Start serving [s]"), pattern=True)
        after = observer.observed(lambda s: s["serving"]["state"] == "idle")
        with socket.socket() as check:
            check.settimeout(1)
            assert check.connect_ex((host, int(port))) == errno.ECONNREFUSED
        retained, = after["runtime"]["models"]
        assert (retained["aliases"], retained["registration_id"], retained["lifecycle"]) == (
            ["configured"], registration, "ready")
        record(f"SGR click y confirm; listener idle, TCP ECONNREFUSED; configured Ready registration={registration}")
        terminal.send(b"\x11", b"confirm")
        os.write(terminal.master, b"y")
        terminal.finish()
        observer.closed()
        record("PASS: embedded host exited 0, observer closed, PTY modes restored")
