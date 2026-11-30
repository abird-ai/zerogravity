"""Actual attached TUI PTY; the Rust test owns the original native Service."""
import codecs
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time
import unicodedata

binary = str(Path(sys.argv[1]).resolve())
root = Path(sys.argv[2])
endpoint = sys.argv[3]
service_id = sys.argv[4]
stalled = len(sys.argv) > 5 and sys.argv[5] == "--stalled"
learned = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 and not stalled else None


def interrupted(_signal, _frame):
    # Let active Terminal contexts terminate and join their TUI children.
    raise SystemExit("PTY driver interrupted")


signal.signal(signal.SIGTERM, interrupted)


class Screen:
    """Current terminal cells, including cursor-skipped spaces in differential frames."""
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.cells = [[" "] * width for _ in range(height)]
        self.row = self.column = 0
        self.saved = (0, 0)
        self.state = "text"
        self.sequence = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def resize(self, width, height):
        self.cells = [(row + [" "] * width)[:width] for row in self.cells[:height]]
        self.cells.extend([[" "] * width for _ in range(height - len(self.cells))])
        self.width, self.height = width, height
        self.row = min(self.row, height - 1)
        self.column = min(self.column, width - 1)

    def text(self):
        return "\n".join("".join(row).rstrip() for row in self.cells)

    def newline(self):
        self.row += 1
        if self.row == self.height:
            self.cells.pop(0)
            self.cells.append([" "] * self.width)
            self.row -= 1

    def put(self, character):
        zero = (unicodedata.category(character).startswith("M")
                or unicodedata.category(character) == "Cf")
        if zero:
            column = min(self.column - 1, self.width - 1)
            while column > 0 and self.cells[self.row][column] == "":
                column -= 1
            if column >= 0:
                self.cells[self.row][column] += character
            return
        width = 2 if unicodedata.east_asian_width(character) in ("W", "F") else 1
        if self.column + width > self.width:
            self.column = 0
            self.newline()
        if self.cells[self.row][self.column] == "" and self.column > 0:
            self.cells[self.row][self.column - 1] = " "
        if self.column + 1 < self.width and self.cells[self.row][self.column + 1] == "":
            self.cells[self.row][self.column + 1] = " "
        self.cells[self.row][self.column] = character
        if width == 2:
            self.cells[self.row][self.column + 1] = ""
        self.column += width

    def csi(self, final):
        private = self.sequence.startswith("?")
        values = self.sequence.lstrip("?").split(";")
        try:
            values = [int(value) if value else 0 for value in values]
        except ValueError:
            return
        first = values[0] if values else 0
        count = first or 1
        if final in ("H", "f"):
            self.row = max(0, min(self.height - 1, count - 1))
            column = values[1] if len(values) > 1 else 1
            self.column = max(0, min(self.width - 1, (column or 1) - 1))
        elif final in ("A", "F"):
            self.row = max(0, self.row - count)
            if final == "F":
                self.column = 0
        elif final in ("B", "E", "e"):
            self.row = min(self.height - 1, self.row + count)
            if final == "E":
                self.column = 0
        elif final in ("C", "a"):
            self.column = min(self.width - 1, self.column + count)
        elif final == "D":
            self.column = max(0, self.column - count)
        elif final == "G":
            self.column = min(self.width - 1, count - 1)
        elif final == "d":
            self.row = min(self.height - 1, count - 1)
        elif final == "J":
            if first in (2, 3):
                self.cells = [[" "] * self.width for _ in range(self.height)]
            elif first == 0:
                self.cells[self.row][self.column:] = [" "] * (self.width - self.column)
                for row in range(self.row + 1, self.height):
                    self.cells[row] = [" "] * self.width
            elif first == 1:
                for row in range(self.row):
                    self.cells[row] = [" "] * self.width
                self.cells[self.row][:self.column + 1] = [" "] * (self.column + 1)
        elif final == "K":
            start = 0 if first in (1, 2) else self.column
            end = self.width if first in (0, 2) else self.column + 1
            self.cells[self.row][start:end] = [" "] * (end - start)
        elif final == "X":
            end = min(self.width, self.column + count)
            self.cells[self.row][self.column:end] = [" "] * (end - self.column)
        elif final == "P":
            row = self.cells[self.row]
            self.cells[self.row] = (row[:self.column] + row[self.column + count:]
                                    + [" "] * count)[:self.width]
        elif final == "@":
            row = self.cells[self.row]
            self.cells[self.row] = (row[:self.column] + [" "] * count
                                    + row[self.column:])[:self.width]
        elif final == "s":
            self.saved = (self.row, self.column)
        elif final == "u":
            self.row, self.column = self.saved
        elif final == "h" and private and 1049 in values:
            self.cells = [[" "] * self.width for _ in range(self.height)]
            self.row = self.column = 0
        # Color, style, cursor visibility, paste/mouse and terminal modes do not change cells.

    def feed(self, data):
        for character in self.decoder.decode(data):
            if self.state == "csi":
                if "@" <= character <= "~":
                    self.csi(character)
                    self.state = "text"
                else:
                    self.sequence += character
            elif self.state == "osc":
                if character == "\x07":
                    self.state = "text"
                elif character == "\x1b":
                    self.state = "osc_escape"
            elif self.state == "osc_escape":
                self.state = "text" if character == "\\" else "osc"
            elif self.state == "charset":
                self.state = "text"
            elif self.state == "escape":
                self.state = "text"
                if character == "[":
                    self.sequence = ""
                    self.state = "csi"
                elif character == "]":
                    self.state = "osc"
                elif character in ("(", ")"):
                    self.state = "charset"
                elif character == "7":
                    self.saved = (self.row, self.column)
                elif character == "8":
                    self.row, self.column = self.saved
                elif character == "D":
                    self.newline()
            elif character == "\x1b":
                self.state = "escape"
            elif character == "\r":
                self.column = 0
            elif character == "\n":
                self.newline()
            elif character == "\b":
                self.column = max(0, self.column - 1)
            elif character == "\t":
                self.column = min(self.width - 1, (self.column // 8 + 1) * 8)
            elif character >= " " and character != "\x7f":
                self.put(character)


class Terminal:
    def __init__(self, selector):
        self.master, self.slave = pty.openpty()
        self.width = 150
        self.screen = Screen(self.width, 40)
        self.resize(self.width)
        self.initial = termios.tcgetattr(self.slave)
        env = dict(
            os.environ, HOME=str(root), XDG_CONFIG_HOME=str(root / "config"),
            XDG_CACHE_HOME=str(root / "cache"), XDG_DATA_HOME=str(root / "data"),
            XDG_STATE_HOME=str(root / "state"), XDG_RUNTIME_DIR=str(root),
            TERM="xterm-256color", NO_COLOR="1", PYTHONDONTWRITEBYTECODE="1",
        )
        env.pop("ZEROGRAVITY_API_KEY", None)
        self.proc = subprocess.Popen(
            [binary, "tui", selector, endpoint], cwd=root, env=env,
            stdin=self.slave, stdout=self.slave, stderr=self.slave,
            start_new_session=True,
        )
        self.pending = bytearray()
        self.transcript = bytearray()
        self.waiting = b"startup"
        self.revision = 0

    def resize(self, width):
        self.width = width
        self.screen.resize(width, 40)
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ,
                    struct.pack("HHHH", 40, width, 0, 0))

    def consume(self, data):
        self.pending.extend(data)
        self.transcript.extend(data)
        self.screen.feed(data)
        if data:
            self.revision += 1

    def until(self, needle, seconds=10, *, after=None):
        self.waiting = needle
        raw = needle.startswith(b"\x1b")
        semantic = "" if raw else needle.decode("utf-8")
        def present():
            if raw:
                return needle in self.pending
            return (after is None or self.revision > after) and semantic in self.screen.text()
        deadline = time.monotonic() + seconds
        while not present():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"missing {needle!r} after {seconds}s")
            if select.select([self.master], [], [], min(remaining, 0.1))[0]:
                self.consume(os.read(self.master, 65536))
            assert self.proc.poll() is None or present(), (
                f"TUI exited before {needle!r}; status={self.proc.returncode}"
            )
        if raw:
            end = self.pending.index(needle) + len(needle)
            del self.pending[:end]

    def send(self, value, expected, seconds=10):
        self.pending.clear()
        while select.select([self.master], [], [], 0)[0]:
            self.consume(os.read(self.master, 65536))
        revision = self.revision
        os.write(self.master, value)
        self.until(expected, seconds, after=revision)

    def started(self):
        self.until(b"\x1b[?1049h")
        self.until(f"Attached Service {service_id}".encode())
        assert termios.tcgetattr(self.slave) != self.initial

    def finish(self, seconds=60):
        self.until(b"\x1b[?1049l", seconds)
        assert self.proc.wait(timeout=seconds) == 0, f"TUI exit status={self.proc.returncode}"
        assert termios.tcgetattr(self.slave) == self.initial
        if b"\x1b[?1006h" in self.transcript:
            assert b"\x1b[?1006l" in self.transcript

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        if error is not None:
            print(f"PTY failure waiting for {self.waiting!r}:\n{self.screen.text()}\n"
                  f"Raw tail: {self.transcript[-1024:]!r}", file=sys.stderr, flush=True)
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        os.close(self.slave)
        os.close(self.master)


def step(value, wait=True):
    print(value, flush=True)
    if wait:
        assert sys.stdin.readline().strip() == "continue", "original owner acknowledgement"


def running(terminal, registration):
    terminal.send(b"\x1b2", b"1 registered model owners")
    terminal.until(b"Registration " + registration + " · ready".encode())


def prompt(terminal, value):
    terminal.send(b"\x1bp", b"Prompt")
    terminal.send(b"\x12", b"Raw")
    os.write(terminal.master, b"\x1b[200~" + value.encode() + b"\x1b[201~\r")


if stalled:
    with Terminal("--connect") as terminal:
        terminal.started()
        step("stalled_ready")
        os.write(terminal.master, b"r")
        # Rust acknowledges only after reading the complete unanswered snapshot query.
        assert sys.stdin.readline().strip() == "continue", "held snapshot acknowledgement"
        started = time.monotonic()
        terminal.proc.send_signal(signal.SIGTERM)
        terminal.finish(seconds=2)
        assert time.monotonic() - started < 3, "stalled native observation delayed TUI shutdown"
    step("stalled_restored", wait=False)
elif learned is None:
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.send(b"\x1b2", b"0 registered model owners")
        terminal.send(b"\x1b1", f"Attached Service {service_id}".encode())
        os.write(terminal.master, b"\x11")
        terminal.finish()
    # Auto attachment uses the same original Service and must ignore invalid local YAML.
    with Terminal("--endpoint") as terminal:
        terminal.started()
        terminal.proc.send_signal(signal.SIGTERM)
        terminal.finish()
    step("cold_restored")
else:
    registration = learned["registration"].encode()
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.until(("Quick run with " + learned["alias"]).encode())
        terminal.until(b"registration " + registration)
        running(terminal, registration)
        prompt(terminal, learned["prompt"])
        # A single original terminal message distinguishes this run from prior counters.
        completed = (f'{learned["output_tokens"]} output tokens · '
                     f'{learned["prompt_tokens"]} prompt tokens · {learned["finish"]}')
        terminal.until(completed.encode(), 180)
        # The original two-token response is short enough for the actual response pane.
        # Force a complete repaint before matching it rather than joining stale cells.
        terminal.pending.clear()
        revision = terminal.revision
        terminal.resize(149 if terminal.width == 150 else 150)
        os.kill(terminal.proc.pid, signal.SIGWINCH)
        terminal.until(learned["text"].strip().encode(), after=revision)
        assert "Response" in terminal.screen.text()
        step("completed")

        prompt(terminal, learned["cancel_prompt"])
        step("cancel_submitted")
        # Rust permits quit only after the original scheduler admits this exact run.
        terminal.send(b"\x11", b"Detach this TUI?")
        os.write(terminal.master, b"y")
        terminal.finish(seconds=180)
    step("cancel_restored")

    # A fresh observer sees the original registration after the first TUI quits.
    with Terminal("--connect") as terminal:
        terminal.started()
        terminal.until(("Quick run with " + learned["alias"]).encode())
        running(terminal, registration)
        terminal.send(b"u", b"Retire " + learned["alias"].encode())
        terminal.until(b"registration " + registration)
        terminal.send(b"y", b"Registration " + registration + b" retired", 180)
        step("unloaded")
        terminal.until(b"0 registered model owners")
        os.write(terminal.master, b"\x11")
        terminal.finish()
    step("learned_restored", wait=False)
