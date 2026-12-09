#!/usr/bin/env python3
"""`rab shell` while its job is not there yet: the launcher's lines once each and one line of where the job is, then
the job's terminal as it is.

    python3 scripts/rab_launch_status.py [--wait <how long the launcher waits>] -- <the launcher and what it is given>

rlaunch, given a terminal, waits in the queue as long as it is told to and prints what it asks of the platform and
what it learns of the worker meanwhile, line after line, the same lines again as it asks again; once the worker is
ready it joins that terminal to the worker's. This runs the command under a terminal of its own and, until the worker
is there, prints each line of the launcher once, be it said again or not (lines that differ in their digits alone are
one line), and above a line of its own that is drawn again in place: how long the job has been waited for, where it is —
queued, starting, ready —, read of the platform by the name of the worker, which the launcher's own lines carry
(`worker=<namespace>/<name>`), and the launcher's last line, that the latest of its repeated lines is the one seen.
Lines of the launcher whose meaning is not in them are followed by a line of this one's that says it. Lines unlike
each other are printed ten at once at most, then one every five seconds while they keep coming; the others are
counted in the line, and the last of them is said once they have stopped. When the platform says the worker is ready,
or when the command puts its terminal into raw mode as a client of a remote terminal does once it is connected,
everything passes unchanged, as it would without this. A command that ends before its worker is there has its last
line said. The values the command is given under names that hold a key, a token or a password (`-e CAPTAIN_API_KEY=…`)
are never printed, whatever the launcher says of them. Without a terminal of its own, the command is run as it is.
Ctrl-C while the job is waited for ends the launcher; Ctrl-L draws the line again."""
from __future__ import annotations

import collections
import errno
import fcntl
import json
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
import termios
import threading
import time
import unicodedata

LEVELS = (b"INFO", b"WARN", b"ERRO", b"DEBU", b"TRAC", b"FATA", b"PANI")
COLOUR = rb"\x1b\[[0-9;]*m"
STATUS = re.compile(rb"^(?:" + COLOUR + rb")?(?:" + b"|".join(LEVELS) + rb")(?:\x1b\[0m)?\[[0-9:]+\]")
ESCAPE = re.compile(rb"\x1b\[[0-9;]*[A-Za-z]")
NAMED = re.compile(rb"\bworker=([A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*)")
SECRET = re.compile(r"^[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*=(.+)$", re.S)
# What a line of the launcher's means, said once under it: from the platform's manual (H 集群使用指引, rlaunch:
# 看懂报错信息) and from what the launcher prints.
EXPLAINED = (
    (re.compile(rb"fail to query worker.*not found"),
     b"rab: that line is the platform asked about the worker in the moment it was being made: not a failure"),
    (re.compile(rb"create podgroup "),
     b"rab: the job is in the queue of the quota group named first; the second name is the job's own at the platform"),
    (re.compile(rb"Launching interactive mode"),
     b"rab: this terminal is joined to the job's shell once the job is there"),
    (re.compile(rb"GPU \xe6\xa1\xa3\xe4\xbd\x8d"),              # 公共资源池配额组已按 GPU 档位覆盖 CPU/内存
     b"rab: of a public GPU pool's quota group a job's CPUs and memory are those of its GPU tier, the lines under that one, not those asked for"),
    (re.compile(rb"fail to pass (project )?quota check|insufficient (group|user|project) quota|does not pass quotaCheck"),
     b"rab: the quota group's quota is used up: the job waits until some of it is given back"),
    (re.compile(rb"has no right to operate\[use\] the resource\[quotagroups\]"),
     b"rab: this account is not a member of that quota group: the job will not start there"),
    (re.compile(rb"No machine is available"),
     b"rab: no node has what the job asks for, a GPU with its CPUs and memory, at the moment: it waits in the queue"),
    (re.compile(rb"Worker has been (scheduled|created)"),
     b"rab: the job has its node; its container is being made there, the image pulled and the volumes mounted"),
    (re.compile(rb"Worker pending(, retry later|\.\.\.)"),
     b"rab: the job is not there yet; the launcher asks the platform again a moment later"),
    (re.compile(rb"Worker pending: (Created container|Failed to create pod sandbox|unable to ensure pod container)|mount nfs for worker|GetPreferredAllocation"),
     b"rab: the node the job was given could not start its container: the platform's trouble, which usually clears by itself; if it stays, the support"),
    (re.compile(rb"worker has been preempted"),
     b"rab: the job was stopped to free its node for another task: it is to be started again"),
    (re.compile(rb"reason=OOMKilled"),
     b"rab: the job used more memory than it was given and was stopped for it: it is to be given more"),
    (re.compile(rb"query worker: Unauthorized|must be logged in|transport is closing|etcdserver: request timeout|unable to handle the request"),
     b"rab: the platform itself is slow or failing for a moment, not this job"),
)
ASKED = 5.0            # seconds between two readings of the worker
FLOW = (10, 5.0)       # of the launcher's lines unlike any printed before: the most printed at once, and the seconds between two more
QUIET = 2.0            # seconds without such a line folded: they have stopped coming, and the last of them is said
PAUSE = 0.5            # seconds without a line of the launcher's: the block of them that is said of is taken as ended
SHAPES = 500           # of the lines the launcher may print, each remembered by its shape


def secrets(command: list[str]) -> list[bytes]:
    """The values the command is given under names that hold a key, a token or a password: never printed."""
    given = []
    for index, word in enumerate(command):
        pair = word.partition("=")[2] if word.startswith("--env=") else \
            command[index + 1] if word in ("-e", "--env") and index + 1 < len(command) else ""
        found = SECRET.match(pair)
        if found:
            given.append(found.group(1).encode())
    return given


def spell(seconds: float) -> str:
    seconds = int(seconds)
    return "%d m %02d s" % divmod(seconds, 60) if seconds >= 60 else "%d s" % seconds


def cut(text: str, cells: int) -> str:
    """A line for a terminal `cells` cells wide: whole where it fits, else cut before the character that would not,
    by whole characters, with three dots said of the rest."""
    widths = [wide(char) for char in text]
    if sum(widths) <= cells:
        return text
    at = 0
    while at < len(text) and sum(widths[:at + 1]) <= cells - 3:
        at += 1
    return text[:at] + "..."


def wide(char: str) -> int:
    """How many cells a character takes on a terminal."""
    return 0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in "WF" else 1


def shape(line: bytes) -> bytes:
    """What a line of the launcher is apart from its digits and its colours: what makes it one line said again."""
    return re.sub(rb"[0-9]+", b"#", ESCAPE.sub(b"", STATUS.sub(b"", line, count=1)))


def words(line: bytes) -> bytes:
    """A line of the launcher as a person reads it: without its colours, its stamp and its padding."""
    return re.sub(rb"\s+", b" ", ESCAPE.sub(b"", STATUS.sub(b"", line, count=1))).strip()


def may_be_status(start: bytes) -> bool:
    """Whether a line that has no end yet may still begin with a status stamp."""
    colour = re.match(COLOUR, start)
    if start.startswith(b"\x1b") and not colour:
        return re.match(rb"\x1b\[[0-9;]*\Z", start) is not None     # the colour code is not whole yet
    head = (start[colour.end():] if colour else start)[:4]
    return head in LEVELS or any(level.startswith(head) for level in LEVELS)


def ask(namespace: str, worker: str) -> dict | None:
    """The platform's reading of a worker: whether it has a node and whether it is ready. None where it is not answered."""
    try:
        asked = subprocess.run(["brainctl", "get", "processes.workspace.brainpp.cn", worker, "-n", namespace, "-o", "json"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        found = json.loads(asked.stdout) if asked.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not isinstance(found, dict):
        return None
    if found.get("kind") == "List":
        found = (found.get("items") or [{}])[0]
    status = found.get("status") or {}
    conditions = [condition for condition in (status.get("conditions") or []) if isinstance(condition, dict)]
    truth = lambda kind: any(condition.get("type") == kind and condition.get("status") == "True" for condition in conditions)
    placed = next((condition for condition in conditions if condition.get("type") == "PodScheduled"), {})
    return {"ready": status.get("phase") == "Running" or status.get("readyReplicas") == 1 or truth("Ready") or truth("Available"),
            "placed": placed.get("status") in (None, "True")}


class Wait:
    """What is known of the job while the launcher waits for it: its name once the launcher has said it, and the
    platform's reading of it, asked for in a thread of its own."""

    def __init__(self, limit: str) -> None:
        self.started, self.limit = time.monotonic(), limit
        self.worker = self.namespace = None
        self.reading = None
        self.at_hand = shutil.which("brainctl") is not None     # the platform's tool that reads of the worker: without it, the job is not read of
        self.named_now = threading.Event()      # set once the launcher has named the worker: read at once, not a cycle later
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def named(self, namespace: bytes, worker: bytes) -> None:
        if self.worker is None:
            self.namespace, self.worker = namespace.decode(), worker.decode()
            self.named_now.set()

    def watch(self) -> None:
        while not self.stopped.is_set():
            if self.worker is None:
                self.named_now.wait(ASKED)
                self.named_now.clear()
                continue
            reading = ask(self.namespace, self.worker)
            if reading:
                self.reading = reading
                if reading["ready"]:
                    return
            self.stopped.wait(ASKED)

    def said(self) -> str:
        """The one line, but for the launcher's last word: how long, and where the job is."""
        passed = spell(time.monotonic() - self.started)
        if self.reading and self.reading["ready"]:
            return "rab: the job is ready after %s: its shell follows" % passed
        where = "the launcher has not named the job yet" if self.worker is None else \
            "where the job is is not read here: no brainctl on this machine" if not self.at_hand else \
            "the platform has not answered of it yet" if self.reading is None else \
            "queued (no GPU free in the quota group or the pool)" if not self.reading["placed"] else \
            "starting (pulling the image, starting the container)"
        return "rab: waiting, %s of %s: %s" % (passed, self.limit, where)


class View:
    """What goes to the terminal while the launcher waits: each of its lines once, a line of this one's under a line
    that says where the job is and is drawn again in place."""

    def __init__(self, out: int, wait: Wait, given: list[bytes]) -> None:
        self.out, self.wait, self.given = out, wait, given
        self.rest = b""                 # the beginning of a line that has no end yet
        self.opened = False             # ... that does not begin with a status stamp: it is printed as it comes
        self.seen = collections.OrderedDict()         # the shapes of the lines printed, and how many times each came again
        self.last = None                # the launcher's last line, without what it was given under a key: in the line of this one's
        self.drawn = None               # the line drawn last, and when
        self.owed, self.paid = float(FLOW[0]), time.monotonic()      # of the lines unlike each other: what may still be printed, and when it was last counted
        self.folded = None              # such lines folded: how many, the last of them, and when it came
        self.pending = None             # what is said of the launcher's lines printed last, and when the first of them came: said under their block
        self.passes = False             # the job's terminal is joined: everything goes to the terminal as it comes

    def quiet(self, data: bytes) -> bytes:
        for secret in self.given:
            data = data.replace(secret, b"<not shown>")
        return data

    def said(self) -> str:
        text = self.wait.said()
        if self.last:
            text += "  |  the launcher: " + self.last.decode("utf-8", "replace")
        if self.folded:
            text += "  (+%d line%s of the launcher's folded)" % (self.folded[0], "" if self.folded[0] == 1 else "s")
        return text

    def draw(self) -> None:
        now = time.monotonic()
        self.explain(True if self.folded else False)
        if self.folded and now - self.folded[2] > QUIET:       # they have stopped coming: the last of them is said once, with the count
            count, held, _ = self.folded
            self.folded = None
            if count > 1:
                self.show(b"rab: %d lines of the launcher's came faster than they could be read one by one; the last of them:" % count)
            self.show(held)
            return
        text = self.said()
        if self.drawn and self.drawn[0] == text and now - self.drawn[1] < 0.5:
            return
        try:
            columns = os.get_terminal_size(self.out).columns
        except OSError:
            columns = 80
        os.write(self.out, b"\r\x1b[K" + cut(text, columns - 1).encode())
        self.drawn = (text, now)

    def show(self, line: bytes) -> None:
        os.write(self.out, b"\r\x1b[K" + self.quiet(line) + b"\r\n")
        self.drawn = None

    def close(self, by_the_platform: bool) -> None:
        """The job's terminal is joined: the line's last word is said, and from here everything passes as it comes."""
        self.explain(True)
        self.passes = True
        text = self.wait.said() if by_the_platform else \
            "rab: the job's terminal is joined after %s" % spell(time.monotonic() - self.wait.started)
        write(self.out, b"\r\x1b[K" + text.encode() + b"\r\n")

    def once(self, line: bytes) -> None:
        kind = shape(line)
        if kind in self.seen:
            self.seen[kind] += 1
            self.seen.move_to_end(kind)
            return
        self.seen[kind] = 1
        if len(self.seen) > SHAPES:
            self.seen.popitem(last=False)
        now = time.monotonic()
        self.owed = min(FLOW[0], self.owed + (now - self.paid) / FLOW[1])
        self.paid = now
        if self.owed < 1:
            self.folded = (self.folded[0] + 1 if self.folded else 1, line, now)
            return
        self.owed -= 1
        self.show(line)
        said = [gloss for known, gloss in EXPLAINED if known.search(line)]
        if said:
            self.pending = (self.pending[0] if self.pending else time.monotonic(),
                            (self.pending[1] if self.pending else []) + said)

    def explain(self, now: bool) -> None:
        """What is said of the launcher's lines printed last, under their block — a line and those indented under it —:
        before the next line that is not indented, or once the launcher has said nothing for a moment."""
        if self.pending and (now or time.monotonic() - self.pending[0] >= PAUSE):
            for gloss in self.pending[1]:
                self.show(gloss)
            self.pending = None

    def feed(self, data: bytes) -> None:
        self.rest += data
        while True:
            ends = [at for at in (self.rest.find(b"\n"), self.rest.find(b"\r")) if at >= 0]
            if not ends:
                break
            end = min(ends)
            piece, self.rest = self.rest[:end], self.rest[end + 1:]
            if self.opened:
                self.show(piece)
            else:
                self.one(piece)
            self.opened = False
        if self.rest and (self.opened or not may_be_status(self.rest)):
            self.show(self.rest)
            self.rest, self.opened = b"", True

    def one(self, line: bytes) -> None:
        if not line:
            return
        self.explain(not line[:1].isspace())
        named = NAMED.search(line)
        if named:
            self.wait.named(*named.groups())
        self.last = words(self.quiet(line))
        self.once(line)


def joined(master: int) -> bool:
    """Whether the command has put its terminal into raw mode, as a client of a remote terminal does once it is
    connected: that the line discipline of the terminal it was given no longer cooks."""
    try:
        return not termios.tcgetattr(master)[3] & termios.ICANON
    except termios.error:
        return False


def write(out: int, data: bytes) -> None:
    while data:
        data = data[os.write(out, data):]


def run(command: list[str], limit: str) -> int:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, fcntl.ioctl(1, termios.TIOCGWINSZ, b"\0" * 8))
    termios.tcsetattr(slave, termios.TCSANOW, termios.tcgetattr(1))       # the launcher starts from the terminal's own settings

    def born() -> None:               # in the child: a session of its own, whose controlling terminal is the new one
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
    child = subprocess.Popen(command, stdin=slave, stdout=slave, stderr=slave, preexec_fn=born, close_fds=True)
    os.close(slave)
    already = joined(master)          # a terminal raw already, another relay's: nothing to read of the change
    wait = Wait(limit)
    view = View(1, wait, secrets(command))

    was = termios.tcgetattr(1)
    raw = list(was)
    raw[0] &= ~(termios.IGNBRK | termios.BRKINT | termios.PARMRK | termios.ISTRIP | termios.INLCR | termios.IGNCR | termios.ICRNL | termios.IXON)
    raw[1] &= ~termios.OPOST
    raw[2] = (was[2] & ~(termios.CSIZE | termios.PARENB)) | termios.CS8
    raw[3] &= ~(termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN)
    raw[6][termios.VMIN], raw[6][termios.VTIME] = 1, 0
    termios.tcsetattr(1, termios.TCSADRAIN, raw)
    leaving = []                      # a signal this process was given: the command is given it too, and this one follows it out
    stopped = False                   # Ctrl-C, while the job was waited for

    def resized(*_: object) -> None:
        fcntl.ioctl(master, termios.TIOCSWINSZ, fcntl.ioctl(1, termios.TIOCGWINSZ, b"\0" * 8))

    def forwarded(number: int, *_: object) -> None:
        leaving.append(number)
        child.send_signal(number)
        threading.Timer(5, child.kill).start()
    for number, handler in ((signal.SIGWINCH, resized), (signal.SIGTERM, forwarded), (signal.SIGHUP, forwarded)):
        signal.signal(number, handler)

    sources = [0, master]
    view.draw()
    try:
        while True:
            if not view.passes and wait.reading and wait.reading["ready"]:
                view.close(True)                             # said by the platform: ready, after how long
            elif not view.passes and not already and joined(master):
                view.close(False)                            # said by the command, which joined its terminal to the job's
            readable, _, _ = select.select(sources, [], [], None if view.passes else 1.0)
            if not view.passes:
                view.draw()                                   # as it is due: for how long, and where the job is
            if master in readable:
                try:
                    data = os.read(master, 1 << 16)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    data = b""
                if not data:
                    break
                if view.passes:
                    write(1, data)
                else:
                    view.feed(data)
            if 0 in readable:
                data = os.read(0, 4096)
                if not data:
                    sources.remove(0)                         # no terminal to read from any more: the job's end is waited for
                elif not view.passes and b"\x03" in data:
                    stopped = True
                    child.send_signal(signal.SIGINT)          # the launcher gives the job up, as Ctrl-C has it do
                elif not view.passes and data.strip(b"\x0c") == b"":
                    view.drawn = None
                    view.draw()                               # Ctrl-L: the line again
                else:
                    write(master, data)
            if leaving and child.poll() is not None:
                break
    finally:
        wait.stopped.set()
        termios.tcsetattr(1, termios.TCSADRAIN, was)
        if not view.passes:
            write(1, b"\r\x1b[K")
        if child.poll() is None and not leaving and not stopped:
            child.send_signal(signal.SIGHUP)                  # this one ends for another reason: the command is not left behind
    if child.poll() is None:
        child.wait()
    if not view.passes:
        view.explain(True)
        if stopped:
            write(1, b"rab: stopped waiting for the job (Ctrl-C); the launcher was ended\r\n")
        elif child.returncode:
            last = view.last[:100] + (b"..." if view.last and len(view.last) > 100 else b"") if view.last else b""
            write(1, b"rab: the launcher ended before the job was there, with " + str(child.returncode).encode() + b"." +
                  (b" Its last line: " + view.quiet(last) if last else b"") + b"\r\n")
    if leaving:
        return 128 + leaving[0]
    return 128 - child.returncode if child.returncode < 0 else child.returncode


def main(argv: list[str]) -> int:
    limit, args = "30m0s", argv[1:]
    if args[:1] == ["--wait"] and len(args) > 1:
        limit, args = args[1], args[2:]
    if len(args) < 2 or args[0] != "--":
        print("usage: rab_launch_status.py [--wait <how long the launcher waits>] -- <the launcher and what it is given>", file=sys.stderr)
        return 2
    command = args[1:]
    if not (os.isatty(0) and os.isatty(1)):       # no terminal of its own to keep: the command's own, as it is
        os.execvp(command[0], command)
    return run(command, limit)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
