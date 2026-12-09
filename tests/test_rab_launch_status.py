"""scripts/rab_launch_status.py: `rab shell` while its job is not there yet, under a terminal of the test's own.

A stand-in for rlaunch prints what the real one prints at its start, then its waiting lines again and again, then, as
a client of a remote terminal does, puts its terminal into raw mode and runs a shell in a terminal of its own; a
stand-in for the platform's tool answers of the worker what a file says."""
import fcntl
import importlib.util
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "scripts" / "rab_launch_status.py"
KEY = "sk-test-secret-0123456789"
JOINED = r"rab: (?:the job is ready after|the job's terminal is joined after)"
THEIRS = r"\|  the launcher: (?:Waiting for the worker to be ready|.*等待中)"          # what the launcher says meanwhile
QUEUED = r"rab: waiting, \d+ s of 30m0s: queued \(no GPU free in the quota group or the pool\)"
STARTING = r"rab: waiting, \d+ s of 30m0s: starting \(pulling the image, starting the container\)"
LAUNCHER = '''#!/usr/bin/env python3
import fcntl, os, pty, select, signal, subprocess, sys, termios, time

sys.stdout.reconfigure(encoding="utf-8")              # its lines are in Chinese too, whatever the machine's locale
signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
key = next((word.partition("=")[2] for index, word in enumerate(sys.argv) if word == "-e"
            for word in [sys.argv[index + 1]] if word.startswith("CAPTAIN_API_KEY=")), "")
colour = lambda level, code: "\\x1b[%dm%s\\x1b[0m" % (code, level)
print(colour("INFO", 36) + "[0000] Checking image...                    image=\\"registry.example/demo/captain-rab:t1\\"", flush=True)
print("公共资源池配额组已按 GPU 档位覆盖 CPU/内存，预检与提交将使用以下规格：", flush=True)
print("  predict-task: GPU=1 CPU=20 memory=220Gi", flush=True)
print("Launching interactive mode...", flush=True)
print("create podgroup queue-name=demo-gpu-pool group-name=ws-1-task-abc", flush=True)
print("当前任务排队策略: 柔性资源优先", flush=True)
print(colour("ERRO", 31) + "[0000] fail to query worker   error=\\"processes.workspace.brainpp.cn "
      "\\\\\\"ws-1-worker-xyz\\\\\\" not found\\" worker=demo/ws-1-worker-xyz", flush=True)
print("INFO[0000] the command, as given: rlaunch -e CAPTAIN_API_KEY=%s -- bash" % key, flush=True)
if "--fail" in sys.argv:
    print(colour("ERRO", 31) + "[1800] the worker was not ready in 30m0s   worker=demo/ws-1-worker-xyz", flush=True)
    sys.exit(int(sys.argv[sys.argv.index("--fail") + 1]))
time.sleep(0.3)
if "--burst" in sys.argv:                            # a stream of lines unlike each other: more than anyone reads at once
    time.sleep(2.5)
    for index, letter in enumerate("abcdefghijklmnopqrst"):
        print("INFO[%04d] a line unlike the others: %s" % (index, letter), flush=True)
    time.sleep(4.5)
ready, started, tick = float(sys.argv[sys.argv.index("--ready") + 1]), time.monotonic(), 0
while time.monotonic() - started < ready:
    tick += 1
    print("INFO[%04d] Waiting for the worker to be ready   worker=demo/ws-1-worker-xyz status=Starting" % tick, flush=True)
    print("等待中，第 %d 秒" % tick, flush=True)
    time.sleep(0.5)
was = termios.tcgetattr(0)
if "--cooked" not in sys.argv:                 # a client of a remote terminal puts its own into raw mode; this does unless told
    raw = list(was)
    raw[1] &= ~termios.OPOST
    raw[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN)
    termios.tcsetattr(0, termios.TCSADRAIN, raw)
master, slave = pty.openpty()
fcntl.ioctl(slave, termios.TIOCSWINSZ, fcntl.ioctl(0, termios.TIOCGWINSZ, b"\\0" * 8))
def born():
    os.setsid()
    fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
job = subprocess.Popen(["bash", "--norc", "-i"], stdin=slave, stdout=slave, stderr=slave, preexec_fn=born, close_fds=True,
                       env=dict(os.environ, PS1="job$ "))
os.close(slave)
sources = [0, master]
while sources:
    readable, _, _ = select.select(sources, [], [])
    if 0 in readable:
        try:
            data = os.read(0, 4096)
        except OSError:
            data = b""
        os.write(master, data) if data else sources.remove(0)
    if master in readable:
        try:
            data = os.read(master, 4096)
        except OSError:
            data = b""
        if not data:
            break
        os.write(1, data)
termios.tcsetattr(0, termios.TCSADRAIN, was)
job.poll() is None and job.wait()
sys.exit(job.returncode or 0)
'''
PLATFORM = r'''#!/bin/sh
# Stands in for the platform's tool: answers of the worker what the state file says.
case "$(cat "$PLATFORM_STATE")" in
  running)  echo '{"kind":"Process","status":{"phase":"Running","readyReplicas":1,"conditions":[{"type":"PodScheduled","status":"True"}]}}' ;;
  starting) echo '{"status":{"phase":"Starting","conditions":[{"type":"PodScheduled","status":"True"}]}}' ;;
  queued)   echo '{"status":{"phase":"Starting","conditions":[{"type":"PodScheduled","status":"False","reason":"Unschedulable"}]}}' ;;
  *)        exit 1 ;;
esac
'''
# What the launcher prints while its worker is not there, as the platform's manual has them, and what is said of each.
WAITING = (
    (b'ERRO[0000] fail to query worker   error="processes.workspace.brainpp.cn \\"ws-xxxx-worker-xxxx\\" not found" worker=demo/ws-xxxx-worker-xxxx',
     b"not a failure"),
    (b"INFO[0000] create podgroup queue-name=demo-demo-gpu-pool group-name=ws-xxxx-task-xxxx", b"in the queue of the quota group named first"),
    (b"INFO[0000] Launching interactive mode...", b"joined to the job's shell"),
    ("INFO[0000] 公共资源池配额组已按 GPU 档位覆盖 CPU/内存，预检与提交将使用以下规格：".encode(), b"not those asked for"),
    (b'INFO[0001] Worker pending: admission webhook "quota-manager-webserver.kubebrain.brainpp.cn" denied the request: pod[name:ws-xxxx-worker-xxxx]'
     b', namespace:xxxx-xxxx] does not pass quotaCheck with err: insufficient group quota: GPU: 20/5', b"quota is used up"),
    (b'INFO[0001] Worker pending: admission webhook "quota-manager-webserver.kubebrain.brainpp.cn" denied the request: user[xxxx] has no right to'
     b' operate[use] the resource[quotagroups]', b"not a member of that quota group"),
    (b"INFO[0001] No machine is available for your task right now\xef\xbc\x8cyou can use `rlaunch [--cpu|gpu|memory={$count}] --predict-only`"
     b" to check whether your task can be scheduled", b"no node has what the job asks for"),
    (b"INFO[0001] Worker has been created, waiting for mounting nfs server", b"the job has its node"),
    (b"INFO[0002] Worker pending, retry later.", b"asks the platform again"),
    (b"INFO[0002] Worker pending: Created container xxxx", b"could not start its container"),
    (b"INFO[0002] worker job FAILED: mount nfs for worker: context deadline exceeded", b"could not start its container"),
    (b"INFO[0002] worker has been preempted", b"stopped to free its node"),
    (b'INFO[0002] worker xxxx Failed agent=xxxx message="user command: exit status 1" reason=OOMKilled', b"more memory than it was given"),
    (b"INFO[0002] query worker: Unauthorized", b"the platform itself is slow or failing"),
)


def load():
    spec = importlib.util.spec_from_file_location("rab_launch_status", STATUS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return str(path)


class Terminal:
    """A pseudo-terminal a command is given for its own, as a person's terminal is, read as a terminal reads, without
    stopping: what the command wrote to it is in `out`."""

    def __init__(self, command, env, columns=100):
        self.master, self.slave = pty.openpty()
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, columns, 0, 0))
        self.process = subprocess.Popen(command, stdin=self.slave, stdout=self.slave, stderr=self.slave, env=env,
                                        start_new_session=True)
        self.out = bytearray()
        self.flags = None
        self.reader = threading.Thread(target=self.drain, daemon=True)
        self.reader.start()

    def drain(self):
        while True:
            readable, _, _ = select.select([self.master], [], [], 0.1)
            if not readable:
                continue
            try:
                data = os.read(self.master, 1 << 16)
            except OSError:
                return                                      # Linux: every writer of the terminal is gone
            if not data:
                return
            self.out += data

    def until(self, pattern, seconds=15):
        pattern = pattern if isinstance(pattern, bytes) else pattern.encode()      # in what the terminal got
        end = time.monotonic() + seconds
        while time.monotonic() < end and not re.search(pattern, self.out):
            time.sleep(0.05)
        return bool(re.search(pattern, self.out))

    def send(self, text):
        os.write(self.master, text.encode())

    def end(self, seconds=15):
        """The command's exit status, once the terminal has been read to its end and closed."""
        code = self.process.wait(timeout=seconds)
        time.sleep(0.3)
        self.flags = termios.tcgetattr(self.slave)[3]       # as the command left the terminal
        os.close(self.slave)
        self.reader.join(5)
        return code

    def cooked_again(self):
        return bool(self.flags & (termios.ICANON | termios.ECHO))

    def text(self):
        return self.out.decode("utf-8", "replace")


def shown(text):
    """What a person would have read on the terminal: the line that is drawn again in place is gone, as it was overwritten."""
    return re.sub(r"\r\x1b\[Krab: (?:waiting, |the job is ready|the job's terminal is joined|stopped waiting|the launcher ended)[^\r\n]*", "", text)


def stand_ins(tmp_path):
    """The platform's tool and the launcher as stand-ins, and the environment that names them."""
    state = tmp_path / "state"
    state.write_text("queued")
    tool = Path(executable(tmp_path / "bin" / "brainctl", PLATFORM))
    launcher = executable(tmp_path / "launch.py", LAUNCHER)
    return state, launcher, dict(os.environ, PLATFORM_STATE=str(state), PATH=str(tool.parent) + os.pathsep + os.environ["PATH"])


def relay(launcher, env, *arguments, columns=100):
    return Terminal([sys.executable, str(STATUS), "--wait", "30m0s", "--", sys.executable, launcher, *arguments,
                     "-e", "CAPTAIN_API_KEY=" + KEY], env, columns)


def test_the_launcher_once_and_one_line_of_where_the_job_is_then_the_terminal_of_the_jobs(tmp_path):
    state, launcher, env = stand_ins(tmp_path)
    terminal = relay(launcher, env, "--ready", "12", columns=200)      # wide: the line's last part, the launcher's, is read
    try:
        assert terminal.until(QUEUED), terminal.text()
        assert terminal.until(THEIRS), terminal.text()
        state.write_text("starting")
        assert terminal.until(STARTING), terminal.text()
    finally:
        state.write_text("running")
    try:
        assert terminal.until(r"job\$ ", seconds=25), terminal.text()         # its launcher in raw mode: joined at once
        terminal.send("echo hello-from-the-job; stty size\n")
        assert terminal.until(r"hello-from-the-job") and terminal.until(r"30 200"), terminal.text()
        terminal.send("exit 7\n")
        assert terminal.end() == 7
    finally:
        terminal.process.kill()
    text = terminal.text()
    assert re.search(JOINED, text)
    read = shown(text[:re.search(JOINED, text).start()])
    assert terminal.cooked_again()
    assert read.count("Waiting for the worker to be ready") == 1 and read.count("等待中") == 1     # said every half a second
    assert read.count("Launching interactive mode...") == 1 and "Checking image..." in read
    assert read.count("that line is the platform asked about the worker in the moment it was being made: not a failure") == 1
    assert read.count("rab: the job is in the queue of the quota group named first") == 1
    gloss = read.index("rab: of a public GPU pool's quota group a job's CPUs and memory are those of its GPU tier")
    assert read.index("predict-task: GPU=1") < gloss < read.index("Launching interactive mode...")      # under the block it explains
    assert "CAPTAIN_API_KEY=<not shown>" in text and KEY not in text
    assert "|  the launcher: the command, as given: rlaunch -e CAPTAIN_API_KEY=<not shown> -- bash" in text     # in the line drawn in place too


def test_the_platform_saying_the_worker_is_ready_joins_the_terminal_too(tmp_path):
    """Of a launcher that does not put its terminal into raw mode when it connects, the platform's word is what joins."""
    state, launcher, env = stand_ins(tmp_path)
    state.write_text("running")
    terminal = relay(launcher, env, "--ready", "2", "--cooked")
    try:
        assert terminal.until(r"the job is ready after .+: its shell follows", seconds=20), terminal.text()
        terminal.send("echo from-the-job\n")
        assert terminal.until(r"from-the-job\r?\n"), terminal.text()
        terminal.send("exit 3\n")
        assert terminal.end() == 3
    finally:
        terminal.process.kill()
    text = terminal.text()
    assert terminal.cooked_again() and shown(text[:re.search(JOINED, text).start()]).count("Waiting for the worker to be ready") == 1
    assert shown(text).count("Waiting for the worker to be ready") > 2                    # from there the launcher's lines pass as they come


def test_a_launcher_that_ends_before_its_worker_is_there_has_its_last_line_said(tmp_path):
    state, launcher, env = stand_ins(tmp_path)
    terminal = relay(launcher, env, "--fail", "3")
    try:
        assert terminal.end() == 3
    finally:
        terminal.process.kill()
    text = terminal.text()
    assert "rab: the launcher ended before the job was there, with 3. Its last line: the worker was not ready in 30m0s" in text
    assert KEY not in text and terminal.cooked_again()


def test_lines_that_come_unlike_each_other_faster_than_anyone_reads_are_folded(tmp_path):
    state, launcher, env = stand_ins(tmp_path)
    terminal = relay(launcher, env, "--ready", "600", "--burst", columns=200)
    try:
        assert terminal.until(r"\(\+\d+ lines? of the launcher.s folded\)"), terminal.text()
        assert terminal.until(r"\d+ lines? of the launcher.s came faster than they could be read one by one; the last of them:\r\n"
                              r"\r\x1b\[KINFO\[0019\] a line unlike the others: t", seconds=20), terminal.text()
        assert terminal.until(THEIRS, seconds=20), terminal.text()
        terminal.send("\x03")
        assert terminal.end() == 130, terminal.text()
    finally:
        terminal.process.kill()
    read = shown(terminal.text())
    folded = int(re.search(r"rab: (\d+) lines of the launcher's came faster", read).group(1))
    assert folded >= 10 and read.count("a line unlike the others") == 21 - folded          # the rest where they came, the last of them after
    assert "rab: stopped waiting for the job (Ctrl-C); the launcher was ended" in terminal.text() and terminal.cooked_again()


def test_ctrl_c_while_the_job_is_waited_for_ends_the_launcher(tmp_path):
    state, launcher, env = stand_ins(tmp_path)
    terminal = relay(launcher, env, "--ready", "600")
    try:
        assert terminal.until(r"rab: waiting, "), terminal.text()
        terminal.send("\x03")
        assert terminal.end() == 130, terminal.text()
    finally:
        terminal.process.kill()
    assert "rab: stopped waiting for the job (Ctrl-C); the launcher was ended" in terminal.text() and terminal.cooked_again()


def test_what_the_launcher_is_given_under_a_key_is_never_printed_and_lines_are_one_by_their_shape():
    status = load()
    given = ["rlaunch", "-e", "CAPTAIN_API_KEY=abc", "--env=GIT_TOKEN=tok", "-e", "OMNI_KIT_ACCEPT_EULA=YES", "--", "bash"]
    assert status.secrets(given) == [b"abc", b"tok"]
    assert status.shape(b"\x1b[36mINFO\x1b[0m[0012] asked 5 of 9") == status.shape(b"INFO[1800] asked 3 of 4")
    assert status.shape(b"INFO[1] Pulling 45%") != status.shape(b"INFO[1] Pulled")
    assert status.words(b"\x1b[31mERRO\x1b[0m[0000] fail to query worker      worker=demo/w1 ") == b"fail to query worker worker=demo/w1"
    assert status.may_be_status(b"IN") and status.may_be_status(b"\x1b[3") and status.may_be_status(b"\x1b[36mINF")
    assert not status.may_be_status(b"/opt/captain # ") and not status.may_be_status(b"\x1b[?2004h")
    assert status.cut("abc", 3) == "abc" and status.cut("abcdef", 5) == "ab..." and status.cut("abcdef", 2) == "..."
    assert status.cut("rab: 等待中，第 1 秒", 20) == "rab: 等待中，第 1 秒" and status.cut("rab: 等待中，第 1 秒", 19) == "rab: 等待中，第 ..."


def test_what_the_platform_says_of_the_worker_and_what_the_line_says_of_it(tmp_path, monkeypatch):
    status = load()
    state, _, env = stand_ins(tmp_path)
    monkeypatch.setenv("PATH", env["PATH"])
    monkeypatch.setenv("PLATFORM_STATE", str(state))
    for written, asked in (("queued", {"ready": False, "placed": False}), ("starting", {"ready": False, "placed": True}),
                           ("running", {"ready": True, "placed": True})):
        state.write_text(written)
        assert status.ask("demo", "ws-1-worker-xyz") == asked
    state.write_text("gone")
    assert status.ask("demo", "ws-1-worker-xyz") is None
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert status.ask("demo", "ws-1-worker-xyz") is None
    wait = status.Wait.__new__(status.Wait)                                    # said of, without its thread
    wait.started, wait.limit, wait.worker, wait.namespace, wait.reading, wait.at_hand = time.monotonic(), "30m0s", None, None, None, True
    line = lambda: re.sub(r"\d+", "#", wait.said())
    assert "waiting, # s of #m#s: the launcher has not named the job yet" in line()
    wait.worker, wait.namespace = "ws-1-worker-xyz", "demo"
    assert "the platform has not answered of it yet" in line()
    wait.at_hand = False
    assert "no brainctl on this machine" in line()
    wait.at_hand = True
    wait.reading = {"ready": False, "placed": False}
    assert "queued (no GPU free in the quota group or the pool)" in line()
    wait.reading = {"ready": False, "placed": True}
    assert "starting (pulling the image, starting the container)" in line()
    wait.reading = {"ready": True, "placed": True}
    assert re.fullmatch(r"rab: the job is ready after # s: its shell follows", line())


def test_what_is_said_of_the_launchers_lines_while_it_waits():
    status = load()
    for line, said in WAITING:
        found = [gloss for known, gloss in status.EXPLAINED if known.search(line)]
        assert found and all(gloss.startswith(b"rab: ") for gloss in found), line
        assert any(said in gloss for gloss in found), (line, found)
    for line in (b"INFO[0002] Worker pending: Unknown Reason", b"INFO[0000] Checking image...", b"/opt/captain # "):
        assert not any(known.search(line) for known, _ in status.EXPLAINED), line


def test_without_a_terminal_of_its_own_the_command_runs_as_it_is():
    asked = subprocess.run([sys.executable, str(STATUS), "--wait", "1s", "--", "sh", "-c", "echo plain; exit 5"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert (asked.returncode, asked.stdout.strip()) == (5, "plain")
    asked = subprocess.run([sys.executable, str(STATUS), "--wait"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert asked.returncode == 2 and "usage:" in asked.stdout
