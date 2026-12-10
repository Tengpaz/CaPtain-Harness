"""bubblewrap sandbox with Codex's workspace-write semantics.

Root read-only, workspace and /tmp writable, network shared, fresh pid namespace; the
episode's own output directory is hidden behind a tmpfs so command output, logs and audits
written by the host stay invisible to the agent.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


def _chown_tree(path: Path, uid: int, gid: int) -> None:
    """Give one user the workspace recursively, without following symlinks out of it."""
    for root, dirs, files in os.walk(path, followlinks=False):
        os.chown(root, uid, gid)
        for name in dirs + files:
            child = Path(root) / name
            try:
                os.chown(child, uid, gid, follow_symlinks=False)
            except OSError:
                pass


def _prepare_user_sandbox(workspace: Path, hidden_dirs: Sequence[Path], uid: int, gid: int) -> None:
    """A container without bwrap privileges: permissions instead of a mount namespace.

    The workspace belongs to a per-episode uid. Directories the model must not see are root-only; the
    episode/run ancestors are execute-only, so the model can reach its workspace but cannot list its
    siblings. The model runs as that uid, so it cannot read root's files or root's /proc/<pid>/root.
    """
    _chown_tree(workspace, uid, gid)
    workspace.chmod(0o700)
    for hidden in hidden_dirs:
        if not hidden.exists():
            continue
        if hidden in workspace.parents:
            hidden.chmod(0o711)           # traverse to the workspace, but do not list the run
        else:
            hidden.chmod(0o700)           # unreachable to the model's uid


@dataclass(frozen=True)
class Sandbox:
    workspace: Path
    hidden_dirs: tuple[Path, ...] = ()
    writable_dirs: tuple[Path, ...] = (Path("/tmp"),)
    bwrap: str | None = None
    share_net: bool = True
    user_uid: int | None = None
    user_gid: int | None = None
    user_exec_python: str | None = None
    user_exec_script: Path | None = None

    @classmethod
    def detect(cls, workspace: Path, *, hidden_dirs: Sequence[Path] = (), bwrap: str | None = None,
               require: bool = False, user: bool = False, uid: int = 65534, gid: int | None = None) -> "Sandbox":
        workspace = Path(workspace).resolve()
        hidden = tuple(Path(h).resolve() for h in hidden_dirs)
        if user:
            gid = uid if gid is None else gid
            _prepare_user_sandbox(workspace, hidden, uid, gid)
            script = Path(__file__).with_name("user_exec.py").resolve()
            if not script.is_file():
                raise RuntimeError(f"user sandbox helper missing: {script}")
            return cls(workspace=workspace, hidden_dirs=hidden, user_uid=uid, user_gid=gid,
                       user_exec_python=sys.executable, user_exec_script=script)
        binary = bwrap or shutil.which("bwrap")
        if require and not binary:
            raise RuntimeError("bwrap not found; refusing to run without a sandbox")
        return cls(workspace=workspace, hidden_dirs=hidden, bwrap=binary)

    @staticmethod
    def bwrap_isolates(bwrap: str | None = None, timeout_s: float = 30.0) -> bool:
        """Whether bubblewrap can make its sandbox on this machine. A container whose /proc is mounted
        hidepid=invisible, as job containers are, is refused a fresh /proc in a user namespace whatever the job's
        capabilities are; the permission sandbox (``detect(user=True)``) is what a run uses there."""
        binary = bwrap or shutil.which("bwrap")
        if not binary:
            return False
        try:
            done = subprocess.run([binary, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-all", "--share-net",
                                   "--die-with-parent", "--", "/bin/true"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return done.returncode == 0

    @property
    def enabled(self) -> bool:
        return self.bwrap is not None or self.user_uid is not None

    @property
    def kind(self) -> str:
        return "bwrap" if self.bwrap else ("user" if self.user_uid is not None else "none")

    def wrap(self, argv: Sequence[str], *, cwd: Path | None = None) -> list[str]:
        cwd = Path(cwd or self.workspace)
        if self.user_uid is not None and not self.bwrap:
            if not self.user_exec_python or not self.user_exec_script:
                raise RuntimeError("user sandbox has no exec helper")
            return [self.user_exec_python, "-I", "-S", "-B", str(self.user_exec_script),
                    str(self.user_uid), str(self.user_gid), "--", *argv]
        if not self.bwrap:
            return list(argv)
        command = [self.bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
        for directory in self.writable_dirs:
            if directory.exists():
                command += ["--bind", str(directory), str(directory)]
        for hidden in self.hidden_dirs:
            if hidden.exists() and hidden != self.workspace and self.workspace not in hidden.parents:
                command += ["--tmpfs", str(hidden)]
        command += ["--bind", str(self.workspace), str(self.workspace)]
        command += ["--unshare-all"]
        if self.share_net:
            command += ["--share-net"]
        command += ["--die-with-parent", "--chdir", str(cwd), "--", *argv]
        return command


__all__ = ["Sandbox"]
