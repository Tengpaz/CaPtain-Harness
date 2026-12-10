"""Drop to the sandbox's uid and exec the requested program.

Started as root by a job whose container refuses bwrap's fresh /proc mount. The workspace was chowned
to this uid and the run's hidden directories are root-only, so the model's process can write its
workspace but cannot read the episode's host-only files or root's /proc/<pid>/root. This is the
fallback Sandbox.wrap uses when the container runtime does not allow bubblewrap.
"""
from __future__ import annotations

import os
import sys


def main(argv: list[str]) -> int:
    try:
        separator = argv.index("--")
    except ValueError:
        print("user_exec: missing -- before the command", file=sys.stderr)
        return 2
    if separator != 3:
        print("user_exec: usage: user_exec.py UID GID -- COMMAND [ARG...]", file=sys.stderr)
        return 2
    uid, gid = int(argv[1]), int(argv[2])
    command = argv[separator + 1:]
    if not command:
        print("user_exec: empty command", file=sys.stderr)
        return 2
    if os.geteuid() == 0:
        try:
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)
        except OSError as exc:
            print(f"user_exec: cannot drop to {uid}:{gid}: {exc}", file=sys.stderr)
            return 126
    elif os.getuid() != uid or os.getgid() != gid:
        print(f"user_exec: cannot drop to {uid}:{gid} from {os.getuid()}:{os.getgid()}", file=sys.stderr)
        return 2
    os.execvpe(command[0], command, os.environ)
    return 127


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
