#!/usr/bin/env python3
"""A model's large files from the Hugging Face Hub, fetched so that its own CLI only has to verify them.

The Hub's CLI (huggingface_hub 2.5) downloads a file into a temporary file of its own for as long as its process
lives: where the process ends before the file does (a network where a transfer stands still, the Hub answering 429 to
the laboratory's shared address, a machine that goes away) what it fetched is lost, and the next start begins that file
again. A model of tens of gigabytes does not finish on such a network. This reads what the Hub lists for a repository
(the size and the sha256 of every file that has them, its LFS files), fetches those files, one connection at a time,
starting a connection again where one stands still (from what it has) and waiting as long as the Hub asks where it
answers 429, and leaves each where `hf download --local-dir` puts it. That CLI then finds the file, checks its sha256
against the Hub's and writes its own record: nothing is taken on trust here. The small files that have no sha256 are
the CLI's.

    <python 3> -I scripts/rab_hub.py <repo id> <revision or -> <directory>

`-` is the repository's default branch. Exits 0 when every large file is in the directory, 1 when one is not after 200
connections to it. HF_ENDPOINT is read as the Hub's own CLI reads it. No token is read: scripts/models/ names no
repository that needs one, and one that did would be the CLI's, with HF_TOKEN."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CONNECTIONS = 200
CHUNK = 1 << 20
AGAIN = (OSError, urllib.error.URLError, ValueError, http.client.HTTPException)
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class Redirects(urllib.request.HTTPRedirectHandler):
    def http_error_308(self, req, fp, code, msg, headers):
        return self.http_error_302(req, fp, 302, msg, headers)      # Python 3.10 neither follows a 308 itself nor lets one through
OPENER = urllib.request.build_opener(Redirects)                        # redirect_request: a mirror named by HF_ENDPOINT answers with one


def again(error: BaseException, wait: int) -> int:
    """Sleep after a failed connection, as the Hub asks where it says 429; the wait to use next time."""
    if isinstance(error, urllib.error.HTTPError) and error.code == 429:
        try:
            asked = int(error.headers.get("Retry-After") or 1)
        except ValueError:
            asked = 1
        time.sleep(max(wait, asked))                          # the Hub limits the laboratory's shared address
        return min(wait * 2, 120)
    time.sleep(5)
    return wait


def ask(url: str) -> tuple[bytes, str | None]:
    """(the body, the Link header): a connection again where one fails."""
    wait = 2
    for _ in range(CONNECTIONS):
        try:
            with OPENER.open(urllib.request.Request(url, headers={"User-Agent": "CaPtain-Harness"}), timeout=60) as source:
                return source.read(), source.headers.get("Link")
        except AGAIN as error:
            print("%s: %s; again" % (url, error), flush=True)
            wait = again(error, wait)
    raise SystemExit("%s: not answered in %d connections" % (url, CONNECTIONS))


def next_page(link: str | None) -> str | None:
    for part in (link or "").split(","):
        address, _, rel = part.partition(";")
        if 'rel="next"' in rel:
            return address.split("<", 1)[1].split(">", 1)[0]
    return None


def listing(root: str, repo: str, revision: str) -> tuple[str, list[tuple[str, str, int]]]:
    """(the commit the revision names, its large files as (path, sha256, bytes)): the Hub's API, as its CLI reads it."""
    base = root + "/api/models/" + urllib.parse.quote(repo, safe="/")
    commit = json.loads(ask(base if revision == "-" else base + "/revision/" + urllib.parse.quote(revision, safe=""))[0])["sha"]
    files, page = [], base + "/tree/" + commit + "?recursive=true"
    while page:
        entries, link = ask(page)
        files += [(entry["path"], entry["lfs"]["oid"], entry["lfs"]["size"])
                  for entry in json.loads(entries) if entry.get("type") == "file" and entry.get("lfs")]
        page = next_page(link)
    return commit, files


def digest_of(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(url: str, directory: Path, name: str, digest: str, size: int) -> bool:
    """One file into the directory: `<name>.urlpart` grows by connections that start again where one stands still, and
    is renamed to `<name>` when it has the size and the sha256 the Hub lists. False where it was there already."""
    target, part = directory / name, directory / (name + ".urlpart")
    if target.is_file():
        if target.stat().st_size == size and digest_of(target) == digest:
            return False
        target.unlink()                                           # not the file the Hub lists: fetched again
    if part.exists() and part.stat().st_size > size:
        part.unlink()                                             # more than the file: it is not this file
    target.parent.mkdir(parents=True, exist_ok=True)
    wait = 2
    for _ in range(CONNECTIONS):
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "CaPtain-Harness"})
        if have:
            request.add_header("Range", "bytes=%d-" % have)
        try:
            with OPENER.open(request, timeout=60) as source:
                if have and source.status != 206:
                    have = 0                                     # the whole file came again: it starts over
                with part.open("ab" if have else "wb") as output:
                    while chunk := source.read(CHUNK):
                        output.write(chunk)
            if part.stat().st_size != size:
                raise OSError("%d bytes of %d" % (part.stat().st_size, size))
            if digest_of(part) != digest:
                part.unlink()                                     # what came is not the file the Hub lists: not kept
                raise OSError("not the sha256 the Hub lists")
            part.rename(target)
            return True
        except AGAIN as error:
            print("%s: %s; again" % (name, error), flush=True)
            wait = again(error, wait)
    raise SystemExit("%s: not fetched in %d connections" % (name, CONNECTIONS))


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("usage: rab_hub.py <repo id> <revision or -> <directory>", file=sys.stderr)
        return 2
    repo, revision, directory = argv[1], argv[2], Path(argv[3])
    root = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    commit, files = listing(root, repo, revision)
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest, size in sorted(files, key=lambda item: -item[2]):      # the long ones first
        if Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name or SHA256.fullmatch(digest) is None:
            raise SystemExit("%s: not a file of the repository as the Hub lists it" % name)
        url = root + "/" + urllib.parse.quote(repo, safe="/") + "/resolve/" + commit + "/" + urllib.parse.quote(name, safe="/")
        if fetch(url, directory, name, digest, size):
            print("fetched %s" % name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
