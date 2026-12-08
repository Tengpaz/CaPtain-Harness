#!/usr/bin/env python3
"""The benchmark's asset archives, fetched so that its own `assets fetch` only has to verify them.

The benchmark downloads each archive over one connection and gives up when nothing arrives for a minute; then it keeps
what it fetched, for a person to look at, and refuses to go on over it. Where a connection now and then stands still,
and where the Hub limits the laboratory's shared address, that does not finish. This reads the manifest the benchmark
reads, fetches the same files from the addresses it names, one connection at a time, starting a connection again where
one stands still (from what it has) and waiting as long as the Hub asks where it answers 429, and leaves each archive
in the benchmark's download cache under its own name. `assets fetch` then finds it there, verifies its size and digest,
and goes on: nothing is taken on trust here. Nothing of the benchmark is read but its manifest, at run time.

    <python 3.11> -I scripts/rab_assets.py <resources/assets-*.json> <cache directory>

Exits 0 when every archive is in the cache, 1 when one is not after 200 connections to it."""
from __future__ import annotations

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CONNECTIONS = 200
CHUNK = 1 << 20
AGAIN = (OSError, urllib.error.URLError, ValueError, http.client.HTTPException)


def url_of(manifest: dict, name: str) -> str:
    host = manifest["hosting"]
    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"       # as the Hub's own CLI reads it
    return (endpoint + "/datasets/" + host["repository"] + "/resolve/" + host["revision"] + "/"
            + urllib.parse.quote(name, safe="/"))


def fetch(manifest: dict, cache: Path, name: str) -> None:
    """One archive into the cache: `<name>.urlpart` grows by connections that start again where one stands still, and
    is renamed to `<name>` when it has the size the manifest gives (the digest is the benchmark's own check)."""
    record = manifest["archives"][name]
    target, part = cache / name, cache / (name + ".urlpart")
    target.parent.mkdir(parents=True, exist_ok=True)
    wait = 2
    for _ in range(CONNECTIONS):
        if target.exists():
            return
        have = part.stat().st_size if part.exists() else 0
        if have > record["bytes"]:
            part.unlink()                                     # more than the file: it is not this file
            have = 0
        request = urllib.request.Request(url_of(manifest, name), headers={"User-Agent": "CaPtain-Harness"})
        if have:
            request.add_header("Range", "bytes=%d-" % have)
        try:
            with urllib.request.urlopen(request, timeout=60) as source:
                if have and source.status != 206:
                    have = 0                                  # the whole file came again: it starts over
                with part.open("ab" if have else "wb") as output:
                    while chunk := source.read(CHUNK):
                        output.write(chunk)
            if part.stat().st_size != record["bytes"]:
                raise OSError("%d bytes of %d" % (part.stat().st_size, record["bytes"]))
            part.rename(target)
            return
        except AGAIN as error:
            print("%s: %s; again" % (name, error), flush=True)
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                try:
                    asked = int(error.headers.get("Retry-After") or 1)
                except ValueError:
                    asked = 1
                time.sleep(max(wait, asked))                  # the Hub limits the laboratory's shared address
                wait = min(wait * 2, 120)
            else:
                time.sleep(5)
    raise SystemExit("%s: not fetched in %d connections" % (name, CONNECTIONS))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: rab_assets.py <resources/assets-*.json> <cache directory>", file=sys.stderr)
        return 2
    manifest = json.loads(Path(argv[1]).read_text())
    cache = Path(argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    for stale in cache.rglob("*.partial"):                    # what the benchmark's own fetch leaves: it refuses to go on over one
        stale.unlink()
    order = sorted(manifest["archives"], key=lambda item: -manifest["archives"][item]["bytes"])   # the long ones first
    for name in order:
        if (cache / name).exists():
            continue
        fetch(manifest, cache, name)
        print("fetched %s" % name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
