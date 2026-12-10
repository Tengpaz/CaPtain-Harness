#!/usr/bin/env python3
"""Can the driver ask this model API? One request through the driver's own client, before an episode is trusted to it.

eval/transfer/run_episode.sh asks a model elsewhere (CAPTAIN_POLICY_API) through the Chat Completions client with what
it gives an episode: the key from the environment as a bearer token, no chat-template keyword, the images a tool
returned hoisted into a user message, 16384 output tokens. The probe sends the first request of the python runtime's
contract - the template, the task, an image - and asks for one python call. What comes back says whether the endpoint,
the key, the model's name, its tool calls and its images work as the driver needs them to:

    POLICY_URL=https://<host>/v1 POLICY_MODEL=<model> CAPTAIN_API_KEY=<key> \\
        <transfer python> scripts/policy_api_probe.py [--image <png>] [--prompt-file <python prompt>]

A proxy is used when the environment names one (https_proxy), as the driver's own requests do; no_proxy keeps the
cluster's services direct. Exit 0 when a python tool call came back. The last line printed is ``POLICY_API {...}``.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from captain_harness.react.catalog import profile_for  # noqa: E402
from captain_harness.react.chat_llm import ChatCompletionsClient  # noqa: E402
from captain_harness.react.request import render_request  # noqa: E402
from captain_harness.server.python_session import PYTHON_PROMPT  # noqa: E402

ASK = ("Read TASK.md. The image attached is the first camera observation. Then call the python tool once to run exactly "
       "this: print(1 + 1)")


def small_png() -> bytes:
    from PIL import Image

    image = Image.new("RGB", (64, 64), (30, 30, 30))
    for x in range(16, 48):
        for y in range(16, 48):
            image.putpixel((x, y), (220, 40, 40))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def listed(endpoint: str, key: str | None) -> str:
    """What ``GET /models`` says, by the way the driver's requests go (proxy included); the key is sent, never said."""
    url = endpoint.rstrip("/") + "/models"
    request = urllib.request.Request(url, headers={"Authorization": "Bearer " + key} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8", "replace"))
        return ", ".join(str(item.get("id")) for item in body.get("data", [])[:40])
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - said as it is
        return f"{type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", default=os.environ.get("POLICY_URL") or "", help="the API's /v1 address [POLICY_URL]")
    parser.add_argument("--model", default=os.environ.get("POLICY_MODEL") or "", help="its model name [POLICY_MODEL]")
    parser.add_argument("--api-key-env", default="CAPTAIN_API_KEY", help="environment variable holding the key")
    parser.add_argument("--image", type=Path, help="a PNG to attach (default: one made here)")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    args = parser.parse_args(argv)
    if not args.endpoint or not args.model:
        parser.error("name the API: --endpoint and --model, or POLICY_URL and POLICY_MODEL")
    key = os.environ.get(args.api_key_env) or None
    report: dict = {"endpoint": args.endpoint, "model": args.model, "key": "set" if key else "none",
                    "https_proxy": os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "none"}
    started = time.monotonic()
    report["models"] = listed(args.endpoint, key)
    print(f"models at the endpoint: {report['models'][:600]}", flush=True)
    report["model_listed"] = args.model in report["models"]
    with __import__("tempfile").TemporaryDirectory(prefix="captain-policy-api-") as directory:
        workspace = Path(directory)
        (workspace / "TASK.md").write_text("# Robot manipulation task\n\nBring the cup to the tray.\n", encoding="utf-8")
        profile = profile_for(args.model, fallback="captain")
        body, items = render_request(profile, model=args.model, workspace=workspace, prompt=PYTHON_PROMPT)
        image = args.image.read_bytes() if args.image else small_png()
        items.append({"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": ASK},
            {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(image).decode()}]})
        report["profile"] = profile.slug
        client = ChatCompletionsClient(args.endpoint, api_key=key, max_output_tokens=args.max_output_tokens,
                                       enable_thinking=None, max_images=12, hoist_tool_images=True)
        request, _custom, stats = client.build_request({**body, "input": items})
        report.update(tool_definitions=[tool["function"]["name"] for tool in request.get("tools", [])],
                      messages=len(request["messages"]), images=stats)
        try:
            response = client.respond({**body, "input": items})
        except Exception as exc:  # noqa: BLE001 - the probe says what went wrong
            report.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:800], seconds=round(time.monotonic() - started, 1))
            print("POLICY_API " + json.dumps(report), flush=True)
            return 1
        calls = [item for item in response.items if item.get("type") in ("custom_tool_call", "function_call")]
        report.update(status=response.status, usage=response.usage, latency_s=round(response.latency_s, 1),
                      calls=[{"name": call.get("name"), "input": str(call.get("input") or call.get("arguments") or "")[:300]}
                             for call in calls],
                      message=" ".join(str(part.get("text", "")) for item in response.items if item.get("type") == "message"
                                      for part in (item.get("content") or []))[:400],
                      seconds=round(time.monotonic() - started, 1))
        report["ok"] = any(call.get("name") == "python" for call in calls)
    print("POLICY_API " + json.dumps(report), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
