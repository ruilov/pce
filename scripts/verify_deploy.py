#!/usr/bin/env python3
"""Wait for Workers Builds to publish the expected dataset, then verify its assets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def fetch(url):
    headers = {"Cache-Control": "no-cache", "User-Agent": "PCE-Explorer-Deployment-Check/1.0"}
    with urlopen(Request(url, headers=headers), timeout=20) as response:
        return response.read()


def verify(origin, expected, hook="", wait_seconds=240):
    deadline = time.monotonic() + wait_seconds
    hook_at = time.monotonic() + 75
    hook_sent = False
    while True:
        try:
            live = json.loads(fetch(f"{origin}/release.json"))
            if all(live.get(field) == expected[field] for field in ("latestMonth", "dataDigest", "assets")):
                for path, digest in expected["assets"].items():
                    if hashlib.sha256(fetch(f"{origin}/{path}")).hexdigest() != digest:
                        raise ValueError("Published data bytes do not match the build")
                print(f"Verified live data through {live['latestMonth']} ({live['dataDigest'][:12]}), commit {live.get('sourceCommit', 'unknown')}")
                return
        except (URLError, OSError, ValueError, AttributeError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("Cloudflare has not published the verified data build. Check Workers Builds and retry deployment.")
        if hook and not hook_sent and time.monotonic() >= hook_at:
            try:
                with urlopen(Request(hook, method="POST"), timeout=20):
                    print("Requested a Workers Builds retry for the production branch.")
            except (URLError, OSError, ValueError):
                raise RuntimeError("Workers Builds deploy hook request failed.") from None
            hook_sent = True
        time.sleep(min(10, max(0, deadline - time.monotonic())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("--manifest", type=Path, default=Path("dist/release.json"))
    args = parser.parse_args()
    origin = args.origin.rstrip("/")
    parsed = urlsplit(origin)
    if parsed.scheme != "https" or not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.username:
        parser.error("origin must be the HTTPS production origin, with no path")
    verify(origin, json.loads(args.manifest.read_text()), os.environ.get("CLOUDFLARE_DEPLOY_HOOK", ""))


if __name__ == "__main__":
    main()
