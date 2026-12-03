#!/usr/bin/env python3
"""Generate a static PEP 503 Simple Repository wheel index from GitHub Releases.

Builds the directory layout expected by `pip install torchoef --extra-index-url`:
    <output>/
      .nojekyll
      index.html
      whl/
        index.html
        cu12/
          index.html
          torchoef/
            index.html
        cu13/
          index.html
          torchoef/
            index.html
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

PACKAGE_NAME = "torchoef"
REQUIRES_PYTHON = ">=3.10"
DEFAULT_CUDA_TAGS = ("cu12", "cu13")
WHEEL_CUDA_TAG_RE = re.compile(r"\+(cu\d+)-")


def _github_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "torchoef-wheel-index-generator",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _fetch_releases(repo: str, token: str | None) -> list[dict]:
    releases: list[dict] = []
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/releases?per_page=100&page={page}"
        req = urllib.request.Request(url, headers=_github_headers(token))
        with urllib.request.urlopen(req, timeout=30) as resp:
            batch = json.loads(resp.read().decode("utf-8"))
        if not batch:
            break
        releases.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return releases


def _get_asset_sha256(asset: dict, token: str | None) -> str:
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.startswith("sha256:"):
        value = digest.split(":", 1)[1].strip().lower()
        if re.fullmatch(r"[0-9a-f]{64}", value):
            return value

    # Fallback: stream-download the release asset to compute its SHA-256 hash.
    url = asset["browser_download_url"]
    headers = {"User-Agent": "torchoef-wheel-index-generator"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as resp:
        while chunk := resp.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _collect_wheels(
    releases: list[dict],
    cuda_tags: tuple[str, ...],
    token: str | None,
) -> dict[str, dict[str, tuple[str, str]]]:
    """Return `{cuda_tag: {filename: (download_url, sha256)}}`."""
    wheels: dict[str, dict[str, tuple[str, str]]] = {tag: {} for tag in cuda_tags}

    for release in releases:
        if release.get("draft"):
            continue
        for asset in release.get("assets", []):
            name = asset.get("name", "")
            if not (name.startswith(f"{PACKAGE_NAME}-") and name.endswith(".whl")):
                continue
            match = WHEEL_CUDA_TAG_RE.search(name)
            if not match:
                continue
            cuda_tag = match.group(1)
            if cuda_tag not in wheels:
                continue
            if name in wheels[cuda_tag]:
                continue
            url = asset["browser_download_url"]
            sha256 = _get_asset_sha256(asset, token)
            wheels[cuda_tag][name] = (url, sha256)

    return wheels


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _render_simple_root(cuda_tag: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "  <head>\n"
        '    <meta charset="utf-8">\n'
        '    <meta name="pypi:repository-version" content="1.0">\n'
        f"    <title>torchoef {html.escape(cuda_tag)} wheel index</title>\n"
        "  </head>\n"
        "  <body>\n"
        f'    <a href="{PACKAGE_NAME}/">{PACKAGE_NAME}</a><br/>\n'
        "  </body>\n"
        "</html>\n"
    )


def _render_package_index(cuda_tag: str, entries: dict[str, tuple[str, str]]) -> str:
    req_py = html.escape(REQUIRES_PYTHON)
    links: list[str] = []
    for filename in sorted(entries):
        url, sha256 = entries[filename]
        href = html.escape(f"{url}#sha256={sha256}", quote=True)
        label = html.escape(filename)
        links.append(f'    <a href="{href}" data-requires-python="{req_py}">{label}</a><br/>')
    body = "\n".join(links) + ("\n" if links else "")
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "  <head>\n"
        '    <meta charset="utf-8">\n'
        '    <meta name="pypi:repository-version" content="1.0">\n'
        f"    <title>Links for {PACKAGE_NAME} ({html.escape(cuda_tag)})</title>\n"
        "  </head>\n"
        "  <body>\n"
        f"    <h1>Links for {PACKAGE_NAME} ({html.escape(cuda_tag)})</h1>\n"
        f"{body}"
        "  </body>\n"
        "</html>\n"
    )


def _render_whl_root(cuda_tags: tuple[str, ...]) -> str:
    items = "\n".join(f'      <li><a href="{tag}/">{tag}/</a></li>' for tag in cuda_tags)
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "  <head>\n"
        '    <meta charset="utf-8">\n'
        "    <title>torchoef CUDA Wheel Indexes</title>\n"
        "  </head>\n"
        "  <body>\n"
        "    <h1>torchoef CUDA Wheel Indexes</h1>\n"
        "    <ul>\n"
        f"{items}\n"
        "    </ul>\n"
        "  </body>\n"
        "</html>\n"
    )


def _render_landing_page(repo: str, cuda_tags: tuple[str, ...]) -> str:
    owner, name = repo.split("/", 1)
    base_url = f"https://{owner.lower()}.github.io/{name}/whl"
    items = "\n".join(
        f'      <li><a href="whl/{tag}/"><code>whl/{tag}/</code></a> &mdash; '
        f'<code>pip install {PACKAGE_NAME} --extra-index-url {base_url}/{tag}/</code></li>'
        for tag in cuda_tags
    )
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "  <head>\n"
        '    <meta charset="utf-8">\n'
        "    <title>torchoef Wheel Index</title>\n"
        "  </head>\n"
        "  <body>\n"
        "    <h1>torchoef Pre-built CUDA Wheel Index</h1>\n"
        "    <ul>\n"
        f"{items}\n"
        "    </ul>\n"
        "  </body>\n"
        "</html>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="GitHub repository in 'owner/name' format")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for static site")
    parser.add_argument(
        "--cuda-tags",
        nargs="+",
        default=list(DEFAULT_CUDA_TAGS),
        help="CUDA tags to publish indexes for (default: cu12 cu13)",
    )
    parser.add_argument(
        "--expect-tag",
        default=None,
        help="Optional release tag expected to be present (retries briefly for API propagation)",
    )
    parser.add_argument(
        "--require-wheels",
        action="store_true",
        help="Fail if any configured CUDA tag has zero wheels",
    )
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN") or None
    cuda_tags = tuple(args.cuda_tags)

    releases: list[dict] = []
    attempts = 6 if args.expect_tag else 1
    for attempt in range(1, attempts + 1):
        releases = _fetch_releases(args.repo, token)
        if not args.expect_tag or any(
            not r.get("draft") and r.get("tag_name") == args.expect_tag for r in releases
        ):
            break
        if attempt < attempts:
            print(f"Waiting for release {args.expect_tag!r} to appear in GitHub API (attempt {attempt}/{attempts})...")
            time.sleep(5)
    else:
        if args.expect_tag:
            print(f"ERROR: Release {args.expect_tag!r} not found in {args.repo}.", file=sys.stderr)
            return 1

    wheels = _collect_wheels(releases, cuda_tags, token)

    out_dir: Path = args.output
    _write_text(out_dir / ".nojekyll", "")
    _write_text(out_dir / "index.html", _render_landing_page(args.repo, cuda_tags))
    _write_text(out_dir / "whl" / "index.html", _render_whl_root(cuda_tags))

    missing: list[str] = []
    for tag in cuda_tags:
        entries = wheels[tag]
        print(f"[{tag}] Indexed {len(entries)} wheel(s):")
        for filename in sorted(entries):
            print(f"  - {filename}")
        if not entries:
            missing.append(tag)
        _write_text(out_dir / "whl" / tag / "index.html", _render_simple_root(tag))
        _write_text(
            out_dir / "whl" / tag / PACKAGE_NAME / "index.html",
            _render_package_index(tag, entries),
        )

    if args.require_wheels and missing:
        print(f"ERROR: No wheels found for CUDA tag(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
