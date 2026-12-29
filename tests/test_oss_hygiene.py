# SPDX-FileCopyrightText: Copyright (c) 2026 ModelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Automated open-source hygiene gate for ModelForge."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_SCAN_DIRS = ("src", "tests")
_SCAN_ROOT_GLOBS = ("README*.md", "pyproject.toml")
_BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bin",
    ".npz",
    ".safetensors",
    ".so",
    ".dll",
    ".dylib",
}

# Dynamically constructed regexes so this file carries zero literal leaks.
_PERSONAL_MAC_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9._-]+")
_PERSONAL_VOLUMES_RE = re.compile(r"/" + "Volumes" + r"/[A-Za-z0-9._-]+")
_PERSONAL_LINUX_HOME_RE = re.compile(
    r"/" + "home" + r"/(?!user\b|runner\b|ubuntu\b|root\b|ci\b)[A-Za-z0-9._-]+"
)
_PERSONAL_WIN_HOME_RE = re.compile(
    r"[A-Za-z]:\\+" + "Users" + r"\\+(?!Public\b|Default\b|user\b)[A-Za-z0-9._-]+"
)
_PRIVATE_USER_TOKEN_RE = re.compile(
    r"\b(?:" + "lo" + "ki" + r"|" + "le" + "na" + r"(?!-Lyn\b))\b",
    re.IGNORECASE,
)
_PRIVATE_IPV4_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3}"
    r")\b"
)
_PRIVATE_HOSTNAME_RE = re.compile(
    r"\b(?:"
    + "50" + "90-" + r"(?:Win|WSL|USB4|WSL-USB4)"
    + r"|"
    + r"[A-Za-z0-9-]+\.local\b"
    + r")",
    re.IGNORECASE,
)
_PRIVATE_MODEL_PATTERNS = [
    re.compile("Mu" + "se[-_ ]" + "Glim" + "mer", re.IGNORECASE),
    re.compile("Ag" + "ent[-_ ]" + "Ve" + "nus", re.IGNORECASE),
    re.compile("Ne" + "mo" + "Cho" + "nk", re.IGNORECASE),
    re.compile("Qw" + "en" + "4[-_ ]35" + "B", re.IGNORECASE),
]
_STUB_MARKER_RE = re.compile(
    r"\b(?:" + "TO" + "DO" + r"|" + "FIX" + "ME" + r"|" + "NotImplemented" + "Error" + r")\b"
)
_FORBIDDEN_KNOBS_RE = re.compile(
    r"\b(?:"
    + "max_" + "tokens"
    + r"|"
    + "max_completion_" + "tokens"
    + r"|"
    + "thinking_" + "budget"
    + r"|"
    + "num_" + "predict"
    + r"|"
    + "reasoning_" + "effort"
    + r"|"
    + "max-" + "tokens"
    + r"|"
    + "thinking-" + "budget"
    + r"|"
    + "num-" + "predict"
    + r")\b",
    re.IGNORECASE,
)


def _iter_source_files() -> list[tuple[str, Path]]:
    found: dict[str, Path] = {}
    for folder in _SCAN_DIRS:
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() in _BINARY_SUFFIXES:
                continue
            if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            found[rel] = path
    for pattern in _SCAN_ROOT_GLOBS:
        for path in REPO_ROOT.glob(pattern):
            if path.is_file():
                rel = path.relative_to(REPO_ROOT).as_posix()
                found[rel] = path
    return sorted(found.items())


def _read_utf8(path: Path) -> str | None:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def test_no_personal_paths_usernames_or_private_endpoints() -> None:
    violations: list[str] = []
    for rel, path in _iter_source_files():
        text = _read_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _PERSONAL_MAC_HOME_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal macOS home path")
            if _PERSONAL_VOLUMES_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal mount path")
            if _PERSONAL_LINUX_HOME_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal Linux home path")
            if _PERSONAL_WIN_HOME_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal Windows home path")
            if _PRIVATE_USER_TOKEN_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal username token")
            if _PRIVATE_IPV4_RE.search(line):
                violations.append(f"{rel}:{lineno}: private LAN IPv4 address")
            if _PRIVATE_HOSTNAME_RE.search(line):
                violations.append(f"{rel}:{lineno}: private hostname or SSH alias")
            for idx, pat in enumerate(_PRIVATE_MODEL_PATTERNS):
                if pat.search(line):
                    violations.append(f"{rel}:{lineno}: private model identifier #{idx}")
    assert not violations, "OSS hygiene leak(s) detected:\n" + "\n".join(violations)


def test_no_truncation_or_thinking_knobs() -> None:
    violations: list[str] = []
    for rel, path in _iter_source_files():
        text = _read_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _FORBIDDEN_KNOBS_RE.search(line):
                violations.append(f"{rel}:{lineno}: forbidden truncation/thinking knob")
    assert not violations, "Forbidden truncation/thinking knob(s) found:\n" + "\n".join(violations)


def test_no_stub_markers() -> None:
    violations: list[str] = []
    for rel, path in _iter_source_files():
        text = _read_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _STUB_MARKER_RE.search(line):
                violations.append(f"{rel}:{lineno}: stub marker found")
    assert not violations, "Stub marker(s) found:\n" + "\n".join(violations)
