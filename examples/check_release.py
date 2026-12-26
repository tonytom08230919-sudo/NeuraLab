"""Check the actual Git objects selected for a public NeuraLab release. No working-tree scans."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {"features.csv", "stripes.npz", "reference.npz", "residual.safetensors"}
ROOT_FILES = {
    "README.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "LICENSE",
    "LICENSE.md",
    ".gitignore",
    ".gitattributes",
    "pyproject.toml",
    "requirements-local.txt",
    "Start-NeuraLab.cmd",
    "setup.ps1",
    ".github/workflows/ci.yml",
}
DOC_REPORTS = {
    "library_check.json",
    "long_replay.json",
    "long_replay_release.json",
    "portability.json",
    "replication.json",
    "replication_protocol.json",
    "reproduction.json",
    "verification.json",
}
PREFIX = "examples/fixtures/"
LIMIT = 5 * 1024**2
# These are common accidental inclusions, not a comprehensive sensitive-data detector.
PATTERNS = {
    "private key": r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----",
    "credential in URL": r"https?://[^/\s:@]+:[^/\s@]+@",
    "credential": r"(?:gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{32,}|sk-[A-Za-z0-9_-]{24,}|AKIA[A-Z0-9]{16})",
    "local user path": r"(?:[a-zA-Z]:[\\/]+Users[\\/]+|/(?:home|Users)/)[^\s<>/\\]+",
    "literal secret": r"""(?i)\b(?:api[_-]?key|password|secret[_-]?key|access[_-]?token)\b['"]?\s*[:=]\s*['"][^'"\n]{8,}['"]""",
}


def git(*args, data=b""):
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT), *args],
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def permitted(path):
    p = PurePosixPath(path)
    if path in ROOT_FILES:
        return True
    if any(
        part.startswith(".")
        or part in {"__pycache__", "labdata", "backups", "scratch", "exports", "reports"}
        for part in p.parts
    ):
        return False
    if p.parent.as_posix() == "examples/fixtures":
        return p.name in FIXTURES | {"checksums.json"}
    if p.suffix == ".py" and p.parts[0] in {"neuralab", "examples", "tests"}:
        return True
    if p.suffix == ".svg" and p.parent.as_posix() == "neuralab/ui/icons":
        return True
    if p.parent.as_posix() == "docs/figures":
        return p.suffix == ".png" or p.name == "timing.json"
    if p.parent.as_posix() == "docs/benchmarks":
        return p.suffix == ".json"
    return p.parent.as_posix() == "docs" and (p.suffix == ".md" or p.name in DOC_REPORTS)


def snapshot(revision):
    raw = git("ls-files", "--stage", "-z") if revision == "index" else git("ls-tree", "-rz", revision)
    paths = {}
    for row in raw.rstrip(b"\0").split(b"\0"):
        header, path = row.decode("utf8").split("\t", 1)
        mode, mid, last = header.split()
        if mode not in {"100644", "100755"} or not permitted(path):
            raise ValueError(f"Unexpected path or file mode: {path}")
        if revision == "index" and last != "0":
            raise ValueError(f"Unmerged path: {path}")
        paths[path] = mid if revision == "index" else last
    return paths


def read_objects(ids):
    request = "".join(oid + "\n" for oid in ids).encode("ascii")
    for line in git("cat-file", "--batch-check", data=request).splitlines():
        oid, kind, size = line.split()
        if kind != b"blob" or int(size) > LIMIT:
            raise ValueError(f"Unexpected or oversized object {oid.decode()[:12]}")
    buffer = git("cat-file", "--batch", data=request)
    offset = 0
    for oid in ids:
        end = buffer.index(b"\n", offset)
        name, kind, size = buffer[offset:end].decode().split()
        if name != oid or kind != "blob":
            raise ValueError("Unexpected object order")
        offset = end + 1 + int(size)
        yield oid, buffer[end + 1 : offset]
        offset += 1


def check_text(path, content):
    body = content.decode("utf-8-sig")
    if "\0" in body:
        raise ValueError(f"Unexpected binary data: {path}")
    for reason, pattern in PATTERNS.items():
        hit = re.search(pattern, body)
        if hit:
            line = body.count("\n", 0, hit.start()) + 1
            raise ValueError(f"Review {reason} in {path} at line {line}")


def check_snapshot(paths, checked):
    pending = {}
    for path, oid in paths.items():
        if (path, oid) not in checked or path.startswith(PREFIX):
            pending.setdefault(oid, []).append(path)
    fixtures = {}
    for oid, content in read_objects(sorted(pending)):
        for path in pending[oid]:
            if path.startswith(PREFIX):
                fixtures[path.removeprefix(PREFIX)] = content
            elif path.endswith(".png"):
                if not content.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError(f"Invalid PNG: {path}")
            else:
                check_text(path, content)
            checked.add((path, oid))
    if set(fixtures) != FIXTURES | {"checksums.json"}:
        raise ValueError("Expected the four synthetic inputs and their checksum list")
    expected = json.loads(fixtures.pop("checksums.json"))
    if expected != {k: hashlib.sha256(v).hexdigest() for k, v in fixtures.items()}:
        raise ValueError("The synthetic fixtures or their checksums changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="Check the Git index before committing")
    mode.add_argument("--history", action="store_true", help="Check all commits reachable from HEAD")
    args = parser.parse_args()
    refs = ["index" if args.staged else "HEAD"]
    if args.history:
        refs = git("rev-list", "--reverse", "HEAD").decode().splitlines()
    checked = set()
    for ref in refs:
        try:
            paths = snapshot(ref)
            check_snapshot(paths, checked)
        except (UnicodeError, ValueError) as exc:
            raise SystemExit(f"{ref[:12]}: {exc}") from None
    print(
        f"NeuraLab: checked {len(refs)} trees, {len(checked)} file versions, {len(paths)} files in the last tree"
    )


if __name__ == "__main__":
    main()
