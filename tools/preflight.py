#!/usr/bin/env python3
"""Offline packaging checks. Never imports the model or starts experiments."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys


MAX_BYTES = 5 * 1024 * 1024
FORBIDDEN_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif",
    ".pt", ".pth", ".ckpt", ".t", ".npy", ".npz", ".h5", ".hdf5",
    ".zip", ".tar", ".gz", ".7z", ".pdf", ".docx", ".pem", ".key",
}
SECRET_PATTERNS = [
    re.compile(r"\b(?:github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,}"
               r"|AKIA[0-9A-Z]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{20,})\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----"),
    re.compile(r"\b(?:password|passwd|api[_-]?key|access[_-]?token|client[_-]?secret)"
               r"\s*[:=]\s*['\"][^'\"\s]{8,}['\"]", re.IGNORECASE),
    re.compile(r"https?://[^\s/:]+:[^\s/@]{8,}@"),
]


def safe_path(root, relative):
    """Reject absolute, parent-traversal and symlink-escape paths before reads."""
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("path outside repository")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("path outside repository")
    return path


def verify_hashes(root):
    issues = []
    manifest = root / "docs/SOURCE_SHA256.txt"
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ["docs/SOURCE_SHA256.txt: missing or unreadable manifest"]
    seen = set()
    for number, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not match:
            issues.append(f"docs/SOURCE_SHA256.txt:{number}: invalid hash entry")
            continue
        expected, name = match.groups()
        try:
            path = safe_path(root, name)
            if name in seen:
                raise ValueError("duplicate entry")
            seen.add(name)
            if not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise ValueError("missing or oversized source")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected.lower():
                issues.append(f"{name}: original-source hash mismatch")
        except (OSError, ValueError):
            issues.append(f"docs/SOURCE_SHA256.txt:{number}: unsafe or unreadable source entry")
    if not seen:
        issues.append("docs/SOURCE_SHA256.txt: no source entries")
    return issues


def scan_files(root, relative_paths):
    """Scan selected payload only; report locations, never matched secret values."""
    issues = []
    for name in sorted(set(map(str, relative_paths))):
        try:
            path = safe_path(root, name)
            if path.is_symlink() or not path.is_file():
                issues.append(f"{name}: missing, non-regular, or symlink payload")
                continue
            parts = [part.lower() for part in Path(name).parts]
            base = parts[-1]
            forbidden_dir = any(
                part in {"data", "datasets", "dataset", "checkpoints", "runs", "logs"}
                or part.endswith("-dataset") for part in parts[:-1])
            credential_name = (
                base == ".env" or base.startswith(".env.")
                or base.startswith(("id_rsa", "id_ed25519"))
                or "credential" in base or "secret" in base)
            if forbidden_dir or credential_name or path.suffix.lower() in FORBIDDEN_SUFFIXES:
                issues.append(f"{name}: prohibited payload type or location")
            if path.stat().st_size > MAX_BYTES:
                issues.append(f"{name}: file exceeds the 5 MiB source-payload limit")
                continue
            content = path.read_bytes()
            if b"\x00" in content:
                issues.append(f"{name}: unexpected binary payload")
                continue
            for number, line in enumerate(content.decode("utf-8", errors="replace").splitlines(), 1):
                if any(pattern.search(line) for pattern in SECRET_PATTERNS):
                    issues.append(f"{name}:{number}: possible embedded credential")
        except (OSError, ValueError):
            issues.append(f"{name}: unsafe or unreadable payload")
    return issues


def syntax_checks(root, relative_paths):
    issues = []
    for relative in sorted(set(map(Path, relative_paths))):
        if relative.suffix != ".py":
            continue
        try:
            path = safe_path(root, relative)
            if path.stat().st_size > MAX_BYTES:
                raise ValueError("oversized source")
            ast.parse(path.read_bytes(), filename=str(relative))
        except SyntaxError as exc:
            issues.append(f"{relative}:{exc.lineno}: Python syntax error")
        except (OSError, ValueError):
            issues.append(f"{relative}: unsafe or unreadable Python source")
    for path in sorted(root.glob("run_*.sh")):
        try:
            result = subprocess.run(["bash", "-n", "--", str(path)],
                                    capture_output=True, timeout=30)
            if result.returncode:
                issues.append(f"{path.name}: shell syntax check failed")
        except (OSError, subprocess.TimeoutExpired):
            issues.append(f"{path.name}: shell syntax check unavailable")
    return issues


def selected_files(root):
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, capture_output=True, check=True, timeout=30)
    return [os.fsdecode(item) for item in result.stdout.split(b"\x00") if item]


def cpu_smoke(root):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    commands = [
        ["-m", "unittest", "discover", "-s", "tests", "-v"],
        ["train.py", "--help"], ["test.py", "--help"],
    ]
    issues = []
    for args in commands:
        try:
            result = subprocess.run([sys.executable, *args], cwd=root, env=env,
                                    capture_output=True, timeout=60)
            if result.returncode:
                issues.append(f"CPU smoke {' '.join(args)}: failed (exit {result.returncode})")
        except (OSError, subprocess.TimeoutExpired):
            issues.append(f"CPU smoke {' '.join(args)}: unavailable or timed out")
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke", action="store_true",
                        help="also run synthetic CPU tests and entry-point --help; requires dependencies")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        files = selected_files(root)
    except (OSError, subprocess.SubprocessError):
        print("FAIL: cannot enumerate the Git payload", file=sys.stderr)
        return 1
    issues = syntax_checks(root, files) + verify_hashes(root) + scan_files(root, files)
    if not issues and args.cpu_smoke:
        issues += cpu_smoke(root)
    for issue in issues:
        print(f"FAIL: {issue}", file=sys.stderr)
    if issues:
        return 1
    print(f"PASS: Python/shell syntax, original-source hashes, and {len(files)} selected files")
    print("No full retrieval-model construction, training, benchmark evaluation, "
          "or pretrained-weight download was performed.")
    if args.cpu_smoke:
        print("PASS: optional synthetic CPU suite and entry-point help checks")
    else:
        print("Default checks used only the Python standard library, Git, and Bash.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
