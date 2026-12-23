import argparse
import importlib
import os
import re
import sys
from typing import Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYPROJECT_PATH = os.path.join(ROOT_DIR, "pyproject.toml")
CHANGELOG_PATH = os.path.join(ROOT_DIR, "docs", "CHANGELOG.md")


def read_project_version(pyproject_path: str = PYPROJECT_PATH) -> str:
    """Read [project].version from pyproject.toml using tomllib (3.11+) or regex fallback."""
    with open(pyproject_path, "rb") as f:
        raw = f.read()

    try:
        tomllib = importlib.import_module("tomllib")
        data = tomllib.loads(raw.decode("utf-8"))
        version = data.get("project", {}).get("version")
        if isinstance(version, str) and version.strip():
            return version.strip()
        raise ValueError(f"Could not find [project].version in {pyproject_path}")
    except ImportError:
        pass

    text = raw.decode("utf-8")
    section_match = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", text)
    if section_match is None:
        raise ValueError(f"Missing [project] section in {pyproject_path}")
    ver_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', section_match.group(1))
    if ver_match is None:
        raise ValueError(f"Could not find version in [project] section of {pyproject_path}")
    return ver_match.group(1).strip()


def extract_changelog_section(
    version: str, changelog_path: str = CHANGELOG_PATH
) -> Optional[str]:
    """Return the markdown body for `## [<version>]` from docs/CHANGELOG.md, or None."""
    if not os.path.exists(changelog_path):
        return None
    with open(changelog_path, "r", encoding="utf-8") as f:
        text = f.read()

    pattern = re.compile(
        rf"(?ms)^##\s+\[?{re.escape(version)}\]?[^\n]*\n(.*?)(?=^##\s+\[|\Z)"
    )
    match = pattern.search(text)
    if not match:
        return None
    body = match.group(1).strip()
    return body or None


def main() -> int:
    parser = argparse.ArgumentParser(description="Version and release-notes helper for LightPhishAI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version", help="Print [project].version from pyproject.toml")

    check_p = sub.add_parser("check-tag", help="Verify git tag equals v<project.version>")
    check_p.add_argument("--tag", required=True, help="Git tag name (e.g. v0.3.0)")

    notes_p = sub.add_parser("notes", help="Extract release notes for a version from docs/CHANGELOG.md")
    notes_p.add_argument("--version", default=None, help="Version string (defaults to pyproject.toml)")
    notes_p.add_argument("--out", required=True, help="Output markdown file path")

    args = parser.parse_args()

    if args.cmd == "version":
        print(read_project_version())
        return 0

    if args.cmd == "check-tag":
        expected = f"v{read_project_version()}"
        if args.tag != expected:
            print(
                f"[ERROR] Tag '{args.tag}' does not match pyproject.toml version '{expected}'.",
                file=sys.stderr,
            )
            return 1
        print(f"[OK] Tag '{args.tag}' matches pyproject.toml.")
        return 0

    if args.cmd == "notes":
        ver = args.version or read_project_version()
        section = extract_changelog_section(ver)
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        if section:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(section + "\n")
            print(f"[OK] Wrote release notes for v{ver} to {args.out}")
            return 0
        print(f"[WARN] No changelog section found for v{ver} in {CHANGELOG_PATH}")
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
