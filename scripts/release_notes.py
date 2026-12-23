import argparse
import importlib
import os
import re
import sys
from typing import List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYPROJECT_PATH = os.path.join(ROOT_DIR, "pyproject.toml")
INIT_PATH = os.path.join(ROOT_DIR, "src", "lightphishai", "__init__.py")
CHANGELOG_PATH = os.path.join(ROOT_DIR, "docs", "CHANGELOG.md")

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def _parse_semver(text: str) -> Optional[Tuple[int, int, int]]:
    match = _SEMVER_RE.match(text.strip())
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _format_semver(ver: Tuple[int, int, int]) -> str:
    return f"{ver[0]}.{ver[1]}.{ver[2]}"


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


def compute_next_version(
    current_version: str,
    existing_tags: List[str],
    commit_message: str = "",
) -> Tuple[str, bool]:
    """Compute the next release version.

    Returns (version_str, needs_bump).
    - If pyproject.toml is already ahead of the highest vX.Y.Z tag, keep it as-is.
    - Otherwise bump minor by default (0.3.0 -> 0.4.0 -> 0.5.0).
      Include [major] or [patch] in commit_message to override bump level.
    """
    pkg_tuple = _parse_semver(current_version)
    if pkg_tuple is None:
        raise ValueError(f"Invalid semver in pyproject.toml: {current_version!r}")

    parsed_tags: List[Tuple[int, int, int]] = []
    for tag in existing_tags:
        parsed = _parse_semver(tag)
        if parsed is not None:
            parsed_tags.append(parsed)

    latest_tag = max(parsed_tags) if parsed_tags else (0, 0, 0)
    if pkg_tuple > latest_tag:
        return (_format_semver(pkg_tuple), False)

    base = max(pkg_tuple, latest_tag)
    msg_low = commit_message.lower()
    if "[major]" in msg_low:
        nxt = (base[0] + 1, 0, 0)
    elif "[patch]" in msg_low:
        nxt = (base[0], base[1], base[2] + 1)
    else:
        nxt = (base[0], base[1] + 1, 0)
    return (_format_semver(nxt), True)


def bump_version_files(
    new_version: str,
    pyproject_path: str = PYPROJECT_PATH,
    init_path: str = INIT_PATH,
) -> None:
    """Update version string in pyproject.toml and src/lightphishai/__init__.py."""
    if _parse_semver(new_version) is None:
        raise ValueError(f"Refusing to write invalid semver: {new_version!r}")

    with open(pyproject_path, "r", encoding="utf-8") as f:
        pyproj_text = f.read()
    updated_pyproj, count = re.subn(
        r'(?m)^(version\s*=\s*")[^"]+(")',
        rf"\g<1>{new_version}\g<2>",
        pyproj_text,
        count=1,
    )
    if count != 1:
        raise ValueError(f"Failed to update version field in {pyproject_path}")
    with open(pyproject_path, "w", encoding="utf-8") as f:
        f.write(updated_pyproj)

    if os.path.exists(init_path):
        with open(init_path, "r", encoding="utf-8") as f:
            init_text = f.read()
        updated_init, init_count = re.subn(
            r'(?m)^(__version__\s*=\s*")[^"]+(")',
            rf"\g<1>{new_version}\g<2>",
            init_text,
            count=1,
        )
        if init_count == 1:
            with open(init_path, "w", encoding="utf-8") as f:
                f.write(updated_init)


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
    if match is None:
        return None
    body = match.group(1).strip()
    return body or None


def main() -> int:
    parser = argparse.ArgumentParser(description="Version and release-notes helper for LightPhishAI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version", help="Print [project].version from pyproject.toml")

    check_p = sub.add_parser("check-tag", help="Verify git tag equals v<project.version>")
    check_p.add_argument("--tag", required=True, help="Git tag name (e.g. v0.3.0)")

    next_p = sub.add_parser("next-version", help="Compute next version from tags and commit message")
    next_p.add_argument("--tags", default="", help="Whitespace- or comma-separated existing git tags")
    next_p.add_argument("--message", default="", help="Latest commit message (supports [major]/[patch])")
    next_p.add_argument("--json-line", action="store_true", help="Print 'version needs_bump'")

    bump_p = sub.add_parser("bump", help="Update version in pyproject.toml and __init__.py")
    bump_p.add_argument("--version", required=True, help="Target X.Y.Z version")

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

    if args.cmd == "next-version":
        raw_tags = [t.strip() for t in re.split(r"[\s,]+", args.tags) if t.strip()]
        current = read_project_version()
        nxt, needs_bump = compute_next_version(current, raw_tags, args.message)
        if args.json_line:
            print(f"{nxt} {'true' if needs_bump else 'false'}")
        else:
            print(nxt)
        return 0

    if args.cmd == "bump":
        bump_version_files(args.version)
        print(f"[OK] Updated project version to {args.version}")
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
