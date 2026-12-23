"""Interactive command-line menu for discovering and executing project .bat scripts."""

import argparse
import datetime
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "menu.log"
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "backups",
    "logs",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
}
SELF_NAME = "menu.bat"


@dataclass
class BatchEntry:
    path: pathlib.Path
    rel_path: str
    purpose: str
    usage: str
    supports_no_pause: bool
    supports_help: bool


def _log(message: str) -> None:
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {message}\n")
    except OSError:
        pass


def _extract_metadata(bat_path: pathlib.Path) -> Tuple[str, str, bool, bool]:
    """Read purpose, usage line, and flag support directly from a .bat script."""
    try:
        text = bat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "Unable to read script metadata.", bat_path.name, False, False

    lines = [line.strip() for line in text.splitlines()]
    supports_no_pause = "--no-pause" in text
    supports_help = bool(re.search(r"(?im)^:show_help\b|--help\b", text))

    usage = ""
    purpose = ""

    # 1. Prefer :show_help block when present.
    in_help = False
    for line in lines:
        low = line.lower()
        if low.startswith(":show_help") and not low.startswith(":show_help_err"):
            in_help = True
            continue
        if in_help:
            if low.startswith("goto ") or (low.startswith(":") and not low.startswith("::")):
                break
            if low.startswith("echo."):
                continue
            if low.startswith("echo "):
                content = line[5:].strip()
                if not usage and content.lower().startswith("usage:"):
                    usage = content
                elif not purpose and content and not content.startswith("-"):
                    purpose = content
            if usage and purpose:
                break

    # 2. Fall back to REM header comments if :show_help lacked metadata.
    if not purpose or not usage:
        for line in lines[:25]:
            match_desc = re.match(r"(?i)^(?:rem\s+|::\s*)(?:purpose|description)\s*:\s*(.+)$", line)
            if match_desc and not purpose:
                purpose = match_desc.group(1).strip()
            match_usage = re.match(r"(?i)^(?:rem\s+|::\s*)usage\s*:\s*(.+)$", line)
            if match_usage and not usage:
                usage = f"Usage: {match_usage.group(1).strip()}"

    rel = str(bat_path.relative_to(PROJECT_ROOT))
    if not purpose:
        purpose = "Custom batch script (no description found)."
    if not usage:
        usage = f"Usage: {rel}"

    return purpose, usage, supports_no_pause, supports_help


def discover_batch_files(root: pathlib.Path = PROJECT_ROOT) -> List[BatchEntry]:
    entries: List[BatchEntry] = []
    for path in root.rglob("*.bat"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.lower() in SKIP_DIRS for part in rel.parts):
            continue
        # Never list or execute menu.bat recursively.
        if path.resolve() == (root / SELF_NAME).resolve() or path.name.lower() == SELF_NAME:
            continue
        purpose, usage, supports_no_pause, supports_help = _extract_metadata(path)
        entries.append(
            BatchEntry(
                path=path,
                rel_path=str(rel),
                purpose=purpose,
                usage=usage,
                supports_no_pause=supports_no_pause,
                supports_help=supports_help,
            )
        )
    # Sort root scripts first, then subdirectories alphabetically.
    entries.sort(key=lambda e: (len(pathlib.Path(e.rel_path).parts), e.rel_path.lower()))
    return entries


def print_menu(entries: List[BatchEntry]) -> None:
    print()
    print("=" * 72)
    print("  LightPhishAI - Interactive Batch Script Menu")
    print(f"  Project root: {PROJECT_ROOT}")
    print("=" * 72)

    if not entries:
        print("  [WARN] No runnable .bat files found in the project directory.")
    else:
        for idx, entry in enumerate(entries, start=1):
            print(f"  [{idx}] {entry.rel_path}")
            print(f"      Purpose: {entry.purpose}")
            print(f"      {entry.usage}")
            print()

    print("-" * 72)
    print("  [R] Refresh menu (rescan for newly added .bat files)")
    print("  [H <#>] Show detailed help for script # (e.g. H 2)")
    print("  [Q] Quit / Exit  (or enter 0)")
    print("=" * 72)


def _split_args(raw: str) -> List[str]:
    if not raw.strip():
        return []
    # Basic Windows-friendly argument splitting preserving quoted segments.
    tokens: List[str] = []
    for match in re.finditer(r'"([^"]*)"|(\S+)', raw):
        tokens.append(match.group(1) if match.group(1) is not None else match.group(2))
    return tokens


def execute_entry(entry: BatchEntry, extra_args: Optional[List[str]] = None) -> int:
    if entry.path.name.lower() == SELF_NAME:
        print("[ERROR] Refusing to execute menu.bat recursively.")
        return 1
    if not entry.path.exists():
        print(f"[ERROR] Script no longer exists: {entry.rel_path}. Press R to refresh.")
        return 1

    args = list(extra_args or [])
    if entry.supports_no_pause and "--no-pause" not in args:
        args.append("--no-pause")

    cmd = ["cmd.exe", "/c", str(entry.path), *args]
    shown = " ".join([entry.rel_path, *args])
    print()
    print(f"[INFO] Running: {shown}")
    print("-" * 72, flush=True)
    _log(f"START {shown}")

    try:
        completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        rc = completed.returncode
    except OSError as exc:
        print(f"[ERROR] Failed to launch {entry.rel_path}: {exc}")
        _log(f"ERROR {shown} -> {exc}")
        return 1

    print("-" * 72)
    if rc == 0:
        print(f"[OK] {entry.rel_path} finished successfully (exit code: 0).")
        _log(f"OK {shown} (exit=0)")
    else:
        print(f"[ERROR] {entry.rel_path} exited with error code: {rc}.")
        _log(f"FAIL {shown} (exit={rc})")
    return rc


def show_entry_help(entry: BatchEntry) -> None:
    if not entry.supports_help:
        print(f"\n[INFO] {entry.rel_path} does not define a --help flag.")
        print(f"       Purpose: {entry.purpose}")
        print(f"       {entry.usage}")
        return
    execute_entry(entry, extra_args=["--help"])


def run_interactive() -> int:
    entries = discover_batch_files()
    _log("Menu session started.")

    while True:
        print_menu(entries)
        try:
            choice = input("\nSelect an option (number, H <#>, R, or Q): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting menu.")
            _log("Menu session ended (interrupt/EOF).")
            return 0

        if not choice:
            print("[WARN] Empty input. Please enter a script number, R, H <#>, or Q.")
            continue

        low = choice.lower()
        if low in {"q", "quit", "exit", "0"}:
            print("[INFO] Goodbye!")
            _log("Menu session exited by user.")
            return 0

        if low in {"r", "refresh"}:
            entries = discover_batch_files()
            print(f"[OK] Menu refreshed. Found {len(entries)} .bat script(s).")
            continue

        help_match = re.match(r"^(?:h|help)\s+(\d+)$", low)
        if help_match:
            num = int(help_match.group(1))
            if 1 <= num <= len(entries):
                show_entry_help(entries[num - 1])
                input("\nPress Enter to return to the menu...")
            else:
                print(f"[ERROR] Invalid script number: {num}. Valid range: 1-{len(entries)}.")
            continue

        if not choice.isdigit():
            print(f"[ERROR] Invalid selection '{choice}'. Enter a number (1-{len(entries)}), H <#>, R, or Q.")
            continue

        num = int(choice)
        if not (1 <= num <= len(entries)):
            print(f"[ERROR] Number out of range: {num}. Valid range: 1-{len(entries)}.")
            continue

        entry = entries[num - 1]
        print(f"\nSelected: {entry.rel_path}")
        print(f"  {entry.usage}")
        try:
            raw_args = input("Optional arguments (press Enter for default, or 'c' to cancel): ")
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Cancelled.")
            continue

        if raw_args.strip().lower() == "c":
            print("[INFO] Cancelled; returning to menu.")
            continue

        execute_entry(entry, extra_args=_split_args(raw_args))
        try:
            input("\nPress Enter to return to the menu...")
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting menu.")
            return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive menu for LightPhishAI batch scripts.")
    ap.add_argument("--list", action="store_true", help="List detected .bat scripts and exit")
    args = ap.parse_args()

    if args.list:
        entries = discover_batch_files()
        print_menu(entries)
        return 0

    return run_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
