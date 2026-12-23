"""Stdlib-only helper CLI used by check.bat, update.bat, and backup.bat."""

import argparse
import datetime
import importlib.metadata as md
import importlib.util
import pathlib
import subprocess
import sys
import zipfile

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE_PACKAGES = ("torch", "numpy", "pandas", "pillow", "scikit-learn")
OPTIONAL_PACKAGES = (
    "onnx",
    "onnxruntime",
    "shap",
    "lime",
    "matplotlib",
    "seaborn",
    "openpyxl",
    "ydata-profiling",
    "build",
    "pip-audit",
)


def cmd_check() -> int:
    print(f"[OK] Python: {sys.executable} | version: {sys.version.split()[0]}")
    print()
    print("[INFO] Checking core and optional package versions...")
    missing = []
    for pkg in CORE_PACKAGES:
        try:
            print(f"[OK]   core     {pkg}: {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"[MISS] core     {pkg}: NOT INSTALLED")
            missing.append(pkg)

    for pkg in OPTIONAL_PACKAGES:
        try:
            print(f"[OK]   optional {pkg}: {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"[SKIP] optional {pkg}: not installed")

    if missing:
        print(f"[ERROR] Missing required core packages: {', '.join(missing)}")
        return 1
    return 0


def cmd_update(apply_updates: bool) -> int:
    print("[INFO] Checking outdated installed packages...")
    res = subprocess.run([sys.executable, "-m", "pip", "list", "--outdated"], check=False)
    if res.returncode != 0:
        print("[WARN] Could not query outdated packages (offline or network restricted).")
        if not apply_updates:
            return 0

    if not apply_updates:
        print()
        print("[INFO] Check-only mode complete. Re-run with --apply to upgrade safely.")
        return 0

    specs = []
    for pkg in CORE_PACKAGES:
        try:
            ver = md.version(pkg)
        except md.PackageNotFoundError:
            print(f"[SKIP] {pkg} is not installed; skipping.")
            continue
        major = ver.split(".", 1)[0]
        if major.isdigit():
            specs.append(f"{pkg}>={ver},<{int(major) + 1}")
        else:
            print(f"[WARN] Non-numeric major version for {pkg} ({ver}); skipping.")

    if not specs:
        print("[WARN] No installed core packages found to update.")
        return 0

    print()
    print(f"[INFO] Upgrading within current major versions: {', '.join(specs)}")
    up = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", *specs],
        check=False,
    )
    if up.returncode != 0:
        print("[ERROR] Dependency upgrade failed.")
        return up.returncode

    print("[INFO] Verifying dependency graph with pip check...")
    chk = subprocess.run([sys.executable, "-m", "pip", "check"], check=False)
    return chk.returncode


def cmd_backup(include_artifacts: bool) -> int:
    backups_dir = PROJECT_ROOT / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_path = backups_dir / f"lightphishai_backup_{ts}.zip"
    skip_parts = {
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

    count = 0
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            parts = rel.parts
            if any(part in skip_parts or part.endswith(".egg-info") for part in parts):
                continue
            if path.suffix in {".pyc", ".pyo", ".log"} or rel.name == ".env":
                continue
            if not include_artifacts and parts[0] == "artifacts":
                continue
            zf.write(path, rel)
            count += 1

    size_kb = archive_path.stat().st_size / 1024.0
    print(f"[OK] Archived {count} files to: {archive_path}")
    print(f"[OK] Archive size: {size_kb:.1f} KB")
    return 0


def cmd_has_module(name: str) -> int:
    return 0 if importlib.util.find_spec(name) is not None else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Maintenance helper for LightPhishAI batch scripts.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p_upd = sub.add_parser("update")
    p_upd.add_argument("--apply", action="store_true")
    p_bak = sub.add_parser("backup")
    p_bak.add_argument("--no-artifacts", action="store_true")
    p_mod = sub.add_parser("has-module")
    p_mod.add_argument("name")
    args = ap.parse_args()

    if args.command == "check":
        return cmd_check()
    if args.command == "update":
        return cmd_update(apply_updates=args.apply)
    if args.command == "backup":
        return cmd_backup(include_artifacts=not args.no_artifacts)
    return cmd_has_module(args.name)


if __name__ == "__main__":
    raise SystemExit(main())
