import argparse
import importlib
import os
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from lightphishai.utils.paths import DEFAULT_CSV_PATH, REPORTS_DIR


def generate_eda_report(
    data_path: str = DEFAULT_CSV_PATH,
    out_dir: Optional[str] = None,
    show: bool = False,
) -> None:
    target_dir = out_dir or str(REPORTS_DIR)
    os.makedirs(target_dir, exist_ok=True)

    print(f"[INFO] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"[INFO] Shape: {df.shape}")

    # Basic summary
    print("\n[INFO] Basic Information:")
    df.info()
    print("\n[INFO] Missing Values:")
    print(df.isnull().sum())

    summary = df.describe(include="all")
    excel_path = os.path.join(target_dir, "EDA_Report.xlsx")
    summary.to_excel(excel_path)
    print(f"[SUCCESS] Summary saved to Excel: {excel_path}")

    try:
        ydata_mod = importlib.import_module("ydata_profiling")
        profile_cls = getattr(ydata_mod, "ProfileReport")
        html_path = os.path.join(target_dir, "EDA_Report.html")
        profile = profile_cls(df, title="LightPhishAI Dataset EDA", explorative=True)
        profile.to_file(html_path)
        print(f"[SUCCESS] Interactive EDA report saved to HTML: {html_path}")
    except ImportError:
        print(
            "[WARN] 'ydata-profiling' is not installed; skipped interactive HTML report. "
            "Install with: pip install -e \".[eda]\""
        )

    heatmap_path = os.path.join(target_dir, "missing_values_heatmap.png")
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False)
    plt.title("Missing Values Heatmap")
    plt.tight_layout()
    plt.savefig(heatmap_path)
    print(f"[SUCCESS] Missing values heatmap saved to: {heatmap_path}")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate EDA reports for a LightPhishAI CSV dataset.")
    ap.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to CSV dataset")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to artifacts/reports)")
    ap.add_argument("--show", action="store_true", help="Display the heatmap window interactively")
    args = ap.parse_args()
    generate_eda_report(args.csv, out_dir=args.out_dir, show=args.show)
