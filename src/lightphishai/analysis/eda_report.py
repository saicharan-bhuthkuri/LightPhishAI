import argparse
import hashlib
import html
import importlib
import math
import os
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from lightphishai.data.dataset import resolve_image_path
from lightphishai.utils.paths import DEFAULT_CSV_PATH, DEFAULT_IMAGE_DIR, REPORTS_DIR

_COLUMN_DESCRIPTIONS: Dict[str, str] = {
    "url": "Website address (text link) analyzed for phishing patterns.",
    "image_path": "File path to the website screenshot linked to this row.",
    "domain_age": "How many days old the domain is (older domains are often more trustworthy).",
    "ssl_valid": "Whether the site has a valid SSL/HTTPS certificate (1 = yes, 0 = no).",
    "whois_count": "Count of WHOIS/registration record entries associated with the domain.",
    "label": "Ground-truth category: 0 = Legitimate website, 1 = Phishing website.",
}

_STAT_LABELS: Dict[str, str] = {
    "count": "Filled entries (count)",
    "unique": "Distinct values (unique)",
    "top": "Most common value (top)",
    "freq": "Times most common appears (freq)",
    "mean": "Average (mean)",
    "std": "Typical spread (std)",
    "min": "Lowest value (min)",
    "25%": "Lower quarter / 25% below (25%)",
    "50%": "Middle value / median (50%)",
    "75%": "Upper quarter / 75% below (75%)",
    "max": "Highest value (max)",
}


def _friendly_dtype(dtype_str: str) -> str:
    low = dtype_str.lower()
    if "bool" in low:
        return f"Yes / No flag ({dtype_str})"
    if "int" in low:
        return f"Whole number ({dtype_str})"
    if "float" in low:
        return f"Decimal number ({dtype_str})"
    if "datetime" in low:
        return f"Date / time ({dtype_str})"
    return f"Text ({dtype_str})"


def _friendly_label(value: object) -> str:
    if value == 0 or value == 0.0:
        return "Legitimate (0)"
    if value == 1 or value == 1.0:
        return "Phishing (1)"
    return str(value)


def _format_cell_md(value: object) -> str:
    if value is None or value is pd.NA or value is pd.NaT:
        return "—"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.2f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _audit_images(
    df: pd.DataFrame, data_path: str
) -> Tuple[int, int, int, List[Tuple[str, int, str, str]]]:
    """Return (found_count, missing_count, unique_count, top_duplicates)."""
    csv_dir = os.path.join(os.path.dirname(os.path.abspath(data_path)), "images")
    img_dir = csv_dir if os.path.isdir(csv_dir) else DEFAULT_IMAGE_DIR

    has_label = "label" in df.columns
    hash_rows: Dict[str, List[Tuple[str, Optional[str]]]] = {}
    missing_imgs = 0
    found_imgs = 0

    for idx, raw in enumerate(df["image_path"].astype(str).tolist()):
        resolved = resolve_image_path(raw, image_dir=img_dir)
        if os.path.exists(resolved):
            found_imgs += 1
            with open(resolved, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()[:8]
            lbl_text = _friendly_label(df["label"].iloc[idx]) if has_label else None
            hash_rows.setdefault(digest, []).append((raw, lbl_text))
        else:
            missing_imgs += 1

    duplicates: List[Tuple[str, int, str, str]] = []
    for digest, entries in sorted(hash_rows.items(), key=lambda kv: -len(kv[1])):
        if len(entries) > 1:
            sample_path = entries[0][0]
            if has_label:
                lbl_counts: Dict[str, int] = {}
                for _, lbl in entries:
                    if lbl is not None:
                        lbl_counts[lbl] = lbl_counts.get(lbl, 0) + 1
                breakdown = ", ".join(f"{k}: {v}" for k, v in sorted(lbl_counts.items()))
            else:
                breakdown = "Not labeled"
            duplicates.append((digest, len(entries), sample_path, breakdown))

    return found_imgs, missing_imgs, len(hash_rows), duplicates


def _build_takeaways(
    df: pd.DataFrame,
    dup_rows: int,
    missing_total: int,
    missing_by_col: Dict[str, int],
    img_summary: Optional[Tuple[int, int, int, List[Tuple[str, int, str, str]]]],
    num_cols: List[str],
) -> List[str]:
    notes: List[str] = []
    total_rows = len(df)

    if "label" in df.columns and total_rows > 0:
        counts = df["label"].value_counts().sort_index()
        parts = [
            f"{_friendly_label(k)}: {v} ({(v / total_rows) * 100:.1f}%)"
            for k, v in counts.items()
        ]
        ratio = (
            (max(counts.tolist()) / min(counts.tolist()))
            if len(counts) > 1 and min(counts.tolist()) > 0
            else 1.0
        )
        balance_note = (
            "The groups are fairly balanced."
            if ratio <= 1.5
            else "One group is noticeably larger than the other, so check precision, recall, and F1 rather than accuracy alone."
        )
        notes.append(f"**Category mix:** {'; '.join(parts)}. {balance_note}")

    if missing_total == 0:
        notes.append("**Complete records:** No blank or missing cells were found in any column.")
    else:
        affected = [f"`{k}` ({v})" for k, v in missing_by_col.items() if v > 0]
        notes.append(
            f"**Missing values:** {missing_total} blank cell(s) found across "
            f"{', '.join(affected)}. Fill or remove them before training."
        )

    if dup_rows == 0:
        notes.append("**No repeated rows:** Every row in the spreadsheet is unique.")
    else:
        notes.append(
            f"**Repeated rows:** {dup_rows} exact duplicate row(s) were found. "
            "Remove duplicates before splitting train and test sets."
        )

    if img_summary is not None:
        found_imgs, missing_imgs, unique_imgs, _ = img_summary
        if missing_imgs > 0:
            notes.append(
                f"**Missing screenshots:** {missing_imgs} of {total_rows} image path(s) "
                "could not be found on disk and would fall back to black placeholders during training."
            )
        if found_imgs > 0 and unique_imgs < found_imgs:
            notes.append(
                f"**Repeated screenshot files:** {found_imgs} rows point to only "
                f"{unique_imgs} unique image file(s) (checked by MD5 fingerprint). "
                "Results from image-only tests should be treated cautiously because the model is seeing repeated or placeholder images."
            )
        elif found_imgs > 0:
            notes.append(
                f"**Unique screenshots:** All {found_imgs} found screenshot files are distinct."
            )

    if "label" in df.columns:
        unique_lbls = set(df["label"].dropna().tolist())
        if unique_lbls == {0, 1}:
            legit = df[df["label"] == 0]
            phish = df[df["label"] == 1]
            for col in num_cols:
                if col == "label":
                    continue
                l_vals = legit[col].dropna()
                p_vals = phish[col].dropna()
                if len(l_vals) == 0 or len(p_vals) == 0:
                    continue
                if float(l_vals.min()) > float(p_vals.max()) or float(p_vals.min()) > float(l_vals.max()):
                    notes.append(
                        f"**Easy numeric clue detected:** `{col}` has no overlap between "
                        f"Legitimate ({float(l_vals.min()):,.2f} to {float(l_vals.max()):,.2f}) and "
                        f"Phishing ({float(p_vals.min()):,.2f} to {float(p_vals.max()):,.2f}). "
                        "A model can score very high on this dataset by relying mostly on this single column."
                    )

    return notes


def _save_charts(
    df: pd.DataFrame,
    target_dir: str,
    num_cols: List[str],
    show: bool = False,
) -> List[Tuple[str, str, str]]:
    """Save clean standalone PNG charts and return (title, relative_md_path, caption) list."""
    charts_dir = os.path.join(target_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    total_rows = len(df)
    saved: List[Tuple[str, str, str]] = []

    if "label" in df.columns:
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        counts = df["label"].value_counts().sort_index()
        x_labels = [_friendly_label(k) for k in counts.index]
        y_vals = counts.tolist()
        bar_colors = ["#2563eb", "#dc2626", "#0d9488", "#d97706"]
        bars = ax.bar(
            x_labels,
            y_vals,
            color=[bar_colors[i % len(bar_colors)] for i in range(len(y_vals))],
        )
        ax.set_title("Number of Examples per Category")
        ax.set_ylabel("Number of websites")
        ax.set_ylim(0, max(y_vals) * 1.18 if y_vals else 1)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        for bar, val in zip(bars, y_vals):
            pct = (val / total_rows * 100) if total_rows > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + (max(y_vals) * 0.03 if y_vals else 0.1),
                f"{val} ({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig.tight_layout()
        fig.savefig(os.path.join(charts_dir, "category_balance.png"), dpi=130)
        plt.close(fig)
        saved.append(
            (
                "Category Balance",
                "charts/category_balance.png",
                "Shows how many legitimate vs. phishing websites are in the dataset. Roughly even bars make it easier for the model to learn both categories fairly.",
            )
        )

    heatmap_path = os.path.join(target_dir, "missing_values_heatmap.png")
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    sns.heatmap(df.isnull(), cbar=False, ax=ax, cmap=["#1e293b", "#facc15"])
    ax.set_title("Map of Blank (Missing) Cells")
    ax.set_ylabel("Row number")
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=130)
    print(f"[SUCCESS] Missing values heatmap saved to: {heatmap_path}")
    if show:
        plt.show()
    plt.close(fig)
    saved.append(
        (
            "Where Missing Values Appear",
            "missing_values_heatmap.png",
            "Every row is stacked top to bottom and each column runs left to right. A solid dark block means everything is filled in; bright yellow stripes mark blank cells.",
        )
    )

    if len(num_cols) >= 2:
        fig, ax = plt.subplots(figsize=(6.0, 4.4))
        sns.heatmap(
            df[num_cols].corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            ax=ax,
        )
        ax.set_title("How Numeric Fields Move Together")
        fig.tight_layout()
        fig.savefig(os.path.join(charts_dir, "feature_correlation.png"), dpi=130)
        plt.close(fig)
        saved.append(
            (
                "Relationships Between Numbers (Correlation)",
                "charts/feature_correlation.png",
                "Values run from -1 (as one rises, the other falls) to +1 (they rise together). Values near 0 mean little straight-line link. Strong links to `label` highlight the strongest clues.",
            )
        )

    if "url" in df.columns:
        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        lengths = df["url"].astype(str).str.len()
        if "label" in df.columns:
            uniq_lbls = sorted(df["label"].dropna().unique().tolist())
            hist_colors = ["#2563eb", "#dc2626", "#0d9488", "#d97706"]
            for i, lbl in enumerate(uniq_lbls):
                ax.hist(
                    lengths[df["label"] == lbl],
                    bins=12,
                    alpha=0.65,
                    label=_friendly_label(lbl),
                    color=hist_colors[i % len(hist_colors)],
                )
            ax.legend()
        else:
            ax.hist(lengths, bins=12, color="#4f46e5", alpha=0.8)
        ax.set_title("Length of Website Addresses (URLs)")
        ax.set_xlabel("Number of characters in URL")
        ax.set_ylabel("Number of websites")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        fig.tight_layout()
        fig.savefig(os.path.join(charts_dir, "url_length_distribution.png"), dpi=130)
        plt.close(fig)
        saved.append(
            (
                "Website Address (URL) Length",
                "charts/url_length_distribution.png",
                "Shows how short or long the URLs are in each category. Phishing links often add extra words, subdomains, or numbers to imitate real sites.",
            )
        )

    return saved


def _write_markdown_report(
    df: pd.DataFrame,
    data_path: str,
    md_path: str,
    img_summary: Optional[Tuple[int, int, int, List[Tuple[str, int, str, str]]]],
    num_cols: List[str],
    charts: List[Tuple[str, str, str]],
) -> None:
    total_rows = len(df)
    total_cols = len(df.columns)
    dup_rows = int(df.duplicated().sum())
    missing_series = df.isnull().sum()
    missing_by_col = {str(k): int(v) for k, v in missing_series.items()}
    missing_total = sum(missing_by_col.values())

    takeaways = _build_takeaways(df, dup_rows, missing_total, missing_by_col, img_summary, num_cols)

    lines: List[str] = [
        "# LightPhishAI Dataset Overview Report",
        "",
        "A plain-English health check of your dataset before training or evaluating the phishing detection model.",
        "",
        f"**Source file:** `{data_path}`",
        "",
        "> **How to preview this report:** Open `EDA_Report.md` in VS Code / Antigravity and press `Ctrl+Shift+V` (or view it on GitHub) to see formatted tables and embedded charts.",
        "",
        "## At a Glance",
        "",
        "| Check | Value | Status |",
        "| --- | ---: | --- |",
        f"| Total examples (rows) | {total_rows:,} | One website per row |",
        f"| Information fields (columns) | {total_cols} | Inputs plus category label |",
        f"| Blank cells (missing) | {missing_total:,} | {'Every cell is filled in' if missing_total == 0 else 'Review Section 1 below'} |",
        f"| Repeated rows (duplicates) | {dup_rows:,} | {'No exact duplicate rows' if dup_rows == 0 else 'Consider removing duplicates'} |",
        "",
        "## What Stands Out at a Glance",
        "",
    ]
    for item in takeaways:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## 1. What Each Column Contains",
            "",
            "Every row represents one website example, and each column holds one piece of information about it. **Missing cells** shows blank entries, and **Different values** shows how many unique values appear.",
            "",
            "| Column | What it means | Data type | Missing cells | Different values |",
            "| --- | --- | --- | ---: | ---: |",
        ]
    )
    for col in df.columns:
        meaning = _COLUMN_DESCRIPTIONS.get(col, "Custom field included in the dataset.")
        dtype_text = _friendly_dtype(str(df[col].dtype))
        miss_count = missing_by_col[col]
        miss_text = "None (0)" if miss_count == 0 else f"**{miss_count} missing**"
        uniq_count = df[col].nunique()
        lines.append(f"| `{col}` | {meaning} | {dtype_text} | {miss_text} | {uniq_count:,} |")

    desc_df = df.describe(include="all")
    cols_header = " | ".join(f"`{c}`" for c in desc_df.columns)
    cols_sep = " | ".join("---" for _ in desc_df.columns)
    lines.extend(
        [
            "",
            "## 2. Typical Values and Spread",
            "",
            "This table summarizes the range and center of every column. A dash (—) simply means that measure does not apply to that type of data (for example, you cannot calculate an average website URL).",
            "",
            f"| Measure | {cols_header} |",
            f"| --- | {cols_sep} |",
        ]
    )
    for idx_label in desc_df.index:
        raw_stat = str(idx_label)
        friendly_stat = _STAT_LABELS.get(raw_stat, raw_stat)
        vals = " | ".join(_format_cell_md(desc_df.loc[idx_label, c]) for c in desc_df.columns)
        lines.append(f"| **{friendly_stat}** | {vals} |")

    if img_summary is not None:
        found_imgs, missing_imgs, unique_imgs, duplicates = img_summary
        if missing_imgs > 0:
            status_msg = (
                f"**Warning:** {missing_imgs} image path(s) could not be found on disk. "
                "Missing images are replaced with blank black images when the model runs."
            )
        elif unique_imgs < found_imgs:
            status_msg = (
                f"**Warning:** Although {found_imgs} rows list different image filenames, they actually reuse only "
                f"{unique_imgs} identical image file(s). This is common in small toy/demo datasets, "
                "but real-world evaluation needs unique screenshots for each site."
            )
        else:
            status_msg = f"**OK:** All {found_imgs} screenshot files exist on disk and have distinct contents."

        lines.extend(
            [
                "",
                "## 3. Screenshot Check (Duplicate Image Audit)",
                "",
                "Each screenshot is checked using a short **MD5 fingerprint** — a compact code calculated from the image file's bytes. Two files with the same fingerprint are exact copies, even if their filenames differ.",
                "",
                "| Metric | Count |",
                "| --- | ---: |",
                f"| Image rows checked | {total_rows} |",
                f"| Files found | {found_imgs} |",
                f"| Unique files | {unique_imgs} |",
                f"| Missing files | {missing_imgs} |",
                "",
                f"> {status_msg}",
            ]
        )
        if duplicates:
            lines.extend(
                [
                    "",
                    "| MD5 fingerprint | Rows sharing this image | Example file | Categories using it |",
                    "| --- | ---: | --- | --- |",
                ]
            )
            for digest, count, sample, breakdown in duplicates[:10]:
                lines.append(f"| `{digest}` | {count} | `{sample}` | {breakdown} |")

    lines.extend(
        [
            "",
            "## 4. Visual Charts",
            "",
            "Standalone PNG charts saved next to this report to keep this file clean and readable.",
        ]
    )
    for title, rel_path, caption in charts:
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                f"![{title}]({rel_path})",
                "",
                f"*{caption}*",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "*Generated automatically by LightPhishAI (`python -m lightphishai.analysis.eda_report`). Summary statistics are also saved to `EDA_Report.xlsx`.*",
            "",
        ]
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_clean_html_report(
    data_path: str,
    html_path: str,
    charts: List[Tuple[str, str, str]],
) -> None:
    """Write a lightweight optional HTML page linking the external PNG charts (no base64 bloat)."""
    cards = "\n".join(
        f'<section><h2>{html.escape(title)}</h2><img src="{html.escape(rel_path)}" alt="{html.escape(title)}" style="max-width:100%;height:auto;">'
        f"<p>{html.escape(caption)}</p></section>"
        for title, rel_path, caption in charts
    )
    page = (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>LightPhishAI Dataset Charts</title></head>"
        f"<body style=\"font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;\">"
        f"<h1>LightPhishAI Dataset Charts</h1><p>Source: <code>{html.escape(data_path)}</code>. "
        "See <code>EDA_Report.md</code> for the full plain-English report.</p>"
        f"{cards}</body></html>\n"
    )
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)


def generate_eda_report(
    data_path: str = DEFAULT_CSV_PATH,
    out_dir: Optional[str] = None,
    show: bool = False,
    html_report: bool = False,
) -> None:
    target_dir = out_dir or str(REPORTS_DIR)
    os.makedirs(target_dir, exist_ok=True)

    print(f"[INFO] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"[INFO] Shape: {df.shape}")

    print("\n[INFO] Basic Information:")
    df.info()
    print("\n[INFO] Missing Values:")
    print(df.isnull().sum())

    summary = df.describe(include="all")
    excel_path = os.path.join(target_dir, "EDA_Report.xlsx")
    summary.to_excel(excel_path)
    print(f"[SUCCESS] Summary saved to Excel: {excel_path}")

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    img_summary: Optional[Tuple[int, int, int, List[Tuple[str, int, str, str]]]] = None
    if "image_path" in df.columns:
        img_summary = _audit_images(df, data_path)

    charts = _save_charts(df, target_dir, num_cols, show=show)

    md_path = os.path.join(target_dir, "EDA_Report.md")
    _write_markdown_report(df, data_path, md_path, img_summary, num_cols, charts)
    print(f"[SUCCESS] Markdown EDA report saved to: {md_path}")

    if html_report:
        html_path = os.path.join(target_dir, "EDA_Report.html")
        try:
            ydata_mod = importlib.import_module("ydata_profiling")
            profile_cls = getattr(ydata_mod, "ProfileReport")
            profile = profile_cls(df, title="LightPhishAI Dataset EDA", explorative=True)
            profile.to_file(html_path)
            print(f"[SUCCESS] Interactive HTML report saved (ydata-profiling): {html_path}")
        except ImportError:
            _write_clean_html_report(data_path, html_path, charts)
            print(f"[SUCCESS] Lightweight HTML chart page saved to: {html_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate EDA reports for a LightPhishAI CSV dataset.")
    ap.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to CSV dataset")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to artifacts/reports)")
    ap.add_argument("--show", action="store_true", help="Display the heatmap window interactively")
    ap.add_argument("--html", action="store_true", help="Also write an optional HTML report")
    args = ap.parse_args()
    generate_eda_report(args.csv, out_dir=args.out_dir, show=args.show, html_report=args.html)
