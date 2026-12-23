# LightPhishAI Dataset Overview Report

A plain-English health check of your dataset before training or evaluating the phishing detection model.

**Source file:** `data\toy_data.csv`

> **How to preview this report:** Open `EDA_Report.md` in VS Code / Antigravity and press `Ctrl+Shift+V` (or view it on GitHub) to see formatted tables and embedded charts.

## At a Glance

| Check | Value | Status |
| --- | ---: | --- |
| Total examples (rows) | 60 | One website per row |
| Information fields (columns) | 6 | Inputs plus category label |
| Blank cells (missing) | 0 | Every cell is filled in |
| Repeated rows (duplicates) | 0 | No exact duplicate rows |

## What Stands Out at a Glance

- **Category mix:** Legitimate (0): 25 (41.7%); Phishing (1): 35 (58.3%). The groups are fairly balanced.
- **Complete records:** No blank or missing cells were found in any column.
- **No repeated rows:** Every row in the spreadsheet is unique.
- **Repeated screenshot files:** 60 rows point to only 2 unique image file(s) (checked by MD5 fingerprint). Results from image-only tests should be treated cautiously because the model is seeing repeated or placeholder images.
- **Easy numeric clue detected:** `domain_age` has no overlap between Legitimate (400.55 to 3,947.67) and Phishing (4.43 to 298.70). A model can score very high on this dataset by relying mostly on this single column.

## 1. What Each Column Contains

Every row represents one website example, and each column holds one piece of information about it. **Missing cells** shows blank entries, and **Different values** shows how many unique values appear.

| Column | What it means | Data type | Missing cells | Different values |
| --- | --- | --- | ---: | ---: |
| `url` | Website address (text link) analyzed for phishing patterns. | Text (str) | None (0) | 60 |
| `image_path` | File path to the website screenshot linked to this row. | Text (str) | None (0) | 60 |
| `domain_age` | How many days old the domain is (older domains are often more trustworthy). | Decimal number (float64) | None (0) | 60 |
| `ssl_valid` | Whether the site has a valid SSL/HTTPS certificate (1 = yes, 0 = no). | Decimal number (float64) | None (0) | 2 |
| `whois_count` | Count of WHOIS/registration record entries associated with the domain. | Decimal number (float64) | None (0) | 60 |
| `label` | Ground-truth category: 0 = Legitimate website, 1 = Phishing website. | Whole number (int64) | None (0) | 2 |

## 2. Typical Values and Spread

This table summarizes the range and center of every column. A dash (—) simply means that measure does not apply to that type of data (for example, you cannot calculate an average website URL).

| Measure | `url` | `image_path` | `domain_age` | `ssl_valid` | `whois_count` | `label` |
| --- | --- | --- | --- | --- | --- | --- |
| **Filled entries (count)** | 60 | 60 | 60 | 60 | 60 | 60 |
| **Distinct values (unique)** | 60 | 60 | — | — | — | — |
| **Most common value (top)** | https://www.university.org/account/78 | data/images/img_0.png | — | — | — | — |
| **Times most common appears (freq)** | 1 | 1 | — | — | — | — |
| **Average (mean)** | — | — | 1,088.36 | 0.38 | 18.49 | 0.58 |
| **Typical spread (std)** | — | — | 1,315.09 | 0.49 | 21.68 | 0.50 |
| **Lowest value (min)** | — | — | 4.43 | 0 | 0.03 | 0 |
| **Lower quarter / 25% below (25%)** | — | — | 152.53 | 0 | 3.76 | 0 |
| **Middle value / median (50%)** | — | — | 270.29 | 0 | 8.69 | 1 |
| **Upper quarter / 75% below (75%)** | — | — | 2,042.07 | 1 | 29.43 | 1 |
| **Highest value (max)** | — | — | 3,947.67 | 1 | 76.06 | 1 |

## 3. Screenshot Check (Duplicate Image Audit)

Each screenshot is checked using a short **MD5 fingerprint** — a compact code calculated from the image file's bytes. Two files with the same fingerprint are exact copies, even if their filenames differ.

| Metric | Count |
| --- | ---: |
| Image rows checked | 60 |
| Files found | 60 |
| Unique files | 2 |
| Missing files | 0 |

> **Warning:** Although 60 rows list different image filenames, they actually reuse only 2 identical image file(s). This is common in small toy/demo datasets, but real-world evaluation needs unique screenshots for each site.

| MD5 fingerprint | Rows sharing this image | Example file | Categories using it |
| --- | ---: | --- | --- |
| `27f8bc0d` | 35 | `data/images/img_1.png` | Phishing (1): 35 |
| `b282946b` | 25 | `data/images/img_0.png` | Legitimate (0): 25 |

## 4. Visual Charts

Standalone PNG charts saved next to this report to keep this file clean and readable.

### Category Balance

![Category Balance](charts/category_balance.png)

*Shows how many legitimate vs. phishing websites are in the dataset. Roughly even bars make it easier for the model to learn both categories fairly.*

### Where Missing Values Appear

![Where Missing Values Appear](missing_values_heatmap.png)

*Every row is stacked top to bottom and each column runs left to right. A solid dark block means everything is filled in; bright yellow stripes mark blank cells.*

### Relationships Between Numbers (Correlation)

![Relationships Between Numbers (Correlation)](charts/feature_correlation.png)

*Values run from -1 (as one rises, the other falls) to +1 (they rise together). Values near 0 mean little straight-line link. Strong links to `label` highlight the strongest clues.*

### Website Address (URL) Length

![Website Address (URL) Length](charts/url_length_distribution.png)

*Shows how short or long the URLs are in each category. Phishing links often add extra words, subdomains, or numbers to imitate real sites.*

---

*Generated automatically by LightPhishAI (`python -m lightphishai.analysis.eda_report`). Summary statistics are also saved to `EDA_Report.xlsx`.*
