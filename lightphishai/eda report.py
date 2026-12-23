import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pandas_profiling import ProfileReport

# Set dataset path
DATA_PATH = r"C:\Users\avula\slk projects\Mrs. Gaddam Lakshmi\LightPhishAI\data\toy_data.csv"  # change this to your actual dataset file

# Step 1: Load data
print("[INFO] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("[INFO] Dataset loaded successfully!")
print(f"[INFO] Shape: {df.shape}")

# Step 2: Basic summaryghcmh
print("\n[INFO] Basic Information:")
print(df.info())
print("\n[INFO] Missing Values:")
print(df.isnull().sum())

# Step 3: Statistical summary
summary = df.describe(include='all')
print("\n[INFO] Summary statistics generated!")

# Step 4: Save summary to Excel
excel_path = os.path.join(os.path.dirname(DATA_PATH), "EDA_Report.xlsx")
summary.to_excel(excel_path)
print(f"[SUCCESS] Summary saved to Excel: {excel_path}")

# Step 5: Generate full profile report (interactive HTML)
html_path = os.path.join(os.path.dirname(DATA_PATH), "EDA_Report.html")
profile = ProfileReport(df, title="LightPhishAI Dataset EDA", explorative=True)
profile.to_file(html_path)
print(f"[SUCCESS] Interactive EDA report saved to HTML: {html_path}")

# Step 6: Optional — Quick visualization
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(DATA_PATH), "missing_values_heatmap.png"))
plt.show()
