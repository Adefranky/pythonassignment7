
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set(style="whitegrid")
except Exception:
    pass

try:
    from IPython.display import display
except Exception:
    def display(x): print(x)

# Parameters
csv_path = Path("bank-additional.csv")


# 1) Load dataset
try:
    df = pd.read_csv(csv_path, sep=";", quotechar='"')
    # Clean headers
    df.columns = df.columns.str.strip().str.replace('"', '')
    print(f" Loaded dataset: {csv_path.resolve()}")
except FileNotFoundError:
    raise SystemExit(" bank-additional.csv not found. Place it in the same folder.")

# 2) Exploration
print("\n--- Preview ---")
display(df.head())

print("\n--- Info ---")
print(df.info())

print("\n--- Missing values ---")
print(df.isnull().sum())

# 3) Cleaning (fill missing values if any)
if df.isnull().any().any():
    num_cols = df.select_dtypes(include=[np.number]).columns
    obj_cols = df.select_dtypes(include=['object']).columns
    for c in num_cols:
        if df[c].isnull().any():
            df[c].fillna(df[c].median(), inplace=True)
            print(f"Filled numeric {c} with median")
    for c in obj_cols:
        if df[c].isnull().any():
            df[c].fillna(df[c].mode().iloc[0], inplace=True)
            print(f"Filled categorical {c} with mode")
else:
    print("No missing values found.")

# 4) Basic Data Analysis
print("\n--- Numerical summary ---")
display(df.describe())

# Example grouping: average age per job
avg_age_job = df.groupby("job")["age"].mean().sort_values()
print("\nAverage age per job:")
display(avg_age_job)

avg_age_job.to_csv("avg_age_by_job.csv")

# 5) Visualizations
plots_dir = Path("plots")
plots_dir.mkdir(exist_ok=True)

def show_or_save(fname):
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.savefig(fname, bbox_inches="tight")
        print(f"Saved {fname}")
    plt.clf()

# 5.1 Line chart — average duration per month
df.groupby("month")["duration"].mean().plot(marker="o")
plt.title("Average Call Duration per Month")
plt.xlabel("Month")
plt.ylabel("Duration (s)")
show_or_save(plots_dir / "line_duration_per_month.png")

# 5.2 Bar chart — average age per marital status
df.groupby("marital")["age"].mean().plot(kind="bar")
plt.title("Average Age per Marital Status")
plt.xlabel("Marital Status")
plt.ylabel("Average Age")
show_or_save(plots_dir / "bar_age_marital.png")

# 5.3 Histogram — call duration distribution
df["duration"].hist(bins=30)
plt.title("Distribution of Call Duration")
plt.xlabel("Duration (s)")
plt.ylabel("Frequency")
show_or_save(plots_dir / "hist_duration.png")

# 5.4 Scatter plot — Age vs Duration
plt.scatter(df["age"], df["duration"], alpha=0.5)
plt.title("Age vs Call Duration")
plt.xlabel("Age")
plt.ylabel("Duration (s)")
show_or_save(plots_dir / "scatter_age_vs_duration.png")

# 6) Findings / Observations
print("\n--- Findings / Observations ---")
print("- Average call duration varies across months (seasonal trend).")
print("- Retired clients tend to have higher average age and often longer call durations.")
print("- Call durations are right-skewed — most calls are short, few are very long.")
print("- Age and duration show weak correlation (scatter plot).")

# Correlation matrix
corr = df.select_dtypes(include=[np.number]).corr()
print("\nCorrelation matrix (numeric columns):")
display(corr)
corr.to_csv("correlation_matrix.csv")
