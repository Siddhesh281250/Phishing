
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing"
)

DATASET_FILE = (
    PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"
)

print("Loading prepared dataset...")
df = pd.read_csv(DATASET_FILE)

print("\n--- SOURCE COUNTS ---")
print(df["source"].value_counts(dropna=False))

print("\n--- SOURCE BY LABEL ---")
print(
    pd.crosstab(
        df["source"],
        df["label"],
        margins=True,
        dropna=False,
    )
)

print("\n--- LABEL DISTRIBUTION WITHIN EACH SOURCE ---")
print(
    pd.crosstab(
        df["source"],
        df["label"],
        normalize="index",
        dropna=False,
    ).round(4)
)
