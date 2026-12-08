
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing")
DATASET_PATH = (
    PROJECT_DIR
    / "Dataset"
    / "meajor_cleaned_preprocessed.parquet.gzip"
)

print("Loading dataset...")
df = pd.read_parquet(DATASET_PATH)

# 1. Check the target labels
print("\n--- LABEL COUNTS ---")
print(df["label"].value_counts(dropna=False).sort_index())

print("\n--- LABEL PERCENTAGES ---")
print(
    (df["label"].value_counts(normalize=True, dropna=False) * 100)
    .round(2)
)

# 2. Check label distribution by dataset source
print("\n--- LABELS BY SOURCE ---")
print(pd.crosstab(df["source"], df["label"], dropna=False))

# 3. Check missing values in important columns
print("\n--- IMPORTANT MISSING VALUES ---")
for column in ["label", "subject", "body", "urls", "source"]:
    print(f"{column}: {df[column].isna().sum():,}")

# 4. Check whether missing labels or email bodies exist
print("\n--- ROWS WITH MISSING LABELS ---")
print(df.loc[df["label"].isna(), ["subject", "body", "source"]])

print("\n--- ROWS WITH MISSING BODIES ---")
print(df.loc[df["body"].isna(), ["subject", "source", "label"]])

# 5. Preview emails for each observed label
print("\n--- EMAIL EXAMPLES BY LABEL ---")
for label in sorted(df["label"].dropna().unique()):
    print(f"\nLabel: {label}")
    examples = df.loc[
        df["label"] == label, ["subject", "body", "source"]
    ].head(3)

    for _, row in examples.iterrows():
        print("Source:", row["source"])
        print("Subject:", str(row["subject"])[:150])
        print("Body:", str(row["body"])[:300])
        print("-" * 40)

print("\nAnalysis completed.")
