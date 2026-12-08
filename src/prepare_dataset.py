
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing")
DATA_DIR = PROJECT_DIR / "Dataset"

INPUT_FILE = DATA_DIR / "meajor_cleaned_preprocessed.parquet.gzip"
OUTPUT_FILE = DATA_DIR / "meajor_model_ready.csv"

print("Loading dataset...")
df = pd.read_parquet(INPUT_FILE)

print("Original rows:", len(df))

# Remove rows without a usable target label.
df = df.dropna(subset=["label"]).copy()

# Ensure labels are binary integers.
df = df[df["label"].isin([0, 1])].copy()
df["label"] = df["label"].astype(int)

# Remove exact duplicate rows.
df = df.drop_duplicates().copy()

# Combine subject and body for text-based ML.
df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")

df["email_text"] = (
    "Subject: " + df["subject"].astype(str)
    + "\nBody: " + df["body"].astype(str)
).str.strip()

# Keep emails that contain at least some text.
df = df[df["email_text"].str.strip().ne(
    "Subject: \nBody:"
)].copy()

# Check results.
print("\n--- CLEAN DATASET ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n--- LABEL COUNTS ---")
print(df["label"].value_counts().sort_index())

print("\n--- LABEL MEANING ---")
print("0 = Benign / legitimate")
print("1 = Phishing")

print("\n--- MISSING TEXT ---")
print("Empty email text:", df["email_text"].str.strip().eq("").sum())

# Save a copy; retain the original dataset unchanged.
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

print("\nSaved cleaned dataset to:")
print(OUTPUT_FILE)
