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

df = df.dropna(subset=["source", "label"]).copy()
df["label"] = df["label"].astype(int)
df["email_text"] = (
    df["email_text"].fillna("").astype(str).str.strip()
)

# Count how many different sources contain each exact text.
source_counts = df.groupby("email_text")["source"].nunique()

cross_source_texts = source_counts[source_counts > 1]

print("\n--- CROSS-SOURCE DUPLICATE AUDIT ---")
print("Unique email texts:", df["email_text"].nunique())
print(
    "Unique texts appearing in multiple sources:",
    len(cross_source_texts),
)

# Measure overlap for each held-out-source experiment.
for held_out_source in sorted(df["source"].unique()):
    train_df = df[df["source"] != held_out_source]
    test_df = df[df["source"] == held_out_source]

    training_texts = set(train_df["email_text"])
    overlap_mask = test_df["email_text"].isin(training_texts)

    overlap_rows = int(overlap_mask.sum())
    test_rows = len(test_df)

    print(f"\nHeld-out source: {held_out_source}")
    print("Test rows:", test_rows)
    print("Rows also represented in training:", overlap_rows)
    print(
        "Overlap percentage:",
        f"{overlap_rows / test_rows * 100:.2f}%"
    )