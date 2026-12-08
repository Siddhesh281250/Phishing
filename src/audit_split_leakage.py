
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(
    r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing"
)
DATASET_FILE = PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"

print("Loading prepared dataset...")
df = pd.read_csv(DATASET_FILE)

# Reproduce the original model's input preparation.
X = df["email_text"].fillna("").astype(str)
y = df["label"].astype(int)

# Reproduce the original train/test split.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Count the unique email texts in the training set.
train_texts = set(X_train.str.strip())

# Find test emails whose exact text also occurs in training.
test_texts = X_test.str.strip()
overlap_mask = test_texts.isin(train_texts)

overlapping_test_rows = int(overlap_mask.sum())
total_test_rows = len(X_test)

print("\n--- TRAIN/TEST DUPLICATE OVERLAP ---")
print("Training samples:", len(X_train))
print("Testing samples:", total_test_rows)
print("Test rows with text also in training:", overlapping_test_rows)
print(
    "Percentage of test rows overlapping:",
    f"{overlapping_test_rows / total_test_rows * 100:.2f}%"
)

# Examine the labels of overlapping test rows.
overlap_labels = y_test.reset_index(drop=True)[
    overlap_mask.reset_index(drop=True)
]

print("\nOverlapping test rows by actual label:")
print(overlap_labels.value_counts().sort_index())

# Report test rows that do not have an exact text match in training.
print(
    "\nTest rows without an exact training-text match:",
    total_test_rows - overlapping_test_rows,
)