
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

PROJECT_DIR = Path(
    r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing"
)

DATASET_FILE = PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODEL_DIR / "phishing_text_model_grouped.joblib"

print("Loading prepared dataset...")
df = pd.read_csv(DATASET_FILE)

X = df["email_text"].fillna("").astype(str).str.strip()
y = df["label"].astype(int)

# Each distinct email text belongs to one group.
groups = X

print("\nDataset size:", len(df))
print("\nLabel counts:")
print(y.value_counts().sort_index())

# Split groups rather than individual rows.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Verify that no exact email text occurs in both sets.
overlap = set(X_train).intersection(set(X_test))

print("Exact text overlap:", len(overlap))

if overlap:
    raise ValueError("Duplicate text leakage detected!")

# Build the same baseline model as before.
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=100_000,
            sublinear_tf=True,
            min_df=2,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    ),
])

print("\nTraining model...")
model.fit(X_train, y_train)

print("Evaluating on duplicate-safe test data...")
predictions = model.predict(X_test)

print("\n--- GROUPED MODEL RESULTS ---")
print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
print(
    f"Precision: "
    f"{precision_score(y_test, predictions, pos_label=1, zero_division=0):.4f}"
)
print(
    f"Recall:    "
    f"{recall_score(y_test, predictions, pos_label=1, zero_division=0):.4f}"
)
print(
    f"F1-score:  "
    f"{f1_score(y_test, predictions, pos_label=1, zero_division=0):.4f}"
)

print("\n--- CLASSIFICATION REPORT ---")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Benign", "Phishing"],
        digits=4,
        zero_division=0,
    )
)

print("\n--- CONFUSION MATRIX ---")
print("Rows = actual class; columns = predicted class")
print("Order: Benign, Phishing")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_FILE)

print("\nGrouped evaluation model saved to:")
print(MODEL_FILE)
