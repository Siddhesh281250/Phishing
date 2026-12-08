
from pathlib import Path

import pandas as pd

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

DATASET_FILE = (
    PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"
)

print("Loading prepared dataset...")
df = pd.read_csv(DATASET_FILE)

# Keep only records with a recognized source and valid binary label.
df = df.dropna(subset=["source", "label"]).copy()
df = df[df["label"].isin([0, 1])].copy()

df["label"] = df["label"].astype(int)
df["email_text"] = df["email_text"].fillna("").astype(str).str.strip()

# Use the same model configuration as the original baseline.
def build_model():
    return Pipeline([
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


sources = sorted(df["source"].unique())

print("\nSource counts:")
print(df["source"].value_counts())

results = []

for held_out_source in sources:
    print("\n" + "=" * 60)
    print(f"HELD-OUT SOURCE: {held_out_source}")
    print("=" * 60)

    # The held-out source is excluded from all training operations.
    train_df = df[df["source"] != held_out_source].copy()
    test_df = df[df["source"] == held_out_source].copy()

    X_train = train_df["email_text"]
    y_train = train_df["label"]

    X_test = test_df["email_text"]
    y_test = test_df["label"]

    print("Training sources:")
    print(train_df["source"].value_counts())

    print("\nTraining samples:", len(train_df))
    print("Testing samples:", len(test_df))

    print("\nTest label counts:")
    print(y_test.value_counts().sort_index())

    model = build_model()

    print("\nTraining model...")
    model.fit(X_train, y_train)

    print("Evaluating model...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label=1, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label=1, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label=1, zero_division=0
    )

    print("\n--- RESULTS ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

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

    results.append({
        "Held-out source": held_out_source,
        "Training samples": len(train_df),
        "Test samples": len(test_df),
        "Accuracy": accuracy,
        "Phishing precision": precision,
        "Phishing recall": recall,
        "Phishing F1": f1,
    })

print("\n" + "=" * 60)
print("FINAL SOURCE-AWARE COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

