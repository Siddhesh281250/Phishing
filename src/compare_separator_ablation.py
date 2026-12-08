from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. Paths and dataset
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR
    / "Dataset"
    / "meajor_model_ready.csv"
)

REPORTS_DIR = PROJECT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

df["email_text"] = (
    df["email_text"]
    .fillna("")
    .astype(str)
)

# Training data: TREC6 + TREC7
train_df = df[
    df["source"].isin(["trec6", "trec7"])
].copy()

# Test data: TREC5
test_df = df[
    df["source"] == "trec5"
].copy()

X_train = train_df["email_text"]
y_train = train_df["label"].astype(int)

X_test = test_df["email_text"]
y_test = test_df["label"].astype(int)

print("Training emails:", len(train_df))
print("Testing emails:", len(test_df))


# --------------------------------------------------
# 2. Model factory
# --------------------------------------------------

def create_model():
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


# --------------------------------------------------
# 3. Evaluation function
# --------------------------------------------------

def evaluate_model(name, X_train, y_train, X_test, y_test):
    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    results = {
        "model": name,
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "phishing_precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "phishing_recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "phishing_f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
    }

    return results


# --------------------------------------------------
# 4. Model A: original text
# --------------------------------------------------

print("\nTraining baseline model...")

baseline_results = evaluate_model(
    "Baseline",
    X_train,
    y_train,
    X_test,
    y_test,
)


# --------------------------------------------------
# 5. Model B: remove email_separator token
# --------------------------------------------------

def remove_separator(text):
    # Remove this exact underscore-separated marker.
    return text.replace(
        "email_separator",
        " ",
    )


X_train_without = X_train.map(remove_separator)
X_test_without = X_test.map(remove_separator)

print("Training model without email_separator...")

ablation_results = evaluate_model(
    "Without email_separator",
    X_train_without,
    y_train,
    X_test_without,
    y_test,
)


# --------------------------------------------------
# 6. Compare results
# --------------------------------------------------

results = pd.DataFrame([
    baseline_results,
    ablation_results,
])

results["false_positive_rate"] *= 100
results["false_negative_rate"] *= 100

print("\n--- TREC5 MODEL COMPARISON ---")

print(
    results.round(4).to_string(index=False)
)

output_path = (
    REPORTS_DIR
    / "separator_ablation_comparison.csv"
)

results.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")