from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR
    / "Dataset"
    / "meajor_model_ready.csv"
)

REPORTS_DIR = PROJECT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load and prepare the dataset
# --------------------------------------------------

df = pd.read_csv(DATASET_PATH)

df["email_text"] = (
    df["email_text"]
    .fillna("")
    .astype(str)
)

# Train on TREC6 and TREC7.
train_df = df[
    df["source"].isin(["trec6", "trec7"])
].copy()

# Test on TREC5.
test_df = df[
    df["source"] == "trec5"
].copy()

X_train = train_df["email_text"]
y_train = train_df["label"].astype(int)

X_test = test_df["email_text"]
y_test = test_df["label"].astype(int)

print("Dataset loaded successfully.")
print(f"Training emails: {len(train_df):,}")
print(f"Testing emails:  {len(test_df):,}")


# --------------------------------------------------
# 3. Define and train the model
# --------------------------------------------------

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

print("\nTraining model on TREC6 and TREC7...")

model.fit(X_train, y_train)

print("Training completed.")


# --------------------------------------------------
# 4. Calculate phishing scores
# --------------------------------------------------

probabilities = model.predict_proba(X_test)

classifier = model.named_steps["classifier"]

phishing_column = list(classifier.classes_).index(1)

phishing_scores = probabilities[:, phishing_column]


# --------------------------------------------------
# 5. Define thresholds to evaluate
# --------------------------------------------------

thresholds = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
]

results = []


# --------------------------------------------------
# 6. Evaluate each threshold
# --------------------------------------------------

print("\nEvaluating classification thresholds...")

for threshold in thresholds:

    # Predict phishing when the score meets the threshold.
    predictions = (
        phishing_scores >= threshold
    ).astype(int)

    # Confusion matrix:
    # [[TN, FP],
    #  [FN, TP]]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    # False-positive rate:
    # Legitimate emails incorrectly flagged as phishing.

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    # False-negative rate:
    # Phishing emails incorrectly classified as benign.

    fnr = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0.0
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
    })


# --------------------------------------------------
# 7. Display the comparison
# --------------------------------------------------

summary = pd.DataFrame(results)

percentage_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "false_positive_rate",
    "false_negative_rate",
]

display_summary = summary.copy()

display_summary[percentage_columns] = (
    display_summary[percentage_columns] * 100
).round(2)

print("\n" + "=" * 100)
print("THRESHOLD COMPARISON: TRAIN TREC6 + TREC7, TEST TREC5")
print("=" * 100)

print(
    display_summary.to_string(
        index=False,
    )
)

print("\nMetric values are percentages.")
print("Confusion-matrix counts are numbers of emails.")


# --------------------------------------------------
# 8. Save the summary report
# --------------------------------------------------

summary_path = (
    REPORTS_DIR
    / "trec5_threshold_analysis.csv"
)

summary.to_csv(
    summary_path,
    index=False,
)


# --------------------------------------------------
# 9. Save per-email predictions for each threshold
# --------------------------------------------------

email_results = test_df[
    ["source", "label", "email_text"]
].copy()

email_results["actual_label"] = (
    y_test.to_numpy()
)

email_results["phishing_score"] = (
    phishing_scores
)

for threshold in thresholds:

    predictions = (
        phishing_scores >= threshold
    ).astype(int)

    column_name = (
        f"predicted_at_{threshold:.2f}"
    )

    email_results[column_name] = predictions

email_results_path = (
    REPORTS_DIR
    / "trec5_threshold_email_predictions.csv"
)

email_results.to_csv(
    email_results_path,
    index=False,
)

print("\nReports saved successfully:")
print(summary_path)
print(email_results_path)