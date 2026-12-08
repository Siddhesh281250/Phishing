from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix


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
# 2. Load dataset
# --------------------------------------------------

df = pd.read_csv(DATASET_PATH)

df["email_text"] = (
    df["email_text"]
    .fillna("")
    .astype(str)
)

# Train on TREC6 + TREC7.
train_df = df[
    df["source"].isin(["trec6", "trec7"])
].copy()

# Evaluate on TREC5.
test_df = df[
    df["source"] == "trec5"
].copy()

X_train = train_df["email_text"]
y_train = train_df["label"].astype(int)

X_test = test_df["email_text"]
y_test = test_df["label"].astype(int)


# --------------------------------------------------
# 3. Train the model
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

print("Training model on TREC6 and TREC7...")
model.fit(X_train, y_train)


# --------------------------------------------------
# 4. Predict labels and phishing scores
# --------------------------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)

# Find the column corresponding to label 1.
classifier = model.named_steps["classifier"]

phishing_column = list(classifier.classes_).index(1)

phishing_scores = probabilities[:, phishing_column]


# --------------------------------------------------
# 5. Build the results table
# --------------------------------------------------

results = test_df[
    ["source", "label", "email_text"]
].copy()

results["actual_label"] = y_test.to_numpy()
results["predicted_label"] = predictions
results["phishing_score"] = phishing_scores

results["email_length"] = (
    results["email_text"].str.len()
)

# False positives: legitimate emails predicted as phishing.
false_positives = results[
    (results["actual_label"] == 0)
    & (results["predicted_label"] == 1)
].copy()

# True negatives: legitimate emails correctly predicted as benign.
true_negatives = results[
    (results["actual_label"] == 0)
    & (results["predicted_label"] == 0)
].copy()


# --------------------------------------------------
# 6. Summarize the two groups
# --------------------------------------------------

print("\n--- FALSE POSITIVE SUMMARY ---")

print(
    false_positives[
        ["phishing_score", "email_length"]
    ].describe().round(4)
)

print("\n--- TRUE NEGATIVE SUMMARY ---")

print(
    true_negatives[
        ["phishing_score", "email_length"]
    ].describe().round(4)
)


# --------------------------------------------------
# 7. Show highest-scoring false positives
# --------------------------------------------------

print("\n--- 10 HIGHEST-SCORING FALSE POSITIVES ---")

top_false_positives = false_positives.sort_values(
    "phishing_score",
    ascending=False,
).head(10)

print(
    top_false_positives[
        ["phishing_score", "email_length", "email_text"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 8. Save reports
# --------------------------------------------------

false_positives.to_csv(
    REPORTS_DIR / "trec5_false_positive_scores.csv",
    index=False,
)

true_negatives.to_csv(
    REPORTS_DIR / "trec5_true_negative_scores.csv",
    index=False,
)

print(f"\nReports saved to: {REPORTS_DIR}")
