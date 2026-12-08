
from pathlib import Path

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

PROJECT_DIR = Path(
    r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing"
)

DATASET_FILE = (
    PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"
)

OUTPUT_DIR = PROJECT_DIR / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_FILE)
df = df.dropna(subset=["source", "label"]).copy()
df = df[df["label"].isin([0, 1])].copy()

df["label"] = df["label"].astype(int)
df["email_text"] = (
    df["email_text"].fillna("").astype(str).str.strip()
)

# Reproduce the TREC5 held-out experiment.
train_df = df[df["source"] != "trec5"].copy()
test_df = df[df["source"] == "trec5"].copy()

X_train = train_df["email_text"]
y_train = train_df["label"]

X_test = test_df["email_text"]
y_test = test_df["label"]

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

print("Predicting TREC5 emails...")
predictions = model.predict(X_test)

# Preserve the original test records and their indexes.
errors = test_df.copy()
errors["predicted_label"] = predictions
errors["actual_label"] = y_test.to_numpy()

# 0 = benign, 1 = phishing.
false_positives = errors[
    (errors["actual_label"] == 0)
    & (errors["predicted_label"] == 1)
]

false_negatives = errors[
    (errors["actual_label"] == 1)
    & (errors["predicted_label"] == 0)
]

print("\n--- ERROR COUNTS ---")
print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))

# Save errors for inspection.
false_positives.to_csv(
    OUTPUT_DIR / "trec5_false_positives.csv",
    index=False,
    encoding="utf-8",
)

false_negatives.to_csv(
    OUTPUT_DIR / "trec5_false_negatives.csv",
    index=False,
    encoding="utf-8",
)

print("\nSaved error records to:")
print(OUTPUT_DIR)

# Display a few examples without dumping entire email bodies.
for title, subset in [
    ("FALSE POSITIVES: benign predicted as phishing", false_positives),
    ("FALSE NEGATIVES: phishing predicted as benign", false_negatives),
]:
    print(f"\n--- {title} ---")

    for _, row in subset.head(5).iterrows():
        print("\nActual label:", row["actual_label"])
        print("Predicted label:", row["predicted_label"])
        print("Email text:")
        print(str(row["email_text"])[:800])
        print("-" * 60)
