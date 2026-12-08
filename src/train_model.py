
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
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

PROJECT_DIR = Path(r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing")
DATASET_FILE = PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODEL_DIR / "phishing_text_model.joblib"

print("Loading prepared dataset...")
df = pd.read_csv(DATASET_FILE)

# Confirm required fields exist.
required_columns = {"email_text", "label"}
if not required_columns.issubset(df.columns):
    raise ValueError(f"Dataset must contain: {required_columns}")

# Prepare text and target.
X = df["email_text"].fillna("").astype(str)
y = df["label"].astype(int)

print("\nDataset size:", len(df))
print("\nLabel counts:")
print(y.value_counts().sort_index())

# Reserve 20% of data for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# TF-IDF converts text into numerical features.
# The vectorizer is fitted only on training data to prevent leakage.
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

print("Evaluating on held-out test data...")
predictions = model.predict(X_test)

print("\n--- MODEL RESULTS ---")
print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
print(
    f"Precision: {precision_score(y_test, predictions, pos_label=1):.4f}"
)
print(f"Recall:    {recall_score(y_test, predictions, pos_label=1):.4f}")
print(f"F1-score:  {f1_score(y_test, predictions, pos_label=1):.4f}")

print("\n--- CLASSIFICATION REPORT ---")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Benign", "Phishing"],
        digits=4,
    )
)

print("\n--- CONFUSION MATRIX ---")
print("Rows = actual class; columns = predicted class")
print("Order: Benign, Phishing")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

# Save the trained model and vectorizer together.
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_FILE)

print("\nModel saved to:")
print(MODEL_FILE)
