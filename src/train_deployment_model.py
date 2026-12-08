"""Train the deployment model on all labeled records.

This is separate from the evaluation scripts. Do not use its training-set
performance as a test metric; keep the existing held-out evaluation reports.
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dataset" / "meajor_model_ready.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "phishing_final_model.joblib"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {DATA_PATH}")

    print(f"Loading dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, usecols=["email_text", "label"])
    df = df.dropna(subset=["label"]).copy()
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df["email_text"] = df["email_text"].fillna("").astype(str)
    df = df[df["email_text"].str.strip().ne("")].copy()

    X = df["email_text"]
    y = df["label"]
    print(f"Training records: {len(df):,}")
    print("Label counts:")
    print(y.value_counts().sort_index().rename(index={0: "Benign", 1: "Phishing"}))

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=100_000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    print("Training deployment model on all labeled records...")
    model.fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved deployment model: {MODEL_PATH}")
    print("Note: this model is for application inference, not independent evaluation.")


if __name__ == "__main__":
    main()
