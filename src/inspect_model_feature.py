from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"

# Load the dataset
df = pd.read_csv(DATASET_PATH)

# Keep only TREC6 and TREC7 for training.
# TREC5 remains completely held out.
train_df = df[df["source"].isin(["trec6", "trec7"])].copy()

X_train = train_df["email_text"].fillna("").astype(str)
y_train = train_df["label"].astype(int)

# Build the same model configuration used previously.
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

# Train on TREC6 and TREC7 only.
print("Training model on TREC6 and TREC7...")
model.fit(X_train, y_train)

# Extract learned features and coefficients.
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

features = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
})

# Positive coefficients support phishing.
# Negative coefficients support benign email.
phishing_features = features.nlargest(30, "coefficient")
benign_features = features.nsmallest(30, "coefficient")

# Save results.
reports_dir = PROJECT_DIR / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

phishing_features.to_csv(
    reports_dir / "top_phishing_features.csv",
    index=False,
)

benign_features.to_csv(
    reports_dir / "top_benign_features.csv",
    index=False,
)

print("\n--- TOP FEATURES SUPPORTING PHISHING ---")
print(phishing_features.to_string(index=False))

print("\n--- TOP FEATURES SUPPORTING BENIGN EMAIL ---")
print(benign_features.to_string(index=False))

print(f"\nReports saved to: {reports_dir}")