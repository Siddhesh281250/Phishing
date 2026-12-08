
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing"
)
DATASET_FILE = PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"

print("Loading prepared dataset...")
df = pd.read_csv(DATASET_FILE)

# Check exact duplicate email text.
text = df["email_text"].fillna("").astype(str).str.strip()

print("\n--- DUPLICATE TEXT AUDIT ---")
print("Total rows:", len(df))
print("Unique email texts:", text.nunique())
print("Rows belonging to repeated texts:", text.duplicated(keep=False).sum())
print("Repeated text rows after first occurrence:", text.duplicated().sum())

# Check whether identical text has conflicting labels.
audit = pd.DataFrame({
    "email_text": text,
    "label": df["label"],
})

label_counts = audit.groupby("email_text")["label"].nunique()
conflicting_texts = label_counts[label_counts > 1]

print("Unique texts with conflicting labels:", len(conflicting_texts))

if len(conflicting_texts) > 0:
    print("\nExamples of conflicting labels:")
    print(conflicting_texts.head(10))
