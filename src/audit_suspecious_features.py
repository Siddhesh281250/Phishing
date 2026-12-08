from pathlib import Path

import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "Dataset" / "meajor_model_ready.csv"
REPORTS_DIR = PROJECT_DIR / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load the prepared dataset
df = pd.read_csv(DATASET_PATH)

# Normalize text for consistent matching
df["email_text"] = (
    df["email_text"]
    .fillna("")
    .astype(str)
    .str.lower()
)

# Features to investigate
patterns = {
    "email_separator": "email_separator",
    "financial_info": "financial_info",
    "email_address": "email_address",
    "name": "name",
}

results = []

for source in sorted(df["source"].dropna().unique()):
    source_df = df[df["source"] == source]

    for label, class_name in [(0, "Benign"), (1, "Phishing")]:
        class_df = source_df[source_df["label"] == label]

        total = len(class_df)

        for feature, pattern in patterns.items():
            matching_count = (
                class_df["email_text"]
                .str.contains(pattern, regex=False, na=False)
                .sum()
            )

            percentage = (
                matching_count / total * 100
                if total > 0
                else 0
            )

            results.append({
                "source": source,
                "class": class_name,
                "feature": feature,
                "matching_emails": int(matching_count),
                "total_emails": total,
                "percentage": round(percentage, 2),
            })

report = pd.DataFrame(results)

# Display the results
print("\n--- FEATURE FREQUENCY BY SOURCE AND CLASS ---")
print(report.to_string(index=False))

# Save the report
output_path = REPORTS_DIR / "suspicious_feature_audit.csv"
report.to_csv(output_path, index=False)

print(f"\nReport saved to: {output_path}")