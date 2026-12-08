from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\siddh\OneDrive\Desktop\SID\Phishing"
)

DATA_DIR = PROJECT_DIR / "Dataset"

# Find Parquet files, including compressed variants
files = list(DATA_DIR.glob("*.parquet*"))

if not files:
    raise FileNotFoundError(
        f"No Parquet file found in {DATA_DIR}"
    )

print("Available dataset files:")
for i, file in enumerate(files, start=1):
    print(
        f"{i}. {file.name} "
        f"({file.stat().st_size / (1024**2):.2f} MB)"
    )

dataset_path = files[0]

print(f"\nReading: {dataset_path.name}")

df = pd.read_parquet(dataset_path)

print("\n--- DATASET SHAPE ---")
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]:,}")

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- FIRST FIVE ROWS ---")
print(df.head().to_string())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(f"Duplicate rows: {df.duplicated().sum():,}")

print("\n--- DATASET SUMMARY ---")
print(df.describe(include="all").to_string())
