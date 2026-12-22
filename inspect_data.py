from pathlib import Path

import pandas as pd

# Locate the dataset
project_dir = Path(__file__).resolve().parent
data_dir = project_dir / "data"
csv_files = list(data_dir.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV file found in: {data_dir}"
    )

if len(csv_files) > 1:
    raise ValueError(
        f"More than one CSV file found in {data_dir}. "
        "Keep only the assignment dataset in this folder."
    )

csv_path = csv_files[0]
df = pd.read_csv(csv_path)

print("=" * 60)
print("OTOMOTO MARKETING SEGMENTATION: DATA INSPECTION")
print("=" * 60)

print(f"\nDataset file: {csv_path.name}")
print(f"Dataset shape: {df.shape}")

print("\n1. COLUMN NAMES AND DATA TYPES")
print(df.dtypes)

print("\n2. MISSING VALUES")
print(df.isnull().sum())

print("\n3. DUPLICATE ROWS")
print("Duplicate rows:", df.duplicated().sum())

print("\n4. CUSTOMER SEGMENT DISTRIBUTION")
print(df["segment"].value_counts().sort_index())
print("\nSegment proportions:")
print(
    df["segment"]
    .value_counts(normalize=True)
    .sort_index()
    .round(3)
)

print("\n5. CATEGORICAL COLUMNS")
print(df.select_dtypes(include="object").nunique())

print("\n6. NUMERICAL SUMMARY")
print(df.describe().round(2).to_string())

print("\n7. POTENTIAL NUMERICAL OUTLIERS")
numeric_df = df.select_dtypes(include="number").drop(
    columns=["customer_id", "segment"],
    errors="ignore"
)

for column in numeric_df.columns:
    q1 = numeric_df[column].quantile(0.25)
    q3 = numeric_df[column].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_count = (
        (numeric_df[column] < lower_bound)
        | (numeric_df[column] > upper_bound)
    ).sum()

    print(f"{column}: {outlier_count} potential outliers")

print("\nInspection completed.")
