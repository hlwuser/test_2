import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pathlib import Path


def preprocess_data(input_path: Path, output_path: Path) -> None:
    """
    Reads raw housing data, encodes categorical columns,
    and saves processed data as CSV.
    """

    # Load raw data
    df = pd.read_csv(input_path)

    # Categorical columns
    categorical_cols = [
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "prefarea",
        "furnishingstatus"
    ]

    # Encode categorical columns
    encoder = LabelEncoder()
    for col in categorical_cols:
        df[col] = encoder.fit_transform(df[col])

    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save processed data
    df.to_csv(output_path, index=False)
    print(f"✅ Preprocessed data saved at: {output_path}")


if __name__ == "__main__":
    # src/preprocess.py → project root
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Housing.csv"
    PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "housing_processed.csv"

    preprocess_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)
