from pathlib import Path
import pandas as pd

from src.data_preprocessing import split_data
from src.feature_engineering import FEATURE_COLS, TARGET, clean_data, get_features_and_target

RAW_DATA_PATH = Path("Data/car_data.csv")


def test_raw_dataset_exists_and_valid():
    """Verify raw Car Price dataset exists and has expected schema."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 454, f"Expected 454 rows in raw car dataset, got {len(df)}"
    for col in FEATURE_COLS + [TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"


def test_cleaned_data_and_splits_consistent():
    """Verify clean_data removes duplicates/null targets and split_data preserves total rows."""
    df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df = clean_data(df)

    # 454 raw rows - 19 duplicates - 1 missing target = 434 valid rows
    assert len(cleaned_df) == 434, f"Expected 434 cleaned rows, got {len(cleaned_df)}"
    assert cleaned_df[TARGET].isnull().sum() == 0, "Null values found in target after cleaning"
    assert "Midsiz" not in cleaned_df["Vehicle Size"].values, "Category typo 'Midsiz' was not cleaned"

    X, y = get_features_and_target(cleaned_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) + len(X_test) == len(cleaned_df)
    assert len(y_train) + len(y_test) == len(cleaned_df)
    assert list(X_train.columns) == FEATURE_COLS
