
import pandas as pd


TARGET = "MSRP (Manufacturer's suggested retail Price)"


NUM_COLS = [
    "Year",
    "Engine HP",
    "Engine Cylinders",
    "Number of Doors",
    "highway MPG",
    "city mpg",
    "Popularity"
]


NOMINAL_COLS = [
    "Make",
    "Model",
    "Engine Fuel Type",
    "Transmission Type",
    "Driven_Wheels",
    "Vehicle Style",
    "Market Category"
]


ORDINAL_COLS = ["Vehicle Size"]


FEATURE_COLS = NUM_COLS + NOMINAL_COLS + ORDINAL_COLS


def clean_data(df):

    df = df.copy()

    # Remove duplicates
    df = df.drop_duplicates()

    # Remove rows where target is missing
    df = df.dropna(subset=[TARGET])

    # Convert target to numeric
    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(subset=[TARGET])

    # Correct category typo
    if "Vehicle Size" in df.columns:
        df["Vehicle Size"] = df["Vehicle Size"].replace(
            "Midsiz",
            "Midsize"
        )

    print("Data cleaning completed.")
    print("Cleaned dataset shape:", df.shape)

    return df


def get_features_and_target(df):

    X = df[FEATURE_COLS].copy()
    y = df[TARGET].copy()

    return X, y
