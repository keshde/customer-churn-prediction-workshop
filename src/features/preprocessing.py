"""Data loading and preprocessing helpers."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def load_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run: python -m src.data.download"
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw sample while keeping the target and customer ID."""
    required = {"customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset="customerID")
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(0)
    cleaned["Churn"] = cleaned["Churn"].map({"No": 0, "Yes": 1})
    if cleaned["Churn"].isna().any():
        raise ValueError("Churn must contain only 'Yes' and 'No'.")
    return cleaned
