"""Download the public IBM Telco Customer Churn sample dataset."""

from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)


def download_dataset() -> Path:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    if not response.text.startswith("customerID,"):
        raise ValueError("Downloaded file does not look like the expected Telco CSV.")
    DATA_PATH.write_bytes(response.content)
    print(f"Dataset saved to: {DATA_PATH}")
    return DATA_PATH


if __name__ == "__main__":
    download_dataset()
