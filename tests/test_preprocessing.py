import pandas as pd
from src.features.preprocessing import clean_data


def test_clean_data_converts_target_and_total_charges():
    raw = pd.DataFrame({
        "customerID": ["A", "B"],
        "tenure": [0, 12],
        "MonthlyCharges": [30.0, 55.0],
        "TotalCharges": [" ", "660.0"],
        "Churn": ["No", "Yes"],
    })
    cleaned = clean_data(raw)
    assert cleaned["Churn"].tolist() == [0, 1]
    assert cleaned["TotalCharges"].tolist() == [0.0, 660.0]


def test_clean_data_drops_duplicate_customer_ids():
    raw = pd.DataFrame({
        "customerID": ["A", "A"],
        "tenure": [1, 1],
        "MonthlyCharges": [30.0, 30.0],
        "TotalCharges": ["30", "30"],
        "Churn": ["No", "No"],
    })
    assert len(clean_data(raw)) == 1
