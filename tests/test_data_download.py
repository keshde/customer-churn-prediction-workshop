from src.data.download import DATA_URL


def test_dataset_source_is_configured():
    assert DATA_URL.startswith("https://raw.githubusercontent.com/IBM/")
    assert DATA_URL.endswith("Telco-Customer-Churn.csv")
