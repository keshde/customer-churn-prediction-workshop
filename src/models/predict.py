"""Run one illustrative prediction using a customer from the dataset."""

from pathlib import Path
import joblib
from src.features.preprocessing import load_data, clean_data, PROJECT_ROOT


def main() -> None:
    model_path = PROJECT_ROOT / "models" / "churn_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train first with: python -m src.models.train")

    df = clean_data(load_data())
    sample = df.drop(columns=["Churn", "customerID"]).iloc[[0]]
    model = joblib.load(model_path)
    score = float(model.predict_proba(sample)[0, 1])
    predicted = int(score >= 0.5)

    print(f"Illustrative churn probability: {score:.1%}")
    print(f"Predicted class at 0.50 threshold: {'Churn' if predicted else 'No churn'}")
    print("This is a demonstration prediction, not a guarantee or a real retention decision.")


if __name__ == "__main__":
    main()
