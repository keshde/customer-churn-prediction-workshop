"""
Customer Churn Prediction
Main entry point for the ML project.
"""

from src.data.download import download_dataset
from src.models.train import main as train_model
from src.models.predict import main as make_prediction


def main():
    print("=" * 50)
    print("CUSTOMER CHURN PREDICTION SYSTEM")
    print("=" * 50)

    # Step 1: Download dataset
    print("\n[1] Downloading customer dataset...")
    download_dataset()

    # Step 2: Train ML models
    print("\n[2] Training machine learning models...")
    train_model()

    # Step 3: Generate sample prediction
    print("\n[3] Generating sample prediction...")
    make_prediction()

    print("\nProject execution completed successfully!")


if __name__ == "__main__":
    main()
