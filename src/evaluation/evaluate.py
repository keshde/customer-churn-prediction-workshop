"""Small helper for printing evaluation metrics from a trained estimator."""

from sklearn.metrics import classification_report, confusion_matrix


def print_classification_report(y_true, y_pred) -> None:
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, zero_division=0))
