from pathlib import Path

import joblib
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def train_and_save_model(output_path: str = "artifacts/model.joblib") -> Path:
    """Train a small classifier and save it to disk."""
    X, y = make_classification(
        n_samples=800,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    model_path = Path(output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    print(f"Model saved to: {model_path}")
    print(f"Validation accuracy: {accuracy:.4f}")
    return model_path


if __name__ == "__main__":
    train_and_save_model()
