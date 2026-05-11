import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report


def test(model_path: str, test_csv: str) -> str:
    """Тестирование модели на тестовой выборке и сохранение результатов."""
    model = joblib.load(model_path)

    df = pd.read_csv(test_csv)

    X = df.drop("target", axis=1)
    y = df["target"]

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    report = classification_report(y, predictions)

    metrics = {
        "accuracy": accuracy,
        "report": report,
    }

    metrics_path = "model_metrics.json"

    with open(metrics_path, "w") as f:
        json.dump(metrics, f)

    return metrics_path
