import os

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_data() -> str:
    """Загрузка датасета Iris."""

    iris = load_iris(as_frame=True)
    df = iris.frame

    os.makedirs("dataset", exist_ok=True)
    csv_path = "dataset/iris.csv"
    df.to_csv(csv_path, index=False)

    return csv_path


def prepare_data(csv_path: str) -> list[str]:
    """Чтение загруженного датасета и разделение на train и test выборки."""
    df = pd.read_csv(csv_path)

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        shuffle=True,
        stratify=df["target"],
    )

    train_csv_path = "dataset/iris_train.csv"
    test_csv_path = "dataset/iris_test.csv"

    train_df.to_csv(train_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)

    return [train_csv_path, test_csv_path]
