import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression


def train(train_csv: str) -> str:
    """Обучение модели логистической регрессии на тренировочной выборке и сохранение модели."""
    df = pd.read_csv(train_csv)

    X = df.drop("target", axis=1)
    y = df["target"]

    model = LogisticRegression(max_iter=200)

    model.fit(X, y)

    model_path = "model.pkl"

    joblib.dump(model, model_path)

    return model_path
