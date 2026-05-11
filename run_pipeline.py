from data import load_data, prepare_data
from train import train
from test import test


def main():
    iris_csv = load_data()

    train_csv, test_csv = prepare_data(iris_csv)

    model_path = train(train_csv)

    metrics_path = test(model_path, test_csv)

    print(f"pipeline finished")


if __name__ == "__main__":
    main()
