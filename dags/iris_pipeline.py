from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from airflow.sdk import DAG
from airflow.providers.standard.operators.python import PythonOperator

from data import load_data, prepare_data
from train import train
from test import test as test_model



with DAG(
    dag_id="iris_training_pipeline",
    start_date=datetime(2026, 5, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "iris"],
) as dag:
    load_data_task = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
    )

    prepare_data_task = PythonOperator(
        task_id="prepare_data",
        python_callable=prepare_data,
        op_args=["dataset/iris.csv"],
    )

    train_task = PythonOperator(
        task_id="train_model",
        python_callable=train,
        op_args=["dataset/iris_train.csv"],
    )

    test_task = PythonOperator(
        task_id="test_model",
        python_callable=test_model,
        op_args=["model.pkl", "dataset/iris_test.csv"],
    )

    load_data_task >> prepare_data_task >> train_task >> test_task


if __name__ == "__main__":
    dag.test()
