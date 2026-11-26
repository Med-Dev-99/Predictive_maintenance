-- Separate databases on the same Postgres instance: serving tables, MLflow tracking, Airflow metadata.
CREATE DATABASE mlflow;
CREATE DATABASE airflow;
