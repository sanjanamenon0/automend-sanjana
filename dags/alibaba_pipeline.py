"""
Airflow DAG - Alibaba Cluster Trace 2017 Pipeline
Track A: Trigger Engine (Anomaly Classification)
acquire -> preprocess -> validate -> schema_stats -> detect_anomalies -> bias_detection
"""

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, "/mnt/d/NEU/automend/pipeline2")

from scripts.preprocess import run_preprocessing
from scripts.validate_schema import validate_schema
from scripts.anomaly_detection import detect_anomalies, send_alert
from scripts.schema_stats import run_schema_stats
from scripts.bias_detection import run_bias_detection

default_args = {
    "owner": "sanjana",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "email_on_failure": False,
}

with DAG(
    dag_id="alibaba_2017_pipeline",
    description="Alibaba 2017 Cluster Trace - Track A Trigger Engine Pipeline",
    default_args=default_args,
    start_date=datetime(2026, 1, 28),
    schedule="@daily",
    catchup=False,
    tags=["mlops", "automend", "alibaba2017"],
) as dag:

    def acquire():
        import os
        files = [
            "/mnt/d/NEU/automend/pipeline2/data/raw/server_usage_sample.csv",
            "/mnt/d/NEU/automend/pipeline2/data/raw/batch_task_sample.csv",
            "/mnt/d/NEU/automend/pipeline2/data/raw/server_event_sample.csv",
        ]
        for f in files:
            if not os.path.exists(f):
                raise FileNotFoundError(f"Missing: {f}")
            print(f"[ACQUIRE] Found: {f}")

    def preprocess():
        seqs = run_preprocessing()
        print(f"[PREPROCESS] {len(seqs)} Format A sequences created")

    def validate():
        passed = validate_schema()
        if not passed:
            raise ValueError("Schema validation failed")
        print("[VALIDATE] Passed")

    def schema_stats():
        stats = run_schema_stats()
        print(f"[STATS] {stats['total_sequences']} sequences | {stats['label_distribution']}")

    def anomaly_detect():
        anomalies = detect_anomalies()
        send_alert(anomalies)
        print(f"[ANOMALY] {len(anomalies)} anomalies detected")

    def bias_detect():
        report = run_bias_detection()
        print(f"[BIAS] Status bias: {report['raw_data_slicing']['status_slice']['bias_detected']}")
        print(f"[BIAS] Sequence bias: {report['sequence_bias']['bias_detected']}")
        print(f"[BIAS] Mitigation: {report['mitigation']['techniques_applied']}")

    t1 = PythonOperator(task_id="acquire_data",     python_callable=acquire)
    t2 = PythonOperator(task_id="preprocess_data",  python_callable=preprocess)
    t3 = PythonOperator(task_id="validate_schema",  python_callable=validate)
    t4 = PythonOperator(task_id="schema_stats",     python_callable=schema_stats)
    t5 = PythonOperator(task_id="detect_anomalies", python_callable=anomaly_detect)
    t6 = PythonOperator(task_id="bias_detection",   python_callable=bias_detect)

    t1 >> t2 >> t3 >> t4 >> t5 >> t6