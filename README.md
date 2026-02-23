# AutoMend Data Pipeline — Alibaba Cluster Trace 2017
---

## Overview

This pipeline processes the **Alibaba Cluster Trace 2017** dataset to produce **Format A** sequences for training the AutoMend Trigger Engine — a BERT-based sequence classifier (LogBERT) that classifies 5-minute windows of infrastructure activity into one of 5 states:

| Label | Class | Description |
|-------|-------|-------------|
| 0 | Normal | No anomaly detected |
| 1 | Resource_Exhaustion | High memory/CPU usage leading to OOM |
| 2 | System_Crash | Failed job with low resources |
| 3 | Network_Failure | Infrastructure failure event |
| 4 | Data_Drift | Anomalous job behavior |

**Output Format A:**
```json
{"sequence_ids": [102, 207, 300], "label": 1}
```

---

## Dataset

- **Source**: Alibaba Cluster Trace 2017 — https://github.com/alibaba/clusterdata
- **Download**: `wget http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2017Traces/alibaba-trace-2017.tar.gz`
- **Files used**:
  - `server_usage.csv` — CPU/memory/disk usage per machine (187,963 rows, 100 sampled)
  - `batch_task.csv` — batch job status and resource usage (80,553 rows, 100 sampled)
  - `server_event.csv` — machine-level infrastructure events (1,352 rows, 100 sampled)
- **Note**: Due to dataset size (232MB compressed), 100 rows per file are used for pipeline development. Replace sample CSVs with full dataset for production.

---

## Environment Setup

### Prerequisites
- Python 3.12
- WSL2 (Windows) or Linux/Mac
- Git + DVC

### Steps

**1. Clone the repository:**
```bash
git clone https://github.com/sanjanamenon0/automend-sanjana.git
cd automend-sanjana
```

**2. Create and activate virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate        # Linux/Mac/WSL
venv\Scripts\activate           # Windows CMD
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Pull data with DVC:**
```bash
dvc pull
```

---

## Running the Pipeline

### Option 1 — Run scripts individually
```bash
python3 scripts/preprocess.py
python3 scripts/validate_schema.py
python3 scripts/schema_stats.py
python3 scripts/anomaly_detection.py
python3 scripts/bias_detection.py
```

### Option 2 — Run via Airflow DAG
```bash
export AIRFLOW_HOME=~/airflow
airflow db migrate
airflow dags test alibaba_2017_pipeline 2026-02-22
```

### Option 3 — Run tests
```bash
pytest tests/test_pipeline.py -v
```

---

## Project Structure
```
automend-sanjana/
├── data/
│   ├── raw/                          # Raw data (DVC tracked)
│   │   ├── server_usage_sample.csv
│   │   ├── batch_task_sample.csv
│   │   └── server_event_sample.csv
│   └── processed/                    # Pipeline outputs
│       ├── format_a_sequences.json   # Format A sequences for BERT
│       ├── schema_stats.json         # Auto-generated statistics
│       └── bias_report.json          # Fairlearn bias analysis report
├── scripts/
│   ├── preprocess.py                 # Feature selection, discretization, sliding window, labeling
│   ├── validate_schema.py            # Format A schema validation
│   ├── schema_stats.py               # Auto schema and statistics generation
│   ├── anomaly_detection.py          # Anomaly detection + email alerts
│   └── bias_detection.py             # Fairlearn bias detection and mitigation
├── dags/
│   └── alibaba_pipeline.py           # Airflow DAG — 6 task pipeline
├── tests/
│   └── test_pipeline.py              # 17 unit tests
├── logs/                             # Pipeline execution logs
├── dvc.yaml                          # DVC configuration
├── requirements.txt
└── README.md
```

---

## Pipeline Steps

| Task | Script | Description |
|------|--------|-------------|
| 1. acquire_data | DAG task | Verifies all 3 raw CSV files exist |
| 2. preprocess_data | preprocess.py | Feature selection, discretization, sliding window, label logic, class balancing |
| 3. validate_schema | validate_schema.py | Validates Format A output structure and label ranges |
| 4. schema_stats | schema_stats.py | Auto-generates statistics and quality checks |
| 5. detect_anomalies | anomaly_detection.py | Flags anomalies, sends email alert for critical cases |
| 6. bias_detection | bias_detection.py | Fairlearn MetricFrame slicing and mitigation |

---

## Preprocessing Details

### Feature Selection
Extracted from raw files: `cpu_util_percent`, `mem_util_percent`, `status`, `event_type`

### Discretization (Tokenization)
Continuous metrics binned into integer token IDs for BERT input:
- CPU 0-10% → Token 100, CPU 90-100% → Token 109
- Memory 0-10% → Token 200, Memory 90-100% → Token 209
- Status: Terminated=300, Failed=301, Waiting=302, Running=303
- Events: add=400, remove=401, failure=402

### Sliding Window
Server usage data grouped into 5-row windows (representing ~5 minute intervals) to capture resource trends leading up to failures.

### Label Logic
- Terminated + Memory ≥ 70% → Label 1 (Resource_Exhaustion)
- Failed + CPU ≤ 30% → Label 2 (System_Crash)
- Event type = failure → Label 3 (Network_Failure)
- Waiting/other anomalous → Label 4 (Data_Drift)
- All others → Label 0 (Normal)

---

## Bias Detection & Mitigation

### Bias Found
Using **Fairlearn MetricFrame**, two types of bias were detected:

**1. Status Class Imbalance:**
- 94% of batch tasks have `Terminated` status (Normal)
- Only 1% have `Failed` status
- Fairlearn disparity score = **1.0** (maximum disparity)
- This means a naive model would predict Normal 99% of the time

**2. Sequence Label Imbalance:**
- Before mitigation: ~95% Normal sequences
- The model would be biased toward predicting Normal

### Mitigation Steps Applied
1. **Fairlearn MetricFrame** used to measure selection rate and disparity across status and task_type slices
2. **Undersampling** — Normal class reduced to max 3x the failure class count
3. **Oversampling** — Minority failure classes (labels 1-4) oversampled using random replacement with seed=42
4. After mitigation: 60% Normal, 20% Resource_Exhaustion, 20% Data_Drift

### Trade-offs
- Oversampling with only 100 rows may cause overfitting on minority classes
- Undersampling discards some Normal class information
- Full dataset (80,000+ rows) recommended for production training
- Bias report saved to `data/processed/bias_report.json`

---

## Logging

All pipeline steps log to `logs/`:
- `logs/preprocess.log` — preprocessing progress
- `logs/validate.log` — schema validation results
- `logs/schema_stats.log` — statistics generation
- `logs/anomaly.log` — anomaly alerts (CRITICAL level for serious issues)
- `logs/bias_detection.log` — Fairlearn analysis results

Airflow built-in logging captures per-task execution details.

---

## Error Handling

- `FileNotFoundError` raised if raw data files are missing
- `ValueError` raised if schema validation fails
- Email alert fails gracefully with logged error (pipeline continues)
- All preprocessing functions handle nulls and invalid values explicitly

---

## Data Versioning with DVC

Raw data files are tracked with DVC not Git:
```bash
dvc add data/raw/server_usage_sample.csv
dvc add data/raw/batch_task_sample.csv
dvc add data/raw/server_event_sample.csv
```

`.dvc` files are committed to Git to track data versions. To reproduce:
```bash
git clone https://github.com/sanjanamenon0/automend-sanjana.git
cd automend-sanjana
pip install -r requirements.txt
dvc pull
```

---

## Code Style

- Follows **PEP 8** guidelines throughout
- Modular functions — each preprocessing step is independently callable and testable
- Type hints and docstrings on all major functions
- Consistent naming conventions across all scripts
