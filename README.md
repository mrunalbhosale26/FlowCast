# FlowCast — AI-Powered Smart Traffic Flow Prediction Platform

## 1. Project Overview

FlowCast is a machine-learning-based traffic flow prediction platform designed for the Northline Corridor. It analyses historical traffic, weather and calendar data to predict traffic conditions and provide insights into road-segment performance.

The platform combines classical machine learning, deep learning and an interactive Streamlit dashboard.

## 2. Objectives

- Predict traffic volume for the next 30-minute interval.
- Estimate travel time.
- Classify future congestion levels.
- Estimate accident risk.
- Analyse historical traffic patterns.
- Study the relationship between weather conditions and traffic.
- Compare classical ML and deep learning model performance.

## 3. Technology Stack

| Component            | Technology                  |
|----------------------|-----------------------------|
| Programming language | Python 3.11                 |
| Data processing      | Pandas, NumPy               |
| Machine Learning     | Scikit-learn, XGBoost       |
| Deep Learning        | PyTorch, LSTM               |
| Visualisation        | Matplotlib, Seaborn, Plotly |
| Dashboard            | Streamlit                   |
| Model persistence    | Joblib, PyTorch             |

## 4. Project Structure

FlowCast/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── models/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cleaning.ipynb
│   ├── 03_modelling.ipynb
│   ├── 04_deep_learning.ipynb
│   └── 05_congestion_final_comparison.ipynb
│
├── reports/
│
├── src/
│   ├── dl_inference.py
│   ├── dl_model.py
│   └── evaluate.py
│
├── tests/
│   └── test_flowcast.py
│
├── requirements.txt
└── README.md

## 5. Dataset

FlowCast uses three primary datasets:

- `traffic_sensor_log.csv`
- `weather_observations.csv`
- `calendar_events.csv`

The traffic data contains road-segment observations at 30-minute intervals. Weather and calendar information are integrated to support traffic analysis and prediction.

The processed datasets and data-quality reports are stored in the `data/` and `reports/` directories.

## 6. Machine Learning Models

The classical machine-learning module includes models for:

- Traffic volume prediction
- Travel time prediction
- Congestion classification
- Accident-risk classification

XGBoost was selected as the best-performing classical model for the reported tasks.

### Classical ML test results

| Task           | Model   | Test Metric      |
|----------------|---------|-----------------:|
| Traffic volume | XGBoost | MAPE: 9.55%      |
| Travel time    | XGBoost | MAPE: 9.23%      |
| Congestion     | XGBoost | Macro-F1: 0.7601 |
| Accident risk  | XGBoost | ROC-AUC: 0.5671  |

## 7. Deep Learning

FlowCast includes an LSTM-based sequence model for traffic-volume prediction.

The model uses eight consecutive 30-minute observations to predict traffic volume for the following 30-minute interval.

### LSTM test results

| Metric | Result  |
|--------|--------:|
| RMSE   | 62.5625 |
| MAE    | 40.2407 |
| MAPE   | 9.2129% |
| R²     | 0.9532  |

The classical XGBoost model achieved a lower test RMSE of approximately 58.47. Therefore, the current LSTM model has not yet outperformed the classical model.

## 8. Dashboard

The Streamlit dashboard provides:

1. Overview
2. Near-term prediction replay
3. Generate next-30-minute prediction
4. Historical trends
5. Congestion heatmap
6. Road comparison
7. Model performance
8. Feature importance
9. Forecast visualisation
10. Prediction confidence
11. Weather vs traffic
12. Deep Learning (M6)
13. Data upload

The dashboard currently works with saved historical data and trained model artifacts. It does not provide live sensor streaming.

## 9. Installation and Execution

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd FlowCast
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the dashboard

```bash
streamlit run dashboard/app.py
```

## 10. Running Tests

Run the automated unit tests using:

```bash
python -m unittest discover -s tests -v
```

The current test suite contains 12 tests covering evaluation metrics, model functionality, model loading and deep-learning inference validation.

## 11. Current Limitations

- Congestion Macro-F1 is below the PRD target of 0.80.
- Accident-risk ROC-AUC is below the PRD target of 0.75.
- The LSTM model has not beaten the classical model on test RMSE.
- Live traffic sensor integration is not implemented.
- The complete reproducible one-command training pipeline is still pending.

All reported model metrics are based on held-out test results. The reserved test set was not used for the model-improvement experiments.

## 12. Project Status

FlowCast currently includes exploratory data analysis, data cleaning, classical machine-learning models, an LSTM-based deep-learning model, an interactive dashboard and automated tests.

Further work is required to improve model performance and complete the end-to-end reproducible pipeline.

---

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform  
**Project Code:** PROJ-FLOW-260711  
**Category:** Artificial Intelligence / Machine Learning