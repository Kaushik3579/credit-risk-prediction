# Credit Risk Prediction Dashboard

A standalone machine learning dashboard for credit risk assessment using multiple classification models.

## Features

- Synthetic but realistic credit applicant dataset generation
- Model training with Decision Tree, Random Forest, and Gradient Boosting
- Automatic best-model selection based on ROC AUC
- Interactive Streamlit dashboard for risk scoring
- Model comparison and exploratory analytics views
- Real-time monitoring tab with auto-refreshing applicant events
- CSV export for dataset and model metrics

## Project Structure

```text
credit-risk-dashboard/
├── app.py
├── train_models.py
├── requirements.txt
└── src/
    └── credit_risk/
        ├── __init__.py
        ├── data.py
        └── modeling.py
```

## Setup

```bash
cd "/Users/kaushik/Documents/major proj/credit-risk-dashboard"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 train_models.py
streamlit run app.py
```

The dashboard also auto-trains models on first launch if the artifact files are missing.

## Real-Time Updates

- Open the `Live Monitor` tab inside the dashboard.
- Turn on `Enable real-time updates` from the sidebar.
- Adjust the refresh interval and watch simulated incoming applications update the charts automatically.
- Use `Push New Applicant Event` to manually inject a fresh live event during demos.

## Outputs

Training creates:

- `artifacts/credit_risk_models.joblib`
- `artifacts/model_metrics.json`
- `artifacts/credit_risk_dataset.csv`

## Notes

- The dataset is synthetic and designed for demonstration, prototyping, and academic project work.
- You can later replace the generated dataset with a real credit dataset without changing the dashboard structure.
