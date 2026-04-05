from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data import generate_credit_risk_dataset


NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_years",
    "credit_history_years",
    "loan_amount",
    "loan_term_months",
    "debt_to_income",
    "credit_utilization",
    "late_payments",
    "existing_loans",
]
CATEGORICAL_FEATURES = ["home_ownership", "loan_purpose"]
TARGET = "default"


def _build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def _build_models() -> dict[str, Pipeline]:
    preprocessor = _build_preprocessor()
    return {
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", GradientBoostingClassifier(random_state=42)),
            ]
        ),
    }


def _compute_metrics(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 3),
    }


def _extract_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    encoded_names = list(
        preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(CATEGORICAL_FEATURES)
    )
    return NUMERIC_FEATURES + encoded_names


def _feature_importance(model: Pipeline) -> list[dict[str, float | str]]:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = _extract_feature_names(preprocessor)

    if hasattr(classifier, "feature_importances_"):
        raw_values = classifier.feature_importances_
    else:
        raw_values = np.abs(classifier.coef_[0])

    pairs = sorted(zip(feature_names, raw_values), key=lambda item: item[1], reverse=True)
    return [{"feature": name, "importance": round(float(value), 4)} for name, value in pairs]


def train_and_persist(project_root: Path) -> dict:
    project_root = Path(project_root)
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_credit_risk_dataset()
    X = dataset[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = dataset[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    trained_models: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, float]] = {}

    for name, model in _build_models().items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        metrics[name] = _compute_metrics(model, X_test, y_test)

    best_model_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    best_model = trained_models[best_model_name]
    feature_importance = _feature_importance(best_model)

    bundle = {
        "models": trained_models,
        "best_model_name": best_model_name,
        "feature_importance": feature_importance,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }

    joblib.dump(bundle, artifacts_dir / "credit_risk_models.joblib")
    dataset.to_csv(artifacts_dir / "credit_risk_dataset.csv", index=False)
    with (artifacts_dir / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    return {
        "best_model_name": best_model_name,
        "metrics": metrics,
    }


def ensure_artifacts(project_root: Path) -> None:
    project_root = Path(project_root)
    artifacts_dir = project_root / "artifacts"
    required = [
        artifacts_dir / "credit_risk_models.joblib",
        artifacts_dir / "credit_risk_dataset.csv",
        artifacts_dir / "model_metrics.json",
    ]
    if not all(path.exists() for path in required):
        train_and_persist(project_root)


def load_artifacts(project_root: Path) -> dict:
    project_root = Path(project_root)
    artifacts_dir = project_root / "artifacts"

    bundle = joblib.load(artifacts_dir / "credit_risk_models.joblib")
    dataset = pd.read_csv(artifacts_dir / "credit_risk_dataset.csv")
    with (artifacts_dir / "model_metrics.json").open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    return {
        "models": bundle["models"],
        "best_model_name": bundle["best_model_name"],
        "feature_importance": bundle["feature_importance"],
        "dataset": dataset,
        "metrics": metrics,
    }


def predict_applicant(project_root: Path, applicant: dict) -> dict[str, float | str]:
    artifacts = load_artifacts(project_root)
    model_name = artifacts["best_model_name"]
    model = artifacts["models"][model_name]
    applicant_df = pd.DataFrame([applicant])
    probability = float(model.predict_proba(applicant_df)[0, 1])
    risk_segment = "Low Risk" if probability < 0.35 else "Medium Risk" if probability < 0.65 else "High Risk"
    return {
        "default_probability": round(probability, 4),
        "risk_segment": risk_segment,
        "model_name": model_name,
    }
