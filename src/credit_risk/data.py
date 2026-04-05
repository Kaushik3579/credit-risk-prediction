from __future__ import annotations

import numpy as np
import pandas as pd


HOME_OWNERSHIP = ["rent", "mortgage", "own"]
LOAN_PURPOSES = ["personal", "education", "auto", "home_improvement", "business"]


def generate_credit_risk_dataset(samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 71, size=samples)
    annual_income = np.clip(rng.lognormal(mean=11.0, sigma=0.45, size=samples), 20000, 180000)
    employment_years = np.clip(rng.normal(loc=7.5, scale=5.0, size=samples), 0, 40).round().astype(int)
    credit_history_years = np.clip(age - 18 - rng.integers(0, 12, size=samples), 1, 35).astype(int)
    loan_term_months = rng.choice([12, 24, 36, 48, 60, 72], size=samples, p=[0.12, 0.19, 0.28, 0.19, 0.15, 0.07])
    loan_amount = np.clip(annual_income * rng.uniform(0.05, 0.55, size=samples), 1000, 80000)
    debt_to_income = np.clip(rng.normal(loc=0.29, scale=0.12, size=samples), 0.05, 0.70)
    credit_utilization = np.clip(rng.normal(loc=0.43, scale=0.2, size=samples), 0.05, 0.99)
    late_payments = np.clip(rng.poisson(lam=1.1, size=samples), 0, 10)
    existing_loans = np.clip(rng.poisson(lam=1.4, size=samples), 0, 5)
    home_ownership = rng.choice(HOME_OWNERSHIP, size=samples, p=[0.42, 0.37, 0.21])
    loan_purpose = rng.choice(LOAN_PURPOSES, size=samples, p=[0.28, 0.14, 0.23, 0.18, 0.17])

    income_scaled = (annual_income - annual_income.mean()) / annual_income.std()
    loan_ratio = loan_amount / annual_income

    logit = (
        -0.55
        + 1.35 * debt_to_income
        + 1.05 * credit_utilization
        + 0.12 * late_payments
        + 0.10 * existing_loans
        + 0.45 * loan_ratio
        - 0.18 * income_scaled
        - 0.010 * employment_years
        - 0.008 * credit_history_years
        - 0.007 * (age - 35)
    )

    logit += np.where(home_ownership == "rent", 0.14, 0.0)
    logit += np.where(home_ownership == "own", -0.10, 0.0)
    logit += np.where(loan_purpose == "business", 0.10, 0.0)
    logit += np.where(loan_purpose == "education", 0.07, 0.0)
    logit += rng.normal(0, 0.55, size=samples)

    probability = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, probability)

    dataset = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income.round(0).astype(int),
            "employment_years": employment_years,
            "credit_history_years": credit_history_years,
            "loan_amount": loan_amount.round(0).astype(int),
            "loan_term_months": loan_term_months,
            "debt_to_income": debt_to_income.round(2),
            "credit_utilization": credit_utilization.round(2),
            "late_payments": late_payments,
            "existing_loans": existing_loans,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "default": default.astype(int),
        }
    )
    dataset["risk_label"] = dataset["default"].map({0: "Low Risk", 1: "High Risk"})
    return dataset
