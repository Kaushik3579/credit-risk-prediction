from pathlib import Path
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit_risk.modeling import ensure_artifacts, load_artifacts, predict_applicant


st.set_page_config(
    page_title="Credit Risk Prediction Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)


def render_header() -> None:
    st.markdown(
        """
        <style>
            .hero {
                padding: 1.3rem 1.5rem;
                border-radius: 18px;
                background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 48%, #38bdf8 100%);
                color: white;
                margin-bottom: 1rem;
                box-shadow: 0 20px 45px rgba(15, 23, 42, 0.18);
            }
            .metric-card {
                padding: 0.8rem 1rem;
                border-radius: 16px;
                background: rgba(15, 23, 42, 0.04);
                border: 1px solid rgba(15, 23, 42, 0.08);
            }
        </style>
        <div class="hero">
            <h1 style="margin:0;">Credit Risk Prediction Dashboard</h1>
            <p style="margin:0.45rem 0 0 0; font-size:1rem;">
                Compare classification models, explore applicant patterns, and score new loan applicants in real time.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_gauge(probability: float) -> go.Figure:
    return go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Predicted Default Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0f172a"},
                "steps": [
                    {"range": [0, 35], "color": "#bbf7d0"},
                    {"range": [35, 65], "color": "#fde68a"},
                    {"range": [65, 100], "color": "#fecaca"},
                ],
            },
        )
    )


def initialize_realtime_state() -> None:
    if "live_events" not in st.session_state:
        now = datetime.now().replace(microsecond=0)
        baseline_times = pd.date_range(end=now, periods=18, freq="min")
        baseline_scores = np.clip(np.random.default_rng(42).normal(loc=0.44, scale=0.14, size=18), 0.08, 0.92)
        st.session_state.live_events = [
            {
                "timestamp": ts.to_pydatetime(),
                "applicant_id": f"APP-{index + 1001}",
                "default_probability": round(float(score), 4),
                "risk_segment": "Low Risk" if score < 0.35 else "Medium Risk" if score < 0.65 else "High Risk",
            }
            for index, (ts, score) in enumerate(zip(baseline_times, baseline_scores, strict=False))
        ]


def append_live_event() -> None:
    events = st.session_state.live_events
    rng = np.random.default_rng()
    last_id = len(events) + 1001
    score = float(np.clip(rng.normal(loc=0.48, scale=0.18), 0.05, 0.95))
    events.append(
        {
            "timestamp": datetime.now().replace(microsecond=0),
            "applicant_id": f"APP-{last_id}",
            "default_probability": round(score, 4),
            "risk_segment": "Low Risk" if score < 0.35 else "Medium Risk" if score < 0.65 else "High Risk",
        }
    )
    st.session_state.live_events = events[-60:]


def build_live_dataframe() -> pd.DataFrame:
    return pd.DataFrame(st.session_state.live_events).sort_values("timestamp")


def render_export_section(dataset: pd.DataFrame, metrics: dict) -> None:
    st.subheader("Export")
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        csv_bytes = dataset.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Dataset CSV",
            data=csv_bytes,
            file_name="credit_risk_dataset_export.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with export_col2:
        metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
        st.download_button(
            label="Download Metrics CSV",
            data=metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="credit_risk_model_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )


def build_sidebar_inputs() -> dict:
    st.sidebar.header("Applicant Profile")
    st.sidebar.divider()
    st.sidebar.subheader("Live Monitor")
    realtime_enabled = st.sidebar.toggle("Enable real-time updates", value=True)
    refresh_seconds = st.sidebar.slider("Refresh every (seconds)", 2, 15, 5)

    annual_income = st.sidebar.slider("Annual Income ($)", 20000, 180000, 65000, 1000)
    loan_amount = st.sidebar.slider("Loan Amount ($)", 1000, 80000, 18000, 500)
    loan_term_months = st.sidebar.selectbox("Loan Term (months)", [12, 24, 36, 48, 60, 72], index=2)
    age = st.sidebar.slider("Age", 21, 70, 34)
    employment_years = st.sidebar.slider("Employment Years", 0, 40, 6)
    credit_history_years = st.sidebar.slider("Credit History Years", 1, 35, 8)
    debt_to_income = st.sidebar.slider("Debt-to-Income Ratio", 0.05, 0.70, 0.28, 0.01)
    credit_utilization = st.sidebar.slider("Credit Utilization", 0.05, 0.99, 0.42, 0.01)
    late_payments = st.sidebar.slider("Late Payments", 0, 10, 1)
    existing_loans = st.sidebar.slider("Existing Active Loans", 0, 5, 1)
    home_ownership = st.sidebar.selectbox("Home Ownership", ["rent", "mortgage", "own"])
    loan_purpose = st.sidebar.selectbox(
        "Loan Purpose",
        ["personal", "education", "auto", "home_improvement", "business"],
    )

    return {
        "age": age,
        "annual_income": annual_income,
        "employment_years": employment_years,
        "credit_history_years": credit_history_years,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "debt_to_income": round(debt_to_income, 2),
        "credit_utilization": round(credit_utilization, 2),
        "late_payments": late_payments,
        "existing_loans": existing_loans,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        "realtime_enabled": realtime_enabled,
        "refresh_seconds": refresh_seconds,
    }


def main() -> None:
    render_header()
    initialize_realtime_state()
    ensure_artifacts(ROOT)
    artifacts = load_artifacts(ROOT)
    dataset = artifacts["dataset"]
    metrics = artifacts["metrics"]
    best_model_name = artifacts["best_model_name"]
    feature_importance = artifacts["feature_importance"]

    applicant = build_sidebar_inputs()
    refresh_seconds = applicant.pop("refresh_seconds")
    realtime_enabled = applicant.pop("realtime_enabled")
    prediction = predict_applicant(ROOT, applicant)

    overview_tab, compare_tab, predict_tab, live_tab, data_tab = st.tabs(
        ["Overview", "Model Comparison", "Risk Scoring", "Live Monitor", "Data Explorer"]
    )

    with overview_tab:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Applicants", f"{len(dataset):,}")
        metric_cols[1].metric("Default Rate", f"{dataset['default'].mean() * 100:.1f}%")
        metric_cols[2].metric("Best Model", best_model_name)
        metric_cols[3].metric("Best ROC AUC", f"{metrics[best_model_name]['roc_auc']:.3f}")

        col1, col2 = st.columns([1.1, 1])
        with col1:
            default_fig = px.pie(
                dataset,
                names="risk_label",
                title="Portfolio Risk Distribution",
                color="risk_label",
                color_discrete_map={"Low Risk": "#22c55e", "High Risk": "#ef4444"},
                hole=0.5,
            )
            st.plotly_chart(default_fig, use_container_width=True)

        with col2:
            income_fig = px.box(
                dataset,
                x="risk_label",
                y="annual_income",
                color="risk_label",
                title="Income Distribution by Risk Segment",
                color_discrete_map={"Low Risk": "#0ea5e9", "High Risk": "#f97316"},
            )
            st.plotly_chart(income_fig, use_container_width=True)

        importance_df = pd.DataFrame(feature_importance).head(10)
        importance_fig = px.bar(
            importance_df.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Top Feature Drivers",
            color="importance",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(importance_fig, use_container_width=True)
        render_export_section(dataset, metrics)

    with compare_tab:
        metrics_df = (
            pd.DataFrame(metrics)
            .T.reset_index()
            .rename(columns={"index": "model"})
            .sort_values("roc_auc", ascending=False)
        )

        st.dataframe(metrics_df, use_container_width=True)

        compare_fig = px.bar(
            metrics_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"]),
            x="model",
            y="value",
            color="variable",
            barmode="group",
            title="Model Performance Comparison",
        )
        st.plotly_chart(compare_fig, use_container_width=True)

    with predict_tab:
        col1, col2 = st.columns([0.95, 1.05])
        with col1:
            st.subheader("Prediction")
            st.plotly_chart(probability_gauge(prediction["default_probability"]), use_container_width=True)
            st.metric("Assigned Segment", prediction["risk_segment"])
            st.metric("Recommended Model", prediction["model_name"])

        with col2:
            st.subheader("Applicant Snapshot")
            snapshot = pd.DataFrame(
                [{"feature": key.replace("_", " ").title(), "value": value} for key, value in applicant.items()]
            )
            st.dataframe(snapshot, use_container_width=True, hide_index=True)

            st.subheader("Interpretation")
            if prediction["default_probability"] < 0.35:
                st.success("This applicant is currently in the lower-risk band.")
            elif prediction["default_probability"] < 0.65:
                st.warning("This applicant falls into a medium-risk zone and may need manual review.")
            else:
                st.error("This applicant is in the higher-risk zone and may require stricter approval criteria.")

    with live_tab:
        left, right = st.columns([0.8, 1.2])
        with left:
            st.subheader("Live Queue Controls")
            st.write("Simulate incoming applicants and watch the dashboard refresh automatically.")
            st.metric("Tracked Live Applications", len(st.session_state.live_events))
            st.metric(
                "High-Risk Alerts",
                int(sum(event["default_probability"] >= 0.65 for event in st.session_state.live_events)),
            )
            if st.button("Push New Applicant Event", use_container_width=True):
                append_live_event()
                st.rerun()
            st.caption(
                f"Auto-refresh is {'enabled' if realtime_enabled else 'disabled'} at {refresh_seconds}-second intervals."
            )

        with right:
            st.subheader("Current Status")
            live_df = build_live_dataframe()
            latest_score = float(live_df["default_probability"].iloc[-1])
            st.plotly_chart(probability_gauge(latest_score), use_container_width=True)

        @st.fragment(run_every=f"{refresh_seconds}s" if realtime_enabled else None)
        def render_realtime_panel() -> None:
            if realtime_enabled:
                last_seen = st.session_state.get("last_live_refresh")
                now = datetime.now()
                if last_seen is None or now - last_seen >= timedelta(seconds=max(1, refresh_seconds - 1)):
                    append_live_event()
                    st.session_state.last_live_refresh = now

            live_df = build_live_dataframe()
            trend_df = live_df.copy()
            trend_df["timestamp_label"] = trend_df["timestamp"].dt.strftime("%H:%M:%S")

            trend_fig = px.line(
                trend_df,
                x="timestamp",
                y="default_probability",
                markers=True,
                title="Rolling Default Probability Stream",
                color_discrete_sequence=["#2563eb"],
            )
            trend_fig.update_yaxes(range=[0, 1], tickformat=".0%")
            st.plotly_chart(trend_fig, use_container_width=True)

            risk_mix = (
                live_df.tail(20)["risk_segment"].value_counts().rename_axis("risk_segment").reset_index(name="count")
            )
            mix_fig = px.bar(
                risk_mix,
                x="risk_segment",
                y="count",
                title="Last 20 Live Applications",
                color="risk_segment",
                color_discrete_map={
                    "Low Risk": "#16a34a",
                    "Medium Risk": "#f59e0b",
                    "High Risk": "#dc2626",
                },
            )
            st.plotly_chart(mix_fig, use_container_width=True)

            st.dataframe(
                live_df.tail(12)
                .sort_values("timestamp", ascending=False)
                .assign(
                    timestamp=lambda frame: frame["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                    default_probability=lambda frame: (frame["default_probability"] * 100).round(2).astype(str) + "%",
                ),
                use_container_width=True,
                hide_index=True,
            )

        render_realtime_panel()

    with data_tab:
        col1, col2 = st.columns(2)
        with col1:
            scatter_fig = px.scatter(
                dataset.sample(min(len(dataset), 800), random_state=42),
                x="annual_income",
                y="loan_amount",
                color="risk_label",
                size="credit_utilization",
                hover_data=["debt_to_income", "loan_purpose"],
                title="Income vs Loan Amount",
                color_discrete_map={"Low Risk": "#16a34a", "High Risk": "#dc2626"},
            )
            st.plotly_chart(scatter_fig, use_container_width=True)

        with col2:
            purpose_fig = px.histogram(
                dataset,
                x="loan_purpose",
                color="risk_label",
                barmode="group",
                title="Risk Mix by Loan Purpose",
                color_discrete_map={"Low Risk": "#0284c7", "High Risk": "#ea580c"},
            )
            st.plotly_chart(purpose_fig, use_container_width=True)

        st.dataframe(dataset.head(25), use_container_width=True)


if __name__ == "__main__":
    main()
