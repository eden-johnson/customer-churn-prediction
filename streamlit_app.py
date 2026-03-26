import json
import os
from typing import Any

import pandas as pd
import streamlit as st

import main as backend
from ml.artifacts.train_model import engineer_features, generate_dataset

try:
    from ml.artifacts.gemini_model import get_gemini_analyst
except Exception:
    get_gemini_analyst = None


st.set_page_config(
    page_title="ChurnIQ Dashboard",
    page_icon="📊",
    layout="wide",
)


DEFAULT_FORM_VALUES = {
    "customer_id": "CUST_00001",
    "model_choice": "ensemble",
    "tenure_months": 4,
    "monthly_charges": 89.50,
    "total_charges": 358.00,
    "num_products": 1,
    "num_support_calls": 7,
    "satisfaction_score": 3,
    "contract_type": "Month-to-Month",
    "payment_method": "Electronic Check",
    "internet_service": "Fiber Optic",
    "online_security": "No",
    "tech_support": "No",
    "paperless_billing": "Yes",
    "gender": "Male",
    "senior_citizen": 0,
    "partner": "No",
    "dependents": "No",
}


DEMO_FORM_VALUES = {
    "customer_id": "CUST_00142",
    "model_choice": "ensemble",
    "tenure_months": 3,
    "monthly_charges": 89.50,
    "total_charges": 268.50,
    "num_products": 1,
    "num_support_calls": 8,
    "satisfaction_score": 2,
    "contract_type": "Month-to-Month",
    "payment_method": "Electronic Check",
    "internet_service": "Fiber Optic",
    "online_security": "No",
    "tech_support": "No",
    "paperless_billing": "Yes",
    "gender": "Male",
    "senior_citizen": 0,
    "partner": "No",
    "dependents": "No",
}


def inject_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 0% 0%, rgba(14, 165, 233, 0.16), transparent 24%),
                radial-gradient(circle at 100% 0%, rgba(16, 185, 129, 0.15), transparent 22%),
                linear-gradient(180deg, #07111d 0%, #0b1624 50%, #0f1b2b 100%);
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }
        .hero {
            padding: 1.5rem 1.7rem;
            border-radius: 24px;
            border: 1px solid rgba(148, 163, 184, 0.14);
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(15, 23, 42, 0.76));
            box-shadow: 0 20px 70px rgba(2, 6, 23, 0.28);
            margin-bottom: 1rem;
        }
        .hero-eyebrow {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #7dd3fc;
            font-size: 0.76rem;
            margin-bottom: 0.55rem;
            font-weight: 700;
        }
        .hero-title {
            color: #eff6ff;
            font-size: 2.2rem;
            line-height: 1.1;
            font-weight: 800;
            margin: 0;
        }
        .hero-copy {
            color: #bfd3ea;
            margin-top: 0.7rem;
            max-width: 54rem;
            line-height: 1.7;
            font-size: 0.98rem;
        }
        .stat-card {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 12px 40px rgba(2, 6, 23, 0.2);
        }
        .stat-label {
            color: #93a8bf;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-size: 0.78rem;
        }
        .stat-value {
            color: #f8fafc;
            font-size: 1.8rem;
            margin-top: 0.35rem;
            font-weight: 800;
        }
        .stat-note {
            color: #9fb4ca;
            margin-top: 0.25rem;
            font-size: 0.88rem;
        }
        .section-panel {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 22px;
            padding: 1.15rem 1.2rem;
            box-shadow: 0 14px 46px rgba(2, 6, 23, 0.2);
        }
        .risk-shell {
            border-radius: 24px;
            padding: 1.2rem 1.3rem;
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(15, 23, 42, 0.78));
            border: 1px solid rgba(148, 163, 184, 0.14);
        }
        .risk-pill {
            display: inline-block;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-size: 0.76rem;
        }
        .risk-big {
            font-size: 3.9rem;
            color: #f8fafc;
            font-weight: 800;
            margin: 0.8rem 0 0.15rem;
            line-height: 1;
        }
        .muted {
            color: #9fb4ca;
        }
        .insight-box {
            border-radius: 16px;
            background: rgba(15, 23, 42, 0.74);
            border: 1px solid rgba(148, 163, 184, 0.1);
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }
        .insight-title {
            color: #e2e8f0;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .insight-copy {
            color: #a7bdd3;
            font-size: 0.9rem;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def ensure_backend_loaded():
    if not backend.MODELS:
        backend.load_artifacts()
    return backend


@st.cache_data
def build_portfolio_dataset(sample_size: int = 1200) -> pd.DataFrame:
    backend_module = ensure_backend_loaded()
    raw = generate_dataset(sample_size)
    features = engineer_features(raw.copy())
    feature_columns = backend_module.META["features"]
    x_scaled = backend_module.MODELS["scaler"].transform(features[feature_columns].values)
    model = backend_module.MODELS["ensemble"]

    portfolio = raw.copy()
    portfolio["churn_probability"] = model.predict_proba(x_scaled)[:, 1]
    portfolio["predicted_churn"] = portfolio["churn_probability"] > 0.5
    portfolio["risk_level"] = portfolio["churn_probability"].apply(get_risk_level)
    portfolio["tenure_band"] = pd.cut(
        portfolio["tenure_months"],
        bins=[0, 6, 12, 24, 48, 120],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
        include_lowest=True,
    )
    portfolio["satisfaction_band"] = pd.cut(
        portfolio["satisfaction_score"],
        bins=[0, 3, 6, 8, 10],
        labels=["1-3", "4-6", "7-8", "9-10"],
        include_lowest=True,
    )
    return portfolio


def initialize_form_state():
    for key, value in DEFAULT_FORM_VALUES.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_runtime_gemini_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    return str(secret_key).strip()


def apply_demo_values():
    for key, value in DEMO_FORM_VALUES.items():
        st.session_state[key] = value


def get_risk_level(probability: float) -> str:
    if probability < 0.30:
        return "LOW"
    if probability < 0.60:
        return "MEDIUM"
    if probability < 0.80:
        return "HIGH"
    return "CRITICAL"


def get_risk_color(level: str) -> str:
    return {
        "LOW": "#10b981",
        "MEDIUM": "#f59e0b",
        "HIGH": "#f97316",
        "CRITICAL": "#f43f5e",
    }[level]


def build_customer_payload(form_values: dict[str, Any]) -> dict[str, Any]:
    return {
        "tenure_months": form_values["tenure_months"],
        "monthly_charges": form_values["monthly_charges"],
        "total_charges": form_values["total_charges"],
        "num_products": form_values["num_products"],
        "num_support_calls": form_values["num_support_calls"],
        "satisfaction_score": form_values["satisfaction_score"],
        "contract_type": form_values["contract_type"],
        "payment_method": form_values["payment_method"],
        "internet_service": form_values["internet_service"],
        "online_security": form_values["online_security"],
        "tech_support": form_values["tech_support"],
        "paperless_billing": form_values["paperless_billing"],
        "gender": form_values["gender"],
        "senior_citizen": form_values["senior_citizen"],
        "partner": form_values["partner"],
        "dependents": form_values["dependents"],
        "model_choice": form_values["model_choice"],
    }


def metric_card(label: str, value: str, note: str):
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_driver_insights(form_values: dict[str, Any], meta: dict[str, Any]) -> list[dict[str, str]]:
    insights = []

    if form_values["contract_type"] == "Month-to-Month":
        insights.append({
            "title": "Month-to-month contract",
            "copy": "This customer can leave without a long commitment period, which increases retention sensitivity.",
        })
    if form_values["num_support_calls"] >= 6:
        insights.append({
            "title": "High support volume",
            "copy": f"{form_values['num_support_calls']} support calls suggests unresolved friction or repeated service issues.",
        })
    if form_values["satisfaction_score"] <= 4:
        insights.append({
            "title": "Low satisfaction",
            "copy": f"A satisfaction score of {form_values['satisfaction_score']}/10 is a strong churn warning signal.",
        })
    if form_values["tenure_months"] <= 12:
        insights.append({
            "title": "Low tenure",
            "copy": "Early-tenure customers typically have weaker product attachment and higher switching risk.",
        })
    if form_values["payment_method"] == "Electronic Check":
        insights.append({
            "title": "Electronic check payment",
            "copy": "This payment behavior correlates with elevated churn in the training distribution.",
        })

    for feature in meta.get("top_features", [])[:5]:
        readable = feature.replace("_", " ").title()
        if not any(readable.lower() in item["title"].lower() for item in insights):
            insights.append({
                "title": readable,
                "copy": "This feature is one of the strongest global importance signals in the model.",
            })
        if len(insights) >= 5:
            break

    return insights[:5]


def build_segment_table(portfolio: pd.DataFrame, group_col: str) -> pd.DataFrame:
    grouped = (
        portfolio.groupby(group_col, observed=False)
        .agg(
            customers=("customer_id", "count"),
            avg_risk=("churn_probability", "mean"),
            predicted_churn_rate=("predicted_churn", "mean"),
        )
        .reset_index()
    )
    grouped["avg_risk"] = grouped["avg_risk"].round(3)
    grouped["predicted_churn_rate"] = grouped["predicted_churn_rate"].round(3)
    return grouped


def build_trend_series(portfolio: pd.DataFrame) -> pd.DataFrame:
    trend = (
        portfolio.groupby("tenure_band", observed=False)["churn_probability"]
        .mean()
        .reset_index()
        .rename(columns={"churn_probability": "avg_churn_probability"})
    )
    return trend


def render_executive_overview(portfolio: pd.DataFrame, meta: dict[str, Any]):
    total_customers = len(portfolio)
    avg_risk = portfolio["churn_probability"].mean()
    high_risk_share = (portfolio["risk_level"].isin(["HIGH", "CRITICAL"])).mean()
    predicted_churn_rate = portfolio["predicted_churn"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Portfolio size", f"{total_customers:,}", "Synthetic customer sample scored with the ensemble model")
    with c2:
        metric_card("Average risk", f"{avg_risk:.1%}", "Mean churn probability across the portfolio")
    with c3:
        metric_card("High-risk share", f"{high_risk_share:.1%}", "Customers flagged as high or critical risk")
    with c4:
        metric_card("Predicted churn", f"{predicted_churn_rate:.1%}", "Share above the 50% churn threshold")

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Risk Distribution")
        risk_counts = portfolio["risk_level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH", "CRITICAL"]).fillna(0)
        st.bar_chart(risk_counts)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.subheader("Churn Trend by Tenure")
        trend = build_trend_series(portfolio).set_index("tenure_band")
        st.line_chart(trend)
        st.caption("Stakeholder readout: early-tenure customers generally carry meaningfully higher churn risk than long-tenure cohorts.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Executive Readout")
        st.write(
            f"- The current scored portfolio averages **{avg_risk:.1%}** churn probability."
        )
        st.write(
            f"- **{high_risk_share:.1%}** of customers fall into the high or critical buckets and should be prioritized for retention outreach."
        )
        st.write(
            f"- The ensemble model reports **{meta.get('results', {}).get('ensemble', {}).get('auc_roc', 0):.3f} AUC-ROC**, giving stakeholders a stable ranking view of relative risk."
        )
        top_features = meta.get("top_features", [])[:5]
        if top_features:
            st.write("**Top global churn signals**")
            for feature in top_features:
                st.write(f"- {feature.replace('_', ' ').title()}")
        st.markdown("</div>", unsafe_allow_html=True)


def render_portfolio_trends(portfolio: pd.DataFrame):
    top_left, top_right = st.columns(2, gap="large")

    with top_left:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Risk by Contract Type")
        contract_view = build_segment_table(portfolio, "contract_type").set_index("contract_type")
        st.bar_chart(contract_view["avg_risk"])
        st.dataframe(contract_view, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with top_right:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Risk by Satisfaction Band")
        satisfaction_view = build_segment_table(portfolio, "satisfaction_band").set_index("satisfaction_band")
        st.bar_chart(satisfaction_view["avg_risk"])
        st.dataframe(satisfaction_view, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns(2, gap="large")

    with bottom_left:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Payment Method Comparison")
        payment_view = build_segment_table(portfolio, "payment_method").set_index("payment_method")
        st.bar_chart(payment_view["predicted_churn_rate"])
        st.dataframe(payment_view, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with bottom_right:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Support Calls vs Churn Risk")
        support_view = (
            portfolio.groupby("num_support_calls")["churn_probability"]
            .mean()
            .reset_index()
            .set_index("num_support_calls")
        )
        st.line_chart(support_view)
        st.caption("Operational takeaway: churn risk tends to rise as unresolved support interactions accumulate.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_customer_scoring(meta: dict[str, Any]):
    with st.sidebar:
        st.header("Customer Scoring")
        st.text_input("Customer ID", key="customer_id")
        st.selectbox("Model", ["ensemble", "random_forest", "logistic_regression"], key="model_choice")
        st.number_input("Tenure (months)", min_value=0, max_value=120, key="tenure_months")
        st.number_input("Monthly charges", min_value=0.0, step=0.5, key="monthly_charges")
        st.number_input("Total charges", min_value=0.0, step=1.0, key="total_charges")
        st.number_input("Number of products", min_value=1, max_value=10, key="num_products")
        st.number_input("Support calls", min_value=0, max_value=50, key="num_support_calls")
        st.slider("Satisfaction score", min_value=1, max_value=10, key="satisfaction_score")
        st.selectbox("Contract type", ["Month-to-Month", "One Year", "Two Year"], key="contract_type")
        st.selectbox("Payment method", ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"], key="payment_method")
        st.selectbox("Internet service", ["Fiber Optic", "DSL", "No"], key="internet_service")
        st.selectbox("Online security", ["No", "Yes", "No Internet"], key="online_security")
        st.selectbox("Tech support", ["No", "Yes", "No Internet"], key="tech_support")
        st.selectbox("Paperless billing", ["Yes", "No"], key="paperless_billing")
        st.selectbox("Gender", ["Male", "Female"], key="gender")
        st.selectbox("Senior citizen", [0, 1], format_func=lambda value: "Yes" if value == 1 else "No", key="senior_citizen")
        st.selectbox("Partner", ["No", "Yes"], key="partner")
        st.selectbox("Dependents", ["No", "Yes"], key="dependents")
        st.button("Load high-risk demo", use_container_width=True, on_click=apply_demo_values)
        run_prediction = st.button("Score customer", type="primary", use_container_width=True)

    form_values = {key: st.session_state[key] for key in DEFAULT_FORM_VALUES if key != "customer_id"}
    customer_id = st.session_state["customer_id"]

    if run_prediction:
        payload = build_customer_payload(form_values)
        customer = backend.CustomerInput(**payload)
        result = backend.run_prediction(customer)
        st.session_state["prediction_result"] = result
        st.session_state["prediction_customer_id"] = customer_id
        st.session_state["prediction_form_values"] = form_values

        df = pd.DataFrame([payload])
        features = engineer_features(df)
        st.session_state["scored_feature_payload"] = features[backend.META["features"]].to_dict(orient="records")[0]

    if "prediction_result" not in st.session_state:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Simple customer scoring")
        st.write("Use the sidebar to enter a profile, load a demo customer, or score an individual account for a stakeholder conversation.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    result = st.session_state["prediction_result"]
    saved_form = st.session_state["prediction_form_values"]
    saved_customer_id = st.session_state["prediction_customer_id"]
    probability = result["churn_probability"]
    risk_level = get_risk_level(probability)
    risk_color = get_risk_color(risk_level)
    model_metrics = meta.get("results", {}).get(saved_form["model_choice"], {})
    insights = build_driver_insights(saved_form, meta)

    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="risk-shell">
                <div class="risk-pill" style="background:{risk_color}22;color:{risk_color};border:1px solid {risk_color}55;">{risk_level}</div>
                <div class="risk-big">{probability:.1%}</div>
                <div class="muted">{saved_customer_id} · {saved_form['model_choice'].replace('_', ' ').title()} model</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_cols = st.columns(3)
        with metric_cols[0]:
            metric_card("Accuracy", f"{model_metrics.get('accuracy', 0):.3f}", "Model accuracy")
        with metric_cols[1]:
            metric_card("F1 score", f"{model_metrics.get('f1', 0):.3f}", "Balance of precision and recall")
        with metric_cols[2]:
            metric_card("AUC-ROC", f"{model_metrics.get('auc_roc', 0):.3f}", "Ranking strength")

        st.markdown('<div class="section-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.subheader("Key churn signals")
        for insight in insights:
            st.markdown(
                f"""
                <div class="insight-box">
                    <div class="insight-title">{insight['title']}</div>
                    <div class="insight-copy">{insight['copy']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("Customer summary")
        summary = pd.DataFrame(
            {
                "Field": ["Tenure", "Monthly charges", "Support calls", "Satisfaction", "Contract", "Payment"],
                "Value": [
                    f"{saved_form['tenure_months']} months",
                    f"${saved_form['monthly_charges']:.2f}",
                    saved_form["num_support_calls"],
                    f"{saved_form['satisfaction_score']}/10",
                    saved_form["contract_type"],
                    saved_form["payment_method"],
                ],
            }
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.subheader("Recommended next steps")
        st.write("- Prioritize outreach if the customer is in the high or critical band.")
        st.write("- Review recent support interactions before the next renewal or bill cycle.")
        st.write("- Consider contract or value-based retention offers for month-to-month accounts.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
    st.subheader("Model feature importance")
    importance_df = pd.DataFrame(
        {
            "Feature": [feature.replace("_", " ").title() for feature in meta.get("top_features", [])[:10]],
            "Relative Importance": list(range(10, 10 - min(10, len(meta.get("top_features", []))), -1)),
        }
    )
    if not importance_df.empty:
        st.bar_chart(importance_df.set_index("Feature"))
    st.markdown("</div>", unsafe_allow_html=True)

    render_gemini_section(probability, saved_form, meta, saved_customer_id)

    with st.expander("Raw scored features"):
        st.code(json.dumps(st.session_state.get("scored_feature_payload", {}), indent=2), language="json")


def build_gemini_payload(customer_id: str, probability: float, form_values: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "customer_id": customer_id,
        "churn_probability": probability,
        "model": form_values["model_choice"],
        "features": {
            "tenure_months": form_values["tenure_months"],
            "monthly_charges": form_values["monthly_charges"],
            "num_support_calls": form_values["num_support_calls"],
            "satisfaction_score": form_values["satisfaction_score"],
            "contract_type": form_values["contract_type"],
            "payment_method": form_values["payment_method"],
            "num_products": form_values["num_products"],
        },
        "top_feature_importances": meta.get("top_features", [])[:3],
    }


def render_gemini_section(probability: float, form_values: dict[str, Any], meta: dict[str, Any], customer_id: str):
    st.markdown('<div class="section-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
    st.subheader("Optional Gemini narrative")
    st.caption("Useful for stakeholder-ready summaries and customer-specific action recommendations.")
    env_api_key = get_runtime_gemini_key()
    manual_api_key = st.text_input("Gemini API key", type="password", key="gemini_api_key")
    api_key = manual_api_key.strip() or env_api_key

    if env_api_key:
        st.success("Using `GEMINI_API_KEY` from app secrets or your environment. You can still override it here.")
    else:
        st.caption("Tip: set `GEMINI_API_KEY` in app secrets or your environment so you do not need to paste it each time.")

    if st.button("Generate AI retention summary", use_container_width=True):
        if not api_key:
            st.warning("Set `GEMINI_API_KEY` or enter a Gemini API key first.")
        elif get_gemini_analyst is None:
            st.error("Gemini dependencies are not available in this environment.")
        else:
            payload = build_gemini_payload(customer_id, probability, form_values, meta)
            try:
                analyst = get_gemini_analyst(api_key=api_key)
                analysis = analyst.analyze(payload)
                st.session_state["gemini_analysis"] = analysis
            except Exception as exc:
                st.error(f"Gemini analysis failed: {exc}")

    if "gemini_analysis" in st.session_state:
        analysis = st.session_state["gemini_analysis"]
        if analysis.get("risk_summary"):
            st.info(analysis["risk_summary"])
        if analysis.get("retention_actions"):
            st.write("**Recommended actions**")
            for action in analysis["retention_actions"]:
                st.write(f"- {action.get('priority', 'P?')}: {action.get('action', '')}")
        st.json(analysis, expanded=False)
    st.markdown("</div>", unsafe_allow_html=True)


def render_stakeholder_tab(portfolio: pd.DataFrame):
    st.markdown('<div class="section-panel">', unsafe_allow_html=True)
    st.subheader("Stakeholder narrative")
    st.write("- Customers with low satisfaction and heavy support activity form the clearest churn hotspot.")
    st.write("- Month-to-month contracts and electronic check payment cohorts merit targeted retention plays.")
    st.write("- Tenure remains one of the strongest stabilizing factors, which makes onboarding and first-year experience especially important.")
    st.markdown("</div>", unsafe_allow_html=True)

    at_risk = portfolio[portfolio["risk_level"].isin(["HIGH", "CRITICAL"])]
    contract_mix = at_risk["contract_type"].value_counts(normalize=True).mul(100).round(1)
    payment_mix = at_risk["payment_method"].value_counts(normalize=True).mul(100).round(1)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("High-risk contract mix")
        st.dataframe(contract_mix.rename("share_pct"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-panel">', unsafe_allow_html=True)
        st.subheader("High-risk payment mix")
        st.dataframe(payment_mix.rename("share_pct"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
    st.subheader("High-risk customer sample")
    sample = at_risk[
        [
            "customer_id",
            "churn_probability",
            "contract_type",
            "payment_method",
            "tenure_months",
            "num_support_calls",
            "satisfaction_score",
        ]
    ].sort_values("churn_probability", ascending=False).head(12)
    st.dataframe(sample, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def main():
    inject_styles()
    ensure_backend_loaded()
    initialize_form_state()
    meta = backend.META
    portfolio = build_portfolio_dataset()

    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">Stakeholder-ready retention intelligence</div>
            <div class="hero-title">ChurnIQ Executive Dashboard</div>
            <div class="hero-copy">
                Explore portfolio-level churn patterns, monitor operational risk signals, and score individual customers through a simpler interface designed for business stakeholders, analysts, and customer success teams.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    overview_tab, trends_tab, scoring_tab, stakeholders_tab = st.tabs(
        ["Executive Overview", "Portfolio Trends", "Customer Scoring", "Stakeholder Brief"]
    )

    with overview_tab:
        render_executive_overview(portfolio, meta)

    with trends_tab:
        render_portfolio_trends(portfolio)

    with scoring_tab:
        render_customer_scoring(meta)

    with stakeholders_tab:
        render_stakeholder_tab(portfolio)


if __name__ == "__main__":
    main()
