"""
Theme styling and cached data/model loaders for HidupSihat AI – Lifestyle Intelligence.
Loads persisted models and precomputed metrics without retraining on startup.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd
import streamlit as st

from src.data_preprocessing import METRICS_DIR, load_dataset
from src.prediction import load_inference_artifacts

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .main .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }

    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.01em;
    }
    .hero-banner p {
        color: #CCFBF1;
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Metric KPI card */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #0F766E;
        margin-top: 0.25rem;
        font-weight: 500;
    }

    /* Info / Recommendation cards */
    .segment-box {
        background: #F0FDFA;
        border-left: 4px solid #0F766E;
        border-radius: 8px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 1rem;
    }
    .segment-box h3 {
        margin: 0 0 0.35rem 0;
        color: #115E59;
        font-size: 1.15rem;
    }
    .segment-box p {
        margin: 0;
        color: #1E293B;
        font-size: 0.93rem;
        line-height: 1.55;
    }

    .rec-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .rec-tier {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .tier-primary { background: #CCFBF1; color: #115E59; }
    .tier-priority { background: #FEE2E2; color: #991B1B; }
    .tier-value { background: #DBEAFE; color: #1E40AF; }
    .tier-default { background: #F1F5F9; color: #334155; }
    .rec-title {
        font-size: 1.0rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .rec-desc {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.45;
    }
</style>
"""


def inject_theme() -> None:
    """Inject clean CSS styling into Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a spacious, clean KPI card."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_card(programme: str, tier: str, rationale: str) -> None:
    """Render a styled programme recommendation card."""
    tier_lower = tier.lower()
    if "primary" in tier_lower:
        badge_cls = "tier-primary"
    elif "priority" in tier_lower:
        badge_cls = "tier-priority"
    elif "value" in tier_lower or "retention" in tier_lower:
        badge_cls = "tier-value"
    else:
        badge_cls = "tier-default"

    st.markdown(
        f"""
        <div class="rec-card">
            <span class="rec-tier {badge_cls}">{tier}</span>
            <div class="rec-title">{programme}</div>
            <div class="rec-desc">{rationale}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_trained_artifacts():
    """Load persisted fitted StandardScaler and trained Best KSOM model once."""
    return load_inference_artifacts()


@st.cache_data(show_spinner=False)
def get_all_data_and_metrics() -> Dict[str, Any]:
    """Load dataset and precomputed metrics CSV/JSON outputs."""
    df_raw = load_dataset()
    km_assign = pd.read_csv(METRICS_DIR / "kmeans_customer_assignments.csv")
    som_assign = pd.read_csv(METRICS_DIR / "ksom_customer_assignments.csv")
    km_elbow = pd.read_csv(METRICS_DIR / "kmeans_elbow_metrics.csv")
    km_centroids = pd.read_csv(METRICS_DIR / "kmeans_cluster_centroids.csv")
    som_exps = pd.read_csv(METRICS_DIR / "ksom_experiments_qe_te.csv")
    som_k_eval = pd.read_csv(METRICS_DIR / "ksom_neuron_clustering_k2_to_10.csv")
    som_profiles = pd.read_csv(METRICS_DIR / "ksom_cluster_profiles.csv")
    som_zscores = pd.read_csv(METRICS_DIR / "ksom_cluster_zscores.csv")
    comp_table = pd.read_csv(METRICS_DIR / "kmeans_vs_ksom_comparison.csv")
    contingency = pd.read_csv(METRICS_DIR / "comparison_contingency_matrix.csv", index_col=0)
    new_cust = pd.read_csv(METRICS_DIR / "new_customers_predictions.csv")

    with open(METRICS_DIR / "kmeans_summary.json", "r", encoding="utf-8") as f:
        km_summary = json.load(f)
    with open(METRICS_DIR / "ksom_summary.json", "r", encoding="utf-8") as f:
        som_summary = json.load(f)
    with open(METRICS_DIR / "comparison_summary.json", "r", encoding="utf-8") as f:
        comp_summary = json.load(f)

    return {
        "df_raw": df_raw,
        "km_assign": km_assign,
        "som_assign": som_assign,
        "km_elbow": km_elbow,
        "km_centroids": km_centroids,
        "som_exps": som_exps,
        "som_k_eval": som_k_eval,
        "som_profiles": som_profiles,
        "som_zscores": som_zscores,
        "comp_table": comp_table,
        "contingency": contingency,
        "new_cust": new_cust,
        "km_summary": km_summary,
        "som_summary": som_summary,
        "comp_summary": comp_summary,
    }
