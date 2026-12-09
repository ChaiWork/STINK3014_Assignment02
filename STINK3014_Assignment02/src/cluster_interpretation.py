"""
Cluster Interpretation, Personalised Programme Recommendation Engine,
K-Means vs KSOM Quantitative Comparison, and Three-LLM Prompt Generator
for STINK3014 Assignment 2 – HidupSihat Malaysia.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    METRICS_DIR,
    ensure_directories,
    load_dataset,
)

# Data-grounded segment metadata derived strictly from actual K-Means (K=6) centroids
KMEANS_CLUSTER_METADATA: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "Mature Active Weight-Management Regulars",
        "short_name": "Mature Weight-Managers",
        "summary": (
            "Older members (mean age 47.0) with the highest average BMI (29.14) and highest "
            "workout frequency (4.38 days/week), paired with high daily steps (8,701), low stress "
            "(3.17), solid diet quality (6.10), and slightly shorter sleep (6.19 hrs)."
        ),
    },
    1: {
        "name": "Stressed & Sleep-Deprived Budget Exercisers",
        "short_name": "Stressed Budget Exercisers",
        "summary": (
            "Younger-to-mid adults (mean age 34.8) with elevated BMI (27.34), highest stress (7.35), "
            "shortest sleep (5.83 hrs), lowest monthly spending (RM 103.09), and below-average diet "
            "(3.94), yet maintaining active workouts (3.63 days/week)."
        ),
    },
    2: {
        "name": "High-Stress Active Walkers (Low Gym Engagement)",
        "short_name": "High-Stress Walkers",
        "summary": (
            "Mid-to-older adults (mean age 46.1) logging the highest daily step counts (9,693) and "
            "above-average spending (RM 164.05), but very low structured workouts (1.73 days/week), "
            "high stress (7.21), and below-average diet quality (4.11)."
        ),
    },
    3: {
        "name": "Older Sedentary Casual Spenders",
        "short_name": "Older Sedentary Spenders",
        "summary": (
            "Oldest segment (mean age 50.1) with healthy BMI (24.44) and above-average monthly spend "
            "(RM 161.46), but the lowest daily steps (4,654) and lowest workout frequency (1.51 days/week), "
            "with moderate stress (5.12), sleep (6.66 hrs), and diet (5.48)."
        ),
    },
    4: {
        "name": "Low-Stress Active Poor-Diet Members",
        "short_name": "Active Poor-Diet Members",
        "summary": (
            "Younger-to-mid adults (mean age 34.9) with the lowest BMI (24.40) and lowest stress (2.70), "
            "regular workouts (3.57 days/week), and good sleep (6.80 hrs), but the poorest diet quality "
            "in the cohort (2.22/10)."
        ),
    },
    5: {
        "name": "Young Nutrition-Conscious Premium Members",
        "short_name": "Young Nutrition-Focused",
        "summary": (
            "Youngest segment (mean age 28.5) with the highest diet quality (7.45/10), highest monthly "
            "spend (RM 169.50), longest sleep (6.93 hrs), solid daily steps (7,929), and moderate workout "
            "frequency (2.76 days/week)."
        ),
    },
}

# Data-grounded segment metadata derived strictly from actual Best KSOM (Exp 3, K=6) profiles
KSOM_CLUSTER_METADATA: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "High-Stress Active Walkers (Low Gym Engagement)",
        "short_name": "High-Stress Walkers",
        "color": "#1F77B4",
        "primary_programme": "Stress Management and Guided Gym Transition Programme",
        "summary": (
            "Mid-career adults (mean age 41.3, BMI 26.03) with the highest daily step count (9,711) "
            "and highest stress level (6.86), yet the lowest structured workout frequency (1.16 days/week), "
            "sub-optimal sleep (6.20 hrs), and below-average diet quality (4.04)."
        ),
        "marketing_focus": (
            "Position express 30-minute stress-relief strength & mindfulness sessions and mobile habit "
            "nudges that convert high daily walking momentum into structured weekly workouts."
        ),
        "core_recommendations": [
            "Stress Management and Sleep Improvement Programme",
            "Beginner Fitness and Structured Gym Transition Programme",
        ],
    },
    1: {
        "name": "Young Active Poor-Diet Budget Exercisers",
        "short_name": "Active Poor-Diet Budget",
        "color": "#2CA02C",
        "primary_programme": "Nutrition and Healthy Eating Coaching Programme",
        "summary": (
            "Younger, lean members (mean age 32.6, lowest BMI 24.23) who exercise regularly (3.45 days/week) "
            "on budget-conscious plans (RM 125.00/mo) with modest steps (6,365) and low-moderate stress (4.18), "
            "but exhibit the lowest diet quality across all segments (2.48/10)."
        ),
        "marketing_focus": (
            "Offer affordable digital meal-prep bundles, macro-tracking challenges, and student/young-adult "
            "nutrition add-ons paired with step-goal gamification."
        ),
        "core_recommendations": [
            "Nutrition and Healthy Eating Programme",
            "Daily Movement & Step-Boost Challenge",
        ],
    },
    2: {
        "name": "Mature Weight-Management Gym Regulars",
        "short_name": "Mature Weight-Managers",
        "color": "#9467BD",
        "primary_programme": "Weight Management, Metabolic Recovery & Guided Exercise Programme",
        "summary": (
            "Older, highly committed gym members (mean age 46.8) with the highest average BMI (29.27) "
            "and highest workout frequency (4.53 days/week), strong daily steps (8,656), and the lowest "
            "stress (3.37), but the shortest average sleep duration (6.09 hrs) and moderate diet (5.21)."
        ),
        "marketing_focus": (
            "Deliver evidence-based body-composition coaching, sustainable caloric nutrition counselling, "
            "and sleep-recovery optimisation to help high-effort workouts translate into healthy weight loss."
        ),
        "core_recommendations": [
            "Weight Management and Guided Exercise Programme",
            "Recovery & Sleep Hygiene Optimisation Module",
        ],
    },
    3: {
        "name": "Young Nutrition-Conscious Premium Wellness Members",
        "short_name": "Young Nutrition Premium",
        "color": "#E377C2",
        "primary_programme": "Premium Performance & Personal Training Programme",
        "summary": (
            "Youngest cohort (mean age 27.4) with the highest diet quality (7.06/10), high monthly spend "
            "(RM 168.87), strong daily steps (8,490), healthy sleep (6.71 hrs), and moderate structured "
            "workouts (2.93 days/week) with slightly elevated average BMI (26.60)."
        ),
        "marketing_focus": (
            "Upsell personalised performance coaching, boutique group classes, and wearable-integrated "
            "progressive training plans that elevate moderate gym frequency into measurable athletic gains."
        ),
        "core_recommendations": [
            "Premium Personal Training Programme",
            "Balanced Lifestyle and Athletic Progression Programme",
        ],
    },
    4: {
        "name": "Mature Sedentary High-Spending Casual Members",
        "short_name": "Mature Sedentary Spenders",
        "color": "#BCBD22",
        "primary_programme": "Beginner Low-Impact Activity & Retention Onboarding Programme",
        "summary": (
            "Largest segment (21.4%, n = 107): oldest members (mean age 47.8) paying the highest monthly "
            "membership fees (RM 174.50) despite healthy BMI (24.96), the lowest daily steps (5,047), "
            "low workout frequency (1.85 days/week), and elevated stress (5.65)."
        ),
        "marketing_focus": (
            "Prioritise proactive retention via concierge onboarding, low-impact mobility/Pilates sessions, "
            "and executive stress-relief wellness perks so high-value spenders perceive tangible value."
        ),
        "core_recommendations": [
            "Beginner Fitness and Physical Activity Programme",
            "Executive Low-Impact Mobility & Stress-Relief Wellness Programme",
        ],
    },
    5: {
        "name": "Well-Rested Active Budget Performers",
        "short_name": "Well-Rested Budget Active",
        "color": "#17BECF",
        "primary_programme": "Balanced Lifestyle Maintenance & Value Digital Coaching Programme",
        "summary": (
            "Self-reliant mid-to-older members (mean age 45.2, BMI 25.67) achieving the longest nightly "
            "sleep (7.80 hrs), high workout frequency (3.70 days/week), strong daily steps (8,151), and "
            "above-average diet (5.45), while paying the lowest monthly spend (RM 108.98)."
        ),
        "marketing_focus": (
            "Retain with loyalty rewards, community endurance events, and modular low-cost online coaching "
            "upgrades rather than high-priced premium tiers."
        ),
        "core_recommendations": [
            "Balanced Lifestyle and Wellness Programme",
            "Value Digital Coaching & Endurance Loyalty Track",
        ],
    },
}


def recommend_programmes(
    customer: Dict[str, float],
    ksom_cluster_id: int,
) -> Dict[str, Any]:
    """
    Generate personalised wellness programme recommendations combining:
    1. Cluster-level baseline insight from the customer's assigned KSOM cluster,
       with clinical guardrails so inappropriate cluster defaults (e.g., weight loss
       for a lean BMI < 25 member mapped to a high-workout weight-management cluster)
       are automatically adapted.
    2. Individual-level rule modifiers driven by the customer's exact metrics,
       preventing one-size-fits-all assumptions within any cluster.
    """
    cid = int(ksom_cluster_id)
    meta = KSOM_CLUSTER_METADATA[cid]
    recs: List[Dict[str, str]] = []
    seen: set[str] = set()

    def add_rec(prog: str, tier: str, rationale: str) -> None:
        if prog not in seen:
            recs.append({"programme": prog, "tier": tier, "rationale": rationale})
            seen.add(prog)

    bmi = float(customer["BMI"])
    wf = float(customer["Workout_Freq"])
    steps = float(customer["Avg_Steps"])
    spend = float(customer["Monthly_Spend"])
    stress = float(customer["Stress_Level"])
    sleep = float(customer["Sleep_Hours"])
    diet = float(customer["Diet_Quality"])

    # 1. Context-aware primary cluster programme (with clinical guardrails)
    if cid == 2 and bmi < 25.0:
        add_rec(
            "High-Frequency Athletic Conditioning & Recovery Programme",
            "Primary (Individually Adapted from Cluster 2)",
            (
                f"Mapped to KSOM Cluster 2 due to high workout frequency ({wf:.0f} days/wk), "
                f"but healthy BMI ({bmi:.1f} kg/m²) means weight loss is unnecessary; prioritise "
                f"periodised athletic conditioning and recovery."
            ),
        )
    elif cid == 1 and diet >= 6.0:
        add_rec(
            "Structured Activity & Body-Composition Balance Programme",
            "Primary (Individually Adapted from Cluster 1)",
            (
                f"Mapped to KSOM Cluster 1 ({meta['name']}), but individual diet quality ({diet:.1f}/10) "
                f"is already above cluster average (2.48); focus on body-composition and daily activity balance."
            ),
        )
    else:
        add_rec(
            meta["primary_programme"],
            "Primary (Segment-Matched)",
            f"Aligned with KSOM Cluster {cid} ({meta['name']}).",
        )

    # 2. Individualised clinical & behavioural modifiers
    if bmi >= 27.5:
        add_rec(
            "Weight Management and Guided Exercise Programme",
            "Individual Priority",
            f"Elevated BMI ({bmi:.1f} kg/m²) warrants structured body-composition support and joint-safe programming.",
        )
    elif bmi < 18.5:
        add_rec(
            "Healthy Weight Gain & Clinical Nutrition Consultation",
            "Individual Priority",
            f"Low BMI ({bmi:.1f} kg/m²) indicates underweight risk; prioritise strength hypertrophy and dietitian review.",
        )

    if stress >= 7.0 or sleep < 6.2:
        add_rec(
            "Stress Management and Sleep Improvement Programme",
            "Individual Priority",
            f"Elevated stress ({stress:.1f}/10) and/or short sleep ({sleep:.1f} hrs/night) require recovery and mindfulness interventions.",
        )

    if diet <= 4.0:
        add_rec(
            "Nutrition and Healthy Eating Programme",
            "Individual Priority",
            f"Low diet quality score ({diet:.1f}/10) represents a direct bottleneck to energy, recovery, and fitness outcomes.",
        )

    if wf <= 2.0 and steps < 6000:
        add_rec(
            "Beginner Fitness and Physical Activity Programme",
            "Individual Priority",
            f"Low workout frequency ({wf:.0f} days/wk) and low daily steps ({steps:,.0f}) require gradual habit-building onboarding.",
        )
    elif steps < 4000:
        add_rec(
            "Daily Non-Exercise Activity (NEAT) & Step-Goal Coaching",
            "Individual Priority",
            f"Very low daily step volume ({steps:,.0f} steps/day) despite gym workouts indicates prolonged sedentary periods between sessions.",
        )

    if spend >= 200.0 and wf >= 4.0:
        add_rec(
            "Premium Personal Training Programme",
            "Value-Tier Opportunity",
            f"High monthly budget (RM {spend:.0f}) combined with strong workout commitment ({wf:.0f} days/wk) fits 1-on-1 elite coaching.",
        )
    elif spend >= 200.0 and wf < 4.0:
        add_rec(
            "VIP Concierge Wellness & Guided Accountability Programme",
            "Retention Priority",
            f"High monthly spend (RM {spend:.0f}) with moderate/low gym usage benefits from proactive concierge check-ins to maximise perceived ROI.",
        )

    if len(recs) == 1:
        add_rec(
            "Balanced Lifestyle and Wellness Programme",
            "Maintenance Add-On",
            "Individual metrics are broadly balanced; focus on progressive overload, variety, and preventive wellness.",
        )

    return {
        "cluster_id": cid,
        "cluster_name": meta["name"],
        "cluster_summary": meta["summary"],
        "marketing_focus": meta["marketing_focus"],
        "recommendations": recs,
    }


def compare_kmeans_and_ksom() -> Dict[str, Any]:
    """Perform direct quantitative and cross-tabulation comparison of K-Means vs KSOM."""
    ensure_directories()
    km_assign = pd.read_csv(METRICS_DIR / "kmeans_customer_assignments.csv")
    som_assign = pd.read_csv(METRICS_DIR / "ksom_customer_assignments.csv")
    with open(METRICS_DIR / "kmeans_summary.json", "r", encoding="utf-8") as f:
        km_sum = json.load(f)
    with open(METRICS_DIR / "ksom_summary.json", "r", encoding="utf-8") as f:
        som_sum = json.load(f)

    y_km = km_assign["KMeans_Cluster"].values
    y_som = som_assign["KSOM_Cluster"].values

    ari = float(adjusted_rand_score(y_km, y_som))
    nmi = float(normalized_mutual_info_score(y_km, y_som))

    # Contingency matrix (rows = K-Means clusters, cols = KSOM clusters)
    ct = pd.crosstab(y_km, y_som)
    ct.index = [f"KM C{i}" for i in ct.index]
    ct.columns = [f"KSOM C{j}" for j in ct.columns]

    # Hungarian algorithm optimal 1-to-1 cluster alignment
    row_ind, col_ind = linear_sum_assignment(-ct.values)
    matched_count = int(ct.values[row_ind, col_ind].sum())
    alignment_pct = round(matched_count / len(y_km) * 100.0, 2)
    matched_pairs = [
        {
            "kmeans_cluster": int(r),
            "kmeans_name": KMEANS_CLUSTER_METADATA[int(r)]["short_name"],
            "ksom_cluster": int(c),
            "ksom_name": KSOM_CLUSTER_METADATA[int(c)]["short_name"],
            "shared_customers": int(ct.values[r, c]),
            "pct_of_kmeans_cluster": round(float(ct.values[r, c] / (y_km == r).sum() * 100.0), 1),
            "pct_of_ksom_cluster": round(float(ct.values[r, c] / (y_som == c).sum() * 100.0), 1),
        }
        for r, c in zip(row_ind, col_ind)
    ]

    # Save contingency matrix and comparison table
    ct.to_csv(METRICS_DIR / "comparison_contingency_matrix.csv")

    comp_rows = [
        {
            "Metric": "Number of Clusters (K)",
            "KMeans": km_sum["chosen_k"],
            "KSOM": som_sum["chosen_k"],
            "Notes": "Matched K = 6 for fair direct comparison",
        },
        {
            "Metric": "Customer-Space Silhouette Score (higher better)",
            "KMeans": km_sum["silhouette_score"],
            "KSOM": som_sum["customer_silhouette"],
            "Notes": "K-Means directly minimises Euclidean within-cluster variance",
        },
        {
            "Metric": "Customer-Space Davies-Bouldin Index (lower better)",
            "KMeans": km_sum["davies_bouldin_index"],
            "KSOM": som_sum["customer_davies_bouldin"],
            "Notes": "Both near ~2.0–2.1 reflecting diffuse uniform-like feature distributions",
        },
        {
            "Metric": "Customer-Space Calinski-Harabasz Index (higher better)",
            "KMeans": km_sum["calinski_harabasz_index"],
            "KSOM": som_sum["customer_calinski_harabasz"],
            "Notes": "Variance ratio criterion across 500 samples",
        },
        {
            "Metric": "SOM Neuron-Space Silhouette Score",
            "KMeans": "N/A",
            "KSOM": som_sum["neuron_silhouette"],
            "Notes": "Evaluated over 64 trained SOM prototype weight vectors",
        },
        {
            "Metric": "Quantisation Error (QE) — SOM-specific",
            "KMeans": "N/A (WCSS = 2770.94)",
            "KSOM": som_sum["qe"],
            "Notes": "Mean Euclidean distance from each customer to its BMU prototype",
        },
        {
            "Metric": "Topographic Error (TE) — SOM-specific",
            "KMeans": "N/A (No topology)",
            "KSOM": som_sum["te"],
            "Notes": "97.6% of samples have adjacent 1st and 2nd BMUs on the 8x8 lattice",
        },
        {
            "Metric": "Dead Neurons",
            "KMeans": "N/A",
            "KSOM": som_sum["dead_neurons"],
            "Notes": "All 64 neurons actively represent customers",
        },
        {
            "Metric": "Min / Max Cluster Size",
            "KMeans": f"{min(km_sum['cluster_sizes'].values())} / {max(km_sum['cluster_sizes'].values())}",
            "KSOM": f"{min(som_sum['cluster_sizes'].values())} / {max(som_sum['cluster_sizes'].values())}",
            "Notes": "Both models produce well-balanced customer segments",
        },
        {
            "Metric": "Cross-Model Agreement (ARI / NMI)",
            "KMeans": f"ARI = {ari:.4f}",
            "KSOM": f"NMI = {nmi:.4f}",
            "Notes": f"Hungarian 1-to-1 matched overlap: {matched_count}/500 ({alignment_pct:.1f}%)",
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(METRICS_DIR / "kmeans_vs_ksom_comparison.csv", index=False)

    # Generate comparison visualisation (Contingency Heatmap + Side-by-Side Metrics)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    sns.heatmap(
        ct,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Number of Shared Customers"},
        annot_kws={"size": 10.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"K-Means vs KSOM Customer Assignment Contingency Matrix\n(ARI = {ari:.3f}, NMI = {nmi:.3f}, 1-to-1 Overlap = {alignment_pct:.1f}%)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("KSOM Cluster (Best Exp 3, K = 6)")
    ax.set_ylabel("K-Means Cluster (K = 6)")

    ax = axes[1]
    metrics_labels = ["Silhouette\n(×10, higher better)", "Davies-Bouldin\n(lower better)", "Calinski-Harabasz\n(÷20, higher better)"]
    km_vals = [km_sum["silhouette_score"] * 10, km_sum["davies_bouldin_index"], km_sum["calinski_harabasz_index"] / 20]
    som_vals = [som_sum["customer_silhouette"] * 10, som_sum["customer_davies_bouldin"], som_sum["customer_calinski_harabasz"] / 20]
    x = np.arange(len(metrics_labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, km_vals, width=w, label="K-Means (K = 6)", color="#0F766E", edgecolor="#1E293B")
    b2 = ax.bar(x + w / 2, som_vals, width=w, label="KSOM (8×8, K = 6)", color="#2563EB", edgecolor="#1E293B")

    raw_km = [f"{km_sum['silhouette_score']:.4f}", f"{km_sum['davies_bouldin_index']:.3f}", f"{km_sum['calinski_harabasz_index']:.1f}"]
    raw_som = [f"{som_sum['customer_silhouette']:.4f}", f"{som_sum['customer_davies_bouldin']:.3f}", f"{som_sum['customer_calinski_harabasz']:.1f}"]
    for bar, txt in zip(b1, raw_km):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, txt, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    for bar, txt in zip(b2, raw_som):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, txt, ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=9.2)
    ax.set_ylim(0, max(km_vals + som_vals) * 1.25)
    ax.set_ylabel("Scaled Comparison Value (Actual Values Annotated)")
    ax.set_title("Customer-Space Validity Metrics: K-Means vs KSOM", fontsize=11, fontweight="bold", pad=12)
    ax.legend(fontsize=9.5)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig14_kmeans_vs_ksom_comparison.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    result = {
        "ari": round(ari, 4),
        "nmi": round(nmi, 4),
        "matched_customers": matched_count,
        "alignment_percentage": alignment_pct,
        "matched_pairs": matched_pairs,
        "figure_path": str(fig_path),
    }
    with open(METRICS_DIR / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def generate_three_llm_prompt_pack() -> Path:
    """
    Create identical, reproducible prompt templates for ChatGPT, Google Gemini,
    and DeepSeek using the ACTUAL K-Means and KSOM cluster profiles, plus
    structured comparison tables for recording authentic model outputs.
    (No external LLM responses are fabricated.)
    """
    km_df = pd.read_csv(METRICS_DIR / "kmeans_cluster_centroids.csv")
    som_df = pd.read_csv(METRICS_DIR / "ksom_cluster_profiles.csv")

    def format_table_md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    km_table = format_table_md(km_df)
    som_table = format_table_md(som_df)

    prompt_template = """You are a senior wellness analytics strategist advising HidupSihat Malaysia (a mid-size fitness, gym, online coaching, and nutrition company).

Below are the ACTUAL cluster centroid profiles (in original feature units) derived from 500 members across eight lifestyle features (Age 20–60, BMI, Workout_Freq days/week, Avg_Steps/day, Monthly_Spend in RM, Stress_Level 1–10, Sleep_Hours/night, Diet_Quality 1–10). Population means: Age=40.44, BMI=26.19, Workout_Freq=2.94, Avg_Steps=7,565, Monthly_Spend=RM 151.39, Stress_Level=4.93, Sleep_Hours=6.57, Diet_Quality=5.05.

{table}

For EACH cluster (0 to 5), please provide:
1. A concise, descriptive segment label (3–6 words).
2. Interpretation of its distinguishing lifestyle characteristics based strictly on the numbers above.
3. Recommended fitness, nutrition, or wellness programme(s) tailored to the segment.
4. One concrete targeted marketing strategy for HidupSihat Malaysia.
"""

    content = f"""# Three-LLM Cluster Interpretation Protocol (ChatGPT, Google Gemini, DeepSeek)

> **Academic Integrity Notice:** External commercial LLM APIs (ChatGPT, Google Gemini, DeepSeek) are not invoked programmatically from this offline Python environment. Therefore, no external AI responses are fabricated. Instead, this file provides the **exact, identical, data-grounded prompts** to paste verbatim into all three LLMs, alongside structured comparison tables and our statistically derived baseline interpretations.

---

## Part A: Identical Prompt for K-Means Clustering (K = 6)

Paste the following prompt verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**:

```text
{prompt_template.format(table=km_table)}
```

### K-Means Three-LLM Comparison Table (Insert Verbatim Responses)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Final Adopted Interpretation |
| --- | --- | --- | --- | --- | --- |
"""
    for cid, meta in KMEANS_CLUSTER_METADATA.items():
        content += f"| Cluster {cid} | {meta['name']} | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | {meta['name']} — {meta['summary']} |\n"

    content += f"""
---

## Part B: Identical Prompt for Best KSOM Model (Exp 3: 8×8 Grid, η = 0.10, Epochs = 100, K = 6)

Paste the following prompt verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**:

```text
{prompt_template.format(table=som_table)}
```

### KSOM Three-LLM Comparison Table (Insert Verbatim Responses)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Final Adopted Interpretation |
| --- | --- | --- | --- | --- | --- |
"""
    for cid, meta in KSOM_CLUSTER_METADATA.items():
        content += f"| KSOM Cluster {cid} | {meta['name']} | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | {meta['name']} — {meta['primary_programme']} |\n"

    content += """
---

## Selection Criteria for Final Adopted Interpretations

When synthesising responses across ChatGPT, Google Gemini, and DeepSeek, adopt the final label and recommendations using four objective criteria:
1. **Empirical Fidelity:** Every claim in the label must match the cluster's statistically largest z-score deviations from the 500-member dataset mean.
2. **Cross-Model Consensus:** Prioritise themes consistently identified by at least two of the three LLMs.
3. **Domain Actionability:** Prefer labels and programmes that map directly to HidupSihat Malaysia's service lines (gyms, online coaching, nutrition programmes).
4. **Non-Stereotyping & Individualisation:** Reject stigmatising language (e.g., for high-BMI members) and preserve individual-level modifier rules in the deployed recommender.
"""

    out_path = METRICS_DIR / "three_llm_prompts_and_template.md"
    out_path.write_text(content, encoding="utf-8")

    # Also write dedicated K-Means and KSOM prompt files for direct notebook & report reference
    km_only = f"""# K-Means (K = 6) Three-LLM Interpretation Prompts (ChatGPT, Google Gemini, DeepSeek)

> **Academic Integrity Notice:** External commercial LLM APIs are not fabricated offline. Paste the exact prompt below verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**, then record their responses in the comparison table below.

## Verbatim Prompt (Auto-Generated from Actual K-Means Centroids)

```text
{prompt_template.format(table=km_table)}
```

## Three-LLM Comparison Framework (K-Means, K = 6)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Differences in Reasoning / Adopted Final Label |
| --- | --- | --- | --- | --- | --- |
"""
    for cid, meta in KMEANS_CLUSTER_METADATA.items():
        km_only += f"| Cluster {cid} | {meta['name']} | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | {meta['name']} |\n"
    (METRICS_DIR / "kmeans_three_llm_prompts.md").write_text(km_only, encoding="utf-8")

    som_only = f"""# Best KSOM (E3: 8×8, η = 0.10, 100 Epochs, K = 6) Three-LLM Interpretation Prompts

> **Academic Integrity Notice:** External commercial LLM APIs are not fabricated offline. Paste the exact prompt below verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**, then record their responses in the comparison table below.

## Verbatim Prompt (Auto-Generated from Actual KSOM Cluster Profiles)

```text
{prompt_template.format(table=som_table)}
```

## Three-LLM Comparison Framework (Best KSOM, K = 6)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Recommended Programme & Reasoning Differences |
| --- | --- | --- | --- | --- | --- |
"""
    for cid, meta in KSOM_CLUSTER_METADATA.items():
        som_only += f"| KSOM Cluster {cid} | {meta['name']} | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | {meta['primary_programme']} |\n"
    (METRICS_DIR / "ksom_three_llm_prompts.md").write_text(som_only, encoding="utf-8")

    return out_path


if __name__ == "__main__":
    comp = compare_kmeans_and_ksom()
    prompt_path = generate_three_llm_prompt_pack()
    print("Model comparison completed:")
    print(f"  ARI = {comp['ari']}, NMI = {comp['nmi']}, 1-to-1 Alignment = {comp['matched_customers']}/500 ({comp['alignment_percentage']}%)")
    for pair in comp["matched_pairs"]:
        print(f"  KM C{pair['kmeans_cluster']} ({pair['kmeans_name']}) <-> KSOM C{pair['ksom_cluster']} ({pair['ksom_name']}): {pair['shared_customers']} shared")
    print(f"Three-LLM prompt pack saved to: {prompt_path}")
