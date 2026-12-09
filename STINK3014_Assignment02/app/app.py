"""
HidupSihat AI – Lifestyle Intelligence
Interactive Customer Lifestyle Segmentation & Wellness Programme Recommendation System
powered by the Best Trained Kohonen Self-Organising Map (KSOM).

Course: STINK3014 – Neural Networks (A261), Assignment 2
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root and app dir are on sys.path when launched via `streamlit run app/app.py`
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import (
    plot_cluster_profile_heatmap,
    plot_component_plane,
    plot_customer_radar,
    plot_elbow_curve,
    plot_qe_te_experiments,
    plot_segment_distribution,
    plot_som_cluster_map,
    plot_som_umatrix,
)
from components.theme import (
    get_all_data_and_metrics,
    get_trained_artifacts,
    inject_theme,
    render_kpi_card,
    render_recommendation_card,
)
from src.cluster_interpretation import (
    KMEANS_CLUSTER_METADATA,
    KSOM_CLUSTER_METADATA,
    recommend_programmes,
)
from src.data_preprocessing import FEATURE_COLUMNS, FEATURE_METADATA
from src.prediction import ASSIGNMENT_NEW_CUSTOMERS, predict_customer

st.set_page_config(
    page_title="HidupSihat AI – Lifestyle Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()

# Load pre-trained models & precomputed metrics (zero retraining on startup)
try:
    scaler, som_bundle = get_trained_artifacts()
    data = get_all_data_and_metrics()
except Exception as exc:
    st.error(
        f"Could not load trained models or metrics. Ensure pipeline scripts have been run first.\n\nDetails: {exc}"
    )
    st.stop()

# Sidebar navigation
with st.sidebar:
    st.markdown("### 🌿 HidupSihat AI")
    st.caption("Lifestyle Intelligence Platform • STINK3014 KSOM Prototype")
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "Executive Dashboard",
            "Customer Segmentation",
            "New Customer Assessment",
            "Four Assignment Customers & Programmes",
            "Model Insights",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Active Production Model**")
    st.caption(
        f"Best KSOM ({som_bundle['best_experiment']})\n\n"
        f"Grid: {som_bundle['grid_shape'][0]}×{som_bundle['grid_shape'][1]} • "
        f"η = {som_bundle['learning_rate']} • Epochs = {som_bundle['epochs']}\n\n"
        f"QE = {som_bundle['qe']:.4f} • TE = {som_bundle['te']:.4f} • K = {som_bundle['chosen_k']}"
    )


# =============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# =============================================================================
if page == "Executive Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>HidupSihat AI – Lifestyle Intelligence</h1>
            <p>Unsupervised Kohonen Self-Organising Map (KSOM) customer segmentation and adaptive
            wellness programme recommendation platform built on 500 HidupSihat Malaysia members.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_raw = data["df_raw"]
    som_profiles = data["som_profiles"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Members", f"{len(df_raw):,}", "Complete 8-feature records")
    with c2:
        render_kpi_card("Lifestyle Segments", f"{som_bundle['chosen_k']}", "Contiguous KSOM clusters")
    with c3:
        render_kpi_card("Average BMI", f"{df_raw['BMI'].mean():.2f}", "kg/m² (SD 4.33)")
    with c4:
        render_kpi_card("Avg Workout Freq", f"{df_raw['Workout_Freq'].mean():.2f}", "days/week")
    with c5:
        render_kpi_card("Avg Monthly Spend", f"RM {df_raw['Monthly_Spend'].mean():.2f}", "per member/month")

    st.markdown("")
    col_left, col_right = st.columns([1.35, 1.0], gap="large")
    with col_left:
        st.plotly_chart(plot_segment_distribution(som_profiles), width="stretch")
    with col_right:
        spend_df = som_profiles[["Cluster", "Monthly_Spend", "Count"]].copy()
        spend_df["Segment"] = [
            f"C{int(c)}: {KSOM_CLUSTER_METADATA[int(c)]['short_name']}" for c in spend_df["Cluster"]
        ]
        spend_df["Est_Monthly_Revenue"] = spend_df["Monthly_Spend"] * spend_df["Count"]
        fig_rev = px.bar(
            spend_df.sort_values("Est_Monthly_Revenue", ascending=True),
            x="Est_Monthly_Revenue",
            y="Segment",
            orientation="h",
            title="Estimated Monthly Revenue Contribution by Segment (RM)",
            labels={"Est_Monthly_Revenue": "Estimated Monthly Revenue (RM)", "Segment": ""},
            color="Monthly_Spend",
            color_continuous_scale="Teal",
            text_auto=",.0f",
        )
        fig_rev.update_layout(height=370, margin=dict(l=10, r=20, t=48, b=36), plot_bgcolor="white")
        st.plotly_chart(fig_rev, width="stretch")

    st.subheader("Identified KSOM Customer Segments Overview")
    overview_rows = []
    for _, row in som_profiles.iterrows():
        cid = int(row["Cluster"])
        meta = KSOM_CLUSTER_METADATA[cid]
        overview_rows.append(
            {
                "Cluster": f"C{cid}",
                "Segment Label": meta["name"],
                "Members": f"{int(row['Count'])} ({row['Percentage']:.1f}%)",
                "Age": f"{row['Age']:.1f}",
                "BMI": f"{row['BMI']:.2f}",
                "Workouts/wk": f"{row['Workout_Freq']:.2f}",
                "Steps/day": f"{row['Avg_Steps']:,.0f}",
                "Spend (RM)": f"{row['Monthly_Spend']:.2f}",
                "Stress": f"{row['Stress_Level']:.2f}",
                "Sleep (h)": f"{row['Sleep_Hours']:.2f}",
                "Diet": f"{row['Diet_Quality']:.2f}",
            }
        )
    st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)


# =============================================================================
# PAGE 2: CUSTOMER SEGMENTATION
# =============================================================================
elif page == "Customer Segmentation":
    st.title("Customer Segmentation Explorer")
    st.caption("Inspect KSOM topological maps, component planes, and side-by-side K-Means vs KSOM profiles.")

    tab_som, tab_profiles, tab_explore = st.tabs(
        ["KSOM Topological Maps", "K-Means vs KSOM Profiles", "Segment Deep Dive"]
    )

    with tab_som:
        c1, c2 = st.columns([1.05, 1.0], gap="large")
        with c1:
            st.plotly_chart(plot_som_cluster_map(som_bundle), width="stretch")
        with c2:
            selected_feat = st.selectbox(
                "Inspect Component Plane (Original Feature Scale)",
                options=FEATURE_COLUMNS,
                format_func=lambda f: FEATURE_METADATA[f]["label"],
            )
            st.plotly_chart(
                plot_component_plane(som_bundle, scaler, selected_feat),
                width="stretch",
            )

    with tab_profiles:
        st.plotly_chart(
            plot_cluster_profile_heatmap(
                data["som_profiles"],
                data["som_zscores"],
                "KSOM (Best Exp 3, K = 6) Cluster Profiles — Original Means & Standardised z-scores",
            ),
            width="stretch",
        )

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("#### K-Means Cluster Distribution (K = 6)")
            km_c = data["km_centroids"].copy()
            km_c["Label"] = [KMEANS_CLUSTER_METADATA[int(c)]["short_name"] for c in km_c["Cluster"]]
            fig_km = px.bar(
                km_c,
                x="Label",
                y="Count",
                text="Count",
                color_discrete_sequence=["#0F766E"],
            )
            fig_km.update_layout(height=340, xaxis_title="", yaxis_title="Members", plot_bgcolor="white")
            st.plotly_chart(fig_km, width="stretch")

        with col_b:
            st.markdown("#### KSOM Cluster Distribution (K = 6)")
            som_c = data["som_profiles"].copy()
            som_c["Label"] = [KSOM_CLUSTER_METADATA[int(c)]["short_name"] for c in som_c["Cluster"]]
            fig_som = px.bar(
                som_c,
                x="Label",
                y="Count",
                text="Count",
                color_discrete_sequence=["#2563EB"],
            )
            fig_som.update_layout(height=340, xaxis_title="", yaxis_title="Members", plot_bgcolor="white")
            st.plotly_chart(fig_som, width="stretch")

    with tab_explore:
        chosen_cid = st.selectbox(
            "Select KSOM Customer Segment to Explore",
            options=list(range(6)),
            format_func=lambda c: f"KSOM Cluster {c}: {KSOM_CLUSTER_METADATA[c]['name']}",
        )
        meta = KSOM_CLUSTER_METADATA[chosen_cid]
        st.markdown(
            f"""
            <div class="segment-box">
                <h3>KSOM Cluster {chosen_cid} — {meta['name']}</h3>
                <p>{meta['summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        seg_members = data["som_assign"].loc[data["som_assign"]["KSOM_Cluster"] == chosen_cid]
        st.markdown(f"**Member Records in Cluster {chosen_cid}** (`n = {len(seg_members)}`, {len(seg_members)/5:.1f}% of base)")
        st.dataframe(
            seg_members[["ID"] + FEATURE_COLUMNS + ["BMU_Row", "BMU_Col"]].head(50),
            width="stretch",
            hide_index=True,
        )


# =============================================================================
# PAGE 3: NEW CUSTOMER ASSESSMENT
# =============================================================================
elif page == "New Customer Assessment":
    st.title("New Customer Assessment")
    st.caption(
        "Classify a new member using the persisted StandardScaler and Best Trained KSOM model (no retraining)."
    )

    # Quick-load presets for the 4 assignment test customers {A, B, C, D}
    st.markdown("**Quick-Load Assignment Test Profiles**")
    pcols = st.columns(5)
    preset_defaults = {
        "Age": 36.0,
        "BMI": 25.5,
        "Workout_Freq": 3.0,
        "Avg_Steps": 7500.0,
        "Monthly_Spend": 150.0,
        "Stress_Level": 5.0,
        "Sleep_Hours": 6.8,
        "Diet_Quality": 5.0,
    }
    if "form_values" not in st.session_state:
        st.session_state["form_values"] = dict(preset_defaults)
        st.session_state["form_label"] = "Custom Customer"

    for idx, rec in enumerate(ASSIGNMENT_NEW_CUSTOMERS):
        with pcols[idx]:
            if st.button(f"Load Customer {rec['Customer']}", width="stretch"):
                st.session_state["form_values"] = {c: float(rec[c]) for c in FEATURE_COLUMNS}
                st.session_state["form_label"] = f"Customer {rec['Customer']}"
    with pcols[4]:
        if st.button("Reset to Median", width="stretch"):
            st.session_state["form_values"] = dict(preset_defaults)
            st.session_state["form_label"] = "Custom Customer"

    fv = st.session_state["form_values"]

    with st.form("customer_assessment_form"):
        st.markdown(f"#### Enter Member Lifestyle Metrics (`{st.session_state['form_label']}`)")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        age = r1c1.number_input("Age (years)", min_value=15.0, max_value=90.0, value=float(fv["Age"]), step=1.0)
        bmi = r1c2.number_input("BMI (kg/m²)", min_value=10.0, max_value=60.0, value=float(fv["BMI"]), step=0.1)
        workout_freq = r1c3.number_input(
            "Workout Frequency (days/wk)", min_value=0.0, max_value=14.0, value=float(fv["Workout_Freq"]), step=1.0
        )
        avg_steps = r1c4.number_input(
            "Average Daily Steps", min_value=0.0, max_value=40000.0, value=float(fv["Avg_Steps"]), step=100.0
        )

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        monthly_spend = r2c1.number_input(
            "Monthly Spend (RM)", min_value=0.0, max_value=2000.0, value=float(fv["Monthly_Spend"]), step=5.0
        )
        stress_level = r2c2.slider(
            "Stress Level (1–10)", min_value=1.0, max_value=10.0, value=float(fv["Stress_Level"]), step=0.5
        )
        sleep_hours = r2c3.number_input(
            "Sleep Hours (hrs/night)", min_value=1.0, max_value=16.0, value=float(fv["Sleep_Hours"]), step=0.1
        )
        diet_quality = r2c4.slider(
            "Diet Quality (1–10)", min_value=1.0, max_value=10.0, value=float(fv["Diet_Quality"]), step=0.5
        )

        submitted = st.form_submit_button("Predict KSOM Segment & Recommend Programmes", type="primary")

    if submitted:
        customer_input = {
            "Customer": st.session_state["form_label"],
            "Age": age,
            "BMI": bmi,
            "Workout_Freq": workout_freq,
            "Avg_Steps": avg_steps,
            "Monthly_Spend": monthly_spend,
            "Stress_Level": stress_level,
            "Sleep_Hours": sleep_hours,
            "Diet_Quality": diet_quality,
        }
        try:
            prediction = predict_customer(customer_input, scaler=scaler, bundle=som_bundle)
            st.session_state["last_prediction"] = prediction
        except ValueError as err:
            st.error(f"Input validation error: {err}")

    if "last_prediction" in st.session_state:
        pred = st.session_state["last_prediction"]
        cid = pred["ksom_cluster"]

        st.divider()
        st.markdown(
            f"""
            <div class="segment-box">
                <h3>Predicted Segment: KSOM Cluster {cid} — {pred['cluster_name']}</h3>
                <p>{pred['cluster_summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if pred["out_of_range_warnings"]:
            for w in pred["out_of_range_warnings"]:
                st.warning(f"**Out-of-training-range notice:** {w}")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Assigned Cluster", f"KSOM C{cid}", KSOM_CLUSTER_METADATA[cid]["short_name"])
        with m2:
            render_kpi_card("Best Matching Unit", pred["bmu_coords"], "8×8 Kohonen lattice")
        with m3:
            render_kpi_card("BMU Distance", f"{pred['bmu_distance']:.4f}", "Standardised Euclidean")
        with m4:
            render_kpi_card("2nd Nearest BMU", pred["second_bmu_coords"], f"d = {pred['second_bmu_distance']:.4f}")

        st.markdown("")
        vc1, vc2 = st.columns([1.0, 1.05], gap="large")
        with vc1:
            st.plotly_chart(
                plot_som_cluster_map(
                    som_bundle,
                    highlight_bmu=(pred["bmu_row"], pred["bmu_col"]),
                    customer_label=pred["customer_id"],
                ),
                width="stretch",
            )
        with vc2:
            cluster_z_row = data["som_zscores"].loc[data["som_zscores"]["Cluster"] == cid].iloc[0]
            st.plotly_chart(
                plot_customer_radar(pred["z_scores"], cluster_z_row, KSOM_CLUSTER_METADATA[cid]["short_name"]),
                width="stretch",
            )

        st.subheader("Personalised Wellness Programme Recommendations")
        st.caption(
            "Combines segment-level strategy with individual-level clinical and behavioural guardrails."
        )
        for rec in pred["recommendations"]:
            render_recommendation_card(rec["programme"], rec["tier"], rec["rationale"])

        with st.expander("View Assignment Batch Results for Customers {A, B, C, D}"):
            st.dataframe(data["new_cust"], width="stretch", hide_index=True)


# =============================================================================
# PAGE 4: FOUR ASSIGNMENT CUSTOMERS & PROGRAMME RECOMMENDATION
# =============================================================================
elif page == "Four Assignment Customers & Programmes":
    st.title("Four Assignment Customers {A, B, C, D} & Adaptive Programmes")
    st.caption(
        "Preloaded live KSOM predictions for Customers A, B, C, and D (matching Notebook 03) "
        "plus HidupSihat Malaysia's segment-matched and clinically guarded programme rules."
    )

    tab_four, tab_prog = st.tabs(
        ["Four Assignment Customers {A, B, C, D}", "Segment Programme Playbook & Guardrails"]
    )

    with tab_four:
        st.markdown("#### Exact Classification Results Using Persisted StandardScaler & Best KSOM (E3)")
        st.dataframe(data["new_cust"], width="stretch", hide_index=True)

        st.markdown("#### Individual Customer Breakdown")
        for rec in ASSIGNMENT_NEW_CUSTOMERS:
            p = predict_customer(rec, scaler=scaler, bundle=som_bundle)
            cid = p["ksom_cluster"]
            with st.expander(
                f"Customer {p['customer_id']} → KSOM Cluster {cid}: {p['cluster_name']} | BMU {p['bmu_coords']} (d = {p['bmu_distance']:.3f})",
                expanded=True,
            ):
                c_left, c_right = st.columns([1.0, 1.35], gap="large")
                with c_left:
                    st.markdown(
                        f"**Profile:** Age `{rec['Age']:.0f}`, BMI `{rec['BMI']:.1f}`, "
                        f"Workouts `{rec['Workout_Freq']:.0f}/wk`, Steps `{rec['Avg_Steps']:,.0f}`, "
                        f"Spend `RM {rec['Monthly_Spend']:.0f}`, Stress `{rec['Stress_Level']:.0f}/10`, "
                        f"Sleep `{rec['Sleep_Hours']:.1f}h`, Diet `{rec['Diet_Quality']:.0f}/10`"
                    )
                    if p["out_of_range_warnings"]:
                        for w in p["out_of_range_warnings"]:
                            st.warning(w)
                    else:
                        st.success("All eight inputs lie within the training dataset range.")
                with c_right:
                    for item in p["recommendations"]:
                        render_recommendation_card(item["programme"], item["tier"], item["rationale"])

    with tab_prog:
        if "last_prediction" in st.session_state:
            pred = st.session_state["last_prediction"]
            st.info(
                f"Showing recommendations for your most recently evaluated profile: "
                f"**{pred['customer_id']}** → **KSOM Cluster {pred['ksom_cluster']} ({pred['cluster_name']})**."
            )
            for rec in pred["recommendations"]:
                render_recommendation_card(rec["programme"], rec["tier"], rec["rationale"])
            st.divider()

        st.subheader("Segment-Level Programme Matrix (All 6 KSOM Segments)")
        selected_seg = st.selectbox(
            "Inspect Segment Strategy & Marketing Playbook",
            options=list(range(6)),
            format_func=lambda c: f"KSOM Cluster {c}: {KSOM_CLUSTER_METADATA[c]['name']}",
        )
        meta = KSOM_CLUSTER_METADATA[selected_seg]
        prof_row = data["som_profiles"].loc[data["som_profiles"]["Cluster"] == selected_seg].iloc[0]

        col_s1, col_s2 = st.columns([1.2, 1.0], gap="large")
        with col_s1:
            st.markdown(
                f"""
                <div class="segment-box">
                    <h3>KSOM Cluster {selected_seg} — {meta['name']}</h3>
                    <p><b>Profile:</b> {meta['summary']}</p>
                    <p style="margin-top:0.5rem;"><b>Marketing Strategy:</b> {meta['marketing_focus']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Core Segment Programmes**")
            for prog in meta["core_recommendations"]:
                render_recommendation_card(prog, "Primary (Segment-Matched)", f"Core offering for KSOM Cluster {selected_seg}.")

        with col_s2:
            st.markdown("**Cluster Centroid Metrics (Original Units)**")
            metrics_tbl = pd.DataFrame(
                {
                    "Feature": [FEATURE_METADATA[f]["label"] for f in FEATURE_COLUMNS],
                    "Cluster Mean": [f"{prof_row[f]:,.2f}" if f != "Avg_Steps" else f"{prof_row[f]:,.0f}" for f in FEATURE_COLUMNS],
                    "Population Mean": [
                        f"{data['df_raw'][f].mean():,.2f}" if f != "Avg_Steps" else f"{data['df_raw'][f].mean():,.0f}"
                        for f in FEATURE_COLUMNS
                    ],
                }
            )
            st.dataframe(metrics_tbl, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Why Cluster Membership Alone Is Not Enough (Individual Guardrail Rules)")
        st.markdown(
            """
            Even within a single KSOM segment, members vary meaningfully across BMI, stress, sleep, diet, and budget.
            Therefore, **HidupSihat AI** applies individual override and modifier rules on top of the KSOM cluster:
            - **Clinical BMI Guardrail:** Lean members (`BMI < 25`) mapped to Cluster 2 due to high workout frequency
              receive *Athletic Conditioning & Recovery* rather than Weight Management.
            - **Elevated BMI Modifier (`BMI ≥ 27.5`):** Adds *Weight Management and Guided Exercise Programme*.
            - **Stress & Sleep Modifier (`Stress ≥ 7` or `Sleep < 6.2 hrs`):** Adds *Stress Management and Sleep Improvement Programme*.
            - **Nutrition Modifier (`Diet_Quality ≤ 4`):** Adds *Nutrition and Healthy Eating Programme*.
            - **Sedentary & NEAT Modifier (`Avg_Steps < 4,000`):** Adds *Daily Non-Exercise Activity (NEAT) & Step-Goal Coaching*.
            - **Value-Tier Modifier (`Monthly_Spend ≥ RM 200`):** Matches active members to *Premium Personal Training*
              and under-engaged high spenders to *VIP Concierge Retention*.
            """
        )


# =============================================================================
# PAGE 5: MODEL INSIGHTS
# =============================================================================
elif page == "Model Insights":
    st.title("Model Insights & Experimental Validation")
    st.caption("Transparent inspection of K-Means Elbow validation, 7 KSOM experiments, topology maps, and cross-model comparison.")

    t1, t2, t3, t4 = st.tabs(
        ["KSOM Experiments (QE & TE)", "K-Means Validation", "K-Means vs KSOM Comparison", "SOM Topology & Config"]
    )

    with t1:
        st.plotly_chart(plot_qe_te_experiments(data["som_exps"]), width="stretch")
        st.markdown("#### Controlled Learning Rate (η) and Epoch Experiments (8×8 Grid, σ = 3.0)")
        st.dataframe(
            data["som_exps"][
                ["Experiment", "Learning_Rate", "Epochs", "QE", "TE", "Dead_Neurons", "Composite_Score", "Selected", "Configuration_Note"]
            ],
            width="stretch",
            hide_index=True,
        )
        st.info(
            "**Why Exp 3 (η = 0.10, Epochs = 100) was selected:** Exp 5 achieved a marginally lower QE (1.9342 vs 1.9397), "
            "but more than doubled Topographic Error (0.0580 vs 0.0240). Exp 3 achieves the optimal balance of quantisation "
            "accuracy, 97.6% topological neighbourhood preservation, and zero dead neurons (0/64)."
        )

    with t2:
        c_el1, c_el2 = st.columns([1.25, 1.0], gap="large")
        with c_el1:
            st.plotly_chart(plot_elbow_curve(data["km_elbow"], chosen_k=6), width="stretch")
        with c_el2:
            st.markdown("#### K-Means Evaluation Metrics (K = 2 to 10)")
            st.dataframe(
                data["km_elbow"][["K", "WCSS", "Pct_WCSS_Drop", "Silhouette_Score", "Davies_Bouldin_Index", "Kneedle_Distance"]],
                width="stretch",
                hide_index=True,
            )

    with t3:
        st.markdown("#### Direct Quantitative Comparison (Same 8 Standardised Features, n = 500)")
        st.dataframe(data["comp_table"], width="stretch", hide_index=True)

        c_cmp1, c_cmp2 = st.columns([1.1, 1.0], gap="large")
        with c_cmp1:
            ct = data["contingency"]
            fig_ct = px.imshow(
                ct.values,
                x=list(ct.columns),
                y=list(ct.index),
                text_auto=True,
                color_continuous_scale="Blues",
                title=(
                    f"Customer Assignment Contingency Matrix "
                    f"(ARI = {data['comp_summary']['ari']:.3f}, NMI = {data['comp_summary']['nmi']:.3f})"
                ),
            )
            fig_ct.update_layout(height=390, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_ct, width="stretch")
        with c_cmp2:
            st.markdown("#### Hungarian 1-to-1 Matched Segment Pairs")
            pairs_df = pd.DataFrame(data["comp_summary"]["matched_pairs"])
            st.dataframe(
                pairs_df[["kmeans_cluster", "kmeans_name", "ksom_cluster", "ksom_name", "shared_customers"]],
                width="stretch",
                hide_index=True,
            )
            st.caption(
                f"5 of 6 archetypes align strongly across both methods ({data['comp_summary']['matched_customers']}/500 = "
                f"{data['comp_summary']['alignment_percentage']:.1f}% 1-to-1 overlap). KSOM uniquely uncovers Cluster 5 "
                f"(Well-Rested Active Budget Performers, mean sleep 7.80 hrs)."
            )

    with t4:
        c_top1, c_top2 = st.columns(2, gap="large")
        with c_top1:
            st.plotly_chart(plot_som_umatrix(som_bundle), width="stretch")
        with c_top2:
            st.plotly_chart(plot_som_cluster_map(som_bundle), width="stretch")

        st.markdown("#### Persisted Best KSOM Configuration")
        cfg_df = pd.DataFrame(
            [
                {"Parameter": "Grid Dimensions", "Value": f"{som_bundle['grid_shape'][0]} × {som_bundle['grid_shape'][1]} (64 neurons)"},
                {"Parameter": "Initial Learning Rate (η₀)", "Value": str(som_bundle["learning_rate"])},
                {"Parameter": "Training Epochs", "Value": str(som_bundle["epochs"])},
                {"Parameter": "Neighbourhood Function", "Value": "Gaussian (σ₀ = 3.0, rectangular topology)"},
                {"Parameter": "Weight Initialisation", "Value": "PCA linear initialisation (prevents dead neurons)"},
                {"Parameter": "Two-Stage Clustering", "Value": f"K-Means (K = {som_bundle['chosen_k']}) on 64 trained neuron weight vectors"},
                {"Parameter": "Quantisation Error (QE)", "Value": f"{som_bundle['qe']:.4f}"},
                {"Parameter": "Topographic Error (TE)", "Value": f"{som_bundle['te']:.4f} (97.6% adjacency preservation)"},
                {"Parameter": "Dead Neurons", "Value": f"{som_bundle['dead_neurons']} / 64"},
            ]
        )
        st.dataframe(cfg_df, width="stretch", hide_index=True)
