"""
Interactive Plotly visualisations for HidupSihat AI – Lifestyle Intelligence.
All figures are computed directly from the actual dataset and trained KSOM/K-Means models.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.cluster_interpretation import KSOM_CLUSTER_METADATA
from src.data_preprocessing import FEATURE_COLUMNS, FEATURE_METADATA

SEGMENT_COLORS = [KSOM_CLUSTER_METADATA[i]["color"] for i in range(6)]


def plot_segment_distribution(som_profiles: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of customer counts across the 6 KSOM lifestyle segments."""
    df = som_profiles.copy()
    df["Segment"] = [
        f"C{int(c)}: {KSOM_CLUSTER_METADATA[int(c)]['short_name']}" for c in df["Cluster"]
    ]
    df["Color"] = [KSOM_CLUSTER_METADATA[int(c)]["color"] for c in df["Cluster"]]
    df = df.sort_values("Count", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df["Count"],
            y=df["Segment"],
            orientation="h",
            marker_color=df["Color"],
            text=[f"{int(cnt)} ({pct:.1f}%)" for cnt, pct in zip(df["Count"], df["Percentage"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Members: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Customer Distribution Across KSOM Lifestyle Segments (n = 500)",
        xaxis_title="Number of Members",
        yaxis_title="",
        xaxis=dict(range=[0, df["Count"].max() * 1.22]),
        height=370,
        margin=dict(l=10, r=30, t=48, b=36),
        plot_bgcolor="white",
    )
    return fig


def plot_som_cluster_map(
    bundle: Dict[str, Any],
    highlight_bmu: Optional[Tuple[int, int]] = None,
    customer_label: str = "New Customer",
) -> go.Figure:
    """Interactive 8x8 KSOM Cluster Map with optional BMU highlight for a newly evaluated customer."""
    grid = bundle["neuron_cluster_grid"]
    rows, cols = bundle["grid_shape"]

    z_vals = grid.T  # transpose so X = row, Y = col matching standard SOM display
    hover_text = []
    annot_text = []
    for y in range(cols):
        h_row, a_row = [], []
        for x in range(rows):
            cid = int(grid[x, y])
            h_row.append(f"Neuron ({x}, {y})<br>KSOM Cluster {cid}<br>{KSOM_CLUSTER_METADATA[cid]['name']}")
            a_row.append(f"C{cid}")
        hover_text.append(h_row)
        annot_text.append(a_row)

    colorscale = []
    n_k = len(SEGMENT_COLORS)
    for i, col in enumerate(SEGMENT_COLORS):
        colorscale.append([i / n_k, col])
        colorscale.append([(i + 1) / n_k, col])

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(range(rows)),
            y=list(range(cols)),
            text=annot_text,
            texttemplate="%{text}",
            textfont={"color": "white", "size": 12},
            hovertext=hover_text,
            hoverinfo="text",
            colorscale=colorscale,
            zmin=-0.5,
            zmax=n_k - 0.5,
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )

    if highlight_bmu is not None:
        bx, by = highlight_bmu
        fig.add_trace(
            go.Scatter(
                x=[bx],
                y=[by],
                mode="markers+text",
                marker=dict(symbol="star", size=24, color="#FACC15", line=dict(color="#0F172A", width=2)),
                text=[f"  {customer_label}"],
                textposition="top center",
                textfont=dict(color="#0F172A", size=12, family="Inter"),
                name=f"BMU ({bx}, {by})",
                hovertemplate=f"<b>{customer_label}</b><br>BMU: ({bx}, {by})<extra></extra>",
            )
        )

    fig.update_layout(
        title="Trained 8×8 KSOM Topological Cluster Map (K = 6)",
        xaxis=dict(title="SOM Grid X", tickmode="linear", dtick=1),
        yaxis=dict(title="SOM Grid Y", tickmode="linear", dtick=1),
        height=430,
        margin=dict(l=40, r=20, t=48, b=40),
        plot_bgcolor="white",
    )
    return fig


def plot_som_umatrix(bundle: Dict[str, Any]) -> go.Figure:
    """Interactive U-Matrix (inter-neuron distance map) of the best KSOM."""
    som = bundle["som"]
    u_mat = som.distance_map().T
    rows, cols = bundle["grid_shape"]

    fig = go.Figure(
        go.Heatmap(
            z=u_mat,
            x=list(range(rows)),
            y=list(range(cols)),
            colorscale="Greys",
            colorbar=dict(title="Norm. Dist."),
            hovertemplate="Neuron (%{x}, %{y})<br>U-Matrix Distance: %{z:.3f}<extra></extra>",
            xgap=1,
            ygap=1,
        )
    )
    fig.update_layout(
        title="KSOM U-Matrix (Unified Distance Matrix)",
        xaxis=dict(title="SOM Grid X", dtick=1),
        yaxis=dict(title="SOM Grid Y", dtick=1),
        height=420,
        margin=dict(l=40, r=20, t=48, b=40),
    )
    return fig


def plot_component_plane(bundle: Dict[str, Any], scaler: Any, feature: str) -> go.Figure:
    """Interactive Component Plane in original feature units for any of the 8 lifestyle variables."""
    weights = bundle["weights"]
    rows, cols, n_f = weights.shape
    w_orig = scaler.inverse_transform(weights.reshape(-1, n_f)).reshape(rows, cols, n_f)
    f_idx = FEATURE_COLUMNS.index(feature)
    plane = w_orig[:, :, f_idx].T

    fig = go.Figure(
        go.Heatmap(
            z=plane,
            x=list(range(rows)),
            y=list(range(cols)),
            colorscale="Viridis",
            colorbar=dict(title=FEATURE_METADATA[feature]["unit"]),
            hovertemplate=f"Neuron (%{{x}}, %{{y}})<br>{feature}: %{{z:.2f}}<extra></extra>",
            xgap=1,
            ygap=1,
        )
    )
    fig.update_layout(
        title=f"Component Plane: {FEATURE_METADATA[feature]['label']}",
        xaxis=dict(title="SOM Grid X", dtick=1),
        yaxis=dict(title="SOM Grid Y", dtick=1),
        height=400,
        margin=dict(l=40, r=20, t=48, b=40),
    )
    return fig


def plot_customer_radar(
    customer_z: Dict[str, float],
    cluster_z_row: pd.Series,
    cluster_name: str,
) -> go.Figure:
    """Radar chart comparing the evaluated customer (z-scores) vs their KSOM cluster centroid & population mean."""
    cats = FEATURE_COLUMNS + [FEATURE_COLUMNS[0]]
    cust_vals = [customer_z[c] for c in FEATURE_COLUMNS] + [customer_z[FEATURE_COLUMNS[0]]]
    clus_vals = [float(cluster_z_row[c]) for c in FEATURE_COLUMNS] + [float(cluster_z_row[FEATURE_COLUMNS[0]])]
    zero_vals = [0.0] * len(cats)

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=zero_vals,
            theta=cats,
            mode="lines",
            name="Population Mean (0σ)",
            line=dict(color="#94A3B8", dash="dot", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=clus_vals,
            theta=cats,
            fill="toself",
            name=f"Cluster Mean ({cluster_name})",
            line=dict(color="#0F766E", width=2.2),
            fillcolor="rgba(15, 118, 110, 0.18)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=cust_vals,
            theta=cats,
            fill="toself",
            name="Evaluated Customer",
            line=dict(color="#DC2626", width=2.4),
            fillcolor="rgba(220, 38, 38, 0.14)",
        )
    )

    max_r = max(2.2, float(max(abs(v) for v in cust_vals + clus_vals)) + 0.4)
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[-max_r, max_r])),
        title="Customer Profile vs Assigned KSOM Segment (Standardised z-scores)",
        height=430,
        margin=dict(l=40, r=40, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def plot_cluster_profile_heatmap(profiles_df: pd.DataFrame, z_df: pd.DataFrame, title: str) -> go.Figure:
    """Interactive z-score cluster profile heatmap annotated with original values."""
    z_mat = z_df[FEATURE_COLUMNS].values
    orig_mat = profiles_df[FEATURE_COLUMNS].values
    y_labels = [
        f"C{int(r['Cluster'])} (n={int(r['Count'])})" for _, r in profiles_df.iterrows()
    ]

    text_mat = []
    for i in range(len(profiles_df)):
        row_txt = []
        for j, col in enumerate(FEATURE_COLUMNS):
            val = orig_mat[i, j]
            zv = z_mat[i, j]
            if col == "Avg_Steps":
                row_txt.append(f"{val:,.0f}<br>({zv:+.2f}σ)")
            elif col in ("Age", "Monthly_Spend"):
                row_txt.append(f"{val:.1f}<br>({zv:+.2f}σ)")
            else:
                row_txt.append(f"{val:.2f}<br>({zv:+.2f}σ)")
        text_mat.append(row_txt)

    fig = go.Figure(
        go.Heatmap(
            z=z_mat,
            x=FEATURE_COLUMNS,
            y=y_labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont={"size": 10},
            colorscale="RdYlGn",
            zmid=0.0,
            zmin=-1.4,
            zmax=1.4,
            colorbar=dict(title="z-score"),
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        title=title,
        height=390,
        margin=dict(l=20, r=20, t=48, b=30),
    )
    return fig


def plot_elbow_curve(km_elbow: pd.DataFrame, chosen_k: int = 6) -> go.Figure:
    """Interactive K-Means Elbow WCSS curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=km_elbow["K"],
            y=km_elbow["WCSS"],
            mode="lines+markers",
            name="WCSS",
            line=dict(color="#0F766E", width=2.8),
            marker=dict(size=8),
        )
    )
    chosen_wcss = float(km_elbow.loc[km_elbow["K"] == chosen_k, "WCSS"].iloc[0])
    fig.add_vline(x=chosen_k, line_dash="dash", line_color="#DC2626")
    fig.add_trace(
        go.Scatter(
            x=[chosen_k],
            y=[chosen_wcss],
            mode="markers",
            marker=dict(size=13, color="#DC2626"),
            name=f"Selected K = {chosen_k}",
        )
    )
    fig.update_layout(
        title="K-Means Elbow Method (WCSS across K = 2 to 10)",
        xaxis=dict(title="Number of Clusters (K)", dtick=1),
        yaxis_title="Within-Cluster Sum of Squares (WCSS)",
        height=360,
        plot_bgcolor="white",
        margin=dict(l=30, r=20, t=48, b=36),
    )
    return fig


def plot_qe_te_experiments(som_exps: pd.DataFrame) -> go.Figure:
    """Interactive scatter/bar view of QE vs TE across all 7 controlled KSOM experiments."""
    labels = [
        f"{r['Experiment']} (η={r['Learning_Rate']}, E={r['Epochs']})"
        for _, r in som_exps.iterrows()
    ]
    colors = ["#0F766E" if sel else "#64748B" for sel in som_exps["Selected"]]
    sizes = [18 if sel else 12 for sel in som_exps["Selected"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=som_exps["QE"],
            y=som_exps["TE"],
            mode="markers+text",
            text=som_exps["Experiment"],
            textposition="top center",
            marker=dict(size=sizes, color=colors, line=dict(color="#0F172A", width=1.2)),
            hovertext=labels,
            hovertemplate="<b>%{hovertext}</b><br>QE: %{x:.4f}<br>TE: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="KSOM Hyperparameter Trade-Off: Quantisation Error (QE) vs Topographic Error (TE)",
        xaxis_title="Quantisation Error (QE) — Lower is Better",
        yaxis_title="Topographic Error (TE) — Lower is Better",
        height=380,
        plot_bgcolor="white",
        margin=dict(l=30, r=20, t=48, b=36),
    )
    return fig
