"""
K-Means Clustering Pipeline for STINK3014 Assignment 2
HidupSihat Malaysia – Customer Lifestyle Segmentation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ensure_directories,
    load_dataset,
    load_scaler,
    preprocess_features,
    save_scaler,
)

KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 30
DEFAULT_K = 6


def compute_kneedle_scores(k_values: np.ndarray, wcss_values: np.ndarray) -> np.ndarray:
    """
    Compute perpendicular distance of each (K, WCSS) point from the straight line
    joining the endpoints in normalised [0, 1] space (Kneedle elbow heuristic).
    """
    x_norm = (k_values - k_values.min()) / (k_values.max() - k_values.min())
    y_norm = (wcss_values - wcss_values.min()) / (wcss_values.max() - wcss_values.min())

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    dists = []
    for xi, yi in zip(x_norm, y_norm):
        p = np.array([xi, yi])
        # 2D cross-product magnitude |a_x * b_y - a_y * b_x|
        diff = p1 - p
        cross_mag = abs(line_vec[0] * diff[1] - line_vec[1] * diff[0])
        dists.append(float(cross_mag / line_len))
    return np.array(dists)


def evaluate_kmeans_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = KMEANS_RANDOM_STATE,
    n_init: int = KMEANS_N_INIT,
) -> pd.DataFrame:
    """Evaluate K-Means across K = k_min..k_max using WCSS, Silhouette, Davies-Bouldin, and CH."""
    rows: List[Dict[str, Any]] = []
    prev_wcss: Optional[float] = None

    for k in range(k_min, k_max + 1):
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            max_iter=500,
            random_state=random_state,
        )
        labels = km.fit_predict(X_scaled)
        wcss = float(km.inertia_)
        sil = float(silhouette_score(X_scaled, labels))
        dbi = float(davies_bouldin_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        delta_wcss = (prev_wcss - wcss) if prev_wcss is not None else np.nan
        pct_drop = (delta_wcss / prev_wcss * 100.0) if prev_wcss is not None else np.nan
        counts = np.bincount(labels)

        rows.append(
            {
                "K": k,
                "WCSS": round(wcss, 4),
                "Delta_WCSS": round(delta_wcss, 4) if not np.isnan(delta_wcss) else np.nan,
                "Pct_WCSS_Drop": round(pct_drop, 2) if not np.isnan(pct_drop) else np.nan,
                "Silhouette_Score": round(sil, 4),
                "Davies_Bouldin_Index": round(dbi, 4),
                "Calinski_Harabasz_Index": round(ch, 2),
                "Min_Cluster_Size": int(counts.min()),
                "Max_Cluster_Size": int(counts.max()),
            }
        )
        prev_wcss = wcss

    eval_df = pd.DataFrame(rows)
    eval_df["Kneedle_Distance"] = np.round(
        compute_kneedle_scores(eval_df["K"].values, eval_df["WCSS"].values), 4
    )
    return eval_df


def train_final_kmeans(
    X_scaled: np.ndarray,
    n_clusters: int = DEFAULT_K,
    random_state: int = KMEANS_RANDOM_STATE,
    n_init: int = KMEANS_N_INIT,
) -> Tuple[KMeans, np.ndarray]:
    """Fit final K-Means model with selected K."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=500,
        random_state=random_state,
    )
    labels = model.fit_predict(X_scaled)
    return model, labels


def build_kmeans_profiles(
    df_orig: pd.DataFrame,
    model: KMeans,
    labels: np.ndarray,
    scaler: Any,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build inverse-transformed centroid table and full cluster profile summary
    in original feature units (plus z-score deviations from overall mean).
    """
    centroids_orig = scaler.inverse_transform(model.cluster_centers_)
    centroids_df = pd.DataFrame(centroids_orig, columns=FEATURE_COLUMNS)
    centroids_df.insert(0, "Cluster", range(model.n_clusters))

    counts = pd.Series(labels).value_counts().sort_index()
    centroids_df["Count"] = [int(counts.get(c, 0)) for c in range(model.n_clusters)]
    centroids_df["Percentage"] = np.round(centroids_df["Count"] / len(df_orig) * 100.0, 2)

    # Full profile table with z-scores relative to dataset mean
    overall_mean = df_orig[FEATURE_COLUMNS].mean()
    overall_std = df_orig[FEATURE_COLUMNS].std(ddof=0)

    z_df = pd.DataFrame(index=range(model.n_clusters), columns=FEATURE_COLUMNS, dtype=float)
    for col in FEATURE_COLUMNS:
        z_df[col] = (centroids_df[col].values - overall_mean[col]) / overall_std[col]
    z_df.insert(0, "Cluster", range(model.n_clusters))

    return centroids_df.round(2), z_df.round(3)


def generate_kmeans_figures(
    X_scaled: np.ndarray,
    eval_df: pd.DataFrame,
    centroids_df: pd.DataFrame,
    z_df: pd.DataFrame,
    labels: np.ndarray,
    chosen_k: int,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, Path]:
    """Generate Elbow, multi-metric validation, PCA scatter, and cluster profile charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    paths: Dict[str, Path] = {}

    # 1. Elbow Method + Silhouette & Davies-Bouldin multi-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)

    # Panel A: Elbow Curve (WCSS)
    ax = axes[0]
    ax.plot(eval_df["K"], eval_df["WCSS"], marker="o", linewidth=2.2, color="#0F766E", label="WCSS")
    chosen_wcss = float(eval_df.loc[eval_df["K"] == chosen_k, "WCSS"].iloc[0])
    ax.axvline(chosen_k, color="#DC2626", linestyle="--", linewidth=1.5, label=f"Selected K = {chosen_k}")
    ax.scatter([chosen_k], [chosen_wcss], color="#DC2626", s=95, zorder=5)
    ax.annotate(
        f"Elbow (K={chosen_k})\nWCSS={chosen_wcss:.1f}",
        xy=(chosen_k, chosen_wcss),
        xytext=(chosen_k + 0.6, chosen_wcss + 180),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color="#991B1B",
    )
    ax.set_title("Elbow Method (WCSS vs K)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Within-Cluster Sum of Squares (WCSS)")
    ax.set_xticks(eval_df["K"])
    ax.legend(fontsize=9)

    # Panel B: Silhouette Score
    ax = axes[1]
    ax.plot(eval_df["K"], eval_df["Silhouette_Score"], marker="s", linewidth=2.2, color="#2563EB")
    chosen_sil = float(eval_df.loc[eval_df["K"] == chosen_k, "Silhouette_Score"].iloc[0])
    ax.axvline(chosen_k, color="#DC2626", linestyle="--", linewidth=1.5)
    ax.scatter([chosen_k], [chosen_sil], color="#DC2626", s=95, zorder=5)
    ax.set_title("Silhouette Score vs K (Higher is Better)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Average Silhouette Score")
    ax.set_xticks(eval_df["K"])

    # Panel C: Davies-Bouldin Index
    ax = axes[2]
    ax.plot(eval_df["K"], eval_df["Davies_Bouldin_Index"], marker="^", linewidth=2.2, color="#D97706")
    chosen_dbi = float(eval_df.loc[eval_df["K"] == chosen_k, "Davies_Bouldin_Index"].iloc[0])
    ax.axvline(chosen_k, color="#DC2626", linestyle="--", linewidth=1.5)
    ax.scatter([chosen_k], [chosen_dbi], color="#DC2626", s=95, zorder=5)
    ax.set_title("Davies-Bouldin Index vs K (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Davies-Bouldin Index")
    ax.set_xticks(eval_df["K"])

    fig.suptitle(
        f"K-Means Cluster Validation Across K = 2 to 10 (Selected K = {chosen_k})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    elbow_path = figures_dir / "fig05_kmeans_elbow_validation.png"
    fig.savefig(elbow_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["elbow_validation"] = elbow_path

    # 2. Cluster Profile Z-Score Heatmap with Original Values Annotated
    z_mat = z_df.set_index("Cluster")[FEATURE_COLUMNS]
    orig_mat = centroids_df.set_index("Cluster")[FEATURE_COLUMNS]
    annot_text = pd.DataFrame(index=z_mat.index, columns=z_mat.columns, dtype=str)
    for c in z_mat.index:
        for col in FEATURE_COLUMNS:
            val = orig_mat.loc[c, col]
            zv = z_mat.loc[c, col]
            if col == "Avg_Steps":
                annot_text.loc[c, col] = f"{val:,.0f}\n({zv:+.2f}σ)"
            elif col in ("Age", "Monthly_Spend"):
                annot_text.loc[c, col] = f"{val:.1f}\n({zv:+.2f}σ)"
            else:
                annot_text.loc[c, col] = f"{val:.2f}\n({zv:+.2f}σ)"

    fig, ax = plt.subplots(figsize=(12.5, 5.8), dpi=300)
    sns.heatmap(
        z_mat.astype(float),
        annot=annot_text.values,
        fmt="",
        cmap="RdYlGn",
        center=0.0,
        vmin=-1.4,
        vmax=1.4,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Standardised Deviation from Population Mean (z-score)"},
        annot_kws={"size": 8.8},
        ax=ax,
    )
    y_labels = [
        f"Cluster {c} (n={int(centroids_df.loc[centroids_df['Cluster']==c, 'Count'].iloc[0])})"
        for c in z_mat.index
    ]
    ax.set_yticklabels(y_labels, rotation=0, fontsize=9.5)
    ax.set_title(
        f"K-Means (K = {chosen_k}) Cluster Centroid Profiles (Original Scale & z-score)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    profile_path = figures_dir / "fig06_kmeans_cluster_profiles.png"
    fig.savefig(profile_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["cluster_profiles"] = profile_path

    # 3. PCA 2D Projection & Cluster Size Bar Chart
    pca = PCA(n_components=2, random_state=KMEANS_RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_ * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.5, 1]})
    palette = sns.color_palette("tab10", n_colors=chosen_k)

    ax = axes[0]
    for c in range(chosen_k):
        mask = labels == c
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=36,
            alpha=0.75,
            color=palette[c],
            label=f"Cluster {c} (n={mask.sum()})",
            edgecolors="white",
            linewidths=0.4,
        )
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance explained)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance explained)")
    ax.set_title(f"K-Means Clusters Projected onto First Two Principal Components", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, loc="best")

    ax = axes[1]
    counts = centroids_df["Count"].values
    bars = ax.bar(
        [f"C{c}" for c in centroids_df["Cluster"]],
        counts,
        color=palette,
        edgecolor="#1F2937",
        linewidth=0.7,
    )
    for bar, cnt, pct in zip(bars, counts, centroids_df["Percentage"].values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.22)
    ax.set_xlabel("K-Means Cluster")
    ax.set_ylabel("Number of Members")
    ax.set_title("K-Means Customer Segment Distribution", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    pca_path = figures_dir / "fig07_kmeans_pca_and_distribution.png"
    fig.savefig(pca_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["pca_distribution"] = pca_path

    return paths


def run_kmeans_pipeline(chosen_k: int = DEFAULT_K) -> Dict[str, Any]:
    """Execute full K-Means evaluation, training, profiling, and artefact persistence."""
    ensure_directories()
    df = load_dataset()
    try:
        scaler = load_scaler()
        X_scaled, scaler, _ = preprocess_features(df, fit=False, scaler=scaler)
    except FileNotFoundError:
        X_scaled, scaler, _ = preprocess_features(df, fit=True)
        save_scaler(scaler)

    eval_df = evaluate_kmeans_range(X_scaled, k_min=2, k_max=10)
    model, labels = train_final_kmeans(X_scaled, n_clusters=chosen_k)
    centroids_df, z_df = build_kmeans_profiles(df, model, labels, scaler)
    fig_paths = generate_kmeans_figures(X_scaled, eval_df, centroids_df, z_df, labels, chosen_k)

    # Persist model and metrics
    joblib.dump(model, KMEANS_MODEL_PATH)
    eval_df.to_csv(METRICS_DIR / "kmeans_elbow_metrics.csv", index=False)
    centroids_df.to_csv(METRICS_DIR / "kmeans_cluster_centroids.csv", index=False)
    z_df.to_csv(METRICS_DIR / "kmeans_cluster_zscores.csv", index=False)

    assigned_df = df.copy()
    assigned_df["KMeans_Cluster"] = labels
    assigned_df.to_csv(METRICS_DIR / "kmeans_customer_assignments.csv", index=False)

    sil = float(silhouette_score(X_scaled, labels))
    dbi = float(davies_bouldin_score(X_scaled, labels))
    ch = float(calinski_harabasz_score(X_scaled, labels))
    sample_sil = silhouette_samples(X_scaled, labels)
    per_cluster_sil = {
        int(c): round(float(sample_sil[labels == c].mean()), 4) for c in range(chosen_k)
    }

    summary = {
        "chosen_k": chosen_k,
        "wcss": round(float(model.inertia_), 4),
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(dbi, 4),
        "calinski_harabasz_index": round(ch, 2),
        "per_cluster_silhouette": per_cluster_sil,
        "cluster_sizes": {int(row["Cluster"]): int(row["Count"]) for _, row in centroids_df.iterrows()},
        "model_path": str(KMEANS_MODEL_PATH),
        "figures": {k: str(v) for k, v in fig_paths.items()},
    }
    with open(METRICS_DIR / "kmeans_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_kmeans_pipeline(chosen_k=DEFAULT_K)
    print(f"K-Means (K={res['chosen_k']}) completed successfully.")
    print(f"WCSS={res['wcss']}, Silhouette={res['silhouette_score']}, DBI={res['davies_bouldin_index']}")
    print("Cluster sizes:", res["cluster_sizes"])
