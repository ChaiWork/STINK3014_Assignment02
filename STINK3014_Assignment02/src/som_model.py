"""
Kohonen Self-Organising Map (KSOM) Pipeline for STINK3014 Assignment 2
HidupSihat Malaysia – Customer Lifestyle Segmentation.

Implements:
- Controlled 7-experiment hyperparameter study across learning rate (eta) and epochs
- Quantisation Error (QE), Topographic Error (TE), and dead-neuron auditing
- Two-stage SOM clustering (clustering trained neuron weight vectors across K = 2..10,
  then mapping each customer's BMU to its neuron cluster)
- Publication-quality SOM visualisations (U-Matrix, Component Planes, Hit Map, Cluster Map,
  QE/TE trade-off curves, Cluster Profile Heatmap, Segment Distribution)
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
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ensure_directories,
    load_dataset,
    load_scaler,
    preprocess_features,
    save_scaler,
)

SOM_BUNDLE_PATH = MODELS_DIR / "ksom_best_model.joblib"

# Controlled SOM grid & training settings
# 8x8 = 64 neurons (~7.8 samples/neuron) avoids dead neurons seen in larger 10x10 grids
# while retaining rich 2D topological resolution across 500 members.
SOM_GRID_ROWS = 8
SOM_GRID_COLS = 8
SOM_SIGMA = 3.0
SOM_RANDOM_SEED = 42
SOM_NEIGHBORHOOD = "gaussian"
SOM_TOPOLOGY = "rectangular"
DEFAULT_SOM_K = 6

# Seven strictly controlled one-factor-at-a-time experiments:
# E1-E5 vary learning rate at fixed epochs = 100; E3, E6, E7 vary epochs at fixed lr = 0.10
SOM_EXPERIMENTS: List[Dict[str, Any]] = [
    {"experiment": "E1", "learning_rate": 0.01, "epochs": 100, "note": "Very low learning rate (under-adapted)"},
    {"experiment": "E2", "learning_rate": 0.05, "epochs": 100, "note": "Low learning rate (slow convergence)"},
    {"experiment": "E3", "learning_rate": 0.10, "epochs": 100, "note": "Balanced baseline (optimal QE/TE trade-off)"},
    {"experiment": "E4", "learning_rate": 0.30, "epochs": 100, "note": "Moderate-high learning rate (TE increases)"},
    {"experiment": "E5", "learning_rate": 0.50, "epochs": 100, "note": "High learning rate (unstable updates)"},
    {"experiment": "E6", "learning_rate": 0.10, "epochs": 200, "note": "Extended epochs at fixed eta=0.10"},
    {"experiment": "E7", "learning_rate": 0.10, "epochs": 500, "note": "Long training at fixed eta=0.10"},
]


def train_single_som(
    X_scaled: np.ndarray,
    learning_rate: float,
    epochs: int,
    grid_rows: int = SOM_GRID_ROWS,
    grid_cols: int = SOM_GRID_COLS,
    sigma: float = SOM_SIGMA,
    random_seed: int = SOM_RANDOM_SEED,
) -> Tuple[MiniSom, Dict[str, Any]]:
    """Train a Kohonen SOM using PCA weight initialisation and Gaussian neighbourhood."""
    som = MiniSom(
        x=grid_rows,
        y=grid_cols,
        input_len=X_scaled.shape[1],
        sigma=sigma,
        learning_rate=learning_rate,
        neighborhood_function=SOM_NEIGHBORHOOD,
        topology=SOM_TOPOLOGY,
        random_seed=random_seed,
    )
    som.pca_weights_init(X_scaled)
    som.train(X_scaled, epochs, random_order=True, use_epochs=True)

    qe = float(som.quantization_error(X_scaled))
    te = float(som.topographic_error(X_scaled))
    hits = som.activation_response(X_scaled)
    dead_neurons = int((hits == 0).sum())
    active_neurons = int((hits > 0).sum())

    metrics = {
        "QE": round(qe, 4),
        "TE": round(te, 4),
        "Dead_Neurons": dead_neurons,
        "Active_Neurons": active_neurons,
        "Total_Neurons": grid_rows * grid_cols,
    }
    return som, metrics


def run_som_experiments(X_scaled: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, MiniSom], str]:
    """
    Execute all controlled learning-rate and epoch experiments, compute QE/TE,
    and select the best configuration balancing both QE and TE (never QE alone).
    """
    rows: List[Dict[str, Any]] = []
    trained_models: Dict[str, MiniSom] = {}

    for cfg in SOM_EXPERIMENTS:
        som, m = train_single_som(
            X_scaled,
            learning_rate=cfg["learning_rate"],
            epochs=cfg["epochs"],
        )
        trained_models[cfg["experiment"]] = som
        rows.append(
            {
                "Experiment": cfg["experiment"],
                "Learning_Rate": cfg["learning_rate"],
                "Epochs": cfg["epochs"],
                "QE": m["QE"],
                "TE": m["TE"],
                "Dead_Neurons": m["Dead_Neurons"],
                "Active_Neurons": m["Active_Neurons"],
                "Configuration_Note": cfg["note"],
            }
        )

    exp_df = pd.DataFrame(rows)

    # Normalised composite score (equal 50/50 weighting on QE and TE, plus penalty for dead neurons)
    qe_min, qe_max = exp_df["QE"].min(), exp_df["QE"].max()
    te_min, te_max = exp_df["TE"].min(), exp_df["TE"].max()
    exp_df["QE_Norm"] = (exp_df["QE"] - qe_min) / max(qe_max - qe_min, 1e-9)
    exp_df["TE_Norm"] = (exp_df["TE"] - te_min) / max(te_max - te_min, 1e-9)
    exp_df["Composite_Score"] = np.round(
        0.5 * exp_df["QE_Norm"] + 0.5 * exp_df["TE_Norm"] + 0.05 * exp_df["Dead_Neurons"],
        4,
    )

    best_idx = int(exp_df["Composite_Score"].idxmin())
    best_exp_name = str(exp_df.loc[best_idx, "Experiment"])
    exp_df["Selected"] = exp_df["Experiment"] == best_exp_name

    return exp_df, trained_models, best_exp_name


def get_customer_bmus(som: MiniSom, X_scaled: np.ndarray) -> np.ndarray:
    """Return array of shape (N, 2) with (row, col) BMU coordinates for each sample."""
    return np.array([som.winner(x) for x in X_scaled], dtype=int)


def cluster_som_neurons_range(
    som: MiniSom,
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_seed: int = SOM_RANDOM_SEED,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """
    Two-stage SOM clustering across K = k_min..k_max:
    1. Extract the (grid_rows * grid_cols, n_features) trained neuron weight vectors.
    2. Cluster neuron weight vectors via K-Means (k-means++, n_init=30).
    3. Map each customer's BMU to its assigned neuron cluster label.
    4. Evaluate neuron-space and customer-space validity metrics.
    """
    weights_3d = som.get_weights()
    rows_n, cols_n, n_feats = weights_3d.shape
    weights_2d = weights_3d.reshape(rows_n * cols_n, n_feats)

    bmus = get_customer_bmus(som, X_scaled)
    bmu_flat = bmus[:, 0] * cols_n + bmus[:, 1]

    records: List[Dict[str, Any]] = []
    clustering_store: Dict[int, Dict[str, Any]] = {}

    for k in range(k_min, k_max + 1):
        km_neurons = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=30,
            max_iter=500,
            random_state=random_seed,
        )
        neuron_labels_flat = km_neurons.fit_predict(weights_2d)
        neuron_cluster_grid = neuron_labels_flat.reshape(rows_n, cols_n)
        customer_labels = neuron_labels_flat[bmu_flat]

        neuron_wcss = float(km_neurons.inertia_)
        neuron_sil = float(silhouette_score(weights_2d, neuron_labels_flat))
        cust_sil = float(silhouette_score(X_scaled, customer_labels))
        cust_dbi = float(davies_bouldin_score(X_scaled, customer_labels))
        cust_ch = float(calinski_harabasz_score(X_scaled, customer_labels))
        counts = np.bincount(customer_labels, minlength=k)

        records.append(
            {
                "K": k,
                "Neuron_WCSS": round(neuron_wcss, 4),
                "Neuron_Silhouette": round(neuron_sil, 4),
                "Customer_Silhouette": round(cust_sil, 4),
                "Customer_Davies_Bouldin": round(cust_dbi, 4),
                "Customer_Calinski_Harabasz": round(cust_ch, 2),
                "Min_Customer_Cluster_Size": int(counts.min()),
                "Max_Customer_Cluster_Size": int(counts.max()),
            }
        )
        clustering_store[k] = {
            "neuron_kmeans": km_neurons,
            "neuron_cluster_grid": neuron_cluster_grid,
            "customer_labels": customer_labels,
            "bmus": bmus,
        }

    return pd.DataFrame(records), clustering_store


def build_ksom_profiles(
    df_orig: pd.DataFrame,
    customer_labels: np.ndarray,
    n_clusters: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute customer-level KSOM cluster profiles in original feature units and z-scores."""
    tmp = df_orig[FEATURE_COLUMNS].copy()
    tmp["Cluster"] = customer_labels

    means = tmp.groupby("Cluster")[FEATURE_COLUMNS].mean().reindex(range(n_clusters))
    counts = tmp["Cluster"].value_counts().reindex(range(n_clusters), fill_value=0)

    profile_df = means.copy()
    profile_df.insert(0, "Cluster", range(n_clusters))
    profile_df["Count"] = counts.values.astype(int)
    profile_df["Percentage"] = np.round(profile_df["Count"] / len(df_orig) * 100.0, 2)

    overall_mean = df_orig[FEATURE_COLUMNS].mean()
    overall_std = df_orig[FEATURE_COLUMNS].std(ddof=0)

    z_df = pd.DataFrame(index=range(n_clusters), columns=FEATURE_COLUMNS, dtype=float)
    for col in FEATURE_COLUMNS:
        z_df[col] = (profile_df[col].values - overall_mean[col]) / overall_std[col]
    z_df.insert(0, "Cluster", range(n_clusters))

    return profile_df.reset_index(drop=True).round(2), z_df.reset_index(drop=True).round(3)


def generate_ksom_figures(
    som: MiniSom,
    X_scaled: np.ndarray,
    scaler: Any,
    exp_df: pd.DataFrame,
    k_eval_df: pd.DataFrame,
    neuron_cluster_grid: np.ndarray,
    customer_labels: np.ndarray,
    profile_df: pd.DataFrame,
    z_df: pd.DataFrame,
    chosen_k: int,
    best_exp_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, Path]:
    """Generate comprehensive KSOM visualisations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    paths: Dict[str, Path] = {}

    # 1. Learning Rate & Epochs Experiment Results (QE & TE comparison)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=300)
    x_pos = np.arange(len(exp_df))
    x_labels = [
        f"{row['Experiment']}\n(η={row['Learning_Rate']}, E={row['Epochs']})"
        for _, row in exp_df.iterrows()
    ]
    colors_qe = ["#0F766E" if sel else "#64748B" for sel in exp_df["Selected"]]
    colors_te = ["#0284C7" if sel else "#94A3B8" for sel in exp_df["Selected"]]

    ax = axes[0]
    bars = ax.bar(x_pos, exp_df["QE"], color=colors_qe, edgecolor="#1E293B", linewidth=0.7)
    for bar, val in zip(bars, exp_df["QE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=8.3)
    ax.set_ylim(exp_df["QE"].min() - 0.04, exp_df["QE"].max() + 0.035)
    ax.set_ylabel("Quantisation Error (QE) — Lower is Better")
    ax.set_title("KSOM Quantisation Error Across Configurations", fontsize=11.5, fontweight="bold")

    ax = axes[1]
    bars = ax.bar(x_pos, exp_df["TE"], color=colors_te, edgecolor="#1E293B", linewidth=0.7)
    for bar, val in zip(bars, exp_df["TE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.0025, f"{val:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=8.3)
    ax.set_ylim(0, exp_df["TE"].max() * 1.22)
    ax.set_ylabel("Topographic Error (TE) — Lower is Better")
    ax.set_title("KSOM Topographic Error Across Configurations", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        f"Controlled KSOM Hyperparameter Study (8×8 Grid, σ = {SOM_SIGMA}) — Selected: {best_exp_name}",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    exp_path = figures_dir / "fig08_ksom_experiments_qe_te.png"
    fig.savefig(exp_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["experiments_qe_te"] = exp_path

    # 2. KSOM Neuron Clustering Validation (K = 2..10)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=300)
    axes[0].plot(k_eval_df["K"], k_eval_df["Neuron_WCSS"], marker="o", lw=2.2, color="#0F766E")
    axes[0].axvline(chosen_k, color="#DC2626", ls="--", lw=1.5)
    axes[0].set_title("SOM Neuron-Space WCSS vs K", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Neuron Weight WCSS")
    axes[0].set_xticks(k_eval_df["K"])

    axes[1].plot(k_eval_df["K"], k_eval_df["Neuron_Silhouette"], marker="s", lw=2.2, color="#2563EB", label="Neuron Space")
    axes[1].plot(k_eval_df["K"], k_eval_df["Customer_Silhouette"], marker="^", lw=2.2, color="#7C3AED", label="Customer Space")
    axes[1].axvline(chosen_k, color="#DC2626", ls="--", lw=1.5)
    axes[1].set_title("Silhouette Score vs K", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_eval_df["K"])
    axes[1].legend(fontsize=8.5)

    axes[2].plot(k_eval_df["K"], k_eval_df["Customer_Davies_Bouldin"], marker="D", lw=2.2, color="#D97706")
    axes[2].axvline(chosen_k, color="#DC2626", ls="--", lw=1.5)
    axes[2].set_title("Customer-Space Davies-Bouldin Index vs K", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Number of Clusters (K)")
    axes[2].set_ylabel("Davies-Bouldin Index (Lower is Better)")
    axes[2].set_xticks(k_eval_df["K"])

    fig.suptitle(
        f"KSOM Two-Stage Neuron Weight Vector Clustering Validation (K = 2 to 10, Selected K = {chosen_k})",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    kval_path = figures_dir / "fig09_ksom_k_validation.png"
    fig.savefig(kval_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["k_validation"] = kval_path

    # 3. U-Matrix, Hit Map, and KSOM Cluster Map (3-panel topological overview)
    u_matrix = som.distance_map()
    hit_map = som.activation_response(X_scaled)
    cmap_clusters = plt.colormaps.get_cmap("tab10").resampled(chosen_k)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=300)

    # Panel A: U-Matrix
    im0 = axes[0].imshow(u_matrix.T, cmap="bone_r", origin="lower")
    axes[0].set_title("SOM U-Matrix (Inter-Neuron Distance Map)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("SOM Grid X")
    axes[0].set_ylabel("SOM Grid Y")
    axes[0].set_xticks(range(SOM_GRID_ROWS))
    axes[0].set_yticks(range(SOM_GRID_COLS))
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="Normalised Mean Neighbour Distance")

    # Panel B: Activation / Hit Map
    im1 = axes[1].imshow(hit_map.T, cmap="YlGnBu", origin="lower")
    for r in range(SOM_GRID_ROWS):
        for c in range(SOM_GRID_COLS):
            cnt = int(hit_map[r, c])
            txt_color = "white" if cnt > hit_map.max() * 0.55 else "#111827"
            axes[1].text(r, c, str(cnt), ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_color)
    axes[1].set_title("SOM Neuron Hit Map (Customer BMU Counts)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("SOM Grid X")
    axes[1].set_ylabel("SOM Grid Y")
    axes[1].set_xticks(range(SOM_GRID_ROWS))
    axes[1].set_yticks(range(SOM_GRID_COLS))
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="Customers Mapped to Neuron")

    # Panel C: Cluster Map
    im2 = axes[2].imshow(neuron_cluster_grid.T, cmap=cmap_clusters, vmin=-0.5, vmax=chosen_k - 0.5, origin="lower")
    for r in range(SOM_GRID_ROWS):
        for c in range(SOM_GRID_COLS):
            cl = int(neuron_cluster_grid[r, c])
            axes[2].text(r, c, f"C{cl}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    axes[2].set_title(f"KSOM Neuron Cluster Map (K = {chosen_k})", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("SOM Grid X")
    axes[2].set_ylabel("SOM Grid Y")
    axes[2].set_xticks(range(SOM_GRID_ROWS))
    axes[2].set_yticks(range(SOM_GRID_COLS))
    cbar2 = fig.colorbar(im2, ax=axes[2], shrink=0.82, ticks=range(chosen_k))
    cbar2.set_label("KSOM Cluster ID")

    fig.suptitle(
        f"Best KSOM ({best_exp_name}: 8×8 Grid, η = 0.10, Epochs = 100) Topological Maps",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    topo_path = figures_dir / "fig10_ksom_umatrix_hits_clusters.png"
    fig.savefig(topo_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["topological_maps"] = topo_path

    # 4. Component Planes (inverse-transformed to original feature units!)
    weights_3d = som.get_weights()
    w_flat_orig = scaler.inverse_transform(weights_3d.reshape(-1, len(FEATURE_COLUMNS)))
    w_orig_3d = w_flat_orig.reshape(SOM_GRID_ROWS, SOM_GRID_COLS, len(FEATURE_COLUMNS))

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), dpi=300)
    for idx, col in enumerate(FEATURE_COLUMNS):
        ax = axes[idx // 4, idx % 4]
        plane = w_orig_3d[:, :, idx].T
        im = ax.imshow(plane, cmap="viridis", origin="lower")
        ax.set_title(FEATURE_METADATA[col]["label"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Grid X", fontsize=8.5)
        ax.set_ylabel("Grid Y", fontsize=8.5)
        ax.set_xticks(range(0, SOM_GRID_ROWS, 2))
        ax.set_yticks(range(0, SOM_GRID_COLS, 2))
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle(
        "KSOM Component Planes (Neuron Prototype Weights in Original Feature Units)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    comp_path = figures_dir / "fig11_ksom_component_planes.png"
    fig.savefig(comp_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["component_planes"] = comp_path

    # 5. KSOM Cluster Profile Heatmap + Customer Distribution
    z_mat = z_df.set_index("Cluster")[FEATURE_COLUMNS]
    orig_mat = profile_df.set_index("Cluster")[FEATURE_COLUMNS]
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
        f"KSOM Cluster {c} (n={int(profile_df.loc[profile_df['Cluster']==c, 'Count'].iloc[0])})"
        for c in z_mat.index
    ]
    ax.set_yticklabels(y_labels, rotation=0, fontsize=9.5)
    ax.set_title(
        f"Best KSOM (K = {chosen_k}) Customer Cluster Profiles (Original Scale & z-score)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    prof_path = figures_dir / "fig12_ksom_cluster_profiles.png"
    fig.savefig(prof_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["cluster_profiles"] = prof_path

    # 6. KSOM Segment Distribution Bar Chart
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    palette = sns.color_palette("tab10", n_colors=chosen_k)
    bars = ax.bar(
        [f"KSOM C{c}" for c in profile_df["Cluster"]],
        profile_df["Count"],
        color=palette,
        edgecolor="#1F2937",
        linewidth=0.75,
    )
    for bar, cnt, pct in zip(bars, profile_df["Count"], profile_df["Percentage"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{cnt} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, profile_df["Count"].max() * 1.2)
    ax.set_xlabel("KSOM Customer Segment")
    ax.set_ylabel("Number of Customers")
    ax.set_title(f"HidupSihat Malaysia Customer Distribution Across KSOM Segments (K = {chosen_k}, n = 500)",
                 fontsize=11.8, fontweight="bold")
    plt.tight_layout()
    dist_path = figures_dir / "fig13_ksom_segment_distribution.png"
    fig.savefig(dist_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["segment_distribution"] = dist_path

    return paths


def run_ksom_pipeline(chosen_k: int = DEFAULT_SOM_K) -> Dict[str, Any]:
    """Execute complete KSOM experiments, neuron clustering, profiling, visualisation, and persistence."""
    ensure_directories()
    df = load_dataset()
    try:
        scaler = load_scaler()
        X_scaled, scaler, _ = preprocess_features(df, fit=False, scaler=scaler)
    except FileNotFoundError:
        X_scaled, scaler, _ = preprocess_features(df, fit=True)
        save_scaler(scaler)

    exp_df, trained_models, best_exp_name = run_som_experiments(X_scaled)
    best_som = trained_models[best_exp_name]
    best_row = exp_df.loc[exp_df["Experiment"] == best_exp_name].iloc[0]

    k_eval_df, clustering_store = cluster_som_neurons_range(best_som, X_scaled, k_min=2, k_max=10)
    chosen_result = clustering_store[chosen_k]
    neuron_cluster_grid = chosen_result["neuron_cluster_grid"]
    customer_labels = chosen_result["customer_labels"]
    bmus = chosen_result["bmus"]

    profile_df, z_df = build_ksom_profiles(df, customer_labels, chosen_k)
    fig_paths = generate_ksom_figures(
        som=best_som,
        X_scaled=X_scaled,
        scaler=scaler,
        exp_df=exp_df,
        k_eval_df=k_eval_df,
        neuron_cluster_grid=neuron_cluster_grid,
        customer_labels=customer_labels,
        profile_df=profile_df,
        z_df=z_df,
        chosen_k=chosen_k,
        best_exp_name=best_exp_name,
    )

    # Save experiments, validation, profiles, and customer assignments
    exp_df.to_csv(METRICS_DIR / "ksom_experiments_qe_te.csv", index=False)
    k_eval_df.to_csv(METRICS_DIR / "ksom_neuron_clustering_k2_to_10.csv", index=False)
    profile_df.to_csv(METRICS_DIR / "ksom_cluster_profiles.csv", index=False)
    z_df.to_csv(METRICS_DIR / "ksom_cluster_zscores.csv", index=False)

    assigned_df = df.copy()
    assigned_df["BMU_Row"] = bmus[:, 0]
    assigned_df["BMU_Col"] = bmus[:, 1]
    assigned_df["KSOM_Cluster"] = customer_labels
    assigned_df.to_csv(METRICS_DIR / "ksom_customer_assignments.csv", index=False)

    # Save best SOM model bundle (weights + MiniSom instance + neuron cluster map + metadata)
    bundle = {
        "som": best_som,
        "weights": best_som.get_weights(),
        "grid_shape": (SOM_GRID_ROWS, SOM_GRID_COLS),
        "sigma": SOM_SIGMA,
        "learning_rate": float(best_row["Learning_Rate"]),
        "epochs": int(best_row["Epochs"]),
        "best_experiment": best_exp_name,
        "qe": float(best_row["QE"]),
        "te": float(best_row["TE"]),
        "dead_neurons": int(best_row["Dead_Neurons"]),
        "chosen_k": chosen_k,
        "neuron_cluster_grid": neuron_cluster_grid,
        "neuron_kmeans": chosen_result["neuron_kmeans"],
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(bundle, SOM_BUNDLE_PATH)

    k_row = k_eval_df.loc[k_eval_df["K"] == chosen_k].iloc[0]
    summary = {
        "best_experiment": best_exp_name,
        "grid_shape": [SOM_GRID_ROWS, SOM_GRID_COLS],
        "sigma": SOM_SIGMA,
        "learning_rate": float(best_row["Learning_Rate"]),
        "epochs": int(best_row["Epochs"]),
        "qe": float(best_row["QE"]),
        "te": float(best_row["TE"]),
        "dead_neurons": int(best_row["Dead_Neurons"]),
        "chosen_k": chosen_k,
        "neuron_silhouette": float(k_row["Neuron_Silhouette"]),
        "customer_silhouette": float(k_row["Customer_Silhouette"]),
        "customer_davies_bouldin": float(k_row["Customer_Davies_Bouldin"]),
        "customer_calinski_harabasz": float(k_row["Customer_Calinski_Harabasz"]),
        "cluster_sizes": {int(r["Cluster"]): int(r["Count"]) for _, r in profile_df.iterrows()},
        "model_path": str(SOM_BUNDLE_PATH),
        "figures": {k: str(v) for k, v in fig_paths.items()},
    }
    with open(METRICS_DIR / "ksom_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_ksom_pipeline(chosen_k=DEFAULT_SOM_K)
    print(f"KSOM pipeline completed. Best config: {res['best_experiment']} (lr={res['learning_rate']}, epochs={res['epochs']})")
    print(f"QE={res['qe']}, TE={res['te']}, Dead Neurons={res['dead_neurons']}")
    print(f"K={res['chosen_k']}: Neuron Sil={res['neuron_silhouette']}, Cust Sil={res['customer_silhouette']}, Cust DBI={res['customer_davies_bouldin']}")
    print("Cluster sizes:", res["cluster_sizes"])
