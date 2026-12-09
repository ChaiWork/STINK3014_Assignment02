"""
Data Loading, Exploration, Validation, and Preprocessing Pipeline
for STINK3014 Assignment 2 – HidupSihat Malaysia Customer Lifestyle Segmentation.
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
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"

DATASET_FILENAME = "STINK3014_Assignment02_Customer_Lifestyle.csv"
DEFAULT_DATA_PATH = DATA_DIR / DATASET_FILENAME
FALLBACK_DATA_PATH = PROJECT_ROOT / DATASET_FILENAME
SCALER_PATH = MODELS_DIR / "standard_scaler.joblib"

# Exact eight lifestyle features used for unsupervised clustering
FEATURE_COLUMNS: List[str] = [
    "Age",
    "BMI",
    "Workout_Freq",
    "Avg_Steps",
    "Monthly_Spend",
    "Stress_Level",
    "Sleep_Hours",
    "Diet_Quality",
]

FEATURE_METADATA: Dict[str, Dict[str, Any]] = {
    "Age": {
        "label": "Age (years)",
        "unit": "years",
        "min_valid": 15.0,
        "max_valid": 90.0,
        "train_range": (20.0, 59.0),
        "description": "Member age in years (20–60 in study scope).",
    },
    "BMI": {
        "label": "BMI (kg/m²)",
        "unit": "kg/m²",
        "min_valid": 10.0,
        "max_valid": 60.0,
        "train_range": (11.7, 38.7),
        "description": "Body Mass Index indicating weight-to-height ratio.",
    },
    "Workout_Freq": {
        "label": "Workout Frequency (days/wk)",
        "unit": "days/week",
        "min_valid": 0.0,
        "max_valid": 14.0,
        "train_range": (0.0, 6.0),
        "description": "Structured exercise sessions or days per week.",
    },
    "Avg_Steps": {
        "label": "Average Daily Steps",
        "unit": "steps/day",
        "min_valid": 0.0,
        "max_valid": 40000.0,
        "train_range": (3001.0, 11984.0),
        "description": "Average daily ambulatory step count.",
    },
    "Monthly_Spend": {
        "label": "Monthly Spend (RM)",
        "unit": "RM",
        "min_valid": 0.0,
        "max_valid": 2000.0,
        "train_range": (41.0, 259.0),
        "description": "Monthly expenditure on fitness and wellness services in Malaysian Ringgit.",
    },
    "Stress_Level": {
        "label": "Stress Level (1–10)",
        "unit": "score (1–10)",
        "min_valid": 1.0,
        "max_valid": 10.0,
        "train_range": (1.0, 9.0),
        "description": "Self-reported psychological stress rating on a 1–10 scale.",
    },
    "Sleep_Hours": {
        "label": "Sleep Hours (hrs/night)",
        "unit": "hours/night",
        "min_valid": 1.0,
        "max_valid": 16.0,
        "train_range": (3.1, 10.0),
        "description": "Average nightly sleep duration in hours.",
    },
    "Diet_Quality": {
        "label": "Diet Quality (1–10)",
        "unit": "score (1–10)",
        "min_valid": 1.0,
        "max_valid": 10.0,
        "train_range": (1.0, 9.0),
        "description": "Nutritional quality score on a 1–10 scale.",
    },
}


def ensure_directories() -> None:
    """Create all required output directories."""
    for d in (DATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def resolve_dataset_path(path: Optional[Path | str] = None) -> Path:
    """Resolve the path to the original HidupSihat Malaysia CSV dataset."""
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found at {p}")
        return p
    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH
    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH
    raise FileNotFoundError(
        f"Could not locate {DATASET_FILENAME} in {DATA_DIR} or {PROJECT_ROOT}."
    )


def load_dataset(path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load and validate the customer lifestyle CSV dataset."""
    csv_path = resolve_dataset_path(path)
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required feature columns: {missing_cols}")
    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute comprehensive EDA diagnostics on the dataset."""
    X = df[FEATURE_COLUMNS]

    desc = X.describe().T
    desc["median"] = X.median()
    desc["skewness"] = X.skew()
    desc["kurtosis"] = X.kurtosis()
    desc["iqr"] = desc["75%"] - desc["25%"]

    outlier_summary: Dict[str, Dict[str, Any]] = {}
    for col in FEATURE_COLUMNS:
        q1 = float(X[col].quantile(0.25))
        q3 = float(X[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (X[col] < lower) | (X[col] > upper)
        outlier_vals = sorted([float(v) for v in X.loc[mask, col].tolist()])
        outlier_summary[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": int(mask.sum()),
            "outlier_values": outlier_vals,
        }

    # Pairwise Pearson correlations and p-values
    corr_matrix = X.corr(method="pearson")
    corr_pairs: List[Dict[str, Any]] = []
    for i in range(len(FEATURE_COLUMNS)):
        for j in range(i + 1, len(FEATURE_COLUMNS)):
            f1, f2 = FEATURE_COLUMNS[i], FEATURE_COLUMNS[j]
            r_val, p_val = pearsonr(X[f1], X[f2])
            abs_r = abs(r_val)
            if abs_r >= 0.7:
                strength = "strong"
            elif abs_r >= 0.4:
                strength = "moderate"
            elif abs_r >= 0.1:
                strength = "weak"
            else:
                strength = "very weak / negligible"
            corr_pairs.append(
                {
                    "feature_1": f1,
                    "feature_2": f2,
                    "r": round(float(r_val), 4),
                    "p_value": round(float(p_val), 4),
                    "direction": "positive" if r_val >= 0 else "negative",
                    "strength": strength,
                    "significant_005": bool(p_val < 0.05),
                }
            )
    corr_pairs.sort(key=lambda d: abs(d["r"]), reverse=True)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols_total": int(df.shape[1]),
        "n_features": len(FEATURE_COLUMNS),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
        "total_missing": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "descriptive_stats": desc.round(4).to_dict(orient="index"),
        "outliers_iqr": outlier_summary,
        "correlation_matrix": corr_matrix.round(4).to_dict(),
        "top_correlations": corr_pairs,
    }


def preprocess_features(
    df: pd.DataFrame,
    fit: bool = True,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """
    Select the eight lifestyle features, apply median imputation only if missing values exist,
    and standardise via StandardScaler (zero mean, unit variance).
    """
    X_df = df[FEATURE_COLUMNS].copy()

    # Defensive missing-value handling (no-op on clean data, prevents failures on new records)
    if X_df.isnull().any().any():
        imputer = SimpleImputer(strategy="median")
        X_df = pd.DataFrame(
            imputer.fit_transform(X_df),
            columns=FEATURE_COLUMNS,
            index=X_df.index,
        )

    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_df.values.astype(float))
    else:
        if scaler is None:
            raise ValueError("A fitted StandardScaler must be supplied when fit=False.")
        X_scaled = scaler.transform(X_df.values.astype(float))

    return X_scaled, scaler, X_df


def save_scaler(scaler: StandardScaler, path: Path = SCALER_PATH) -> Path:
    """Persist fitted StandardScaler to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    return path


def load_scaler(path: Path = SCALER_PATH) -> StandardScaler:
    """Load persisted StandardScaler from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Fitted scaler not found at {path}")
    return joblib.load(path)


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Dict[str, Path]:
    """Generate publication-quality EDA visualisations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

    X = df[FEATURE_COLUMNS]
    paths: Dict[str, Path] = {}

    # 1. Correlation Heatmap (Seaborn)
    corr = X.corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5,
        center=0.0,
        square=True,
        linewidths=0.8,
        linecolor="#EAECEF",
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation Coefficient (r)"},
        annot_kws={"size": 10, "weight": "medium"},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Heatmap of HidupSihat Malaysia Customer Lifestyle Features (n = 500)",
        fontsize=12.5,
        fontweight="bold",
        pad=16,
    )
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    heatmap_path = figures_dir / "fig01_correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["correlation_heatmap"] = heatmap_path

    # 2. Feature Distributions (Histograms + KDE)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=300)
    palette = ["#0F766E", "#0284C7", "#2563EB", "#7C3AED", "#D97706", "#DC2626", "#059669", "#4F46E5"]
    for idx, (col, color) in enumerate(zip(FEATURE_COLUMNS, palette)):
        ax = axes[idx // 4, idx % 4]
        sns.histplot(X[col], kde=True, color=color, alpha=0.65, edgecolor="white", bins=18, ax=ax)
        mean_val = X[col].mean()
        med_val = X[col].median()
        ax.axvline(mean_val, color="#111827", linestyle="--", linewidth=1.3, label=f"Mean: {mean_val:.1f}")
        ax.axvline(med_val, color="#DC2626", linestyle=":", linewidth=1.3, label=f"Median: {med_val:.1f}")
        ax.set_title(FEATURE_METADATA[col]["label"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8, frameon=True, loc="upper right")
    fig.suptitle(
        "Distribution of the Eight Customer Lifestyle Features (HidupSihat Malaysia, n = 500)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    dist_path = figures_dir / "fig02_feature_distributions.png"
    fig.savefig(dist_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["feature_distributions"] = dist_path

    # 3. Standardised Boxplots for Outlier Inspection
    X_scaled, _, _ = preprocess_features(df, fit=True)
    scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS)
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    sns.boxplot(
        data=scaled_df,
        palette="crest",
        width=0.55,
        flierprops={"marker": "o", "markerfacecolor": "#DC2626", "markersize": 5.5, "alpha": 0.85},
        ax=ax,
    )
    ax.axhline(0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(
        "Standardised Feature Distributions (z-scores) and IQR Outlier Check",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Standardised Value (z-score)")
    ax.set_xlabel("Lifestyle Feature")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    box_path = figures_dir / "fig03_outlier_boxplots.png"
    fig.savefig(box_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["outlier_boxplots"] = box_path

    # 4. Top Three Statistically Significant Relationships Scatter + Trendlines
    top_pairs = [
        ("Workout_Freq", "Stress_Level", "Workout Frequency (days/week)", "Stress Level (1–10)", "#DC2626"),
        ("BMI", "Workout_Freq", "BMI (kg/m²)", "Workout Frequency (days/week)", "#0F766E"),
        ("BMI", "Avg_Steps", "BMI (kg/m²)", "Average Daily Steps", "#2563EB"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    for ax, (xcol, ycol, xlabel, ylabel, color) in zip(axes, top_pairs):
        r_val, p_val = pearsonr(X[xcol], X[ycol])
        sns.regplot(
            x=X[xcol],
            y=X[ycol],
            scatter_kws={"alpha": 0.45, "s": 28, "color": color},
            line_kws={"color": "#111827", "linewidth": 2.0},
            x_jitter=0.15 if xcol == "Workout_Freq" else 0.0,
            y_jitter=0.15 if ycol in ("Workout_Freq", "Stress_Level") else 0.0,
            ax=ax,
        )
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{xcol} vs {ycol}\n(r = {r_val:+.3f}, p = {p_val:.4f})", fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Three Statistically Significant (Weak) Linear Relationships in the Customer Dataset",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    rel_path = figures_dir / "fig04_top_relationships.png"
    fig.savefig(rel_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["top_relationships"] = rel_path

    return paths


def run_preprocessing_pipeline() -> Dict[str, Any]:
    """Execute full data inspection, scaling, persistence, and EDA figure export."""
    ensure_directories()
    df = load_dataset()
    summary = inspect_dataset(df)

    X_scaled, scaler, _ = preprocess_features(df, fit=True)
    scaler_path = save_scaler(scaler)
    fig_paths = generate_eda_figures(df)

    # Save descriptive stats CSV and EDA JSON
    desc_df = pd.DataFrame.from_dict(summary["descriptive_stats"], orient="index")
    desc_df.index.name = "Feature"
    desc_df.to_csv(METRICS_DIR / "eda_descriptive_statistics.csv")

    corr_df = pd.DataFrame(summary["correlation_matrix"])
    corr_df.to_csv(METRICS_DIR / "eda_correlation_matrix.csv")

    top_corr_df = pd.DataFrame(summary["top_correlations"])
    top_corr_df.to_csv(METRICS_DIR / "eda_pairwise_correlations.csv", index=False)

    with open(METRICS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "summary": summary,
        "scaler_path": str(scaler_path),
        "figures": {k: str(v) for k, v in fig_paths.items()},
        "X_scaled_shape": list(X_scaled.shape),
    }


if __name__ == "__main__":
    res = run_preprocessing_pipeline()
    print("EDA and preprocessing completed successfully.")
    print(f"Dataset shape: {res['summary']['n_rows']} rows x {res['summary']['n_cols_total']} cols")
    print(f"Missing values: {res['summary']['total_missing']}, Duplicates: {res['summary']['duplicate_rows']}")
    print(f"Scaled feature matrix shape: {res['X_scaled_shape']}")
    print(f"Saved scaler: {res['scaler_path']}")
    for name, path in res["figures"].items():
        print(f"Generated figure [{name}]: {path}")
