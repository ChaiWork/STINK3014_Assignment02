"""
Inference & New Customer Classification Module for STINK3014 Assignment 2
HidupSihat Malaysia – Best Trained KSOM Deployment Engine.

Loads the persisted StandardScaler and Best KSOM bundle (without retraining),
validates inputs, identifies each customer's BMU, maps to the learned KSOM cluster,
and generates personalised wellness programme recommendations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cluster_interpretation import KSOM_CLUSTER_METADATA, recommend_programmes
from src.data_preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    FIGURES_DIR,
    METRICS_DIR,
    SCALER_PATH,
    ensure_directories,
    load_scaler,
)
from src.som_model import SOM_BUNDLE_PATH

# Exact FOUR new customer records specified in Assignment 2 PDF (Page 3, Task 3d)
ASSIGNMENT_NEW_CUSTOMERS: List[Dict[str, Any]] = [
    {
        "Customer": "A",
        "Age": 50.0,
        "BMI": 28.0,
        "Workout_Freq": 6.0,
        "Avg_Steps": 6638.0,
        "Monthly_Spend": 60.0,
        "Stress_Level": 3.0,
        "Sleep_Hours": 7.9,
        "Diet_Quality": 5.0,
    },
    {
        "Customer": "B",
        "Age": 28.0,
        "BMI": 34.1,
        "Workout_Freq": 7.0,
        "Avg_Steps": 2000.0,
        "Monthly_Spend": 87.0,
        "Stress_Level": 3.0,
        "Sleep_Hours": 7.0,
        "Diet_Quality": 6.0,
    },
    {
        "Customer": "C",
        "Age": 44.0,
        "BMI": 23.0,
        "Workout_Freq": 5.0,
        "Avg_Steps": 8000.0,
        "Monthly_Spend": 300.0,
        "Stress_Level": 5.0,
        "Sleep_Hours": 8.0,
        "Diet_Quality": 3.0,
    },
    {
        "Customer": "D",
        "Age": 25.0,
        "BMI": 21.0,
        "Workout_Freq": 8.0,
        "Avg_Steps": 10000.0,
        "Monthly_Spend": 200.0,
        "Stress_Level": 7.0,
        "Sleep_Hours": 6.0,
        "Diet_Quality": 4.0,
    },
]


def load_inference_artifacts(
    scaler_path: Path = SCALER_PATH,
    som_bundle_path: Path = SOM_BUNDLE_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load persisted fitted StandardScaler and trained KSOM bundle."""
    scaler = load_scaler(scaler_path)
    if not som_bundle_path.exists():
        raise FileNotFoundError(f"Trained KSOM bundle not found at {som_bundle_path}")
    bundle = joblib.load(som_bundle_path)
    return scaler, bundle


def validate_customer_input(customer: Dict[str, Any]) -> Tuple[Dict[str, float], List[str]]:
    """
    Validate all eight required numeric features.
    Raises ValueError for missing/non-numeric/out-of-domain inputs.
    Returns cleaned float dict and a list of out-of-training-distribution warnings.
    """
    cleaned: Dict[str, float] = {}
    warnings: List[str] = []

    for col in FEATURE_COLUMNS:
        if col not in customer or customer[col] is None:
            raise ValueError(f"Missing required feature: {col}")
        try:
            val = float(customer[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric, got {customer[col]!r}") from exc
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"Feature '{col}' cannot be NaN or infinite.")

        meta = FEATURE_METADATA[col]
        if val < meta["min_valid"] or val > meta["max_valid"]:
            raise ValueError(
                f"Feature '{col}' value {val} is outside valid domain "
                f"[{meta['min_valid']}, {meta['max_valid']}]."
            )

        t_lo, t_hi = meta["train_range"]
        if val < t_lo or val > t_hi:
            warnings.append(
                f"{col} = {val:g} lies outside the training range [{t_lo:g}, {t_hi:g}] "
                f"(extrapolated via fitted StandardScaler)."
            )
        cleaned[col] = val

    return cleaned, warnings


def predict_customer(
    customer: Dict[str, Any],
    scaler: Any = None,
    bundle: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Classify a single customer using the saved StandardScaler and Best KSOM model.
    Returns BMU coordinates, BMU distance, second BMU, KSOM cluster ID/label,
    validation warnings, feature z-scores, and personalised recommendations.
    """
    if scaler is None or bundle is None:
        scaler, bundle = load_inference_artifacts()

    cleaned, warnings = validate_customer_input(customer)
    x_raw = np.array([[cleaned[c] for c in FEATURE_COLUMNS]], dtype=float)
    x_scaled = scaler.transform(x_raw)[0]

    weights = bundle["weights"]  # shape (rows, cols, 8)
    grid_rows, grid_cols, _ = weights.shape
    neuron_cluster_grid = bundle["neuron_cluster_grid"]

    # Compute Euclidean distances to all 64 trained neuron weight vectors
    diff = weights - x_scaled.reshape(1, 1, -1)
    dists = np.linalg.norm(diff, axis=2)  # shape (rows, cols)
    flat_order = np.argsort(dists.ravel())

    bmu_idx = int(flat_order[0])
    second_idx = int(flat_order[1])
    bmu_row, bmu_col = divmod(bmu_idx, grid_cols)
    sec_row, sec_col = divmod(second_idx, grid_cols)

    bmu_dist = float(dists[bmu_row, bmu_col])
    second_dist = float(dists[sec_row, sec_col])
    cluster_id = int(neuron_cluster_grid[bmu_row, bmu_col])

    # Inverse-transformed BMU prototype vector for explainability
    bmu_proto_orig = scaler.inverse_transform(weights[bmu_row, bmu_col].reshape(1, -1))[0]
    bmu_prototype = {
        col: round(float(val), 2) for col, val in zip(FEATURE_COLUMNS, bmu_proto_orig)
    }

    rec_payload = recommend_programmes(cleaned, cluster_id)
    z_scores = {col: round(float(z), 3) for col, z in zip(FEATURE_COLUMNS, x_scaled)}

    return {
        "customer_id": customer.get("Customer", "New"),
        "input_features": cleaned,
        "z_scores": z_scores,
        "bmu_row": int(bmu_row),
        "bmu_col": int(bmu_col),
        "bmu_coords": f"({bmu_row}, {bmu_col})",
        "bmu_distance": round(bmu_dist, 4),
        "second_bmu_coords": f"({sec_row}, {sec_col})",
        "second_bmu_distance": round(second_dist, 4),
        "bmu_prototype_original_scale": bmu_prototype,
        "ksom_cluster": cluster_id,
        "cluster_name": rec_payload["cluster_name"],
        "cluster_summary": rec_payload["cluster_summary"],
        "marketing_focus": rec_payload["marketing_focus"],
        "recommendations": rec_payload["recommendations"],
        "out_of_range_warnings": warnings,
    }


def evaluate_assignment_new_customers() -> Tuple[pd.DataFrame, List[Dict[str, Any]], Path]:
    """Classify the exact four new customers {A, B, C, D}, save outputs, and plot on SOM grid."""
    ensure_directories()
    scaler, bundle = load_inference_artifacts()

    results: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []

    for rec in ASSIGNMENT_NEW_CUSTOMERS:
        pred = predict_customer(rec, scaler=scaler, bundle=bundle)
        results.append(pred)
        prog_str = "; ".join(r["programme"] for r in pred["recommendations"])
        rows.append(
            {
                "Customer": rec["Customer"],
                **{c: rec[c] for c in FEATURE_COLUMNS},
                "BMU_Coords": pred["bmu_coords"],
                "BMU_Distance": pred["bmu_distance"],
                "KSOM_Cluster": pred["ksom_cluster"],
                "Segment_Label": pred["cluster_name"],
                "Recommended_Programmes": prog_str,
                "Out_Of_Range_Notes": " | ".join(pred["out_of_range_warnings"]) if pred["out_of_range_warnings"] else "Within training bounds",
            }
        )

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(METRICS_DIR / "new_customers_predictions.csv", index=False)
    with open(METRICS_DIR / "new_customers_predictions.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Visualise the four new customers projected onto the trained 8x8 KSOM Cluster Map
    grid = bundle["neuron_cluster_grid"]
    chosen_k = bundle["chosen_k"]
    grid_rows, grid_cols = bundle["grid_shape"]

    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=300)
    cmap = plt.colormaps.get_cmap("tab10").resampled(chosen_k)
    im = ax.imshow(grid.T, cmap=cmap, vmin=-0.5, vmax=chosen_k - 0.5, origin="lower", alpha=0.82)

    for r in range(grid_rows):
        for c in range(grid_cols):
            ax.text(r, c, f"C{int(grid[r, c])}", ha="center", va="center",
                    fontsize=8, color="white", alpha=0.8, fontweight="bold")

    # Overlay Customers A, B, C, D with distinct high-contrast markers
    offsets = {"A": (0.0, 0.22), "B": (0.0, -0.22), "C": (0.0, 0.22), "D": (0.0, -0.22)}
    for pred in results:
        cid = pred["customer_id"]
        br, bc = pred["bmu_row"], pred["bmu_col"]
        ax.scatter(br, bc, s=260, marker="*", facecolor="#FACC15", edgecolor="#111827", linewidth=1.4, zorder=6)
        dx, dy = offsets.get(cid, (0.0, 0.22))
        ax.annotate(
            f"Customer {cid}\nBMU({br},{bc}) → C{pred['ksom_cluster']}",
            xy=(br, bc),
            xytext=(br + dx, bc + dy + (0.45 if bc < 6 else -0.65)),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FEF9C3", "ec": "#111827", "lw": 1.0},
            arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 1.1},
            zorder=7,
        )

    ax.set_xticks(range(grid_rows))
    ax.set_yticks(range(grid_cols))
    ax.set_xlabel("SOM Grid X")
    ax.set_ylabel("SOM Grid Y")
    ax.set_title("Projection of New Customers {A, B, C, D} onto Best KSOM Cluster Map", fontsize=12, fontweight="bold", pad=12)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, ticks=range(chosen_k))
    cbar.set_label("KSOM Cluster ID")
    plt.tight_layout()

    fig_path = FIGURES_DIR / "fig15_new_customers_som_mapping.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pred_df, results, fig_path


if __name__ == "__main__":
    df_res, full_res, fig_p = evaluate_assignment_new_customers()
    print("New customer classifications (Best KSOM):")
    for r in full_res:
        print(
            f"  Customer {r['customer_id']}: BMU={r['bmu_coords']} (d={r['bmu_distance']}) "
            f"-> KSOM Cluster {r['ksom_cluster']} ({r['cluster_name']})"
        )
        print(f"    Warnings: {r['out_of_range_warnings']}")
        print(f"    Programmes: {[p['programme'] for p in r['recommendations']]}")
    print(f"Saved figure: {fig_p}")
