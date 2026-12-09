"""
Self-contained KSOM inference, input validation, and clinically guarded
programme recommendation engine for the standalone deploy/ bundle.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import joblib
import numpy as np

from core.config import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    KSOM_CLUSTER_METADATA,
    SCALER_PATH,
    SOM_BUNDLE_PATH,
)


def load_inference_artifacts() -> Tuple[Any, Dict[str, Any]]:
    """Load persisted fitted StandardScaler and trained Best KSOM bundle."""
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Fitted scaler not found at {SCALER_PATH}")
    if not SOM_BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Trained KSOM bundle not found at {SOM_BUNDLE_PATH}")
    return joblib.load(SCALER_PATH), joblib.load(SOM_BUNDLE_PATH)


def validate_customer_input(customer: Dict[str, Any]) -> Tuple[Dict[str, float], List[str]]:
    """Validate all eight numeric lifestyle features against domain and training ranges."""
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
                f"Feature '{col}' value {val} is outside valid domain [{meta['min_valid']}, {meta['max_valid']}]."
            )

        t_lo, t_hi = meta["train_range"]
        if val < t_lo or val > t_hi:
            warnings.append(
                f"{col} = {val:g} lies outside the training range [{t_lo:g}, {t_hi:g}] "
                f"(extrapolated via fitted StandardScaler)."
            )
        cleaned[col] = val

    return cleaned, warnings


def recommend_programmes(customer: Dict[str, float], ksom_cluster_id: int) -> Dict[str, Any]:
    """Combine segment-level KSOM strategy with individual clinical guardrails."""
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

    if cid == 2 and bmi < 25.0:
        add_rec(
            "High-Frequency Athletic Conditioning & Recovery Programme",
            "Primary (Individually Adapted from Cluster 2)",
            f"Mapped to KSOM Cluster 2 due to high workout frequency ({wf:.0f} days/wk), "
            f"but healthy BMI ({bmi:.1f} kg/m²) means weight loss is unnecessary.",
        )
    elif cid == 1 and diet >= 6.0:
        add_rec(
            "Structured Activity & Body-Composition Balance Programme",
            "Primary (Individually Adapted from Cluster 1)",
            f"Mapped to KSOM Cluster 1 ({meta['name']}), but individual diet quality ({diet:.1f}/10) "
            f"is already above cluster average (2.48); focus on body-composition balance.",
        )
    else:
        add_rec(
            meta["primary_programme"],
            "Primary (Segment-Matched)",
            f"Aligned with KSOM Cluster {cid} ({meta['name']}).",
        )

    if bmi >= 27.5:
        add_rec(
            "Weight Management and Guided Exercise Programme",
            "Individual Priority",
            f"Elevated BMI ({bmi:.1f} kg/m²) warrants structured body-composition support.",
        )
    elif bmi < 18.5:
        add_rec(
            "Healthy Weight Gain & Clinical Nutrition Consultation",
            "Individual Priority",
            f"Low BMI ({bmi:.1f} kg/m²) indicates underweight risk; prioritise strength & dietitian review.",
        )

    if stress >= 7.0 or sleep < 6.2:
        add_rec(
            "Stress Management and Sleep Improvement Programme",
            "Individual Priority",
            f"Elevated stress ({stress:.1f}/10) and/or short sleep ({sleep:.1f} hrs/night) require recovery focus.",
        )

    if diet <= 4.0:
        add_rec(
            "Nutrition and Healthy Eating Programme",
            "Individual Priority",
            f"Low diet quality score ({diet:.1f}/10) is a direct bottleneck to recovery and fitness outcomes.",
        )

    if wf <= 2.0 and steps < 6000:
        add_rec(
            "Beginner Fitness and Physical Activity Programme",
            "Individual Priority",
            f"Low workout frequency ({wf:.0f} days/wk) and low daily steps ({steps:,.0f}) require gradual onboarding.",
        )
    elif steps < 4000:
        add_rec(
            "Daily Non-Exercise Activity (NEAT) & Step-Goal Coaching",
            "Individual Priority",
            f"Very low daily step volume ({steps:,.0f} steps/day) indicates prolonged sedentary periods.",
        )

    if spend >= 200.0 and wf >= 4.0:
        add_rec(
            "Premium Personal Training Programme",
            "Value-Tier Opportunity",
            f"High monthly budget (RM {spend:.0f}) + strong commitment ({wf:.0f} days/wk) fits 1-on-1 coaching.",
        )
    elif spend >= 200.0 and wf < 4.0:
        add_rec(
            "VIP Concierge Wellness & Guided Accountability Programme",
            "Retention Priority",
            f"High monthly spend (RM {spend:.0f}) with lower gym usage benefits from proactive concierge check-ins.",
        )

    if len(recs) == 1:
        add_rec(
            "Balanced Lifestyle and Wellness Programme",
            "Maintenance Add-On",
            "Individual metrics are broadly balanced; focus on progressive overload and preventive wellness.",
        )

    return {
        "cluster_id": cid,
        "cluster_name": meta["name"],
        "cluster_summary": meta["summary"],
        "marketing_focus": meta["marketing_focus"],
        "recommendations": recs,
    }


def predict_customer(
    customer: Dict[str, Any],
    scaler: Any = None,
    bundle: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Predict BMU, KSOM cluster, and personalised programme recommendations."""
    if scaler is None or bundle is None:
        scaler, bundle = load_inference_artifacts()

    cleaned, warnings = validate_customer_input(customer)
    x_raw = np.array([[cleaned[c] for c in FEATURE_COLUMNS]], dtype=float)
    x_scaled = scaler.transform(x_raw)[0]

    weights = bundle["weights"]
    _, grid_cols, _ = weights.shape
    neuron_cluster_grid = bundle["neuron_cluster_grid"]

    dists = np.linalg.norm(weights - x_scaled.reshape(1, 1, -1), axis=2)
    flat_order = np.argsort(dists.ravel())

    bmu_row, bmu_col = divmod(int(flat_order[0]), grid_cols)
    sec_row, sec_col = divmod(int(flat_order[1]), grid_cols)
    cluster_id = int(neuron_cluster_grid[bmu_row, bmu_col])

    rec_payload = recommend_programmes(cleaned, cluster_id)
    z_scores = {col: round(float(z), 3) for col, z in zip(FEATURE_COLUMNS, x_scaled)}

    return {
        "customer_id": customer.get("Customer", "New"),
        "input_features": cleaned,
        "z_scores": z_scores,
        "bmu_row": int(bmu_row),
        "bmu_col": int(bmu_col),
        "bmu_coords": f"({bmu_row}, {bmu_col})",
        "bmu_distance": round(float(dists[bmu_row, bmu_col]), 4),
        "second_bmu_coords": f"({sec_row}, {sec_col})",
        "second_bmu_distance": round(float(dists[sec_row, sec_col]), 4),
        "ksom_cluster": cluster_id,
        "cluster_name": rec_payload["cluster_name"],
        "cluster_summary": rec_payload["cluster_summary"],
        "marketing_focus": rec_payload["marketing_focus"],
        "recommendations": rec_payload["recommendations"],
        "out_of_range_warnings": warnings,
    }
