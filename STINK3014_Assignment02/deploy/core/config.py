"""
Self-contained feature metadata, paths, and cluster interpretation definitions
for HidupSihat AI – Lifestyle Intelligence (Standalone Deployment Bundle).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

DEPLOY_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = DEPLOY_ROOT / "assets"
DATA_PATH = ASSETS_DIR / "data" / "STINK3014_Assignment02_Customer_Lifestyle.csv"
MODELS_DIR = ASSETS_DIR / "models"
METRICS_DIR = ASSETS_DIR / "metrics"
SCALER_PATH = MODELS_DIR / "standard_scaler.joblib"
SOM_BUNDLE_PATH = MODELS_DIR / "ksom_best_model.joblib"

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
    "Age": {"label": "Age (years)", "unit": "years", "min_valid": 15.0, "max_valid": 90.0, "train_range": (20.0, 59.0)},
    "BMI": {"label": "BMI (kg/m²)", "unit": "kg/m²", "min_valid": 10.0, "max_valid": 60.0, "train_range": (11.7, 38.7)},
    "Workout_Freq": {"label": "Workout Frequency (days/wk)", "unit": "days/week", "min_valid": 0.0, "max_valid": 14.0, "train_range": (0.0, 6.0)},
    "Avg_Steps": {"label": "Average Daily Steps", "unit": "steps/day", "min_valid": 0.0, "max_valid": 40000.0, "train_range": (3001.0, 11984.0)},
    "Monthly_Spend": {"label": "Monthly Spend (RM)", "unit": "RM", "min_valid": 0.0, "max_valid": 2000.0, "train_range": (41.0, 259.0)},
    "Stress_Level": {"label": "Stress Level (1–10)", "unit": "score (1–10)", "min_valid": 1.0, "max_valid": 10.0, "train_range": (1.0, 9.0)},
    "Sleep_Hours": {"label": "Sleep Hours (hrs/night)", "unit": "hours/night", "min_valid": 1.0, "max_valid": 16.0, "train_range": (3.1, 10.0)},
    "Diet_Quality": {"label": "Diet Quality (1–10)", "unit": "score (1–10)", "min_valid": 1.0, "max_valid": 10.0, "train_range": (1.0, 9.0)},
}

KMEANS_CLUSTER_METADATA: Dict[int, Dict[str, Any]] = {
    0: {"name": "Mature Active Weight-Management Regulars", "short_name": "Mature Weight-Managers"},
    1: {"name": "Stressed & Sleep-Deprived Budget Exercisers", "short_name": "Stressed Budget Exercisers"},
    2: {"name": "High-Stress Active Walkers (Low Gym Engagement)", "short_name": "High-Stress Walkers"},
    3: {"name": "Older Sedentary Casual Spenders", "short_name": "Older Sedentary Spenders"},
    4: {"name": "Low-Stress Active Poor-Diet Members", "short_name": "Active Poor-Diet Members"},
    5: {"name": "Young Nutrition-Conscious Premium Members", "short_name": "Young Nutrition-Focused"},
}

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

ASSIGNMENT_NEW_CUSTOMERS: List[Dict[str, Any]] = [
    {"Customer": "A", "Age": 50.0, "BMI": 28.0, "Workout_Freq": 6.0, "Avg_Steps": 6638.0, "Monthly_Spend": 60.0, "Stress_Level": 3.0, "Sleep_Hours": 7.9, "Diet_Quality": 5.0},
    {"Customer": "B", "Age": 28.0, "BMI": 34.1, "Workout_Freq": 7.0, "Avg_Steps": 2000.0, "Monthly_Spend": 87.0, "Stress_Level": 3.0, "Sleep_Hours": 7.0, "Diet_Quality": 6.0},
    {"Customer": "C", "Age": 44.0, "BMI": 23.0, "Workout_Freq": 5.0, "Avg_Steps": 8000.0, "Monthly_Spend": 300.0, "Stress_Level": 5.0, "Sleep_Hours": 8.0, "Diet_Quality": 3.0},
    {"Customer": "D", "Age": 25.0, "BMI": 21.0, "Workout_Freq": 8.0, "Avg_Steps": 10000.0, "Monthly_Spend": 200.0, "Stress_Level": 7.0, "Sleep_Hours": 6.0, "Diet_Quality": 4.0},
]
