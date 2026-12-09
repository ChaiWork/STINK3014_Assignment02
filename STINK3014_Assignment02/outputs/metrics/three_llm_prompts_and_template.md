# Three-LLM Cluster Interpretation Protocol (ChatGPT, Google Gemini, DeepSeek)

> **Academic Integrity Notice:** External commercial LLM APIs (ChatGPT, Google Gemini, DeepSeek) are not invoked programmatically from this offline Python environment. Therefore, no external AI responses are fabricated. Instead, this file provides the **exact, identical, data-grounded prompts** to paste verbatim into all three LLMs, alongside structured comparison tables and our statistically derived baseline interpretations.

---

## Part A: Identical Prompt for K-Means Clustering (K = 6)

Paste the following prompt verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**:

```text
You are a senior wellness analytics strategist advising HidupSihat Malaysia (a mid-size fitness, gym, online coaching, and nutrition company).

Below are the ACTUAL cluster centroid profiles (in original feature units) derived from 500 members across eight lifestyle features (Age 20–60, BMI, Workout_Freq days/week, Avg_Steps/day, Monthly_Spend in RM, Stress_Level 1–10, Sleep_Hours/night, Diet_Quality 1–10). Population means: Age=40.44, BMI=26.19, Workout_Freq=2.94, Avg_Steps=7,565, Monthly_Spend=RM 151.39, Stress_Level=4.93, Sleep_Hours=6.57, Diet_Quality=5.05.

| Cluster | Age | BMI | Workout_Freq | Avg_Steps | Monthly_Spend | Stress_Level | Sleep_Hours | Diet_Quality | Count | Percentage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 47.03 | 29.14 | 4.38 | 8701.15 | 155.83 | 3.17 | 6.19 | 6.1 | 99.0 | 19.8 |
| 1.0 | 34.77 | 27.34 | 3.63 | 6681.74 | 103.09 | 7.35 | 5.83 | 3.94 | 65.0 | 13.0 |
| 2.0 | 46.12 | 25.79 | 1.73 | 9693.35 | 164.05 | 7.21 | 6.89 | 4.11 | 82.0 | 16.4 |
| 3.0 | 50.1 | 24.44 | 1.51 | 4654.45 | 161.46 | 5.12 | 6.66 | 5.48 | 83.0 | 16.6 |
| 4.0 | 34.88 | 24.4 | 3.57 | 7273.65 | 140.04 | 2.7 | 6.8 | 2.22 | 77.0 | 15.4 |
| 5.0 | 28.47 | 25.64 | 2.76 | 7929.38 | 169.5 | 4.77 | 6.93 | 7.45 | 94.0 | 18.8 |

For EACH cluster (0 to 5), please provide:
1. A concise, descriptive segment label (3–6 words).
2. Interpretation of its distinguishing lifestyle characteristics based strictly on the numbers above.
3. Recommended fitness, nutrition, or wellness programme(s) tailored to the segment.
4. One concrete targeted marketing strategy for HidupSihat Malaysia.

```

### K-Means Three-LLM Comparison Table (Insert Verbatim Responses)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Final Adopted Interpretation |
| --- | --- | --- | --- | --- | --- |
| Cluster 0 | Mature Active Weight-Management Regulars | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Mature Active Weight-Management Regulars — Older members (mean age 47.0) with the highest average BMI (29.14) and highest workout frequency (4.38 days/week), paired with high daily steps (8,701), low stress (3.17), solid diet quality (6.10), and slightly shorter sleep (6.19 hrs). |
| Cluster 1 | Stressed & Sleep-Deprived Budget Exercisers | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Stressed & Sleep-Deprived Budget Exercisers — Younger-to-mid adults (mean age 34.8) with elevated BMI (27.34), highest stress (7.35), shortest sleep (5.83 hrs), lowest monthly spending (RM 103.09), and below-average diet (3.94), yet maintaining active workouts (3.63 days/week). |
| Cluster 2 | High-Stress Active Walkers (Low Gym Engagement) | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | High-Stress Active Walkers (Low Gym Engagement) — Mid-to-older adults (mean age 46.1) logging the highest daily step counts (9,693) and above-average spending (RM 164.05), but very low structured workouts (1.73 days/week), high stress (7.21), and below-average diet quality (4.11). |
| Cluster 3 | Older Sedentary Casual Spenders | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Older Sedentary Casual Spenders — Oldest segment (mean age 50.1) with healthy BMI (24.44) and above-average monthly spend (RM 161.46), but the lowest daily steps (4,654) and lowest workout frequency (1.51 days/week), with moderate stress (5.12), sleep (6.66 hrs), and diet (5.48). |
| Cluster 4 | Low-Stress Active Poor-Diet Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Low-Stress Active Poor-Diet Members — Younger-to-mid adults (mean age 34.9) with the lowest BMI (24.40) and lowest stress (2.70), regular workouts (3.57 days/week), and good sleep (6.80 hrs), but the poorest diet quality in the cohort (2.22/10). |
| Cluster 5 | Young Nutrition-Conscious Premium Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Young Nutrition-Conscious Premium Members — Youngest segment (mean age 28.5) with the highest diet quality (7.45/10), highest monthly spend (RM 169.50), longest sleep (6.93 hrs), solid daily steps (7,929), and moderate workout frequency (2.76 days/week). |

---

## Part B: Identical Prompt for Best KSOM Model (Exp 3: 8×8 Grid, η = 0.10, Epochs = 100, K = 6)

Paste the following prompt verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**:

```text
You are a senior wellness analytics strategist advising HidupSihat Malaysia (a mid-size fitness, gym, online coaching, and nutrition company).

Below are the ACTUAL cluster centroid profiles (in original feature units) derived from 500 members across eight lifestyle features (Age 20–60, BMI, Workout_Freq days/week, Avg_Steps/day, Monthly_Spend in RM, Stress_Level 1–10, Sleep_Hours/night, Diet_Quality 1–10). Population means: Age=40.44, BMI=26.19, Workout_Freq=2.94, Avg_Steps=7,565, Monthly_Spend=RM 151.39, Stress_Level=4.93, Sleep_Hours=6.57, Diet_Quality=5.05.

| Cluster | Age | BMI | Workout_Freq | Avg_Steps | Monthly_Spend | Stress_Level | Sleep_Hours | Diet_Quality | Count | Percentage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 41.28 | 26.03 | 1.16 | 9710.75 | 156.45 | 6.86 | 6.2 | 4.04 | 69.0 | 13.8 |
| 1.0 | 32.61 | 24.23 | 3.45 | 6365.0 | 125.0 | 4.18 | 6.29 | 2.48 | 82.0 | 16.4 |
| 2.0 | 46.79 | 29.27 | 4.53 | 8655.89 | 155.54 | 3.37 | 6.09 | 5.21 | 97.0 | 19.4 |
| 3.0 | 27.41 | 26.6 | 2.93 | 8490.31 | 168.87 | 4.8 | 6.71 | 7.06 | 85.0 | 17.0 |
| 4.0 | 47.81 | 24.96 | 1.85 | 5046.55 | 174.5 | 5.65 | 6.65 | 5.69 | 107.0 | 21.4 |
| 5.0 | 45.18 | 25.67 | 3.7 | 8151.4 | 108.98 | 5.13 | 7.8 | 5.45 | 60.0 | 12.0 |

For EACH cluster (0 to 5), please provide:
1. A concise, descriptive segment label (3–6 words).
2. Interpretation of its distinguishing lifestyle characteristics based strictly on the numbers above.
3. Recommended fitness, nutrition, or wellness programme(s) tailored to the segment.
4. One concrete targeted marketing strategy for HidupSihat Malaysia.

```

### KSOM Three-LLM Comparison Table (Insert Verbatim Responses)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Final Adopted Interpretation |
| --- | --- | --- | --- | --- | --- |
| KSOM Cluster 0 | High-Stress Active Walkers (Low Gym Engagement) | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | High-Stress Active Walkers (Low Gym Engagement) — Stress Management and Guided Gym Transition Programme |
| KSOM Cluster 1 | Young Active Poor-Diet Budget Exercisers | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Young Active Poor-Diet Budget Exercisers — Nutrition and Healthy Eating Coaching Programme |
| KSOM Cluster 2 | Mature Weight-Management Gym Regulars | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Mature Weight-Management Gym Regulars — Weight Management, Metabolic Recovery & Guided Exercise Programme |
| KSOM Cluster 3 | Young Nutrition-Conscious Premium Wellness Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Young Nutrition-Conscious Premium Wellness Members — Premium Performance & Personal Training Programme |
| KSOM Cluster 4 | Mature Sedentary High-Spending Casual Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Mature Sedentary High-Spending Casual Members — Beginner Low-Impact Activity & Retention Onboarding Programme |
| KSOM Cluster 5 | Well-Rested Active Budget Performers | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Well-Rested Active Budget Performers — Balanced Lifestyle Maintenance & Value Digital Coaching Programme |

---

## Selection Criteria for Final Adopted Interpretations

When synthesising responses across ChatGPT, Google Gemini, and DeepSeek, adopt the final label and recommendations using four objective criteria:
1. **Empirical Fidelity:** Every claim in the label must match the cluster's statistically largest z-score deviations from the 500-member dataset mean.
2. **Cross-Model Consensus:** Prioritise themes consistently identified by at least two of the three LLMs.
3. **Domain Actionability:** Prefer labels and programmes that map directly to HidupSihat Malaysia's service lines (gyms, online coaching, nutrition programmes).
4. **Non-Stereotyping & Individualisation:** Reject stigmatising language (e.g., for high-BMI members) and preserve individual-level modifier rules in the deployed recommender.
