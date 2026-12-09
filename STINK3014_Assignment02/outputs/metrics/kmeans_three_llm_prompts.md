# K-Means (K = 6) Three-LLM Interpretation Prompts (ChatGPT, Google Gemini, DeepSeek)

> **Academic Integrity Notice:** External commercial LLM APIs are not fabricated offline. Paste the exact prompt below verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**, then record their responses in the comparison table below.

## Verbatim Prompt (Auto-Generated from Actual K-Means Centroids)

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

## Three-LLM Comparison Framework (K-Means, K = 6)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Differences in Reasoning / Adopted Final Label |
| --- | --- | --- | --- | --- | --- |
| Cluster 0 | Mature Active Weight-Management Regulars | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Mature Active Weight-Management Regulars |
| Cluster 1 | Stressed & Sleep-Deprived Budget Exercisers | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Stressed & Sleep-Deprived Budget Exercisers |
| Cluster 2 | High-Stress Active Walkers (Low Gym Engagement) | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | High-Stress Active Walkers (Low Gym Engagement) |
| Cluster 3 | Older Sedentary Casual Spenders | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Older Sedentary Casual Spenders |
| Cluster 4 | Low-Stress Active Poor-Diet Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Low-Stress Active Poor-Diet Members |
| Cluster 5 | Young Nutrition-Conscious Premium Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Young Nutrition-Conscious Premium Members |
