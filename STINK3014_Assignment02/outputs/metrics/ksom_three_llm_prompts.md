# Best KSOM (E3: 8×8, η = 0.10, 100 Epochs, K = 6) Three-LLM Interpretation Prompts

> **Academic Integrity Notice:** External commercial LLM APIs are not fabricated offline. Paste the exact prompt below verbatim into **ChatGPT**, **Google Gemini**, and **DeepSeek**, then record their responses in the comparison table below.

## Verbatim Prompt (Auto-Generated from Actual KSOM Cluster Profiles)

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

## Three-LLM Comparison Framework (Best KSOM, K = 6)

| Cluster ID | Statistical Baseline Label | ChatGPT Interpretation | Google Gemini Interpretation | DeepSeek Interpretation | Recommended Programme & Reasoning Differences |
| --- | --- | --- | --- | --- | --- |
| KSOM Cluster 0 | High-Stress Active Walkers (Low Gym Engagement) | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Stress Management and Guided Gym Transition Programme |
| KSOM Cluster 1 | Young Active Poor-Diet Budget Exercisers | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Nutrition and Healthy Eating Coaching Programme |
| KSOM Cluster 2 | Mature Weight-Management Gym Regulars | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Weight Management, Metabolic Recovery & Guided Exercise Programme |
| KSOM Cluster 3 | Young Nutrition-Conscious Premium Wellness Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Premium Performance & Personal Training Programme |
| KSOM Cluster 4 | Mature Sedentary High-Spending Casual Members | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Beginner Low-Impact Activity & Retention Onboarding Programme |
| KSOM Cluster 5 | Well-Rested Active Budget Performers | *[Paste ChatGPT output]* | *[Paste Gemini output]* | *[Paste DeepSeek output]* | Balanced Lifestyle Maintenance & Value Digital Coaching Programme |
