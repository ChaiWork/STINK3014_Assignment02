# STINK3014 Neural Networks (A261) — Assignment 2

**Case Study:** HidupSihat Malaysia – Customer Lifestyle Segmentation  
**Models:** K-Means Clustering (`K = 6`) & Kohonen Self-Organising Map (`8×8` KSOM, `η = 0.10`, `100` epochs, `K = 6`)  
**Interactive Application:** *HidupSihat AI – Lifestyle Intelligence* (Streamlit + Plotly)

---

## Project Structure

```text
STINK3014_Assignment02/
├── data/
│   └── STINK3014_Assignment02_Customer_Lifestyle.csv   # Official 500-member, 8-feature dataset
├── notebooks/
│   ├── 01_Data_Exploration.ipynb                       # Executed EDA, outlier audit & correlation heatmap
│   ├── 02_KMeans_Clustering.ipynb                      # Executed Elbow/Kneedle/DBI validation & K=6 centroids
│   ├── 03_KSOM_Experiments.ipynb                       # Executed 7-config KSOM study, maps & {A,B,C,D} predictions
│   └── 04_Model_Comparison.ipynb                       # Executed K-Means vs KSOM metrics & contingency matrix
├── src/
│   ├── data_preprocessing.py                           # EDA, IQR outlier check, StandardScaler persistence
│   ├── kmeans_model.py                                 # K-Means K=2..10 evaluation, K=6 training & figures
│   ├── som_model.py                                    # MiniSom 8x8 controlled experiments, QE/TE, neuron clustering
│   ├── cluster_interpretation.py                       # Segment profiles, clinical guardrail recommender, 3-LLM prompts
│   ├── prediction.py                                   # Persisted KSOM inference engine & {A,B,C,D} evaluation
│   ├── generate_theory_diagrams.py                     # Part I theoretical diagrams (SOM, ART, Autoencoders)
│   ├── build_notebooks.py                              # Reproducible notebook builder
│   └── generate_report.py                              # Automated university-level DOCX report generator
├── app/
│   ├── app.py                                          # 5-page Streamlit GUI (HidupSihat AI)
│   └── components/
│       ├── theme.py                                    # Styling & cached model/metric loaders
│       └── charts.py                                   # Interactive Plotly charts (SOM map, U-Matrix, Radar, etc.)
├── outputs/
│   ├── figures/                                        # 18 high-resolution (300 DPI) academic figures
│   ├── metrics/                                        # All experimental CSVs, JSONs & 3-LLM prompt protocol
│   └── models/                                         # Persisted StandardScaler, K-Means & Best KSOM (.joblib)
├── report/
│   └── Assignment_Report.docx                          # Complete university-level assignment report
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Full Reproducible ML Pipeline (Optional — artefacts are already generated)

```bash
python -m src.data_preprocessing
python -m src.kmeans_model
python -m src.som_model
python -m src.cluster_interpretation
python -m src.prediction
python -m src.generate_theory_diagrams
python -m src.generate_report
```

### 3. Launch the Interactive GUI (*HidupSihat AI – Lifestyle Intelligence*)

```bash
streamlit run app/app.py
```

The application loads the persisted `outputs/models/standard_scaler.joblib` and `outputs/models/ksom_best_model.joblib` directly without retraining on startup.

---

## Key Verified Experimental Results

- **Dataset:** `500` members × `8` clustering features (`0` missing values, `0` duplicates). All pairwise linear correlations are weak (`|r| < 0.12`), with three statistically significant relationships (`Workout_Freq` vs `Stress_Level`: `r = -0.117, p = 0.009`; `BMI` vs `Workout_Freq`: `r = +0.115, p = 0.010`; `BMI` vs `Avg_Steps`: `r = +0.091, p = 0.042`).
- **K-Means (`K = 6`):** WCSS = `2770.94`, Kneedle peak = `0.1323`, Silhouette = `0.1028`, Davies-Bouldin = `2.0103`.
- **Best KSOM (`Exp 3`: `8×8` Grid, `σ = 3.0`, `η = 0.10`, `100` Epochs, PCA init, `K = 6`):**
  - Quantisation Error (`QE`) = `1.9397`
  - Topographic Error (`TE`) = `0.0240` (`97.6%` neighbourhood adjacency preservation)
  - Dead Neurons = `0 / 64`
  - Neuron-Space Silhouette = `0.2897`, Customer-Space Silhouette = `0.0775`, Customer Davies-Bouldin = `2.1260`
- **K-Means vs KSOM Alignment:** `ARI = 0.3761`, `NMI = 0.4040`, Hungarian 1-to-1 customer overlap = `305 / 500 (61.0%)` across 5 shared high-level archetypes; KSOM uniquely discovers Cluster 5 (*Well-Rested Active Budget Performers*, mean sleep `7.80` hrs).
- **New Customer Classifications (`{A, B, C, D}`):**
  - **Customer A:** `BMU (5, 4)` (`d = 1.616`) → **KSOM Cluster 5** (*Well-Rested Active Budget Performers*)
  - **Customer B:** `BMU (7, 3)` (`d = 3.423`) → **KSOM Cluster 1** (*Young Active Poor-Diet Budget Exercisers*) + Weight Management & NEAT Step-Goal guardrails
  - **Customer C:** `BMU (4, 1)` (`d = 2.381`) → **KSOM Cluster 2** (*Mature Weight-Management Gym Regulars*) + Athletic Conditioning (BMI 23.0), Nutrition & Premium PT guardrails
  - **Customer D:** `BMU (4, 0)` (`d = 2.904`) → **KSOM Cluster 2** (*Mature Weight-Management Gym Regulars*) + Athletic Conditioning (BMI 21.0), Stress/Sleep, Nutrition & Premium PT guardrails

---

## Web Deployment Instructions (GitHub + Streamlit Community Cloud)

1. Push this project folder to a public GitHub repository (make sure `outputs/models/*.joblib`, `outputs/metrics/*`, and `data/STINK3014_Assignment02_Customer_Lifestyle.csv` are committed).
2. Visit [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to:
   ```text
   app/app.py
   ```
4. Click **Deploy**. Streamlit Community Cloud automatically installs `requirements.txt` and serves **HidupSihat AI – Lifestyle Intelligence** at a public `https://*.streamlit.app` URL.
5. Copy the resulting public URL into Section 3.8 and the Cover Page of `report/Assignment_Report.docx`.

---

## Three-LLM Interpretation Note

External commercial LLM APIs (ChatGPT, Google Gemini, DeepSeek) are not fabricated offline. Identical, verbatim prompts containing the actual K-Means and KSOM cluster tables are ready in [`outputs/metrics/three_llm_prompts_and_template.md`](outputs/metrics/three_llm_prompts_and_template.md) for direct execution and insertion into Tables 8 and 12 of the report.
