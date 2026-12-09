# Final Consolidated Notebooks – HidupSihat Malaysia (STINK3014 Assignment #2)

This folder contains the **self-contained, independently executable** university-level Jupyter notebooks consolidating the complete Part II unsupervised learning workflow for **STINK3014 – Neural Networks (Semester A261, UUM)**.

## Folder Contents

- **`01_KMeans_Clustering.ipynb`**  
  Complete end-to-end K-Means clustering workflow implemented directly inside the notebook (zero `src/` imports): EDA, `StandardScaler` preprocessing, K-Means theory, `K = 2..10` validation (Elbow, Kneedle, Silhouette, DBI, CH), `K = 6` training & inverse-transformed centroids, PCA/heatmap/boxplots, LLM-assisted interpretation with deterministic statistical fallback, model evaluation, fair comparison against a K-SOM baseline, and Assignment Q&A.
- **`02_KSOM_Clustering.ipynb`**  
  Complete end-to-end Kohonen Self-Organising Map (K-SOM) workflow implemented directly inside the notebook (zero `src/` imports): EDA, `StandardScaler` preprocessing, K-SOM theory, 7 controlled learning-rate and epoch experiments (`E1–E7`), two-stage occupied-neuron codebook clustering (`K = 2..10`), U-Matrix, Component Planes, Hit Map, Cluster Map, LLM interpretation with deterministic fallback, fair comparison against K-Means, classification of unseen customers `{A, B, C, D}`, and Assignment Q&A.
- **`03_Part_II_Questions_and_Technical_Solutions.ipynb`**  
  Dedicated question-by-question Part II assignment notebook answering every task (`1a–1b`, `2a–2e`, `3a–3d`, `4a–4b`, `5a–5c`, `6a–6d`) from `STINK3014-A261-Assignment02.pdf`, with complete inline K-Means and KSOM Python execution, tables, and charts.
- **`model_comparison.csv`**  
  Reproducible side-by-side comparison metrics table generated automatically when either notebook executes.

---

## Installation

From the project root (`STINK3014_Assignment02/`):

```bash
pip install -r requirements.txt
```

Core dependencies: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `minisom`, `jupyter`, `nbformat`.

---

## Dataset Location

Both notebooks resolve the dataset using **relative paths** (working whether launched from `final_notebook/` or the project root):

```text
../data/STINK3014_Assignment02_Customer_Lifestyle.csv
```

---

## How to Run

1. Open either `final_notebook/01_KMeans_Clustering.ipynb` or `final_notebook/02_KSOM_Clustering.ipynb` in JupyterLab, VS Code, or Jupyter Notebook.
2. Select **Restart Kernel and Run All Cells**.
3. Neither notebook requires running the other first, and neither depends on any external `src/` script.

---

## Optional LLM Integration

Section 9 in both notebooks supports optional external LLM interpretation via environment variables (never hardcoded, and only aggregated anonymised cluster statistics are sent):

```powershell
# Optional (PowerShell)
$env:OPENAI_API_KEY="your-api-key-here"
```

If `OPENAI_API_KEY` is not set or network access is unavailable, both notebooks automatically use the built-in **deterministic statistical interpretation fallback** without error.

---

## Expected Outputs

- Inline rendered tables and high-resolution visualisations inside both executed `.ipynb` files.
- Updated `final_notebook/model_comparison.csv` containing actual computed metrics for both K-Means and K-SOM (`K = 6`).
