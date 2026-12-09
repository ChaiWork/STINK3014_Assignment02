# HidupSihat AI – Lifestyle Intelligence (Standalone Deployment Bundle)

Self-contained Streamlit web application powered by the persisted **Best Trained Kohonen Self-Organising Map (`E3`: 8×8 grid, η = 0.10, 100 epochs, K = 6)** for **STINK3014 – Neural Networks (A261), Assignment #2**.

## Folder Contents

```text
deploy/
├── app.py                              # Main 5-page Streamlit application
├── components/                         # UI theme, cached loaders & Plotly visualisations
├── core/                               # Input validation, KSOM BMU prediction & recommender
├── assets/
│   ├── data/                           # STINK3014_Assignment02_Customer_Lifestyle.csv
│   ├── models/                         # standard_scaler.joblib & ksom_best_model.joblib
│   └── metrics/                        # Precomputed experimental CSV/JSON metrics
├── .streamlit/config.toml              # Theme & headless server configuration
├── requirements.txt                    # Lean runtime dependencies
└── README.md
```

---

## Run Locally

```bash
cd deploy
pip install -r requirements.txt
streamlit run app.py
```

---

## Deploy to Web via GitHub & Streamlit Community Cloud

1. **Create a GitHub repository** (e.g., `hidupsihatai-ksom`) and push the contents of this `deploy/` folder:
   ```bash
   cd deploy
   git init
   git add .
   git commit -m "Deploy HidupSihat AI KSOM prototype"
   git branch -M main
   git remote add origin https://github.com/<your-username>/hidupsihatai-ksom.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud:**
   - Sign in at [https://share.streamlit.io](https://share.streamlit.io) with GitHub.
   - Click **Create app** → **Deploy a public app from GitHub**.
   - Select your repository, branch `main`, and set **Main file path** to `app.py`.
   - Click **Deploy**.
3. Copy your live `https://*.streamlit.app` URL into Section 3.8 / Task 5(c) of your assignment submission.
