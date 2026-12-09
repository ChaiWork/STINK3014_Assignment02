"""
Construct four comprehensive, university-level academic Jupyter notebooks
covering every requirement of STINK3014 Assignment #2 – Part II (Questions 1 to 6):
  - notebooks/01_Data_Familiarisation.ipynb
  - notebooks/02_KMeans_Clustering.ipynb
  - notebooks/03_KSOM_Clustering.ipynb
  - notebooks/04_Model_Comparison_and_Analysis.ipynb
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def make_notebook(cells: List[Tuple[str, str]], out_path: Path) -> Path:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    for ctype, src in cells:
        if ctype == "md":
            nb.cells.append(new_markdown_cell(src))
        else:
            nb.cells.append(new_code_cell(src))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    return out_path


def build_notebook_01() -> Path:
    cells: List[Tuple[str, str]] = [
        ("md", """# Notebook 01: Data Familiarisation & Exploratory Data Analysis
**Course:** STINK3014 – Neural Networks (Semester A261, Universiti Utara Malaysia)  
**Assignment:** Assignment #2 (10%) — Part II, Question 1 (a) and (b)  
**Case Study:** HidupSihat Malaysia – Customer Lifestyle Segmentation (`n = 500`, 8 lifestyle features)

---

## 1.1 Introduction & Conceptual Background

**Purpose of Customer Lifestyle Segmentation:**  
HidupSihat Malaysia operates gyms, online coaching, and nutrition programmes. To design personalised membership packages, targeted marketing campaigns, and adaptive wellness recommendations, management must understand how members actually behave across physical activity, spending, stress, sleep, and nutrition—not merely who they are demographically.

**Why Traditional Demographic Segmentation Is Insufficient:**  
Grouping customers solely by age, gender, or postcode assumes that demographically similar individuals share identical fitness needs. In practice, two 35-year-old members in the same city can have completely different lifestyles—one may train five days a week with poor diet quality, while another may be sedentary with high stress and high monthly spending.

**Why Unsupervised Learning Is Appropriate (Clustering vs. Classification):**  
- **Classification (Supervised Learning)** requires pre-labelled training targets (e.g., known churn/non-churn labels) and learns a mapping $f(x) \\to y$.  
- **Clustering (Unsupervised Learning)** discovers natural, data-driven groupings directly from unlabelled feature vectors $x \\in \\mathbb{R}^8$ without predefined categories. Because HidupSihat Malaysia does not have pre-existing behavioural segment labels, unsupervised clustering (K-Means and Kohonen Self-Organising Maps) is the appropriate paradigm."""),

        ("md", "## 1.2 Load and Inspect the Dataset"),
        ("code", """import sys
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from IPython.display import display, Markdown

from src.data_preprocessing import FEATURE_COLUMNS, FEATURE_METADATA, load_dataset, inspect_dataset

sns.set_theme(style='whitegrid', context='notebook', font_scale=1.0)

df = load_dataset()
print(f'Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns')
print('Columns:', list(df.columns))
print('\\nData Types:')
display(df.dtypes.to_frame('Data Type'))

print('First 10 Records:')
display(df.head(10))

print('Last 5 Records:')
display(df.tail(5))"""),

        ("code", """# Data quality audit: missing values, duplicates, unique counts, and descriptive summary
quality_df = pd.DataFrame({
    'Missing_Values': df.isnull().sum(),
    'Unique_Values': df.nunique(),
    'Min': df.min(),
    'Max': df.max(),
})
print(f'Total Missing Values: {int(df.isnull().sum().sum())}')
print(f'Duplicate Rows (Full): {int(df.duplicated().sum())}')
print(f'Duplicate Feature Profiles (8 features): {int(df[FEATURE_COLUMNS].duplicated().sum())}')
display(quality_df)

print('\\nDescriptive Statistics (Eight Lifestyle Features):')
desc = df[FEATURE_COLUMNS].describe().T
desc['median'] = df[FEATURE_COLUMNS].median()
desc['skewness'] = df[FEATURE_COLUMNS].skew()
desc['kurtosis'] = df[FEATURE_COLUMNS].kurtosis()
display(desc.round(3))"""),

        ("md", """## 1.3 Question 1(a): Description and Relevance of All Eight Variables

| Feature | Description | Relevance to Lifestyle Segmentation |
|---|---|---|
| **Age** | Member age in years (observed 20–59) | Captures life-stage wellness goals, recovery capacity, and preference for low-impact vs. high-intensity programmes. |
| **BMI** | Body Mass Index in kg/m² (observed 11.7–38.7) | Primary anthropometric indicator distinguishing weight-management candidates from lean athletic or maintenance members. |
| **Workout_Freq** | Structured exercise days per week (observed 0–6) | Directly measures gym engagement and training discipline, separating casual members from committed regulars. |
| **Avg_Steps** | Average daily ambulatory step count (observed 3,001–11,984) | Captures non-exercise activity thermogenesis (NEAT) and everyday mobility outside structured gym visits. |
| **Monthly_Spend** | Monthly expenditure on fitness services in RM (observed RM 41–259) | Indicates commercial value, willingness to pay for premium tiers, and retention priority. |
| **Stress_Level** | Self-reported stress rating on a 1–10 scale (observed 1–9) | Identifies psychological strain driving demand for mindfulness, recovery, and stress-relief programmes. |
| **Sleep_Hours** | Average nightly sleep duration in hours (observed 3.1–10.0) | Core physiological recovery variable influencing metabolic health, injury risk, and energy levels. |
| **Diet_Quality** | Nutrition quality score on a 1–10 scale (observed 1–9) | Directly determines whether a member requires nutritional coaching or meal-planning interventions. |

Note: `ID` is strictly a record identifier and is excluded from all scaling and clustering steps."""),

        ("md", "## 1.4 Exploratory Data Analysis: Distributions, Outliers & Pairwise Relationships"),
        ("code", """# 1-8. Individual feature distribution histograms with KDE, mean, and median
fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), dpi=140)
palette = ['#0F766E', '#0284C7', '#2563EB', '#7C3AED', '#D97706', '#DC2626', '#059669', '#4F46E5']

for idx, (col, color) in enumerate(zip(FEATURE_COLUMNS, palette)):
    ax = axes[idx // 4, idx % 4]
    sns.histplot(df[col], kde=True, color=color, alpha=0.65, edgecolor='white', bins=18, ax=ax)
    ax.axvline(df[col].mean(), color='#111827', linestyle='--', lw=1.4, label=f'Mean: {df[col].mean():.1f}')
    ax.axvline(df[col].median(), color='#DC2626', linestyle=':', lw=1.4, label=f'Median: {df[col].median():.1f}')
    ax.set_title(f'{FEATURE_METADATA[col]["label"]} Distribution', fontsize=10.5, fontweight='bold')
    ax.set_xlabel(FEATURE_METADATA[col]['unit'])
    ax.set_ylabel('Member Count')
    ax.legend(fontsize=8)

fig.suptitle('Distributions of All Eight Customer Lifestyle Features (HidupSihat Malaysia, n = 500)',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()"""),

        ("code", """# 9. Boxplots for outlier detection (standardised z-scores + IQR audit table)
from sklearn.preprocessing import StandardScaler

X_std = pd.DataFrame(StandardScaler().fit_transform(df[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
fig, ax = plt.subplots(figsize=(12.5, 5.0), dpi=140)
sns.boxplot(data=X_std, palette='crest', width=0.55,
            flierprops={'marker': 'o', 'markerfacecolor': '#DC2626', 'markersize': 5.5}, ax=ax)
ax.axhline(0, color='#64748B', linestyle='--', lw=1.0)
ax.set_title('Standardised Feature Boxplots (z-scores) for Outlier Detection', fontsize=12, fontweight='bold')
ax.set_xlabel('Lifestyle Feature')
ax.set_ylabel('Standardised Value (z-score)')
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.show()

summary = inspect_dataset(df)
outlier_tbl = pd.DataFrame.from_dict(summary['outliers_iqr'], orient='index')
display(outlier_tbl[['q1', 'q3', 'lower_bound', 'upper_bound', 'outlier_count', 'outlier_values']])"""),

        ("code", """# 10. Pairplot of selected key lifestyle features
selected_cols = ['BMI', 'Workout_Freq', 'Avg_Steps', 'Monthly_Spend', 'Stress_Level']
g = sns.pairplot(df[selected_cols], diag_kind='kde', corner=True,
                 plot_kws={'alpha': 0.45, 's': 22, 'color': '#0F766E'},
                 diag_kws={'color': '#0284C7', 'fill': True})
g.fig.suptitle('Pairplot of Selected Lifestyle Features (BMI, Workout_Freq, Avg_Steps, Monthly_Spend, Stress_Level)',
               y=1.02, fontsize=11.5, fontweight='bold')
plt.show()"""),

        ("md", "## 1.5 Question 1(b): Correlation Heatmap & Three Empirical Behavioural Patterns"),
        ("code", """# Pearson correlation matrix and Seaborn heatmap
corr = df[FEATURE_COLUMNS].corr(method='pearson')

fig, ax = plt.subplots(figsize=(9.8, 7.8), dpi=150)
sns.heatmap(
    corr, annot=True, fmt='.3f', cmap='RdBu_r', vmin=-0.5, vmax=0.5, center=0.0,
    square=True, linewidths=0.8, linecolor='#E2E8F0',
    cbar_kws={'shrink': 0.82, 'label': 'Pearson Correlation Coefficient (r)'}, ax=ax
)
ax.set_title('Pearson Correlation Heatmap of HidupSihat Malaysia Customer Lifestyle Features (n = 500)',
             fontsize=12, fontweight='bold', pad=14)
plt.xticks(rotation=30, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

top_corr = pd.DataFrame(summary['top_correlations'])
print('Top 10 Pairwise Correlations Ranked by |r| with Two-Tailed p-values:')
display(top_corr.head(10))"""),

        ("md", """### Interpretation of Actual Correlations & Three Behavioural Patterns

A rigorous inspection of the Pearson correlation matrix reveals that **all pairwise linear correlations are weak (`|r| < 0.12`)**. Rather than fabricating strong correlations that do not exist, hypothesis testing ($\\alpha = 0.05$) identifies **three statistically significant weak behavioural patterns**:

1. **Pattern 1 — Exercise-Associated Stress Reduction (`Workout_Freq` vs. `Stress_Level`: `r = -0.117, p = 0.0090`):**  
   - **Relationship:** Statistically significant weak negative correlation.  
   - **Customer Insight:** Members who exercise more days per week report slightly lower stress levels, consistent with the psychological stress-buffering effect of regular physical activity.  
   - **Relevance to HidupSihat Malaysia:** Supports bundling stress-management and mindfulness offerings with beginner gym onboarding for high-stress, low-workout members.

2. **Pattern 2 — Weight-Management Motivation Among Higher-BMI Members (`BMI` vs. `Workout_Freq`: `r = +0.115, p = 0.0103`):**  
   - **Relationship:** Statistically significant weak positive correlation.  
   - **Customer Insight:** Contrary to the stereotype that higher-BMI members are sedentary, higher-BMI members in this gym dataset actually work out slightly more frequently—suggesting active, goal-driven weight-loss commitment.  
   - **Relevance to HidupSihat Malaysia:** Rather than treating high-BMI members as inactive beginners, HidupSihat should offer structured body-composition coaching, nutrition support, and recovery guidance.

3. **Pattern 3 — Complementary Daily Walking Among Higher-BMI Members (`BMI` vs. `Avg_Steps`: `r = +0.091, p = 0.0423`):**  
   - **Relationship:** Statistically significant very weak positive correlation.  
   - **Customer Insight:** Higher-BMI members also log slightly higher daily step counts, reinforcing that many overweight members combine gym workouts with daily walking. Meanwhile, `Monthly_Spend` has virtually zero linear correlation with `Workout_Freq` (`r = -0.049, p = 0.279`), indicating that high-paying members are not necessarily frequent exercisers.

---

## 1.6 Conclusion

The HidupSihat Malaysia dataset (`500 × 8` features) is clean (`0` missing values, `0` duplicates) with only six mild univariate IQR tail points retained as plausible lifestyle profiles. Because linear pairwise correlations are weak and six variables span broad uniform-like ranges (excess kurtosis `−1.08` to `−1.24`), simple univariate or demographic rules cannot segment members cleanly. Multivariate unsupervised clustering (**K-Means** and **KSOM**) on standardised features is therefore well-suited to uncover multi-attribute lifestyle archetypes."""),
    ]
    return make_notebook(cells, NOTEBOOKS_DIR / "01_Data_Familiarisation.ipynb")


def build_notebook_02() -> Path:
    cells: List[Tuple[str, str]] = [
        ("md", """# Notebook 02: K-Means Clustering Analysis
**Course:** STINK3014 – Neural Networks (Semester A261, Universiti Utara Malaysia)  
**Assignment:** Assignment #2 (10%) — Part II, Question 2 (a)–(e)  
**Objective:** Standardise the eight lifestyle features, identify the optimal number of clusters $K$ across $K = 2..10$, train the final K-Means model, inverse-transform centroids, interpret every segment, and prepare the Three-LLM evaluation protocol."""),

        ("md", """## 2.1 Data Preprocessing & Feature Standardisation

**Why Feature Scaling Is Essential:**  
K-Means minimises Euclidean distance between samples and centroids. Without scaling, `Avg_Steps` (range `3,001–11,984`) and `Monthly_Spend` (`41–259`) would completely dominate distance calculations over `Sleep_Hours` (`3.1–10.0`) and `Workout_Freq` (`0–6`). Applying `StandardScaler` ($z = (x - \\mu)/\\sigma$) gives all eight lifestyle features equal variance (`1.0`) while excluding `ID` from clustering."""),

        ("code", """import sys
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from IPython.display import display

from src.data_preprocessing import FEATURE_COLUMNS, METRICS_DIR, load_dataset, load_scaler, preprocess_features
from src.kmeans_model import evaluate_kmeans_range, train_final_kmeans, build_kmeans_profiles, DEFAULT_K
from src.cluster_interpretation import KMEANS_CLUSTER_METADATA, generate_three_llm_prompt_pack

sns.set_theme(style='whitegrid', context='notebook', font_scale=1.0)

df = load_dataset()
scaler = load_scaler()
X_scaled, scaler, X_df = preprocess_features(df, fit=False, scaler=scaler)

print('Standardised Matrix Shape:', X_scaled.shape)
display(pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS).agg(['mean', 'std', 'min', 'max']).T.round(4))"""),

        ("md", """## 2.2 Question 2(a)–(b): Elbow Method & Multi-Criteria Optimal $K$ Selection

**What Inertia (WCSS) Represents:**  
Within-Cluster Sum of Squares (WCSS / inertia) measures the sum of squared Euclidean distances from each customer to their assigned cluster centroid: $\\text{WCSS} = \\sum_{k=1}^{K} \\sum_{x_i \\in C_k} \\|x_i - \\mu_k\\|_2^2$. As $K$ increases, inertia always decreases monotonically because adding more centroids reduces average distance to the nearest centre. The **elbow point** identifies where marginal WCSS reduction diminishes sharply, supplemented here by **Kneedle perpendicular distance**, **Silhouette Score**, **Davies-Bouldin Index (DBI)**, and **Calinski-Harabasz Index (CH)**."""),

        ("code", """eval_df = evaluate_kmeans_range(X_scaled, k_min=2, k_max=10)
display(eval_df)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=140)
axes[0].plot(eval_df['K'], eval_df['WCSS'], marker='o', lw=2.2, color='#0F766E')
axes[0].axvline(DEFAULT_K, color='#DC2626', ls='--', lw=1.5, label=f'Selected K = {DEFAULT_K}')
axes[0].set_title('Elbow Curve (WCSS vs K)', fontweight='bold')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('WCSS (Inertia)')
axes[0].set_xticks(eval_df['K'])
axes[0].legend()

axes[1].plot(eval_df['K'], eval_df['Silhouette_Score'], marker='s', lw=2.2, color='#2563EB')
axes[1].axvline(DEFAULT_K, color='#DC2626', ls='--', lw=1.5)
axes[1].set_title('Silhouette Score vs K (Higher Better)', fontweight='bold')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_xticks(eval_df['K'])

axes[2].plot(eval_df['K'], eval_df['Davies_Bouldin_Index'], marker='^', lw=2.2, color='#D97706')
axes[2].axvline(DEFAULT_K, color='#DC2626', ls='--', lw=1.5)
axes[2].set_title('Davies-Bouldin Index vs K (Lower Better)', fontweight='bold')
axes[2].set_xlabel('Number of Clusters (K)')
axes[2].set_ylabel('Davies-Bouldin Index')
axes[2].set_xticks(eval_df['K'])

plt.suptitle(f'K-Means Multi-Criteria Validation (K = 2 to 10) — Optimal K = {DEFAULT_K}', fontsize=12.5, fontweight='bold', y=1.03)
plt.tight_layout()
plt.show()"""),

        ("md", """### Justification for Optimal $K = 6$

Rather than arbitrarily assuming $K = 3$ or $K = 4$, four convergent metrics support **$K = 6$**:
1. **Peak Kneedle Elbow Distance:** The perpendicular chord distance peaks strictly at $K = 6$ (`0.1323` vs. `0.1306` at $K=5$ and `0.1137` at $K=7$).
2. **Diminishing WCSS Drop:** Marginal WCSS reduction drops noticeably after $K = 6$ (from `5.13%` at $K=5\\to 6$ down to `4.19%` at $K=6\\to 7$ and `3.30%` at $K=7\\to 8$).
3. **Davies-Bouldin Elbow:** DBI improves steeply down to $K = 6$ (`2.854 → 2.010`) before flattening (`1.963` at $K=7$).
4. **Silhouette Rebound & Balanced Segments:** Silhouette rebounds at $K = 6$ (`0.1028` vs. `0.1003` at $K=5$) while yielding six balanced, business-actionable segments (`65` to `99` members each)."""),

        ("md", "## 2.3 Question 2(c)–(d): Train Final K-Means Model ($K = 6$) & Inverse-Transformed Centroids"),
        ("code", """model, labels = train_final_kmeans(X_scaled, n_clusters=DEFAULT_K)
centroids_df, z_df = build_kmeans_profiles(df, model, labels, scaler)

df_km = df.copy()
df_km['KMeans_Cluster'] = labels
df_km['Segment_Label'] = [KMEANS_CLUSTER_METADATA[c]['short_name'] for c in labels]

print('Inverse-Transformed K-Means Cluster Centroids (Original Feature Units):')
display(centroids_df)

print('\\nStandardised z-score Deviations from Population Mean:')
display(z_df)"""),

        ("md", "## 2.4 Visualising K-Means Clusters (PCA, Distribution, Heatmap, Radar & Feature Boxplots)"),
        ("code", """# 1. PCA 2D scatter + 2. Cluster distribution bar chart
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var_exp = pca.explained_variance_ratio_ * 100
palette = sns.color_palette('tab10', n_colors=DEFAULT_K)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=140, gridspec_kw={'width_ratios': [1.4, 1]})
for c in range(DEFAULT_K):
    mask = labels == c
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], s=34, alpha=0.75, color=palette[c],
                    label=f'C{c}: {KMEANS_CLUSTER_METADATA[c]["short_name"]} (n={mask.sum()})', edgecolors='white', lw=0.4)
axes[0].set_title('PCA 2D Projection of K-Means Clusters (K = 6)', fontweight='bold')
axes[0].set_xlabel(f'PC1 ({var_exp[0]:.1f}% variance)')
axes[0].set_ylabel(f'PC2 ({var_exp[1]:.1f}% variance)')
axes[0].legend(fontsize=8, loc='best')

bars = axes[1].bar([f'C{c}' for c in centroids_df['Cluster']], centroids_df['Count'], color=palette, edgecolor='#1E293B')
for bar, cnt, pct in zip(bars, centroids_df['Count'], centroids_df['Percentage']):
    axes[1].text(bar.get_x() + bar.get_width()/2, cnt + 2, f'{cnt}\\n({pct:.1f}%)', ha='center', fontsize=8.5, fontweight='bold')
axes[1].set_ylim(0, centroids_df['Count'].max() * 1.24)
axes[1].set_title('K-Means Cluster Size Distribution', fontweight='bold')
axes[1].set_xlabel('Cluster ID')
axes[1].set_ylabel('Number of Customers')
plt.tight_layout()
plt.show()"""),

        ("code", """# 3. Cluster centroid heatmap (z-scores annotated with original values)
z_mat = z_df.set_index('Cluster')[FEATURE_COLUMNS]
orig_mat = centroids_df.set_index('Cluster')[FEATURE_COLUMNS]
annot = pd.DataFrame(index=z_mat.index, columns=z_mat.columns, dtype=str)
for c in z_mat.index:
    for col in FEATURE_COLUMNS:
        v, zv = orig_mat.loc[c, col], z_mat.loc[c, col]
        annot.loc[c, col] = f'{v:,.0f}\\n({zv:+.2f}σ)' if col == 'Avg_Steps' else f'{v:.2f}\\n({zv:+.2f}σ)'

fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=140)
sns.heatmap(z_mat.astype(float), annot=annot.values, fmt='', cmap='RdYlGn', center=0, vmin=-1.4, vmax=1.4,
            linewidths=0.8, linecolor='white', cbar_kws={'label': 'z-score vs Population Mean'}, ax=ax)
ax.set_yticklabels([f'C{c}: {KMEANS_CLUSTER_METADATA[c]["short_name"]}' for c in z_mat.index], rotation=0)
ax.set_title('K-Means (K = 6) Centroid Profile Heatmap (Original Units & z-scores)', fontweight='bold', pad=12)
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.show()"""),

        ("code", """# 4. Radar chart of K-Means lifestyle profiles (z-scores)
angles = np.linspace(0, 2 * np.pi, len(FEATURE_COLUMNS), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7.5, 7.0), subplot_kw={'polar': True}, dpi=140)
for c in range(DEFAULT_K):
    vals = z_df.loc[z_df['Cluster'] == c, FEATURE_COLUMNS].iloc[0].tolist()
    vals += vals[:1]
    ax.plot(angles, vals, lw=2.0, color=palette[c], label=f'C{c}: {KMEANS_CLUSTER_METADATA[c]["short_name"]}')
    ax.fill(angles, vals, alpha=0.06, color=palette[c])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(FEATURE_COLUMNS, fontsize=9.5)
ax.set_title('K-Means (K = 6) Standardised Lifestyle Profile Radar Chart', fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.38, 1.12), fontsize=8.5)
plt.tight_layout()
plt.show()"""),

        ("code", """# 5. Feature comparison boxplots by cluster
fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), dpi=140)
for idx, col in enumerate(FEATURE_COLUMNS):
    ax = axes[idx // 4, idx % 4]
    sns.boxplot(data=df_km, x='KMeans_Cluster', y=col, hue='KMeans_Cluster', palette='tab10', legend=False, ax=ax)
    ax.set_title(f'{col} by K-Means Cluster', fontsize=10, fontweight='bold')
    ax.set_xlabel('Cluster')
fig.suptitle('Feature Comparison Boxplots Across K-Means Clusters (K = 6)', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()"""),

        ("md", "## 2.5 Question 2(e): Cluster Interpretation Table & Three-LLM Protocol"),
        ("code", """interp_rows = []
for _, r in centroids_df.iterrows():
    cid = int(r['Cluster'])
    interp_rows.append({
        'Cluster': f'C{cid}',
        'Size': f"{int(r['Count'])} ({r['Percentage']:.1f}%)",
        'Descriptive Label': KMEANS_CLUSTER_METADATA[cid]['name'],
        'Main Characteristics': (
            f"Age {r['Age']:.1f}, BMI {r['BMI']:.1f}, WF {r['Workout_Freq']:.2f}d/wk, "
            f"Steps {r['Avg_Steps']:,.0f}, Spend RM {r['Monthly_Spend']:.0f}, "
            f"Stress {r['Stress_Level']:.2f}, Sleep {r['Sleep_Hours']:.2f}h, Diet {r['Diet_Quality']:.2f}"
        ),
        'Behavioural Interpretation': KMEANS_CLUSTER_METADATA[cid]['summary'],
    })
display(pd.DataFrame(interp_rows))

# Ensure Three-LLM prompt file is generated from actual centroids
generate_three_llm_prompt_pack()
km_prompt_path = METRICS_DIR / 'kmeans_three_llm_prompts.md'
print(f'Saved K-Means Three-LLM Prompt Pack to: {km_prompt_path}')
print('Preview (first 25 lines):')
print('\\n'.join(km_prompt_path.read_text(encoding='utf-8').splitlines()[:25]))"""),

        ("md", """## 2.6 Conclusion

K-Means (`K = 6`) partitions the 500 HidupSihat Malaysia members into six balanced, interpretable segments (`WCSS = 2770.94`, `Silhouette = 0.1028`, `DBI = 2.0103`). Its strengths are computational speed, transparent centroid averages, and direct Euclidean variance minimisation. Its primary limitations are sensitivity to spherical/linear Voronoi boundaries and the absence of a 2D topological map showing continuous transitions between neighbouring customer profiles—motivating the Kohonen Self-Organising Map in Notebook 03."""),
    ]
    return make_notebook(cells, NOTEBOOKS_DIR / "02_KMeans_Clustering.ipynb")


def build_notebook_03() -> Path:
    cells: List[Tuple[str, str]] = [
        ("md", """# Notebook 03: Kohonen Self-Organising Map (KSOM) Clustering & New Customer Classification
**Course:** STINK3014 – Neural Networks (Semester A261, Universiti Utara Malaysia)  
**Assignment:** Assignment #2 (10%) — Part II, Question 3 (a)–(d)

---

## 3.1 KSOM Architecture & Mathematical Foundations

A **Kohonen Self-Organising Map (KSOM)** is an unsupervised competitive neural network that projects 8-dimensional customer lifestyle vectors $\\mathbf{x} \\in \\mathbb{R}^8$ onto a 2D discrete lattice of prototype neurons while preserving topological neighbourhood relationships:

- **Input Layer:** 8 standardised lifestyle features.
- **2D Kohonen Output Grid:** An $8 \\times 8$ rectangular lattice (`64` neurons), each storing an 8D weight vector $\\mathbf{w}_i \\in \\mathbb{R}^8$.
- **Best Matching Unit (BMU):** For input $\\mathbf{x}(t)$, the winning neuron $b$ minimises Euclidean distance: $b = \\arg\\min_i \\|\\mathbf{x}(t) - \\mathbf{w}_i(t)\\|_2$.
- **Gaussian Neighbourhood Function:** $h_{bi}(t) = \\exp\\left(-\\frac{\\|\\mathbf{r}_b - \\mathbf{r}_i\\|^2}{2\\sigma(t)^2}\\right)$, coupling nearby neurons so similar customers map to adjacent grid coordinates.
- **Competitive Weight Update Rule:** $\\mathbf{w}_i(t+1) = \\mathbf{w}_i(t) + \\eta(t) \\cdot h_{bi}(t) \\cdot [\\mathbf{x}(t) - \\mathbf{w}_i(t)]$.
- **Quantisation Error (QE):** Mean Euclidean distance from each customer to their BMU weight vector (lower = tighter prototype fit).
- **Topographic Error (TE):** Proportion of customers whose 1st and 2nd BMUs are **not** adjacent on the rectangular grid (lower = stronger topology preservation).

**Architecture Justification (`8×8` Grid, `σ₀ = 3.0`, PCA Initialisation, `seed = 42`):**  
For `n = 500` members, a larger `10×10` grid (`100` neurons) produced `3–10` dead neurons in preliminary checks. An `8×8` lattice (`64` neurons, ~`7.8` members/neuron) paired with PCA linear weight initialisation eliminates dead neurons (`0/64`) while preserving rich 2D resolution."""),

        ("md", "## 3.2 Question 3(b): Seven Controlled Learning-Rate & Epoch Experiments (QE & TE)"),
        ("code", """import sys
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from IPython.display import display

from src.data_preprocessing import FEATURE_COLUMNS, FEATURE_METADATA, METRICS_DIR, load_dataset, load_scaler, preprocess_features
from src.som_model import (
    SOM_GRID_ROWS, SOM_GRID_COLS, SOM_SIGMA, DEFAULT_SOM_K,
    run_som_experiments, cluster_som_neurons_range, build_ksom_profiles
)
from src.cluster_interpretation import KSOM_CLUSTER_METADATA, generate_three_llm_prompt_pack
from src.prediction import ASSIGNMENT_NEW_CUSTOMERS, load_inference_artifacts, predict_customer

sns.set_theme(style='whitegrid', context='notebook', font_scale=1.0)

df = load_dataset()
scaler = load_scaler()
X_scaled, scaler, _ = preprocess_features(df, fit=False, scaler=scaler)

# Run strictly controlled one-factor-at-a-time experiments:
# E1-E5 vary learning rate at fixed epochs=100; E3, E6, E7 vary epochs at fixed lr=0.10
exp_df, trained_models, best_exp_name = run_som_experiments(X_scaled)
print(f'Selected Best KSOM Configuration: {best_exp_name}')
display(exp_df[['Experiment', 'Learning_Rate', 'Epochs', 'QE', 'TE', 'Dead_Neurons', 'Composite_Score', 'Selected', 'Configuration_Note']])"""),

        ("code", """# Controlled Experiment Visualisations (6 panels: QE bar, TE bar, LR vs QE, LR vs TE, Epochs vs QE, Epochs vs TE)
fig, axes = plt.subplots(2, 3, figsize=(17, 9.2), dpi=140)
x_pos = np.arange(len(exp_df))
colors_sel = ['#0F766E' if s else '#64748B' for s in exp_df['Selected']]

# 1. QE comparison bar
axes[0, 0].bar(x_pos, exp_df['QE'], color=colors_sel, edgecolor='#1E293B')
axes[0, 0].set_xticks(x_pos)
axes[0, 0].set_xticklabels(exp_df['Experiment'])
axes[0, 0].set_ylim(exp_df['QE'].min() - 0.03, exp_df['QE'].max() + 0.03)
axes[0, 0].set_title('1. Quantisation Error (QE) Comparison', fontweight='bold')
axes[0, 0].set_ylabel('QE (Lower Better)')

# 2. TE comparison bar
axes[0, 1].bar(x_pos, exp_df['TE'], color=['#0284C7' if s else '#94A3B8' for s in exp_df['Selected']], edgecolor='#1E293B')
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(exp_df['Experiment'])
axes[0, 1].set_title('2. Topographic Error (TE) Comparison', fontweight='bold')
axes[0, 1].set_ylabel('TE (Lower Better)')

# 3 & 4. Learning rate vs QE and TE (fixed Epochs = 100: E1-E5)
lr_df = exp_df[exp_df['Epochs'] == 100].sort_values('Learning_Rate')
axes[0, 2].plot(lr_df['Learning_Rate'], lr_df['QE'], marker='o', lw=2.2, color='#0F766E')
axes[0, 2].set_title('3. Learning Rate vs QE (Epochs = 100)', fontweight='bold')
axes[0, 2].set_xlabel('Learning Rate (η)')
axes[0, 2].set_ylabel('QE')

axes[1, 0].plot(lr_df['Learning_Rate'], lr_df['TE'], marker='s', lw=2.2, color='#DC2626')
axes[1, 0].set_title('4. Learning Rate vs TE (Epochs = 100)', fontweight='bold')
axes[1, 0].set_xlabel('Learning Rate (η)')
axes[1, 0].set_ylabel('TE')

# 5 & 6. Epochs vs QE and TE (fixed LR = 0.10: E3, E6, E7)
ep_df = exp_df[exp_df['Learning_Rate'] == 0.10].sort_values('Epochs')
axes[1, 1].plot(ep_df['Epochs'], ep_df['QE'], marker='o', lw=2.2, color='#2563EB')
axes[1, 1].set_title('5. Epochs vs QE (Fixed η = 0.10)', fontweight='bold')
axes[1, 1].set_xlabel('Epochs')
axes[1, 1].set_ylabel('QE')

axes[1, 2].plot(ep_df['Epochs'], ep_df['TE'], marker='^', lw=2.2, color='#D97706')
axes[1, 2].set_title('6. Epochs vs TE (Fixed η = 0.10)', fontweight='bold')
axes[1, 2].set_xlabel('Epochs')
axes[1, 2].set_ylabel('TE')

fig.suptitle(f'Controlled KSOM Hyperparameter Study (8×8 Grid, σ = {SOM_SIGMA}, Seed = 42) — Best: {best_exp_name}',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()"""),

        ("md", """### Interpretation of Learning Rate & Epoch Experiments

- **Very Low / Low Learning Rate (`E1: η=0.01`, `E2: η=0.05`):** Slow prototype adaptation yields higher QE and dead neurons because weight updates are too small to pull boundary prototypes into populated data regions within 100 epochs.
- **Balanced Optimal Configuration (`E3: η=0.10, Epochs=100` — SELECTED):** Achieves the best joint trade-off (`QE = 1.9397`, `TE = 0.0240`, `0/64` dead neurons), preserving `97.6%` of topological adjacencies.
- **High Learning Rates (`E4: η=0.30`, `E5: η=0.50`):** Although `E4` marginally lowers QE (`1.9342`), its Topographic Error more than doubles (`0.0580`), and `E5` degrades both QE and TE. Selecting solely by lowest QE would sacrifice map topology.
- **Extended Epochs at Fixed `η=0.10` (`E6: 200`, `E7: 500`):** Longer training does not improve QE meaningfully and steadily worsens TE as fine-grained overfitting introduces minor topological folding."""),

        ("md", """## 3.3 Question 3(a): Two-Stage Neuron Weight Vector Clustering ($K = 2..10$)

**Clarifying Neurons vs. Customer Segments:**  
The `8×8` SOM grid has `64` micro-prototype neurons (all `64` are occupied in `E3`, `0` dead neurons). These `64` neurons are **not** 64 customer clusters. Instead, we cluster the occupied neuron codebook vectors using K-Means across $K = 2..10$, then map each customer's BMU to its neuron's cluster label."""),

        ("code", """best_som = trained_models[best_exp_name]
k_eval_df, clustering_store = cluster_som_neurons_range(best_som, X_scaled, k_min=2, k_max=10)
display(k_eval_df)

chosen_res = clustering_store[DEFAULT_SOM_K]
neuron_cluster_grid = chosen_res['neuron_cluster_grid']
som_labels = chosen_res['customer_labels']
profile_df, z_df = build_ksom_profiles(df, som_labels, DEFAULT_SOM_K)

print(f'Best KSOM ({best_exp_name}, K = {DEFAULT_SOM_K}) Customer Cluster Profiles (Original Units):')
display(profile_df)"""),

        ("md", "## 3.4 Comprehensive Best KSOM Visualisations (U-Matrix, Component Planes, Hit Map, PCA, Heatmap & Radar)"),
        ("code", """# 1. U-Matrix, 2. Hit Map, 3. KSOM Cluster Map
fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), dpi=140)
u_mat = best_som.distance_map()
hits = best_som.activation_response(X_scaled)
cmap_c = plt.colormaps.get_cmap('tab10').resampled(DEFAULT_SOM_K)

im0 = axes[0].imshow(u_mat.T, cmap='bone_r', origin='lower')
axes[0].set_title('SOM U-Matrix (Inter-Neuron Distance)', fontweight='bold')
axes[0].set_xlabel('Grid X'); axes[0].set_ylabel('Grid Y')
fig.colorbar(im0, ax=axes[0], shrink=0.8)

im1 = axes[1].imshow(hits.T, cmap='YlGnBu', origin='lower')
for r in range(SOM_GRID_ROWS):
    for c in range(SOM_GRID_COLS):
        cnt = int(hits[r, c])
        axes[1].text(r, c, str(cnt), ha='center', va='center', fontsize=8, fontweight='bold',
                     color='white' if cnt > hits.max()*0.55 else '#0F172A')
axes[1].set_title('SOM BMU Hit Map (0 Dead Neurons)', fontweight='bold')
axes[1].set_xlabel('Grid X'); axes[1].set_ylabel('Grid Y')
fig.colorbar(im1, ax=axes[1], shrink=0.8)

im2 = axes[2].imshow(neuron_cluster_grid.T, cmap=cmap_c, vmin=-0.5, vmax=DEFAULT_SOM_K-0.5, origin='lower')
for r in range(SOM_GRID_ROWS):
    for c in range(SOM_GRID_COLS):
        axes[2].text(r, c, f'C{int(neuron_cluster_grid[r, c])}', ha='center', va='center', fontsize=8.5, fontweight='bold', color='white')
axes[2].set_title(f'Contiguous KSOM Cluster Map (K = {DEFAULT_SOM_K})', fontweight='bold')
axes[2].set_xlabel('Grid X'); axes[2].set_ylabel('Grid Y')
fig.colorbar(im2, ax=axes[2], shrink=0.8, ticks=range(DEFAULT_SOM_K))
plt.tight_layout()
plt.show()"""),

        ("code", """# 4. Component Planes for all eight features (in original units)
w_3d = best_som.get_weights()
w_orig_3d = scaler.inverse_transform(w_3d.reshape(-1, len(FEATURE_COLUMNS))).reshape(SOM_GRID_ROWS, SOM_GRID_COLS, len(FEATURE_COLUMNS))

fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.5), dpi=140)
for idx, col in enumerate(FEATURE_COLUMNS):
    ax = axes[idx // 4, idx % 4]
    im = ax.imshow(w_orig_3d[:, :, idx].T, cmap='viridis', origin='lower')
    ax.set_title(FEATURE_METADATA[col]['label'], fontsize=10.5, fontweight='bold')
    ax.set_xlabel('Grid X'); ax.set_ylabel('Grid Y')
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle('KSOM Component Planes (Trained Neuron Weights in Original Feature Scale)', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()"""),

        ("code", """# 5. PCA projection of customer observations + 6. Cluster distribution bar chart
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
palette = sns.color_palette('tab10', n_colors=DEFAULT_SOM_K)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), dpi=140, gridspec_kw={'width_ratios': [1.4, 1]})
for c in range(DEFAULT_SOM_K):
    mask = som_labels == c
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], s=34, alpha=0.75, color=palette[c],
                    label=f'C{c}: {KSOM_CLUSTER_METADATA[c]["short_name"]} (n={mask.sum()})', edgecolors='white', lw=0.4)
axes[0].set_title('PCA 2D Projection of KSOM Customer Segments', fontweight='bold')
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
axes[0].legend(fontsize=8)

bars = axes[1].bar([f'C{c}' for c in profile_df['Cluster']], profile_df['Count'], color=palette, edgecolor='#1E293B')
for bar, cnt, pct in zip(bars, profile_df['Count'], profile_df['Percentage']):
    axes[1].text(bar.get_x() + bar.get_width()/2, cnt + 2, f'{cnt}\\n({pct:.1f}%)', ha='center', fontsize=8.5, fontweight='bold')
axes[1].set_ylim(0, profile_df['Count'].max() * 1.24)
axes[1].set_title('KSOM Customer Segment Distribution', fontweight='bold')
axes[1].set_xlabel('KSOM Cluster')
axes[1].set_ylabel('Customers')
plt.tight_layout()
plt.show()"""),

        ("code", """# 7. KSOM Centroid Heatmap + 8. Radar Chart
z_mat = z_df.set_index('Cluster')[FEATURE_COLUMNS]
orig_mat = profile_df.set_index('Cluster')[FEATURE_COLUMNS]
annot = pd.DataFrame(index=z_mat.index, columns=z_mat.columns, dtype=str)
for c in z_mat.index:
    for col in FEATURE_COLUMNS:
        v, zv = orig_mat.loc[c, col], z_mat.loc[c, col]
        annot.loc[c, col] = f'{v:,.0f}\\n({zv:+.2f}σ)' if col == 'Avg_Steps' else f'{v:.2f}\\n({zv:+.2f}σ)'

fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=140)
sns.heatmap(z_mat.astype(float), annot=annot.values, fmt='', cmap='RdYlGn', center=0, vmin=-1.4, vmax=1.4,
            linewidths=0.8, linecolor='white', cbar_kws={'label': 'z-score vs Population Mean'}, ax=ax)
ax.set_yticklabels([f'KSOM C{c}: {KSOM_CLUSTER_METADATA[c]["short_name"]}' for c in z_mat.index], rotation=0)
ax.set_title('Best KSOM (K = 6) Cluster Profile Heatmap', fontweight='bold', pad=12)
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.show()

angles = np.linspace(0, 2 * np.pi, len(FEATURE_COLUMNS), endpoint=False).tolist() + [0]
fig, ax = plt.subplots(figsize=(7.5, 7.0), subplot_kw={'polar': True}, dpi=140)
for c in range(DEFAULT_SOM_K):
    vals = z_df.loc[z_df['Cluster'] == c, FEATURE_COLUMNS].iloc[0].tolist()
    vals += vals[:1]
    ax.plot(angles, vals, lw=2.0, color=palette[c], label=f'C{c}: {KSOM_CLUSTER_METADATA[c]["short_name"]}')
    ax.fill(angles, vals, alpha=0.06, color=palette[c])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(FEATURE_COLUMNS, fontsize=9.5)
ax.set_title('Best KSOM (K = 6) Standardised Lifestyle Profile Radar Chart', fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.38, 1.12), fontsize=8.5)
plt.tight_layout()
plt.show()"""),

        ("md", "## 3.5 Question 3(c): KSOM Segment Interpretation, Programme Rules & Three-LLM Protocol"),
        ("code", """som_tbl = []
for _, r in profile_df.iterrows():
    cid = int(r['Cluster'])
    m = KSOM_CLUSTER_METADATA[cid]
    som_tbl.append({
        'Cluster': f'C{cid}',
        'Label': m['name'],
        'Size': f"{int(r['Count'])} ({r['Percentage']:.1f}%)",
        'Lifestyle Characteristics': (
            f"Age {r['Age']:.1f}, BMI {r['BMI']:.1f}, WF {r['Workout_Freq']:.2f}d/wk, "
            f"Steps {r['Avg_Steps']:,.0f}, Spend RM {r['Monthly_Spend']:.0f}, "
            f"Stress {r['Stress_Level']:.2f}, Sleep {r['Sleep_Hours']:.2f}h, Diet {r['Diet_Quality']:.2f}"
        ),
        'Interpretation': m['summary'],
        'Recommended Programme': m['primary_programme'],
    })
display(pd.DataFrame(som_tbl))

generate_three_llm_prompt_pack()
som_prompt_path = METRICS_DIR / 'ksom_three_llm_prompts.md'
print(f'Saved KSOM Three-LLM Prompt Pack to: {som_prompt_path}')
print('Preview (first 25 lines):')
print('\\n'.join(som_prompt_path.read_text(encoding='utf-8').splitlines()[:25]))"""),

        ("md", """## 3.6 Question 3(d): Classification of Four Unseen Customers `{A, B, C, D}`

Using the **exact persisted `StandardScaler` and Best KSOM model (`E3`) without retraining**, we classify Customers `A, B, C, D` (with `10,000` parsed cleanly as integer `10000`) and apply individual clinical guardrails so lean high-workout members are not erroneously prescribed weight-loss programmes."""),

        ("code", """saved_scaler, saved_bundle = load_inference_artifacts()
nc_rows = []
for rec in ASSIGNMENT_NEW_CUSTOMERS:
    p = predict_customer(rec, scaler=saved_scaler, bundle=saved_bundle)
    nc_rows.append({
        'Customer': p['customer_id'],
        'Predicted Cluster': f"C{p['ksom_cluster']}",
        'Cluster Label': p['cluster_name'],
        'BMU': f"{p['bmu_coords']} (d={p['bmu_distance']:.3f})",
        'Recommended Programme(s)': '; '.join(x['programme'] for x in p['recommendations']),
        'Out-of-Range Notes': ' | '.join(p['out_of_range_warnings']) if p['out_of_range_warnings'] else 'Within training bounds',
    })
display(pd.DataFrame(nc_rows))"""),

        ("md", """### Individual Explanations for Customers A, B, C, and D

- **Customer A (`Age 50, BMI 28, WF 6, Steps 6638, RM 60, Stress 3, Sleep 7.9, Diet 5`) → KSOM Cluster 5 (`BMU (5,4)`, `d = 1.616`):** Best prototype match among all four records. Mature age, long restorative sleep (`7.9h`), frequent workouts, low stress, and budget spending mirror Cluster 5 (*Well-Rested Active Budget Performers*), while individual `BMI 28.0` triggers an added *Weight Management* module.
- **Customer B (`Age 28, BMI 34.1, WF 7, Steps 2000, RM 87, Stress 3, Sleep 7, Diet 6`) → KSOM Cluster 1 (`BMU (7,3)`, `d = 3.423`):** Young age, low spend, high workout frequency (`7 > max 6`), and very low daily steps (`2,000 < min 3,001`) map Customer B to Cluster 1's border with Cluster 2. Individual guardrails prioritise *Weight Management* (`BMI 34.1`) and *Daily NEAT Step-Goal Coaching* (`2,000` steps) rather than generic poor-diet coaching (since Diet is `6/10`).
- **Customer C (`Age 44, BMI 23, WF 5, Steps 8000, RM 300, Stress 5, Sleep 8, Diet 3`) → KSOM Cluster 2 (`BMU (4,1)`, `d = 2.381`):** High workout frequency (`5`), mature age, and `8,000` steps pull Customer C into Cluster 2's boundary near Cluster 3. Because `BMI 23.0` is healthy, the clinical guardrail adapts the primary track to *High-Frequency Athletic Conditioning & Recovery*, paired with *Nutrition Coaching* (`Diet 3`) and *Premium Personal Training* (`RM 300`).
- **Customer D (`Age 25, BMI 21, WF 8, Steps 10000, RM 200, Stress 7, Sleep 6, Diet 4`) → KSOM Cluster 2 (`BMU (4,0)`, `d = 2.904`):** Extreme workout frequency (`8`) and `10,000` steps anchor Customer D at `(4,0)` on the C2/C3 frontier. Despite sharing Cluster 2 with Customer C, Customer D is 25, lean (`BMI 21.0`), high-stress (`7`), and sleep-restricted (`6.0h`)—triggering *Athletic Conditioning*, *Stress & Sleep Improvement*, *Nutrition Coaching*, and *Premium Personal Training*.

---

## 3.7 Conclusion

The `8×8` PCA-initialised KSOM (`E3: η = 0.10, 100` epochs, `K = 6`) achieves strong topological fidelity (`TE = 0.0240`, `0` dead neurons), produces six contiguous lifestyle regions explained transparently by its Component Planes, and powers clinically guarded predictions for unseen customers."""),
    ]
    return make_notebook(cells, NOTEBOOKS_DIR / "03_KSOM_Clustering.ipynb")


def build_notebook_04() -> Path:
    cells: List[Tuple[str, str]] = [
        ("md", """# Notebook 04: Model Comparison, Critical Analysis & Ethical Reflection
**Course:** STINK3014 – Neural Networks (Semester A261, Universiti Utara Malaysia)  
**Assignment:** Assignment #2 (10%) — Part II, Question 4 (a)–(b) and Question 6 (a)–(d)

---

## 4.1 Question 4(a): Direct Quantitative Comparison — K-Means vs. KSOM

Both models were evaluated on the exact same `500 × 8` standardised dataset at `K = 6`. Note that **Quantisation Error (QE = 1.9397)** and **Topographic Error (TE = 0.0240)** are SOM-specific prototype and topology metrics and are **not** directly equivalent to K-Means WCSS or Silhouette Score."""),

        ("code", """import sys, json
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from src.data_preprocessing import METRICS_DIR

sns.set_theme(style='whitegrid', context='notebook', font_scale=1.0)

comp_df = pd.read_csv(METRICS_DIR / 'kmeans_vs_ksom_comparison.csv')
ct_df = pd.read_csv(METRICS_DIR / 'comparison_contingency_matrix.csv', index_col=0)
with open(METRICS_DIR / 'comparison_summary.json', 'r', encoding='utf-8') as f:
    comp_sum = json.load(f)

display(comp_df)

fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=140)
sns.heatmap(ct_df, annot=True, fmt='d', cmap='Blues', linewidths=0.8, linecolor='white',
            cbar_kws={'label': 'Shared Customers'}, annot_kws={'size': 11, 'weight': 'bold'}, ax=ax)
ax.set_title(
    f"K-Means vs KSOM Customer Assignment Contingency Matrix\\n"
    f"(ARI = {comp_sum['ari']:.4f}, NMI = {comp_sum['nmi']:.4f}, Hungarian 1-to-1 Overlap = {comp_sum['alignment_percentage']:.1f}%)",
    fontweight='bold', pad=12
)
ax.set_xlabel('KSOM Cluster (Best E3, K = 6)')
ax.set_ylabel('K-Means Cluster (K = 6)')
plt.tight_layout()
plt.show()

print('Hungarian Optimal 1-to-1 Matched Segment Pairs:')
display(pd.DataFrame(comp_sum['matched_pairs']))"""),

        ("md", """## 4.2 Behavioural Dimension Comparison Table

| Behavioural Dimension | K-Means Findings (`K = 6`) | KSOM Findings (`8×8`, `K = 6`) | Similarities / Differences |
|---|---|---|---|
| **Mature Weight-Management Regulars** | KM C0 (`n=99`): Age `47.0`, BMI `29.14`, WF `4.38`, Stress `3.17` | KSOM C2 (`n=97`): Age `46.8`, BMI `29.27`, WF `4.53`, Stress `3.37` | **Strong match** (`75` shared members) |
| **Older Sedentary High Spenders** | KM C3 (`n=83`): Age `50.1`, Steps `4,654`, WF `1.51`, Spend `RM 161` | KSOM C4 (`n=107`): Age `47.8`, Steps `5,047`, WF `1.85`, Spend `RM 175` | **Strong match** (`68` shared members) |
| **Young Nutrition-Focused Members** | KM C5 (`n=94`): Age `28.5`, Diet `7.45`, Spend `RM 170` | KSOM C3 (`n=85`): Age `27.4`, Diet `7.06`, Spend `RM 169` | **Strong match** (`62` shared members) |
| **Active Poor-Diet Members** | KM C4 (`n=77`): Age `34.9`, BMI `24.40`, Diet `2.22` | KSOM C1 (`n=82`): Age `32.6`, BMI `24.23`, Diet `2.48` | **Strong match** (`48` shared members) |
| **High-Stress Active Walkers** | KM C2 (`n=82`): Steps `9,693`, Stress `7.21`, WF `1.73` | KSOM C0 (`n=69`): Steps `9,711`, Stress `6.86`, WF `1.16` | **Strong match** (`46` shared members) |
| **Sixth Differentiating Segment** | KM C1 (`n=65`): Stressed & Sleep-Deprived Budget (`Stress 7.35`, `Sleep 5.83`) | KSOM C5 (`n=60`): Well-Rested Active Budget (`Sleep 7.80`, `Spend RM 109`) | **Key divergence:** KSOM's manifold isolates a central high-sleep recovery segment visible on the Sleep Component Plane |

**Answer to Q4(a):** Yes—five of the six high-level archetypes align closely across both methods (`305/500 = 61.0%` 1-to-1 overlap, `ARI = 0.3761`, `NMI = 0.4040`), confirming that the core behavioural structure is robust rather than an artefact of a single algorithm.

---

## 4.3 Question 4(b): Which Model Discovered More Meaningful Customer Profiles?

An evidence-based evaluation shows a clear trade-off rather than a blind preference:
- **Where K-Means Wins:** K-Means achieves slightly higher Euclidean compactness (`Silhouette = 0.1028` vs. `0.0775`; `DBI = 2.010` vs. `2.126`; `CH = 43.82` vs. `37.68`) with lower computational complexity and simpler hyperparameter tuning.
- **Where KSOM Wins (and Why It Is Adopted for HidupSihat AI):** KSOM produces **more actionable and explainable customer profiles** because: (1) its **U-Matrix and Component Planes** expose continuous 2D lifestyle gradients and neighbouring migration paths; (2) it uncovered the distinct **Well-Rested Active Budget Performers (Cluster 5)** segment (`7.80` hrs sleep); (3) all 6 clusters form **100% contiguous topological regions** (`TE = 0.0240`, `0` dead neurons); and (4) mapping unseen customers `{A, B, C, D}` to specific BMUs reveals boundary placements (e.g., Customers C and D on the C2/C3 border) that hard K-Means labels conceal.

---

## 4.4 Question 6(a): Two Genuine Technical Challenges & Resolutions

1. **Challenge 1 — SOM Grid Size vs. Dead Neuron Emergence:**  
   - *Problem:* Testing a `10×10` grid (`100` neurons, near Vesanto's $5\\sqrt{500} \\approx 112$ heuristic) produced `3–10` dead neurons (zero winning samples), distorting U-Matrix boundaries and wasting capacity.  
   - *Resolution:* Combining **PCA linear weight initialisation** with an **`8×8` lattice** (`64` neurons, ~`7.8` members/neuron) and `σ₀ = 3.0` eliminated dead neurons completely (`0/64`) while achieving `TE = 0.0240`.

2. **Challenge 2 — Diffuse Low-Correlation Feature Space & Out-of-Range Inference Inputs:**  
   - *Problem:* Weak pairwise correlations (`|r| < 0.12`) and uniform-like distributions yielded modest Silhouette scores (`~0.08–0.10`) and a smooth WCSS curve without a sharp visual kink. Additionally, unseen Customers B, C, and D had values outside the training range (`Workout_Freq = 7–8`, `Avg_Steps = 2,000`, `Monthly_Spend = RM 300`).  
   - *Resolution:* Used multi-criteria convergence (Kneedle peak, DBI elbow, Neuron Silhouette, topological contiguity) to justify `K = 6`; reused the frozen `StandardScaler` with explicit out-of-range warnings; and added individual clinical guardrails in the recommender.

---

## 4.5 Question 6(b): Marketing Benefits and Risks of Lifestyle Segmentation

- **Benefits:** Enables personalised membership tiers, proactive retention of high-revenue low-usage segments (KSOM Cluster 4 paying `RM 174.50/mo` with `5,047` steps/day), budget-aligned nutrition upsells (Cluster 1), and higher marketing ROI.
- **Risks:** Stereotyping or stigmatising high-BMI/high-stress members, locking budget members into promotional "filter bubbles," stale static profiles as habits change, and churn triggered by intrusive or inaccurate health messaging.

---

## 4.6 Question 6(c): Why Customers in the Same Cluster Must Not Be Treated Identically

Clusters are centroid summaries, not homogeneous clinical prescriptions. Our own test results prove this directly: **Customer C (`Age 44, BMI 23.0, Sleep 8.0h`)** and **Customer D (`Age 25, BMI 21.0, Stress 7, Sleep 6.0h`)** both mapped to **KSOM Cluster 2 (`mean BMI 29.27`)** because both exercise frequently (`5` and `8` days/week). Prescribing a weight-loss programme to a lean `BMI 21` athlete would be inappropriate and erode trust. Clustering must therefore be paired with individual threshold guardrails, personal goal intake, and trainer oversight.

---

## 4.7 Question 6(d): Privacy, Fairness & Ethical Considerations (Malaysian PDPA 2010)

- **Consent & Compliance:** BMI, stress, sleep, and diet constitute sensitive health-related personal data under **Malaysia's Personal Data Protection Act 2010 (Act 709 & 2024 Amendment)**, requiring explicit informed consent, data minimisation, encrypted storage, role-based access control, and anonymisation for analytics.
- **Fairness & Non-Discrimination:** Prohibits punitive dynamic pricing based on BMI or stress levels and avoids demeaning internal labels.
- **Transparency & Human Oversight:** Recommendations must be explainable (supported by our GUI's rationale cards and radar plots) and carry clear disclaimers that **HidupSihat AI is a wellness support tool, not a medical diagnosis system**.

---

## 4.8 Final Conclusion

This end-to-end study demonstrated how unsupervised neural networks turn raw 8-feature wellness data (`n = 500`) into actionable business intelligence for HidupSihat Malaysia. Both K-Means and KSOM converged on five core customer archetypes, while the winning `8×8` KSOM (`E3: η = 0.10, 100` epochs, `QE = 1.9397`, `TE = 0.0240`, `0` dead neurons) delivered superior topological interpretability, discovered a sixth high-sleep budget segment, accurately classified unseen customers `{A, B, C, D}`, and now powers the deployed **HidupSihat AI – Lifestyle Intelligence** Streamlit prototype."""),
    ]
    return make_notebook(cells, NOTEBOOKS_DIR / "04_Model_Comparison_and_Analysis.ipynb")


def build_all_notebooks() -> List[Path]:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        build_notebook_01(),
        build_notebook_02(),
        build_notebook_03(),
        build_notebook_04(),
    ]


if __name__ == "__main__":
    for p in build_all_notebooks():
        print("Created notebook:", p)
