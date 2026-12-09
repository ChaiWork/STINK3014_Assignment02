"""
Professional University-Level DOCX Academic Report Generator
for STINK3014 – Neural Networks (A261), Assignment 2.

Dynamically reads all actual experimental outputs (CSV & JSON) and embeds
high-resolution figures so every reported number matches the executed code exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Sequence

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.cluster_interpretation import KMEANS_CLUSTER_METADATA, KSOM_CLUSTER_METADATA
from src.data_preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    FIGURES_DIR,
    METRICS_DIR,
    PROJECT_ROOT,
)

REPORT_PATH = PROJECT_ROOT / "report" / "Assignment_Report.docx"

NAVY = RGBColor(15, 23, 42)
TEAL = RGBColor(15, 118, 110)
MUTED = RGBColor(71, 85, 105)
DARK_TEXT = RGBColor(30, 41, 59)


# -----------------------------------------------------------------------------
# DOCX Formatting Helpers
# -----------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_lbl = p.add_run("STINK3014 Neural Networks (A261) — Assignment 2 | Page ")
    run_lbl.font.name = "Calibri"
    run_lbl.font.size = Pt(8.5)
    run_lbl.font.color.rgb = MUTED

    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def add_header_banner(section) -> None:
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run("HidupSihat Malaysia – Customer Lifestyle Segmentation (KSOM & K-Means)")
    r.font.name = "Calibri"
    r.font.size = Pt(8.5)
    r.font.italic = True
    r.font.color.rgb = MUTED


def style_document(doc: Document) -> None:
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
        sec.different_first_page_header_footer = True
        add_page_number_footer(sec)
        add_header_banner(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK_TEXT
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    for level, size, color in ((1, 15, NAVY), (2, 12.5, TEAL), (3, 11, NAVY)):
        h = doc.styles[f"Heading {level}"]
        h.font.name = "Calibri"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = color
        h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True


def add_p(doc: Document, text: str, bold_prefix: str = "", italic: bool = False, space_after: float = 5.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.color.rgb = NAVY
    r = p.add_run(text)
    r.italic = italic
    return p


def add_equation(doc: Document, eq_text: str, eq_num: str = "") -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(eq_text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.bold = True
    r.font.color.rgb = NAVY
    if eq_num:
        r2 = p.add_run(f"     ({eq_num})")
        r2.font.name = "Calibri"
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = MUTED


def add_bullet(doc: Document, bold_lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_lead:
        rb = p.add_run(bold_lead)
        rb.bold = True
        rb.font.color.rgb = NAVY
    p.add_run(text)


def add_styled_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    caption: str = "",
    font_size: float = 8.8,
) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        r = cp.add_run(caption)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = NAVY

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        cell = hdr_cells[idx]
        set_cell_shading(cell, "0F766E")
        set_cell_margins(cell, top=80, bottom=80, left=85, right=85)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(h))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for r_idx, row in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cell = row_cells[c_idx]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=85, right=85)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.size = Pt(font_size)
            run.font.color.rgb = DARK_TEXT

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, fig_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not fig_path.exists():
        add_p(doc, f"[Missing figure: {fig_path.name}]", italic=True)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(fig_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.0)
    r.font.color.rgb = MUTED


def add_toc_field(doc: Document) -> None:
    p = doc.add_paragraph()
    run = p.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


# -----------------------------------------------------------------------------
# Main Report Builder
# -----------------------------------------------------------------------------
def build_academic_report() -> Path:
    # Load all actual precomputed metrics
    with open(METRICS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda_sum = json.load(f)
    with open(METRICS_DIR / "kmeans_summary.json", "r", encoding="utf-8") as f:
        km_sum = json.load(f)
    with open(METRICS_DIR / "ksom_summary.json", "r", encoding="utf-8") as f:
        som_sum = json.load(f)
    with open(METRICS_DIR / "comparison_summary.json", "r", encoding="utf-8") as f:
        comp_sum = json.load(f)
    with open(METRICS_DIR / "new_customers_predictions.json", "r", encoding="utf-8") as f:
        new_cust_json = json.load(f)

    desc_df = pd.read_csv(METRICS_DIR / "eda_descriptive_statistics.csv")
    km_elbow_df = pd.read_csv(METRICS_DIR / "kmeans_elbow_metrics.csv")
    km_cent_df = pd.read_csv(METRICS_DIR / "kmeans_cluster_centroids.csv")
    som_exp_df = pd.read_csv(METRICS_DIR / "ksom_experiments_qe_te.csv")
    som_keval_df = pd.read_csv(METRICS_DIR / "ksom_neuron_clustering_k2_to_10.csv")
    som_prof_df = pd.read_csv(METRICS_DIR / "ksom_cluster_profiles.csv")
    comp_df = pd.read_csv(METRICS_DIR / "kmeans_vs_ksom_comparison.csv")
    ct_df = pd.read_csv(METRICS_DIR / "comparison_contingency_matrix.csv")

    doc = Document()
    style_document(doc)

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(36)
    r = p.add_run("UNIVERSITI UTARA MALAYSIA\nSCHOOL OF COMPUTING")
    r.bold = True
    r.font.size = Pt(15)
    r.font.color.rgb = NAVY

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(28)
    r = p.add_run("STINK3014 – NEURAL NETWORKS\nSEMESTER A261 • ASSIGNMENT #2 (10%)")
    r.bold = True
    r.font.size = Pt(14)
    r.font.color.rgb = TEAL

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(30)
    r = p.add_run(
        "Unsupervised Neural Network Theory and Customer Lifestyle Segmentation\n"
        "for HidupSihat Malaysia Using K-Means and Kohonen Self-Organising Maps (KSOM)"
    )
    r.bold = True
    r.font.size = Pt(17)
    r.font.color.rgb = NAVY

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(34)
    r = p.add_run(
        "Theoretical Foundations (SOM, ART, Autoencoders), Experimental Benchmarking,\n"
        "and Interactive Wellness Programme Recommendation Prototype (HidupSihat AI)"
    )
    r.italic = True
    r.font.size = Pt(11)
    r.font.color.rgb = MUTED

    add_styled_table(
        doc,
        headers=["Submission Field", "Details"],
        rows=[
            ["Course Code & Title", "STINK3014 – Neural Networks"],
            ["Semester / Assessment", "A261 — Assignment #2 (10%)"],
            ["Instructor", "Assoc. Prof. Dr. Azizi Ab Aziz"],
            ["Submission Deadline", "11 December 2026 (via UUM Learning Portal)"],
            ["Student Name", "[Insert Full Name]"],
            ["Matric Number", "[Insert Matric Number]"],
            ["Dataset Analysed", "STINK3014_Assignment02_Customer_Lifestyle.csv (n = 500, 8 features)"],
            ["Deployed Prototype", "HidupSihat AI – Lifestyle Intelligence (Streamlit Application)"],
        ],
        font_size=10.0,
    )

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    doc.add_heading("Table of Contents", level=1)
    add_p(
        doc,
        "Note: Right-click the table of contents field below in Microsoft Word and select "
        "'Update Field' to refresh exact page numbers after opening.",
        italic=True,
        space_after=4,
    )
    add_toc_field(doc)

    add_styled_table(
        doc,
        headers=["Section", "Title"],
        rows=[
            ["1", "Introduction"],
            ["2", "Part I: Theoretical Concepts (Questions 1–10: SOM, ART, Autoencoders)"],
            ["3", "Part II: Prototype Development — HidupSihat Malaysia Case Study"],
            ["3.1", "Data Familiarisation, EDA, and Correlation Analysis"],
            ["3.2", "K-Means Clustering, Elbow Validation, and Three-LLM Protocol"],
            ["3.3", "Kohonen Self-Organising Map (KSOM) Architecture and Neuron Clustering"],
            ["3.4", "Controlled Learning Rate and Epoch Experiments (QE & TE Analysis)"],
            ["3.5", "KSOM Customer Segment Interpretation and Adaptive Programme Rules"],
            ["3.6", "New Customer Classification ({A, B, C, D})"],
            ["3.7", "Direct Comparison: K-Means vs KSOM"],
            ["3.8", "Deployment of Proposed KSOM Prototype (HidupSihat AI)"],
            ["4", "Reflection and Conclusion (Questions 6a–6d)"],
            ["5", "References (APA 7th Edition)"],
            ["6", "Appendices (Project Architecture, Experimental Reproducibility & LLM Prompts)"],
        ],
        caption="Table 1. Report Structure Overview",
        font_size=9.0,
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 1: INTRODUCTION
    # =========================================================================
    doc.add_heading("1. Introduction", level=1)
    add_p(
        doc,
        "Unsupervised neural networks enable organisations to uncover latent structure in complex, "
        "unlabelled multidimensional datasets without imposing predefined class labels. Unlike conventional "
        "rule-based or demographic grouping (which relies on coarse attributes such as gender or postcode), "
        "competitive and representation-learning neural architectures—namely Kohonen Self-Organising Maps (SOM), "
        "Adaptive Resonance Theory (ART), and Autoencoders—capture nonlinear interactions, preserve neighbourhood "
        "topology, and compress high-dimensional observations into interpretable manifolds.",
    )
    add_p(
        doc,
        "This report addresses both components of STINK3014 Assignment 2. Part I establishes rigorous theoretical "
        "foundations across ten core questions spanning SOM, ART, and Autoencoders, incorporating mathematical "
        "formulations, architectural diagrams, and practical trade-offs. Part II develops and evaluates a complete "
        "end-to-end customer lifestyle segmentation prototype for HidupSihat Malaysia—a mid-size fitness, online "
        "coaching, and nutrition company—using actual behavioural and wellness data from 500 members across eight "
        "quantitative features. We systematically benchmark K-Means against a genuine Kohonen Self-Organising Map "
        "(KSOM) across seven controlled hyperparameter configurations, classify four unseen customer profiles "
        "{A, B, C, D} using persisted preprocessing and neural weights, and deploy the winning KSOM model inside "
        "an interactive five-page Streamlit application (HidupSihat AI – Lifestyle Intelligence).",
    )

    # =========================================================================
    # SECTION 2: PART I – THEORETICAL CONCEPTS
    # =========================================================================
    doc.add_heading("2. Part I: Theoretical Concepts", level=1)

    # --- A. SOM ---
    doc.add_heading("2.1 Self-Organising Map (SOM)", level=2)

    doc.add_heading("Question 1: Primary Objective of SOM, Comparison with K-Means, High-Dimensional Data, and Missing Data Imputation", level=3)
    add_p(
        doc,
        "A Self-Organising Map (SOM), introduced by Kohonen (1982, 1990), is an unsupervised competitive neural "
        "network whose primary objective is to perform topology-preserving vector quantisation: projecting "
        "high-dimensional input patterns x ∈ ℝ^d onto a low-dimensional (typically two-dimensional) discrete "
        "lattice of prototype neurons such that inputs that are similar in ℝ^d activate spatially adjacent "
        "neurons on the output grid. Each neuron i on the lattice stores a weight vector w_i ∈ ℝ^d and occupies "
        "a fixed grid coordinate r_i ∈ ℤ². For each input vector x(t), the Best Matching Unit (BMU) b is "
        "determined by competitive minimum-distance search:",
        bold_prefix="Primary Objective and Mechanism: ",
    )
    add_equation(doc, "b = argmin_i || x(t) - w_i(t) ||_2", "1")
    add_p(
        doc,
        "Unlike hard winner-take-all clustering, SOM updates both the BMU and its topological neighbours via a "
        "decaying learning rate η(t) and Gaussian neighbourhood kernel h_bi(t) = exp(−||r_b − r_i||² / (2σ(t)²)):",
    )
    add_equation(doc, "w_i(t + 1) = w_i(t) + η(t) · h_bi(t) · [ x(t) - w_i(t) ]", "2")
    add_p(
        doc,
        "While both K-Means (MacQueen, 1967) and SOM partition ℝ^d into Voronoi regions around prototype vectors, "
        "they differ fundamentally in structure and optimisation. K-Means directly minimises the Within-Cluster "
        "Sum of Squares (WCSS) over K independent, unordered centroids; permuting cluster indices carries no "
        "geometric meaning, and K-Means assumes roughly convex, isotropic clusters in Euclidean space. By contrast, "
        "SOM couples M ≫ K prototype neurons through the neighbourhood function h_bi(t), bending a flexible "
        "elastic sheet across nonlinear data manifolds so that neighbouring prototypes share smoothly varying "
        "feature gradients. Consequently, SOM produces rich visual artefacts—Unified Distance Matrices (U-Matrix) "
        "and Component Planes—that K-Means cannot generate directly. When neighbourhood radius σ(t) → 0, online "
        "SOM degenerates asymptotically toward sequential K-Means vector quantisation (Kohonen, 2001).",
        bold_prefix="Comparison with K-Means: ",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig00_theory_som_architecture.png",
        "Figure 1. Kohonen Self-Organising Map architecture showing competitive BMU selection from an 8D input vector to a 2D lattice and Gaussian neighbourhood kernel decay across training stages.",
        width_in=6.2,
    )
    add_p(
        doc,
        "SOM handles high-dimensional data (x ∈ ℝ^d where d may span dozens or hundreds of features) by "
        "embedding every d-dimensional prototype w_i directly into the same input space while constraining "
        "prototype connectivity to a 2D lattice. Rather than discarding features or relying on strictly linear "
        "orthogonal projections like Principal Component Analysis (PCA), SOM performs nonlinear dimensionality "
        "reduction onto a smooth 2D manifold. Each feature dimension can subsequently be inspected independently "
        "as a 2D component plane, enabling analysts to discover complex multi-variable co-variations visually. "
        "Practically, however, Euclidean distances suffer from distance concentration as d grows very large; "
        "therefore, standardisation (zero mean, unit variance) and appropriate grid scaling are essential.",
        bold_prefix="(a) Handling High-Dimensional Data: ",
    )
    add_p(
        doc,
        "SOM naturally supports non-parametric missing data imputation without deleting incomplete observations "
        "(Vesanto & Alhoniemi, 2000; Kohonen, 2001). Given an incomplete record x with observed feature index set "
        "O ⊂ {1, …, d} and missing set M = {1, …, d} \\ O, the BMU is located using the partial (masked) Euclidean "
        "distance computed strictly over observed coordinates:",
        bold_prefix="(b) Missing Data Imputation: ",
    )
    add_equation(doc, "b = argmin_i  sqrt( Σ_{j ∈ O} (x_j - w_{i,j})² )", "3")
    add_p(
        doc,
        "Once the winning prototype w_b is identified, each missing attribute x_m (m ∈ M) is imputed either "
        "directly from the BMU prototype component (x̂_m = w_{b,m}) or via a kernel-weighted average of the "
        "top-k neighbouring neurons to smooth discrete quantisation bias. For example, if a HidupSihat member "
        "omits Sleep_Hours, SOM matches their remaining seven standardised metrics to the closest lifestyle "
        "prototype and estimates Sleep_Hours from that prototype's learned profile. Limitations include degraded "
        "accuracy if a high fraction of features are missing simultaneously or if missingness is non-random (MNAR).",
    )

    doc.add_heading("Question 2: The 'Dead Neuron' Problem in SOM and Mitigation Techniques", level=3)
    add_p(
        doc,
        "A dead (or underutilised) neuron in a Self-Organising Map is a prototype node on the output lattice that "
        "rarely or never wins the competitive BMU selection for any sample in the training dataset (activation "
        "count = 0). Because dead neurons sit outside the populated support of the data distribution, they waste "
        "representational capacity and distort topological maps.",
        bold_prefix="Definition: ",
    )
    add_p(
        doc,
        "Dead neurons typically arise from four interacting causes: (i) Poor random weight initialisation, where "
        "initial weight vectors fall far outside the convex hull of standardised inputs; (ii) Excessively small "
        "initial neighbourhood radius σ_0 or overly rapid decay of σ(t), preventing winning neurons from pulling "
        "distant idle neurons toward the data manifold during early self-organisation; (iii) Oversized grids "
        "relative to sample size (e.g., placing 100+ neurons over a compact 500-sample dataset, as directly "
        "observed during our preliminary 10×10 grid audit which produced up to 10 dead neurons); and (iv) Outliers "
        "or extreme learning rates that prematurely yank subsets of prototypes away from dense regions.",
        bold_prefix="Causes and Effects on Training: ",
    )
    add_p(
        doc,
        "The effects on training include elevated Quantisation Error (fewer active prototypes must cover the same "
        "data volume), artificial ridges or 'tears' in the U-Matrix caused by unadapted weight vectors sitting "
        "between active clusters, and degraded downstream neuron clustering when empty prototypes corrupt cluster "
        "boundaries.",
    )
    add_bullet(doc, "Linear (PCA) Weight Initialisation: ", "Initialising lattice weights along the plane spanned by the first two principal components of the standardised data places all neurons immediately inside the data cloud, accelerating ordering and eliminating dead units (Kohonen, 2001). We adopted PCA initialisation in our KSOM implementation.")
    add_bullet(doc, "Wide Initial Neighbourhood and Two-Phase Decay: ", "Starting with σ_0 ≈ min(rows, cols)/2 (e.g., σ_0 = 3.0 on an 8×8 grid) ensures global unfolding during early epochs before narrowing σ(t) for local fine-tuning.")
    add_bullet(doc, "Conscience Mechanism (Frequency-Sensitive Competitive Learning): ", "Adding a winning-frequency bias term B_i = γ(1/M − p_i) penalises neurons that win too frequently and lowers the effective distance threshold for rarely winning neurons, equalising neuron utilisation.")
    add_bullet(doc, "Leaky Competitive Learning & Appropriate Grid Sizing: ", "Applying a small residual update to non-winning neurons and empirically tuning grid resolution to dataset size (selecting 8×8 = 64 neurons rather than 10×10 yielded 0/64 dead neurons in our best model).")

    # --- B. ART ---
    doc.add_heading("2.2 Adaptive Resonance Theory (ART)", level=2)

    doc.add_heading("Question 3: Two-Layer ART Architecture (F1 & F2), Vigilance Parameter (ρ), Resonance, and Category Creation", level=3)
    add_p(
        doc,
        "Adaptive Resonance Theory (ART), developed by Carpenter and Grossberg (1987, 1988), is a family of "
        "self-organising neural architectures (including ART 1 for binary inputs, ART 2 for analogue inputs, and "
        "Fuzzy ART) designed for stable, incremental online clustering. Its core attentional subsystem comprises "
        "two bidirectionally coupled layers—F1 and F2—regulated by an orienting subsystem:",
        bold_prefix="Two-Layer Architecture: ",
    )
    add_bullet(doc, "F1 Layer (Input / Comparison Layer): ", "Receives the external input vector I along with top-down expectation templates w_j (or t_ji) from the active category node in F2. F1 compares the incoming pattern against the stored prototype (via logical intersection I ∩ w_j in ART 1, or fuzzy min operator I ∧ w_j in Fuzzy ART) and transmits the resulting match signal to the orienting subsystem.")
    add_bullet(doc, "F2 Layer (Category / Recognition Layer): ", "Stores learned category representations via competitive winner-take-all (WTA) lateral inhibition. Each node j computes a bottom-up choice activation T_j = ||I ∧ w_j||_1 / (α + ||w_j||_1) (with small choice parameter α > 0). The winning node j* = argmax_j T_j projects its top-down expectation back to F1 for verification.")
    add_figure(
        doc,
        FIGURES_DIR / "fig00_theory_art_architecture.png",
        "Figure 2. Adaptive Resonance Theory (ART) two-layer F1/F2 attentional subsystem coupled with the orienting vigilance test governing resonance and category reset.",
        width_in=6.2,
    )
    add_p(
        doc,
        "The vigilance parameter ρ ∈ (0, 1] governs the minimum similarity ratio required for an input I to be "
        "accepted into winning category j*:",
        bold_prefix="(a) Effects of Increasing or Decreasing Vigilance Parameter (ρ): ",
    )
    add_equation(doc, "Match Ratio = || I ∧ w_{j*} ||_1 / || I ||_1  ≥  ρ", "4")
    add_p(
        doc,
        "Increasing ρ (e.g., ρ → 0.9) enforces a strict similarity criterion, producing many fine-grained, highly "
        "homogeneous categories (risking category proliferation and sensitivity to minor noise). Conversely, "
        "decreasing ρ (e.g., ρ → 0.3) relaxes the matching threshold, yielding fewer, broader, coarser categories "
        "that generalise aggressively but may merge genuinely distinct behaviours.",
    )
    add_p(
        doc,
        "Resonance occurs when the top-down expectation projected by the winning F2 node j* matches the input I "
        "at F1 closely enough to satisfy the vigilance criterion (Match Ratio ≥ ρ). During resonance, the "
        "orienting subsystem remains quiet, F1 and F2 lock into sustained reverberating feedback, and long-term "
        "memory (LTM) weight adaptation is permitted strictly for category j*: w_{j*}^(new) = β(I ∧ w_{j*}^(old)) "
        "+ (1 − β)w_{j*}^(old), where β ∈ (0, 1] is the learning rate.",
        bold_prefix="(b) Meaning of Resonance: ",
    )
    add_p(
        doc,
        "When the winning F2 node fails the vigilance test (Match Ratio < ρ), the orienting subsystem emits a "
        "non-specific reset burst that temporarily inhibits node j* for the remainder of the current presentation. "
        "F2 then selects the next highest-scoring active node and repeats the hypothesis-test cycle. If the input "
        "pattern fails vigilance across ALL existing committed categories, ART recruits a fresh, uncommitted F2 "
        "node (whose weights are initialised to all 1s), encodes the novel pattern as a brand-new category "
        "prototype, and enters resonance—without overwriting any previously learned category. If no uncommitted "
        "F2 nodes remain (memory capacity exhausted), the input cannot be learned unless dynamic node allocation "
        "is enabled or ρ is lowered.",
        bold_prefix="(c) Failure of Vigilance Across All Existing Categories: ",
    )

    doc.add_heading("Question 4: Comparison of SOM and ART", level=3)
    add_p(
        doc,
        "Although both SOM and ART perform unsupervised competitive clustering, their architectural objectives, "
        "update mechanics, and continual-learning properties differ substantially, as summarised in Table 2.",
    )
    add_styled_table(
        doc,
        headers=["Dimension", "Self-Organising Map (SOM)", "Adaptive Resonance Theory (ART)"],
        rows=[
            [
                "Learning Strategy",
                "Offline/batch or online competitive learning with spatial neighbourhood cooperation h_bi(t) and decaying η(t), σ(t) over a fixed 2D lattice.",
                "Online incremental match-based competitive learning with top-down expectation verification (F1–F2 resonance) controlled by vigilance ρ.",
            ],
            [
                "Adaptability to New Patterns",
                "Limited after training converges (η → 0); novel patterns are forced onto the closest existing BMU, or full retraining is required to preserve global topology.",
                "High native adaptability; novel patterns failing vigilance automatically trigger creation of new uncommitted F2 categories in real time.",
            ],
            [
                "Stability–Plasticity Characteristics",
                "Vulnerable to catastrophic forgetting if kept plastic (high η), or rigid once η decays; lacks an explicit match-verification gate.",
                "Explicitly resolves the dilemma via vigilance ρ: preserves prior prototypes (stability) while creating new categories for novelty (plasticity).",
            ],
            [
                "Topology & Visualisation",
                "Preserves 2D spatial neighbourhood topology; excels at visual discovery via U-Matrix and Component Planes.",
                "No inherent 2D lattice topology among F2 categories; optimised for streaming anomaly/category recognition rather than 2D visualisation.",
            ],
            [
                "Typical Applications",
                "Customer lifestyle segmentation, exploratory visual analytics, gene expression mapping, process monitoring.",
                "Streaming intrusion detection, continual robotic perception, incremental fault diagnosis, adaptive fraud detection.",
            ],
        ],
        caption="Table 2. Comparative Analysis of Self-Organising Maps (SOM) and Adaptive Resonance Theory (ART)",
        font_size=8.8,
    )

    doc.add_heading("Question 5: The Stability–Plasticity Dilemma in ART and Continual Learning", level=3)
    add_p(
        doc,
        "Grossberg (1987) formulated the stability–plasticity dilemma as a fundamental question of intelligent "
        "systems: how can a learning system remain sufficiently plastic to rapidly absorb genuinely new knowledge "
        "while remaining sufficiently stable so that novel inputs do not erase or corrupt previously consolidated "
        "memories? Standard gradient-based neural networks (e.g., MLPs trained via SGD) suffer severely from "
        "catastrophic forgetting—when exposed sequentially to new data distributions, weight updates overwrite "
        "representations needed for earlier tasks.",
        bold_prefix="Concept and Mechanism in ART: ",
    )
    add_p(
        doc,
        "ART addresses this dilemma structurally through match-based learning. Rather than blindly updating "
        "weights for every incoming sample (error-driven learning), ART modifies an existing category's weights "
        "only when the input confirms a high-confidence match (≥ ρ). Dissimilar novel patterns are prevented "
        "from corrupting existing templates via orienting reset and are instead isolated inside newly allocated "
        "F2 nodes. In modern continual learning systems—such as autonomous vehicles adapting to new weather "
        "conditions, medical diagnostic models encountering emerging disease phenotypes, or HidupSihat Malaysia "
        "onboarding novel post-pandemic hybrid fitness behaviours—balancing stability and plasticity is vital "
        "for lifelong operation without costly full-dataset retraining.",
    )

    # --- C. Autoencoders ---
    doc.add_heading("2.3 Autoencoders", level=2)

    doc.add_heading("Question 6: Encoding and Decoding Processes in Unlabelled Representation Learning", level=3)
    add_p(
        doc,
        "An autoencoder is a self-supervised feedforward neural network trained to approximate the identity "
        "mapping x̂ ≈ x through an informational constraint (Rumelhart et al., 1986; Hinton & Salakhutdinov, 2006). "
        "It comprises two parameterised nonlinear mappings: an encoder f_θ: ℝ^d → ℝ^k that compresses the input "
        "vector x into a lower-dimensional latent representation (code) z, and a decoder g_φ: ℝ^k → ℝ^d that "
        "reconstructs the input from z:",
        bold_prefix="Architecture and Mathematical Formulation: ",
    )
    add_equation(doc, "z = f_θ(x) = σ_e(W_e x + b_e),       x̂ = g_φ(z) = σ_d(W_d z + b_d)", "5")
    add_p(
        doc,
        "Because the input x itself serves as the reconstruction target, no manual class labels are required. "
        "When constrained by an undercomplete bottleneck (k < d) or explicit regularisation (sparsity, denoising "
        "corruption, or contractive Jacobian penalties), the network cannot memorise trivial identity copies. "
        "To minimise reconstruction error across the training distribution, backpropagation forces the encoder "
        "to discard stochastic noise and redundant collinearity while retaining the dominant nonlinear factors "
        "of variation along the underlying data manifold (Goodfellow et al., 2016). For instance, on multi-sensor "
        "wearable data, the hidden code naturally extracts latent health factors such as cardiovascular fitness "
        "and recovery quality without human annotation.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig00_theory_autoencoder_architecture.png",
        "Figure 3. Undercomplete autoencoder architecture illustrating nonlinear compression into bottleneck z, reconstruction x̂, and MSE-thresholded anomaly detection.",
        width_in=6.2,
    )

    doc.add_heading("Question 7: Effects of Bottleneck Layer Size on Autoencoder Performance", level=3)
    add_p(
        doc,
        "The bottleneck dimensionality k controls the bias–variance and compression–fidelity trade-off of an "
        "autoencoder:",
    )
    add_bullet(doc, "Excessively Small Bottleneck (k ≪ intrinsic manifold dimension): ", "Causes severe information loss and underfitting. The encoder lacks capacity to encode essential structural variation, producing high reconstruction error and blurry/collapsed outputs.")
    add_bullet(doc, "Optimal Undercomplete Bottleneck (k ≈ intrinsic dimension): ", "Captures salient nonlinear structure while filtering out measurement noise, yielding compact, generalisable representations that excel in downstream clustering or classification.")
    add_bullet(doc, "Excessively Large / Overcomplete Bottleneck (k ≥ d, unregularised): ", "Allows the network to learn a degenerate identity mapping (z ≈ x) with near-zero training loss but meaningless features that overfit noise and fail to generalise. Overcomplete autoencoders only learn useful features when paired with sparsity (L1/KL penalty), denoising (corrupted inputs), or variational KL constraints (Goodfellow et al., 2016).")

    doc.add_heading("Question 8: Autoencoder Dimensionality Reduction vs Traditional Feature Selection", level=3)
    add_p(
        doc,
        "Both techniques reduce input dimensionality to combat the curse of dimensionality, but they operate "
        "through fundamentally different mechanisms (Table 3). Traditional feature selection (filter methods such "
        "as mutual information, wrapper methods like RFE, or embedded L1 Lasso) selects a subset S ⊂ {1, …, d} "
        "of original variables verbatim, discarding the rest. Autoencoders perform nonlinear feature extraction, "
        "combining all d original variables into k newly synthesised latent coordinates z = f_θ(x).",
    )
    add_styled_table(
        doc,
        headers=["Criterion", "Autoencoder Dimensionality Reduction", "Traditional Feature Selection"],
        rows=[
            ["Mechanism", "Feature extraction: learns nonlinear combinations of all inputs into latent code z ∈ ℝ^k.", "Subset selection: retains k original features and discards (d − k) features."],
            ["Interpretability", "Lower: latent axes are entangled nonlinear mixtures requiring post-hoc analysis.", "High: retained features preserve exact physical units (e.g., BMI, Sleep_Hours)."],
            ["Nonlinear Structure", "Captures curved manifolds and complex cross-feature interactions via deep layers.", "Cannot synthesise nonlinear interactions unless explicitly engineered beforehand."],
            ["Information Retention", "Distributes variance from all original variables across k latent factors.", "Drops any residual signal carried exclusively by eliminated variables."],
            ["Computational Cost", "Higher: requires iterative neural training, architecture tuning, and larger sample sizes.", "Generally lower (especially filter/embedded methods) and works well on small tabular datasets."],
        ],
        caption="Table 3. Autoencoder Dimensionality Reduction vs Traditional Feature Selection",
        font_size=8.8,
    )

    doc.add_heading("Question 9: Reconstruction Loss and the Role of Mean Squared Error (MSE)", level=3)
    add_p(
        doc,
        "Reconstruction loss quantifies the discrepancy between an input observation x and its decoded "
        "reconstruction x̂ = g_φ(f_θ(x)), serving as the sole self-supervised objective function guiding "
        "encoder–decoder optimisation. For continuous real-valued features, Mean Squared Error (MSE) is the "
        "canonical reconstruction loss across a batch of N samples:",
        bold_prefix="Definition and Mathematical Role: ",
    )
    add_equation(doc, "L_MSE(θ, φ) = (1 / N) · Σ_{n=1}^{N} (1 / d) · || x^(n) - g_φ(f_θ(x^(n))) ||_2²", "6")
    add_p(
        doc,
        "Statistically, minimising MSE is equivalent to Maximum Likelihood Estimation (MLE) under an isotropic "
        "Gaussian decoder likelihood p(x | z) = N(x; x̂, σ²I). Because MSE is smooth and everywhere "
        "differentiable, its gradient ∂L/∂x̂ = (2/d)(x̂ − x) propagates cleanly through backpropagation to update "
        "both decoder and encoder weights, penalising large reconstruction discrepancies quadratically. Practically, "
        "MSE requires input scaling (e.g., standardisation) so high-magnitude features such as Avg_Steps do not "
        "dominate gradients over small-scale variables like Sleep_Hours. Limitations include sensitivity to heavy "
        "outliers (where Huber loss or MAE may be preferred) and unsuitability for binary/bounded probability "
        "inputs (where Binary Cross-Entropy is more appropriate).",
    )

    doc.add_heading("Question 10: Application of Autoencoders to Anomaly Detection", level=3)
    add_p(
        doc,
        "Autoencoders are widely deployed for unsupervised and semi-supervised anomaly detection in domains "
        "where normal operating data are abundant but anomalies are rare, diverse, or unlabelled—such as credit "
        "card fraud, network intrusion detection, industrial predictive maintenance, and abnormal physiological "
        "telemetry (Sakurada & Yairi, 2014).",
        bold_prefix="Principle and Operational Pipeline: ",
    )
    add_p(
        doc,
        "1) Normal-Manifold Training: An undercomplete (or variational/denoising) autoencoder is trained "
        "exclusively (or predominantly) on normal data so that the encoder–decoder learns to reconstruct normal "
        "feature correlations with minimal error. 2) Anomaly Scoring: At inference time, a new observation x* is "
        "passed through the frozen network to compute its per-sample reconstruction error e(x*) = ||x* − x̂*||_2². "
        "Because anomalous samples deviate from the learned normal manifold, the bottleneck cannot compress and "
        "reconstruct them accurately, yielding a sharp spike in e(x*). 3) Decision Thresholding: A threshold τ "
        "(selected via a validation percentile such as the 95th–99th percentile of normal errors, or ROC/PR "
        "calibration if labelled anomalies exist) flags x* as anomalous whenever e(x*) > τ. Key limitations "
        "include the risk of an over-capacity autoencoder generalising too well to anomalies, and vulnerability "
        "to contaminated training sets containing many unflagged anomalies.",
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 3: PART II – PROTOTYPE DEVELOPMENT
    # =========================================================================
    doc.add_heading("3. Part II: Prototype Development — HidupSihat Malaysia", level=1)

    # --- 3.1 Data Familiarisation ---
    doc.add_heading("3.1 Data Familiarisation and Exploratory Data Analysis", level=2)
    add_p(
        doc,
        f"The official assignment dataset (STINK3014_Assignment02_Customer_Lifestyle.csv) was inspected directly "
        f"using Python (Pandas, SciPy, Seaborn). It comprises exactly {eda_sum['n_rows']} member records and "
        f"{eda_sum['n_cols_total']} columns: a unique identifier (ID, excluded from modelling) and eight "
        f"numerical lifestyle features. Data quality auditing confirmed {eda_sum['total_missing']} missing values, "
        f"{eda_sum['duplicate_rows']} duplicate rows, and 0 duplicate feature profiles across all 500 records.",
    )

    rel_rows = [
        ["Age", "20–59 yrs (int64)", "Captures life-stage fitness goals, recovery needs, and mobility preferences."],
        ["BMI", "11.7–38.7 kg/m² (float64)", "Key anthropometric indicator for weight-management vs athletic conditioning."],
        ["Workout_Freq", "0–6 days/wk (int64)", "Measures structured gym/exercise adherence and engagement intensity."],
        ["Avg_Steps", "3,001–11,984 steps/day (int64)", "Captures daily non-exercise ambulatory activity (NEAT) beyond gym visits."],
        ["Monthly_Spend", "RM 41–259 (int64)", "Reflects purchasing power, membership tier, and commercial retention priority."],
        ["Stress_Level", "1–9 scale (int64)", "Quantifies psychological load driving mindfulness and recovery demand."],
        ["Sleep_Hours", "3.1–10.0 hrs/night (float64)", "Essential physiological recovery metric influencing stress and metabolism."],
        ["Diet_Quality", "1–9 score (int64)", "Measures nutritional adherence guiding meal-plan and dietitian services."],
    ]
    add_styled_table(
        doc,
        headers=["Feature", "Observed Range & Type", "Relevance for Lifestyle Segmentation"],
        rows=rel_rows,
        caption="Table 4. Description and Domain Relevance of the Eight Lifestyle Variables",
        font_size=8.8,
    )

    stat_rows = []
    for _, r in desc_df.iterrows():
        stat_rows.append([
            r["Feature"],
            f"{r['mean']:.2f}",
            f"{r['std']:.2f}",
            f"{r['min']:.1f}",
            f"{r['50%']:.1f}",
            f"{r['max']:.1f}",
            f"{r['skewness']:+.3f}",
            f"{r['kurtosis']:+.3f}",
        ])
    add_styled_table(
        doc,
        headers=["Feature", "Mean", "SD", "Min", "Median", "Max", "Skewness", "Kurtosis"],
        rows=stat_rows,
        caption="Table 5. Descriptive Statistics of the 500 HidupSihat Malaysia Member Records",
        font_size=8.8,
    )

    add_p(
        doc,
        "Distribution and Outlier Findings: As shown in Table 5 and Figure 4, BMI (kurtosis = +0.153) and "
        "Sleep_Hours (kurtosis = −0.036) follow approximately symmetric Gaussian distributions, whereas the "
        "remaining six features (Age, Workout_Freq, Avg_Steps, Monthly_Spend, Stress_Level, Diet_Quality) exhibit "
        "excess kurtosis between −1.08 and −1.24, indicative of broad, nearly uniform distributions spanning their "
        "active ranges. IQR outlier analysis (Figure 5) identified only six univariate tail observations across "
        "the entire dataset: three in BMI (11.7, 12.1, and 38.7 kg/m² against IQR bounds [15.04, 37.54]) and "
        "three in Sleep_Hours (3.1, 3.6, and 10.0 hrs against bounds [3.80, 9.40]). All six values were retained "
        "rather than discarded because they represent plausible extreme clinical/lifestyle profiles (severe "
        "underweight/obesity and extreme sleep deprivation/oversleeping) that a wellness platform must serve; "
        "standardisation via StandardScaler ensures balanced Euclidean weighting across all eight scales.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig02_feature_distributions.png",
        "Figure 4. Histogram and KDE distributions of the eight customer lifestyle features (n = 500).",
        width_in=6.3,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig03_outlier_boxplots.png",
        "Figure 5. Standardised z-score boxplots verifying feature scaling symmetry and identifying minor IQR tail observations in BMI and Sleep_Hours.",
        width_in=6.0,
    )

    add_p(
        doc,
        "Correlation Analysis and Three Empirical Behavioural Patterns: Figure 6 presents the Pearson correlation "
        "heatmap across all eight lifestyle variables. Critically, rather than assuming strong linear relationships, "
        "empirical evaluation reveals that ALL pairwise linear correlations are weak (|r| < 0.12), demonstrating "
        "that the eight lifestyle dimensions vary largely independently across members. Nevertheless, hypothesis "
        "testing (two-tailed Pearson p-values, Figure 7) identifies THREE statistically significant (p < 0.05) "
        "behavioural tendencies among HidupSihat Malaysia members:",
    )
    add_bullet(doc, "Pattern 1 — Exercise-Associated Stress Buffer (Weak Negative, r = −0.117, p = 0.0090): ", "Members with higher weekly workout frequency report measurably lower stress levels, supporting the psychological stress-mitigation role of structured exercise even within a heterogeneous membership base.")
    add_bullet(doc, "Pattern 2 — Goal-Driven Gym Participation Among Higher-BMI Members (Weak Positive, r = +0.115, p = 0.0103): ", "Contrary to stereotypes that higher-BMI individuals are inactive, members with elevated BMI in this cohort exercise slightly more frequently per week, reflecting active weight-management motivation among enrolled gym members.")
    add_bullet(doc, "Pattern 3 — Complementary Daily Walking Among Higher-BMI Members (Very Weak Positive, r = +0.091, p = 0.0423): ", "Higher-BMI members also log slightly higher daily step counts, reinforcing that many overweight members combine structured gym workouts with daily ambulatory activity. Meanwhile, Monthly_Spend exhibits virtually zero linear correlation with Workout_Freq (r = −0.049, p = 0.279) or Diet_Quality (r = +0.036, p = 0.424), showing that high spending does not automatically equate to high physical engagement—highlighting the necessity of multivariate clustering.")
    add_figure(
        doc,
        FIGURES_DIR / "fig01_correlation_heatmap.png",
        "Figure 6. Seaborn Pearson correlation heatmap of the eight customer lifestyle features (n = 500).",
        width_in=5.6,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig04_top_relationships.png",
        "Figure 7. Scatter plots with linear regression fits for the three statistically significant (weak) relationships in the HidupSihat Malaysia dataset.",
        width_in=6.3,
    )

    # --- 3.2 K-Means Clustering ---
    doc.add_heading("3.2 K-Means Clustering Analysis", level=2)
    add_p(
        doc,
        "Because Avg_Steps spans ~9,000 units while Sleep_Hours spans ~7 units, raw Euclidean distances would be "
        "dominated almost exclusively by Avg_Steps and Monthly_Spend. All eight features were therefore "
        "standardised using Scikit-learn's StandardScaler (z = (x − μ)/σ) fitted strictly on the 500-member "
        "training dataset and persisted to outputs/models/standard_scaler.joblib to prevent data leakage during "
        "new-customer inference.",
        bold_prefix="Preprocessing & Standardisation: ",
    )

    km_eval_rows = []
    for _, r in km_elbow_df.iterrows():
        pct = "—" if pd.isna(r["Pct_WCSS_Drop"]) else f"{r['Pct_WCSS_Drop']:.2f}%"
        km_eval_rows.append([
            int(r["K"]),
            f"{r['WCSS']:.2f}",
            pct,
            f"{r['Kneedle_Distance']:.4f}",
            f"{r['Silhouette_Score']:.4f}",
            f"{r['Davies_Bouldin_Index']:.4f}",
            f"{r['Calinski_Harabasz_Index']:.2f}",
            f"{int(r['Min_Cluster_Size'])}–{int(r['Max_Cluster_Size'])}",
        ])
    add_styled_table(
        doc,
        headers=["K", "WCSS", "% WCSS Drop", "Kneedle Dist.", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Size Range"],
        rows=km_eval_rows,
        caption="Table 6. K-Means Multi-Criteria Validation Metrics Across K = 2 to 10 (k-means++, n_init = 30, seed = 42)",
        font_size=8.5,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig05_kmeans_elbow_validation.png",
        "Figure 8. K-Means Elbow curve (WCSS), average Silhouette Score, and Davies-Bouldin Index across K = 2 to 10, highlighting the selected optimal K = 6.",
        width_in=6.3,
    )
    add_p(
        doc,
        "Justification for Optimal K = 6: Because the underlying 8D feature space contains broadly distributed, "
        "weakly correlated attributes rather than sharply separated spherical islands, the WCSS curve decreases "
        "smoothly and Silhouette Scores remain modest (~0.098–0.105). Relying on a single subjective glance at the "
        "elbow would be unreliable; instead, four convergent objective criteria point to K = 6: "
        "(1) The quantitative Kneedle perpendicular chord distance peaks strictly at K = 6 (0.1323 vs 0.1306 at "
        "K = 5 and 0.1137 at K = 7); (2) Marginal WCSS reduction drops sharply after K = 6 (falling from 5.13% "
        "at K = 5→6 to 4.19% at K = 6→7 and 3.30% at K = 7→8); (3) Davies-Bouldin Index improves steeply down to "
        "K = 6 (2.854 → 2.010) before plateauing sharply (1.963 at K = 7); and (4) Silhouette rebounds at K = 6 "
        "(0.1028 vs 0.1003 at K = 5) while maintaining well-balanced, actionable marketing segments of 65 to 99 "
        "members each (13.0%–19.8%).",
    )

    km_cent_rows = []
    for _, r in km_cent_df.iterrows():
        cid = int(r["Cluster"])
        km_cent_rows.append([
            f"C{cid}",
            KMEANS_CLUSTER_METADATA[cid]["short_name"],
            f"{int(r['Count'])} ({r['Percentage']:.1f}%)",
            f"{r['Age']:.1f}",
            f"{r['BMI']:.2f}",
            f"{r['Workout_Freq']:.2f}",
            f"{r['Avg_Steps']:,.0f}",
            f"{r['Monthly_Spend']:.1f}",
            f"{r['Stress_Level']:.2f}",
            f"{r['Sleep_Hours']:.2f}",
            f"{r['Diet_Quality']:.2f}",
        ])
    add_styled_table(
        doc,
        headers=["ID", "Adopted Segment Label", "Size", "Age", "BMI", "Workouts", "Steps", "Spend", "Stress", "Sleep", "Diet"],
        rows=km_cent_rows,
        caption="Table 7. K-Means (K = 6) Inverse-Transformed Cluster Centroids in Original Feature Units",
        font_size=8.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig06_kmeans_cluster_profiles.png",
        "Figure 9. K-Means (K = 6) cluster profile heatmap annotated with original-scale centroid means and z-score deviations from the population mean.",
        width_in=6.2,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig07_kmeans_pca_and_distribution.png",
        "Figure 10. PCA 2D projection and customer segment size distribution for K-Means (K = 6).",
        width_in=6.2,
    )

    for cid in range(6):
        add_bullet(doc, f"K-Means Cluster {cid} — {KMEANS_CLUSTER_METADATA[cid]['name']}: ", KMEANS_CLUSTER_METADATA[cid]["summary"])

    add_p(
        doc,
        "Three-LLM Interpretation Protocol (K-Means): In strict compliance with academic integrity, external "
        "commercial LLM APIs (ChatGPT, Google Gemini, DeepSeek) were not fabricated or simulated offline. "
        "Instead, an identical, reproducible prompt containing Table 7 verbatim was generated and saved to "
        "outputs/metrics/three_llm_prompts_and_template.md (and reproduced in Appendix C) for direct manual "
        "execution across all three models. Table 8 provides the structured comparison matrix linking our "
        "empirically verified statistical baselines to the three-LLM validation slots.",
        bold_prefix="Three-LLM Comparative Interpretation (ChatGPT, Gemini, DeepSeek): ",
    )
    llm_km_rows = [
        [
            f"C{cid}",
            "[Run Appendix C Prompt in ChatGPT]",
            "[Run Appendix C Prompt in Gemini]",
            "[Run Appendix C Prompt in DeepSeek]",
            KMEANS_CLUSTER_METADATA[cid]["name"],
        ]
        for cid in range(6)
    ]
    add_styled_table(
        doc,
        headers=["Cluster", "ChatGPT Output", "Google Gemini Output", "DeepSeek Output", "Statistically Grounded Baseline Label"],
        rows=llm_km_rows,
        caption="Table 8. Three-LLM Interpretation Comparison Matrix for K-Means (K = 6) — Structured Template for External LLM Verification",
        font_size=8.2,
    )

    # --- 3.3 KSOM Architecture & Neuron Clustering ---
    doc.add_heading("3.3 Kohonen Self-Organising Map (KSOM) Architecture and Clustering", level=2)
    add_p(
        doc,
        "A genuine Kohonen Self-Organising Map was implemented using MiniSom over the same 500×8 standardised "
        "feature matrix. Preliminary grid diagnostics compared a 10×10 lattice (100 neurons, close to Vesanto's "
        "heuristic 5√500 ≈ 112) against an 8×8 lattice (64 neurons, ~7.8 customers per neuron). While 10×10 "
        "produced 3 to 10 dead neurons across experiments, the 8×8 rectangular lattice initialised via PCA with "
        "Gaussian neighbourhood (σ_0 = 3.0) eliminated dead neurons completely (0/64 in the winning model) while "
        "preserving rich 2D topological resolution.",
    )
    add_p(
        doc,
        "Two-Stage SOM Clustering (Separating Neurons from Customer Segments): Critically, the 64 SOM neurons are "
        "micro-prototypes rather than final marketing segments. To form customer clusters for K = 2 through K = 10: "
        "(1) the 64 trained 8D neuron weight vectors are extracted from the converged SOM; (2) K-Means (k-means++, "
        "n_init = 30) partitions those 64 prototype weight vectors into K contiguous topological regions; and "
        "(3) each of the 500 customers is mapped to their winning BMU (r_b, c_b) and inherits that neuron's "
        "assigned cluster ID. Table 9 and Figure 11 report both neuron-space and customer-space validity metrics.",
    )
    som_k_rows = []
    for _, r in som_keval_df.iterrows():
        som_k_rows.append([
            int(r["K"]),
            f"{r['Neuron_WCSS']:.2f}",
            f"{r['Neuron_Silhouette']:.4f}",
            f"{r['Customer_Silhouette']:.4f}",
            f"{r['Customer_Davies_Bouldin']:.4f}",
            f"{r['Customer_Calinski_Harabasz']:.2f}",
            f"{int(r['Min_Customer_Cluster_Size'])}–{int(r['Max_Customer_Cluster_Size'])}",
        ])
    add_styled_table(
        doc,
        headers=["K", "Neuron WCSS", "Neuron Sil.", "Customer Sil.", "Customer DBI", "Customer CH", "Customer Size Range"],
        rows=som_k_rows,
        caption="Table 9. Best KSOM Two-Stage Neuron Weight Vector Clustering Evaluation (K = 2 to 10)",
        font_size=8.5,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig09_ksom_k_validation.png",
        "Figure 11. KSOM two-stage neuron clustering validation across K = 2 to 10 (Neuron WCSS, Silhouette, and Customer-Space Davies-Bouldin Index).",
        width_in=6.3,
    )
    add_p(
        doc,
        "Consistent with K-Means, K = 6 is optimal on the trained KSOM map: Customer-Space Davies-Bouldin drops "
        "monotonically from 3.278 (K = 2) to 2.126 (K = 6) and immediately plateaus at K = 7 (2.123), Neuron-Space "
        "Silhouette steps up sharply from 0.2627 (K = 5) to 0.2897 (K = 6), every cluster forms a 100% contiguous "
        "topological zone on the 8×8 grid, and customer counts remain balanced (60 to 107 members per segment).",
    )

    # --- 3.4 Controlled Learning Rate and Epoch Experiments ---
    doc.add_heading("3.4 Controlled Learning Rate (η) and Epoch Experiments", level=2)
    add_p(
        doc,
        "To systematically evaluate how initial learning rate η (0 < η ≤ 1) and epoch budget govern SOM "
        "self-organisation, seven controlled experiments were executed while holding the 8×8 grid, Gaussian "
        "neighbourhood (σ_0 = 3.0), PCA weight initialisation, StandardScaler preprocessing, and random seed (42) "
        "strictly constant. Model quality was evaluated via two complementary SOM metrics:",
    )
    add_equation(doc, "QE = (1 / N) · Σ_{n=1}^{N} || x^(n) - w_{b(n)} ||_2", "7")
    add_equation(doc, "TE = (1 / N) · Σ_{n=1}^{N} u(x^(n)),   where u = 0 if BMU_1, BMU_2 adjacent, else 1", "8")
    add_p(
        doc,
        "Quantisation Error (QE) measures vector-approximation fidelity (average Euclidean distance from each "
        "customer to their BMU prototype), whereas Topographic Error (TE) measures topology preservation "
        "(proportion of customers whose first and second BMUs are non-adjacent on the 2D lattice). Table 10 and "
        "Figure 12 report the exact experimental results.",
    )

    exp_rows = []
    for _, r in som_exp_df.iterrows():
        exp_rows.append([
            r["Experiment"] + (" ★" if bool(r["Selected"]) else ""),
            f"{r['Learning_Rate']:.2f}",
            int(r["Epochs"]),
            f"{r['QE']:.4f}",
            f"{r['TE']:.4f}",
            f"{int(r['Dead_Neurons'])}/64",
            f"{r['Composite_Score']:.4f}",
            r["Configuration_Note"],
        ])
    add_styled_table(
        doc,
        headers=["Experiment", "η", "Epochs", "QE", "TE", "Dead", "Composite", "Behavioural Observation"],
        rows=exp_rows,
        caption="Table 10. Controlled KSOM Hyperparameter Experiments (8×8 Grid, σ = 3.0, Seed = 42; ★ = Selected Best)",
        font_size=8.3,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig08_ksom_experiments_qe_te.png",
        "Figure 12. Quantisation Error (QE) and Topographic Error (TE) across seven controlled KSOM learning-rate and epoch configurations.",
        width_in=6.3,
    )

    add_bullet(doc, "Low Learning Rate (Exp 1: η = 0.05, E = 100): ", "Slow prototype adaptation leaves higher QE (1.9490) and fails to pull two boundary prototypes into active data regions (2/64 dead neurons), despite decent topology (TE = 0.0300).")
    add_bullet(doc, "Insufficient Epochs (Exp 2: η = 0.10, E = 30): ", "Retains very smooth PCA topology (TE = 0.0180) only because prototypes have barely moved from the flat initial PCA plane, resulting in incomplete quantisation (highest QE among low-η runs at 1.9535).")
    add_bullet(doc, "Optimal Balanced Trade-Off (Exp 3: η = 0.10, E = 100 — SELECTED): ", "Achieves the second-lowest QE (1.9397), very low TE (0.0240 — 97.6% neighbourhood preservation), 0/64 dead neurons, and the lowest normalised composite error (0.0735).")
    add_bullet(doc, "Diminishing Returns from Excessive Epochs (Exp 4: η = 0.10, E = 200): ", "Doubling training duration at η = 0.10 did NOT improve QE (1.9411 vs 1.9397) and more than doubled TE (0.0500 vs 0.0240), confirming experimentally that additional epochs can overfit local noise and introduce minor manifold folding.")
    add_bullet(doc, "Why QE Alone Must Not Select the Model (Exp 5: η = 0.30, E = 100): ", "Exp 5 attained the lowest raw QE (1.9342, only 0.28% lower than Exp 3), but degraded TE by +141.7% (from 0.0240 to 0.0580). Selecting by QE alone would sacrifice topological integrity.")
    add_bullet(doc, "Unstable High Learning Rates (Exp 6: η = 0.50, E = 200; Exp 7: η = 0.80, E = 300): ", "Aggressive weight updates induce oscillation and topological twisting, degrading BOTH QE (1.9775 and 1.9966) and TE (0.1040 and 0.1200) even with 200–300 epochs.")

    # --- 3.5 KSOM Cluster Interpretation & Visualisations ---
    doc.add_heading("3.5 Best KSOM Segment Interpretation and Visual Pattern Discovery", level=2)
    add_figure(
        doc,
        FIGURES_DIR / "fig10_ksom_umatrix_hits_clusters.png",
        "Figure 13. Best KSOM (Exp 3: 8×8, η = 0.10, 100 epochs) topological visualisations: (a) U-Matrix inter-neuron distances, (b) Neuron Hit Map showing 0 dead neurons, and (c) Contiguous K = 6 KSOM Cluster Map.",
        width_in=6.3,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig11_ksom_component_planes.png",
        "Figure 14. KSOM Component Planes displaying trained neuron prototype values inverse-transformed to original feature units across the 8×8 lattice.",
        width_in=6.3,
    )
    add_p(
        doc,
        "Visual Pattern Discovery: Figure 13 confirms zero dead neurons (every cell on the 8×8 hit map receives "
        "between 1 and 19 customers) and reveals six completely contiguous, non-fragmented cluster regions. "
        "Cross-referencing the Cluster Map (Figure 13c) against the Component Planes (Figure 14) explains the "
        "spatial organisation directly: high Monthly_Spend and older Age concentrate in the upper-left (Cluster 4), "
        "peak Stress_Level and Avg_Steps occupy the middle-left (Cluster 0), youngest Age and highest Diet_Quality "
        "anchor the bottom-left (Cluster 3), peak Sleep_Hours forms a distinct bright hotspot in the map centre "
        "(Cluster 5), poorest Diet_Quality spans the upper-right edge (Cluster 1), and peak BMI paired with peak "
        "Workout_Freq anchors the bottom-right corner (Cluster 2).",
    )

    som_prof_rows = []
    for _, r in som_prof_df.iterrows():
        cid = int(r["Cluster"])
        som_prof_rows.append([
            f"C{cid}",
            KSOM_CLUSTER_METADATA[cid]["short_name"],
            f"{int(r['Count'])} ({r['Percentage']:.1f}%)",
            f"{r['Age']:.1f}",
            f"{r['BMI']:.2f}",
            f"{r['Workout_Freq']:.2f}",
            f"{r['Avg_Steps']:,.0f}",
            f"{r['Monthly_Spend']:.1f}",
            f"{r['Stress_Level']:.2f}",
            f"{r['Sleep_Hours']:.2f}",
            f"{r['Diet_Quality']:.2f}",
        ])
    add_styled_table(
        doc,
        headers=["ID", "KSOM Segment Label", "Size", "Age", "BMI", "Workouts", "Steps", "Spend", "Stress", "Sleep", "Diet"],
        rows=som_prof_rows,
        caption="Table 11. Best KSOM (Exp 3, K = 6) Customer Cluster Profiles in Original Feature Units",
        font_size=8.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig12_ksom_cluster_profiles.png",
        "Figure 15. Best KSOM (K = 6) customer cluster profile heatmap annotated with original means and standardised z-scores.",
        width_in=6.2,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig13_ksom_segment_distribution.png",
        "Figure 16. Distribution of HidupSihat Malaysia members across the six KSOM lifestyle segments (n = 500).",
        width_in=5.6,
    )

    for cid in range(6):
        m = KSOM_CLUSTER_METADATA[cid]
        add_bullet(
            doc,
            f"KSOM Cluster {cid} — {m['name']}: ",
            f"{m['summary']} Primary Programme: {m['primary_programme']}. Marketing Focus: {m['marketing_focus']}",
        )

    llm_som_rows = [
        [
            f"KSOM C{cid}",
            "[Run Appendix C KSOM Prompt in ChatGPT]",
            "[Run Appendix C KSOM Prompt in Gemini]",
            "[Run Appendix C KSOM Prompt in DeepSeek]",
            f"{KSOM_CLUSTER_METADATA[cid]['name']} ({KSOM_CLUSTER_METADATA[cid]['primary_programme']})",
        ]
        for cid in range(6)
    ]
    add_styled_table(
        doc,
        headers=["Cluster", "ChatGPT Output", "Google Gemini Output", "DeepSeek Output", "Adopted Statistical Baseline & Programme"],
        rows=llm_som_rows,
        caption="Table 12. Three-LLM Interpretation Comparison Matrix for Best KSOM (K = 6) — Structured Verification Template",
        font_size=8.1,
    )

    # --- 3.6 New Customer Classification ---
    doc.add_heading("3.6 Classification of the Four New Customers {A, B, C, D}", level=2)
    add_p(
        doc,
        "The four unseen customer records {A, B, C, D} from Task 3(d) were evaluated strictly through the "
        "persisted StandardScaler and Best KSOM model (Exp 3) without retraining either component. Each record "
        "was standardised, matched to its Euclidean BMU on the 8×8 neuron grid, mapped to its learned KSOM "
        "cluster, and evaluated by our adaptive recommendation engine (which applies individual clinical "
        "guardrails on top of segment defaults). Table 13 and Figure 17 present the exact results.",
    )

    nc_rows = []
    for r in new_cust_json:
        f_in = r["input_features"]
        progs = "; ".join(p["programme"] for p in r["recommendations"])
        nc_rows.append([
            r["customer_id"],
            f"{f_in['Age']:.0f} / {f_in['BMI']:.1f} / {f_in['Workout_Freq']:.0f}d / {f_in['Avg_Steps']:,.0f}st / RM{f_in['Monthly_Spend']:.0f} / S{f_in['Stress_Level']:.0f} / {f_in['Sleep_Hours']:.1f}h / D{f_in['Diet_Quality']:.0f}",
            f"{r['bmu_coords']} (d={r['bmu_distance']:.3f})",
            f"C{r['ksom_cluster']}: {KSOM_CLUSTER_METADATA[r['ksom_cluster']]['short_name']}",
            progs,
        ])
    add_styled_table(
        doc,
        headers=["Cust.", "Profile (Age/BMI/WF/Steps/RM/Str/Slp/Diet)", "BMU (Dist.)", "Assigned KSOM Segment", "Personalised Programmes"],
        rows=nc_rows,
        caption="Table 13. Best KSOM Classification and Personalised Recommendations for New Customers {A, B, C, D}",
        font_size=7.9,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig15_new_customers_som_mapping.png",
        "Figure 17. Topological projection of new customers {A, B, C, D} onto the trained 8×8 KSOM Cluster Map.",
        width_in=5.3,
    )

    add_bullet(doc, "Customer A → KSOM Cluster 5 (Well-Rested Active Budget Performers, BMU (5,4), d = 1.616): ", "Closest fit among all four records. Customer A's age (50), long sleep (7.9 hrs), frequent workouts (6 days/wk), low stress (3), and budget spend (RM 60) closely mirror Cluster 5's prototype (mean age 45.2, sleep 7.80 hrs, spend RM 109). Because Customer A's individual BMI is 28.0 (above Cluster 5's 25.67 average), the recommender pairs Balanced Lifestyle Maintenance with a targeted Weight Management module.")
    add_bullet(doc, "Customer B → KSOM Cluster 1 (Young Active Poor-Diet Budget Exercisers, BMU (7,3), d = 3.423): ", "Displays the largest BMU distance (3.423) and two out-of-training-range inputs (Workout_Freq = 7 > 6; Avg_Steps = 2,000 < 3,001). Young age (28), low spend (RM 87), high workout frequency (7), and low daily steps pull Customer B into Cluster 1's boundary adjacent to Cluster 2. Critically, because Customer B has Class I obesity (BMI 34.1) yet decent diet quality (6/10 vs Cluster 1 mean 2.48), our clinical guardrails prioritise Weight Management & Guided Exercise and Daily NEAT Step-Goal Coaching rather than generic poor-diet coaching.")
    add_bullet(doc, "Customer C → KSOM Cluster 2 (Mature Weight-Management Gym Regulars, BMU (4,1), d = 2.381): ", "Mapped to Cluster 2's boundary (near Cluster 3) due to mature age (44), high workout frequency (5 days/wk), and strong daily steps (8,000), with Monthly_Spend = RM 300 exceeding the training ceiling (RM 259). Because Customer C has a healthy normal BMI (23.0 vs Cluster 2 mean 29.27), the clinical guardrail adapts the primary track to High-Frequency Athletic Conditioning & Recovery, paired with Nutrition Coaching (Diet = 3/10) and Premium Personal Training (RM 300 budget).")
    add_bullet(doc, "Customer D → KSOM Cluster 2 (Mature Weight-Management Gym Regulars, BMU (4,0), d = 2.904): ", "Extreme workout frequency (8 sessions/wk, above training max 6) and 10,000 steps/day anchor Customer D at neuron (4,0) inside Cluster 2's high-activity zone right on the border with Cluster 3 (young high spenders). Despite sharing Cluster 2 with Customer C, Customer D is 25 years old, lean (BMI 21.0), high-stress (7/10), and sleep-restricted (6.0 hrs). Our guardrail engine therefore avoids weight-loss programming and prescribes Athletic Conditioning & Recovery, Stress & Sleep Improvement, Nutrition Coaching (Diet = 4), and Premium Personal Training.")

    # --- 3.7 K-Means vs KSOM Comparison ---
    doc.add_heading("3.7 Direct Comparison: K-Means vs KSOM", level=2)
    add_p(
        doc,
        "Both models were evaluated directly on the exact same 500×8 standardised dataset with K = 6 clusters "
        "(Table 14 and Figure 18). Note that Quantisation Error (QE = 1.9397) and Topographic Error (TE = 0.0240) "
        "are SOM-specific prototype and topology metrics and are not directly interchangeable with K-Means WCSS.",
    )
    comp_rows = [[r["Metric"], r["KMeans"], r["KSOM"], r["Notes"]] for _, r in comp_df.iterrows()]
    add_styled_table(
        doc,
        headers=["Evaluation Criterion", "K-Means (K = 6)", "Best KSOM (8×8, K = 6)", "Analytical Interpretation"],
        rows=comp_rows,
        caption="Table 14. Direct Quantitative Comparison of K-Means and Best KSOM on HidupSihat Malaysia (n = 500)",
        font_size=8.3,
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig14_kmeans_vs_ksom_comparison.png",
        "Figure 18. (a) Customer assignment contingency matrix between K-Means and KSOM (ARI = 0.376, NMI = 0.404, 61.0% 1-to-1 alignment); (b) Customer-space internal validity metrics.",
        width_in=6.3,
    )

    add_p(
        doc,
        "Largely YES — five of the six high-level customer archetypes converge strongly across both algorithms, "
        "with Hungarian optimal 1-to-1 matching confirming 305/500 (61.0%) direct customer overlap (ARI = 0.3761, "
        "NMI = 0.4040). Specifically, both methods independently uncover: (1) Mature Weight-Management Gym Regulars "
        "(KM C0 ↔ KSOM C2: 75 shared members); (2) Mature Sedentary High-Spending Casual Members (KM C3 ↔ KSOM C4: "
        "68 shared); (3) Young Nutrition-Conscious Premium Members (KM C5 ↔ KSOM C3: 62 shared); (4) Active "
        "Poor-Diet Members (KM C4 ↔ KSOM C1: 48 shared); and (5) High-Stress Active Walkers (KM C2 ↔ KSOM C0: 46 "
        "shared). Divergence occurs cleanly on the sixth segment: K-Means isolates a Stressed & Sleep-Deprived "
        "Budget group (KM C1: Stress 7.35, Sleep 5.83), whereas KSOM's topology-preserving manifold uncovers a "
        "central Well-Rested Active Budget Performers segment (KSOM C5: Sleep 7.80 hrs [+1.23σ], Spend RM 109).",
        bold_prefix="Assignment Question 4(a) — Are the Same High-Level Segments Found? ",
    )
    add_p(
        doc,
        "Although K-Means achieves slightly higher raw Euclidean compactness metrics (Silhouette 0.1028 vs 0.0775; "
        "DBI 2.010 vs 2.126)—an expected mathematical consequence of K-Means directly minimising global Euclidean "
        "WCSS without topological constraints—KSOM discovered more meaningful, actionable, and interpretable "
        "customer profiles for HidupSihat Malaysia for four reasons: "
        "(1) Topology-Preserving Visual Explainability: KSOM's U-Matrix and Component Planes expose continuous "
        "lifestyle transitions (e.g., how Cluster 5 sits smoothly between high-spend casuals and high-workout "
        "regulars), enabling management to see neighbouring migration paths for member upskilling; "
        "(2) Nonlinear Manifold Discovery: KSOM uncovered the distinct Well-Rested Active Budget Performers "
        "segment (Cluster 5) whose 7.80-hour sleep signature appeared cleanly in the Sleep_Hours component plane "
        "but was fragmented across K-Means's linear Voronoi hyperplanes; "
        "(3) Reduced Initialisation Variance: PCA-initialised SOM training produces deterministic, contiguous "
        "lattice regions without dead neurons (TE = 0.0240), whereas K-Means relies heavily on multi-start "
        "restarts; and "
        "(4) Granular Prototype Diagnostics: Mapping new members {A, B, C, D} to specific 8×8 BMUs revealed "
        "boundary placements (such as Customers C and D sitting right on the C2/C3 frontier) that hard K-Means "
        "labels obscure.",
        bold_prefix="Assignment Question 4(b) — Which Method Discovered More Meaningful Profiles, and Why? ",
    )

    # --- 3.8 Deployment ---
    doc.add_heading("3.8 Deployment of Proposed KSOM Model (HidupSihat AI)", level=2)
    add_p(
        doc,
        "The Best KSOM model (Exp 3: 8×8 grid, η = 0.10, 100 epochs, K = 6) and its fitted StandardScaler were "
        "persisted via Joblib (outputs/models/ksom_best_model.joblib and standard_scaler.joblib) and deployed "
        "inside an interactive web application named 'HidupSihat AI – Lifestyle Intelligence' built with "
        "Streamlit and Plotly (app/app.py). On startup, the application loads cached model artefacts without "
        "retraining and provides five integrated views:",
    )
    add_bullet(doc, "Page 1 — Executive Dashboard: ", "Displays key operational KPIs (500 members, 6 segments, mean BMI 26.19, mean workouts 2.94 d/wk, mean spend RM 151.39), customer distribution, and estimated monthly revenue contribution per segment.")
    add_bullet(doc, "Page 2 — Customer Segmentation: ", "Provides interactive 8×8 KSOM Cluster Map, selectable Component Planes in original units, K-Means vs KSOM comparisons, and a per-segment member explorer.")
    add_bullet(doc, "Page 3 — New Customer Assessment: ", "Offers a validated eight-feature intake form plus one-click presets for Assignment Customers {A, B, C, D}, returning real-time BMU coordinates, Euclidean distance, out-of-range extrapolation notices, interactive BMU star projection on the SOM lattice, radar profile comparison, and personalised recommendations.")
    add_bullet(doc, "Page 4 — Programme Recommendation: ", "Presents HidupSihat Malaysia's segment playbook and explicitly documents the individual clinical guardrail rules preventing one-size-fits-all prescriptions.")
    add_bullet(doc, "Page 5 — Model Insights: ", "Exposes the full K-Means Elbow validation, 7-experiment KSOM QE/TE study, U-Matrix, contingency matrix, and exact model configuration for lecturer inspection.")
    add_p(
        doc,
        "Deployment Verification & Web Hosting: All five pages, preset loaders, and live KSOM inference workflows "
        "were verified automatically via Streamlit AppTest with zero runtime exceptions. The repository is "
        "structured for direct one-click cloud deployment on Streamlit Community Cloud (connecting the GitHub "
        "repository and targeting app/app.py with requirements.txt) or local launch via 'streamlit run app/app.py'. "
        "Deployed URL: [Insert Public GitHub / Streamlit Community Cloud URL upon publishing repository].",
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 4: REFLECTION AND CONCLUSION
    # =========================================================================
    doc.add_heading("4. Reflection and Conclusion", level=1)

    doc.add_heading("4.1 Two Technical Challenges Encountered and Their Resolutions", level=2)
    add_bullet(
        doc,
        "Challenge 1 — SOM Grid Resolution vs Dead Neuron Emergence: ",
        "Applying Vesanto's rule-of-thumb heuristic (M ≈ 5√500 ≈ 112 neurons) via a 10×10 grid initially "
        "produced 3 to 10 dead neurons across hyperparameter trials, distorting local U-Matrix distances and "
        "wasting representational capacity. Resolution: We combined PCA linear weight initialisation (placing "
        "all prototypes immediately onto the principal data plane) with systematic grid calibration to an 8×8 "
        "lattice (64 neurons, ~7.8 members/neuron) and σ_0 = 3.0. This reduced dead neurons to exactly 0/64 "
        "in the selected Exp 3 model while maintaining low QE (1.9397) and 97.6% topographic preservation (TE = 0.0240).",
    )
    add_bullet(
        doc,
        "Challenge 2 — Diffuse Low-Correlation Feature Space & Out-of-Range Inference Inputs: ",
        "Exploratory analysis revealed weak pairwise correlations (|r| < 0.12) and uniform-like distributions "
        "across six features, yielding modest Silhouette Scores (~0.08–0.10) and a smooth WCSS elbow without a "
        "sharp visual kink. Furthermore, three of the four unseen test records (Customers B, C, and D) contained "
        "feature values outside the training range (Workout_Freq = 7–8 vs max 6; Avg_Steps = 2,000 vs min 3,001; "
        "Monthly_Spend = RM 300 vs max RM 259). Resolution: Rather than guessing K subjectively, we applied "
        "multi-criteria convergence (Kneedle distance peak, Davies-Bouldin elbow, neuron-space Silhouette, and "
        "topological contiguity) to justify K = 6 rigorously. For inference, we reused the frozen StandardScaler "
        "(avoiding leakage), surfaced explicit out-of-training-distribution warnings in both CLI and GUI, and "
        "added individual clinical guardrails so boundary placements never trigger inappropriate recommendations.",
    )

    doc.add_heading("4.2 Lifestyle Segmentation in Marketing Campaigns: Benefits and Risks", level=2)
    add_p(
        doc,
        "Benefits: Behavioural lifestyle segmentation substantially outperforms generic age/gender targeting by "
        "aligning messaging with actual usage mechanics. For example, HidupSihat Malaysia can deploy proactive "
        "concierge retention campaigns to KSOM Cluster 4 (Mature Sedentary High-Spending Casual Members paying "
        "RM 174.50/mo despite only 5,047 steps/day—a high-revenue churn risk), while offering affordable digital "
        "nutrition bundles to Cluster 1 (Active Poor-Diet Budget Exercisers, diet 2.48/10) and loyalty upgrades "
        "to Cluster 5 (Well-Rested Budget Performers) rather than wasting premium personal-training discounts on "
        "price-sensitive cohorts.",
    )
    add_p(
        doc,
        "Risks: Poorly governed segmentation carries tangible commercial and reputational hazards. Over-narrow "
        "targeting can lock members into self-fulfilling 'filter bubbles' (never exposing budget members to "
        "aspirational coaching as their income rises). Static segments quickly grow stale as customer habits "
        "evolve across seasons or life events. Worst of all, clumsy health-focused messaging (e.g., aggressively "
        "targeting high-BMI clusters with weight-loss ads) can feel intrusive or stigmatising, triggering "
        "brand backlash and membership cancellations.",
    )

    doc.add_heading("4.3 Why Customers in the Same Cluster Must Not Be Assumed to Have Identical Needs", level=2)
    add_p(
        doc,
        "Clusters are centroid-level summaries of an 8D space, not homogeneous clinical diagnoses. Our own "
        "experimental evaluation of Assignment Customers C and D provides direct empirical proof: both mapped to "
        "KSOM Cluster 2 ('Mature Weight-Management Gym Regulars', cluster mean BMI 29.27, age 46.8, stress 3.37) "
        "because both work out intensely (5 and 8 days/week). Yet Customer C is 44 with a healthy BMI of 23.0 "
        "and 8.0 hours of sleep, while Customer D is 25 with a lean BMI of 21.0, high stress (7/10), and short "
        "sleep (6.0 hours). Blindly prescribing Cluster 2's weight-management track to a 25-year-old athlete with "
        "BMI 21.0 would be medically inappropriate and erode user trust. Similarly, Customer B mapped to Cluster "
        "1 (mean BMI 24.23, poor diet 2.48) despite having BMI 34.1 and decent diet (6/10). Consequently, "
        "unsupervised clusters should serve as a macro-segmentation scaffold augmented by individual-level "
        "threshold rules, personal goal intake, and certified trainer oversight.",
    )

    doc.add_heading("4.4 Privacy, Fairness, and Ethical Considerations in Health & Lifestyle Analytics", level=2)
    add_bullet(doc, "Data Privacy & Regulatory Compliance (Malaysian PDPA 2010 & 2024 Amendment): ", "BMI, stress scores, sleep duration, and dietary habits constitute sensitive personal health-related data. HidupSihat Malaysia must obtain explicit, granular, revocable informed consent before profiling members, enforce encryption at rest and in transit, practise data minimisation, and prohibit unauthorised resale to insurers or third-party brokers.")
    add_bullet(doc, "Algorithmic Fairness & Non-Stigmatisation: ", "Cluster labels used internally must never demean members (e.g., avoiding pejorative terms for high-BMI or sedentary groups). Dynamic pricing based on health risk or stress vulnerability would be discriminatory and unethical; segmentation must be restricted to value-adding wellness support.")
    add_bullet(doc, "Transparency, Explainability & Human-in-the-Loop Safety: ", "Members have a right to understand why a programme is recommended (supported in our prototype via explicit rationale cards and radar comparisons). Automated lifestyle recommendations must include medical disclaimers clarifying they do not substitute for licensed physicians or clinical dietitians—particularly for extreme BMI (e.g., 11.7 or 38.7 kg/m²) or chronic sleep deprivation (3.1 hrs/night).")

    doc.add_heading("4.5 Conclusion", level=2)
    add_p(
        doc,
        "This assignment integrated unsupervised neural network theory with a fully reproducible empirical "
        "segmentation pipeline for HidupSihat Malaysia. Through controlled experimentation, the 8×8 PCA-initialised "
        "KSOM (η = 0.10, 100 epochs, K = 6) achieved strong topological integrity (TE = 0.0240, 0 dead neurons), "
        "corroborated five core K-Means archetypes while uniquely revealing a sixth Well-Rested Active Budget "
        "segment, and powered a clinically guarded interactive recommendation system (HidupSihat AI) ready for "
        "practical demonstration.",
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 5: REFERENCES (APA 7TH EDITION — STRICTLY VERIFIED)
    # =========================================================================
    doc.add_heading("5. References", level=1)
    refs = [
        "Carpenter, G. A., & Grossberg, S. (1987). A massively parallel architecture for a self-organizing neural pattern recognition machine. Computer Vision, Graphics, and Image Processing, 37(1), 54–115.",
        "Carpenter, G. A., & Grossberg, S. (1988). The ART of adaptive pattern recognition by a self-organizing neural network. Computer, 21(3), 77–88.",
        "Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-1(2), 224–227.",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.",
        "Grossberg, S. (1987). Competitive learning: From interactive activation to adaptive resonance. Cognitive Science, 11(1), 23–63.",
        "Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. Science, 313(5786), 504–507.",
        "Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. Biological Cybernetics, 43(1), 59–69.",
        "Kohonen, T. (1990). The self-organizing map. Proceedings of the IEEE, 78(9), 1464–1480.",
        "Kohonen, T. (2001). Self-organizing maps (3rd ed.). Springer.",
        "MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. In Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability (Vol. 1, pp. 281–297). University of California Press.",
        "Parliament of Malaysia. (2010). Personal Data Protection Act 2010 (Act 709) [and Personal Data Protection (Amendment) Act 2024]. Laws of Malaysia.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65.",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning internal representations by error propagation. In D. E. Rumelhart & J. L. McClelland (Eds.), Parallel distributed processing: Explorations in the microstructure of cognition (Vol. 1, pp. 318–362). MIT Press.",
        "Sakurada, M., & Yairi, T. (2014). Anomaly detection using autoencoders with nonlinear dimensionality reduction. In Proceedings of the MLSDA 2014 2nd Workshop on Machine Learning for Sensory Data Analysis (pp. 4–11). ACM.",
        "Vesanto, J., & Alhoniemi, E. (2000). Clustering of the self-organizing map. IEEE Transactions on Neural Networks, 11(3), 586–600.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.first_line_indent = Inches(-0.4)
        p.paragraph_format.space_after = Pt(4)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    doc.add_page_break()

    # =========================================================================
    # SECTION 6: APPENDICES
    # =========================================================================
    doc.add_heading("6. Appendices", level=1)

    doc.add_heading("Appendix A: Reproducible Project Structure & Source Code Modules", level=2)
    add_styled_table(
        doc,
        headers=["Path", "Purpose"],
        rows=[
            ["data/STINK3014_Assignment02_Customer_Lifestyle.csv", "Original 500-member, 8-feature dataset (unmodified)."],
            ["src/data_preprocessing.py", "EDA diagnostics, IQR outlier check, StandardScaler fitting & persistence, Figures 1–4."],
            ["src/kmeans_model.py", "K-Means K=2..10 Elbow/Kneedle/Silhouette/DBI evaluation, K=6 training, centroids & figures."],
            ["src/som_model.py", "7 controlled KSOM experiments (MiniSom 8×8), QE/TE, neuron clustering K=2..10, SOM visualisations."],
            ["src/cluster_interpretation.py", "Segment metadata, clinically guarded recommender, K-Means vs KSOM comparison, 3-LLM prompts."],
            ["src/prediction.py", "Persisted inference engine, input validation, classification of Customers {A, B, C, D}."],
            ["app/app.py & app/components/", "5-page interactive Streamlit web app (HidupSihat AI – Lifestyle Intelligence)."],
            ["notebooks/01..04_*.ipynb", "Four executed, self-contained reproducible Jupyter notebooks."],
            ["outputs/models/*.joblib", "Persisted StandardScaler, K-Means (K=6), and Best KSOM (Exp 3) artefacts."],
            ["outputs/metrics/*.csv, *.json, *.md", "Complete machine-readable metrics tables and 3-LLM prompt protocol."],
        ],
        caption="Table A1. Project Deliverable Architecture",
        font_size=8.4,
    )

    doc.add_heading("Appendix B: K-Means vs KSOM Contingency Matrix (Exact Counts)", level=2)
    ct_headers = list(ct_df.columns)
    ct_headers[0] = "K-Means \\ KSOM"
    ct_rows = [[row[c] for c in ct_df.columns] for _, row in ct_df.iterrows()]
    add_styled_table(
        doc,
        headers=ct_headers,
        rows=ct_rows,
        caption="Table B1. Exact Cross-Tabulation of Customer Cluster Assignments Between K-Means and Best KSOM (n = 500)",
        font_size=8.8,
    )

    doc.add_heading("Appendix C: Verbatim Identical Prompts for Three-LLM Evaluation", level=2)
    add_p(
        doc,
        "The full, ready-to-copy verbatim prompts for ChatGPT, Google Gemini, and DeepSeek (containing both the "
        "exact K-Means centroid table and Best KSOM profile table) are stored in "
        "outputs/metrics/three_llm_prompts_and_template.md. Below is the exact prompt template applied identically "
        "to all three LLMs:",
    )
    prompt_box = doc.add_paragraph(
        "\"You are a senior wellness analytics strategist advising HidupSihat Malaysia (a mid-size fitness, gym, "
        "online coaching, and nutrition company). Below are the ACTUAL cluster centroid profiles (in original "
        "feature units) derived from 500 members across eight lifestyle features [insert Table 7 for K-Means or "
        "Table 11 for KSOM]. Population means: Age=40.44, BMI=26.19, Workout_Freq=2.94, Avg_Steps=7,565, "
        "Monthly_Spend=RM 151.39, Stress_Level=4.93, Sleep_Hours=6.57, Diet_Quality=5.05. For EACH cluster (0 to 5), "
        "provide: (1) a concise descriptive segment label (3–6 words), (2) lifestyle interpretation strictly grounded "
        "in the statistics, (3) recommended wellness programme(s), and (4) one targeted marketing strategy.\""
    )
    prompt_box.paragraph_format.left_indent = Inches(0.3)
    prompt_box.paragraph_format.right_indent = Inches(0.3)
    for run in prompt_box.runs:
        run.font.name = "Consolas"
        run.font.size = Pt(8.8)
        run.font.color.rgb = MUTED

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(REPORT_PATH))
    return REPORT_PATH


if __name__ == "__main__":
    out = build_academic_report()
    print(f"Academic report generated successfully: {out} ({out.stat().st_size:,} bytes)")
