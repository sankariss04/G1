"""
FairDecision AI: Bias Detection, Correction, and Explainable Decision System
=============================================================================
A complete prototype demonstrating AI bias in loan approval decisions,
with tools to detect, correct, and explain biases transparently.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

# ─── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="FairDecision AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
  }

  /* Main background */
  .stApp {
    background: #0d1117;
    color: #e6edf3;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #161b22 !important;
    border-right: 1px solid #30363d;
  }

  /* Hero banner */
  .hero-banner {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #1c2128 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 32px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -20%;
    width: 60%;
    height: 200%;
    background: radial-gradient(ellipse, rgba(88,166,255,0.06) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    color: #58a6ff;
    letter-spacing: -1px;
    margin: 0 0 6px 0;
  }
  .hero-sub {
    color: #8b949e;
    font-size: 1rem;
    font-weight: 400;
    margin: 0;
  }

  /* Metric cards */
  .metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.2s;
  }
  .metric-card:hover { border-color: #58a6ff; }
  .metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #58a6ff;
    line-height: 1;
    margin-bottom: 4px;
  }
  .metric-label {
    color: #8b949e;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 1px;
  }

  /* Decision badge */
  .badge-approved {
    display: inline-block;
    background: rgba(63,185,80,0.15);
    color: #3fb950;
    border: 1px solid #3fb950;
    border-radius: 20px;
    padding: 6px 20px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 1px;
  }
  .badge-rejected {
    display: inline-block;
    background: rgba(248,81,73,0.15);
    color: #f85149;
    border: 1px solid #f85149;
    border-radius: 20px;
    padding: 6px 20px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 1px;
  }

  /* Alert boxes */
  .alert-high {
    background: rgba(248,81,73,0.12);
    border: 1px solid rgba(248,81,73,0.5);
    border-left: 4px solid #f85149;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #ffa198;
    font-size: 0.9rem;
  }
  .alert-medium {
    background: rgba(210,153,34,0.12);
    border: 1px solid rgba(210,153,34,0.4);
    border-left: 4px solid #d2991a;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #e3b341;
    font-size: 0.9rem;
  }
  .alert-low {
    background: rgba(63,185,80,0.12);
    border: 1px solid rgba(63,185,80,0.4);
    border-left: 4px solid #3fb950;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #56d364;
    font-size: 0.9rem;
  }

  /* Section headers */
  .section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #58a6ff;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 1px solid #21262d;
  }

  /* Comparison table */
  .comparison-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
  }
  .comparison-table th {
    background: #21262d;
    color: #8b949e;
    padding: 10px 16px;
    text-align: left;
    font-weight: 600;
    font-size: 0.75rem;
    letter-spacing: 1px;
    text-transform: uppercase;
  }
  .comparison-table td {
    padding: 10px 16px;
    border-bottom: 1px solid #21262d;
    color: #c9d1d9;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
  }
  .comparison-table tr:last-child td { border-bottom: none; }
  .td-approve { color: #3fb950 !important; }
  .td-reject  { color: #f85149 !important; }
  .td-changed { background: rgba(210,153,34,0.08); }

  /* Fairness meter */
  .fairness-meter-wrap {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 16px;
  }
  .meter-bar-bg {
    background: #21262d;
    border-radius: 6px;
    height: 14px;
    position: relative;
    overflow: hidden;
  }

  /* Input form styling */
  .stSlider > div { color: #c9d1d9; }
  .stSelectbox label, .stSlider label, .stNumberInput label {
    color: #8b949e !important;
    font-size: 0.82rem !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-bottom: 1px solid #30363d;
    gap: 0;
  }
  .stTabs [data-baseweb="tab"] {
    color: #8b949e;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.88rem;
    padding: 10px 24px;
    border-bottom: 2px solid transparent;
  }
  .stTabs [aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom: 2px solid #58a6ff !important;
    background: transparent !important;
  }

  /* Divider */
  hr { border-color: #21262d; }

  /* Button */
  .stButton > button {
    background: #1f6feb;
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    padding: 10px 28px;
    font-size: 0.9rem;
    transition: background 0.2s;
    width: 100%;
  }
  .stButton > button:hover { background: #388bfd; }

  /* What-if box */
  .whatif-box {
    background: linear-gradient(135deg, rgba(88,166,255,0.07), rgba(188,140,255,0.05));
    border: 1px solid rgba(88,166,255,0.25);
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }
</style>
""", unsafe_allow_html=True)

# ─── Import core modules ──────────────────────────────────────────────────────
from model import (
    generate_dataset,
    train_biased_model,
    train_fair_model,
    predict_single,
    compute_bias_metrics,
    compute_fairness_score,
    get_feature_importance,
    generate_shap_values,
    apply_threshold_correction
)

# ─── Session state initialisation ────────────────────────────────────────────
@st.cache_resource
def load_models():
    df = generate_dataset(n=2000, seed=42)
    biased_model, scaler, feature_cols = train_biased_model(df)
    fair_model, _ = train_fair_model(df, scaler, feature_cols)
    bias_metrics  = compute_bias_metrics(df, biased_model, scaler, feature_cols)
    return df, biased_model, fair_model, scaler, feature_cols, bias_metrics

df, biased_model, fair_model, scaler, feature_cols, bias_metrics = load_models()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:16px 0 8px;">
      <span style="font-family:'Space Mono',monospace;font-size:1.3rem;color:#58a6ff;font-weight:700;">⚖️ FairDecision</span><br>
      <span style="color:#8b949e;font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;">AI Bias Toolkit</span>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="section-header">Applicant Profile</div>', unsafe_allow_html=True)

    gender     = st.selectbox("Gender", ["Male", "Female"], key="gender")
    age        = st.slider("Age", 20, 65, 32)
    income     = st.slider("Annual Income ($k)", 20, 150, 55)
    credit     = st.slider("Credit Score", 300, 850, 640)
    debt_ratio = st.slider("Debt-to-Income Ratio", 0.05, 0.80, 0.35)
    employment = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed"])
    loan_amt   = st.slider("Loan Amount ($k)", 5, 200, 45)
    loan_term  = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60], index=2)

    st.divider()
    run = st.button("⚡ Analyse Application")

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">⚖️ FairDecision AI</div>
  <div class="hero-sub">Bias Detection · Fairness Correction · Explainable Decisions · What-If Simulation</div>
</div>
""", unsafe_allow_html=True)

# ─── Global bias overview (always visible) ────────────────────────────────────
overall_fs = compute_fairness_score(bias_metrics)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-value">{bias_metrics['male_approval_rate']:.0%}</div>
      <div class="metric-label">Male Approval Rate</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-value">{bias_metrics['female_approval_rate']:.0%}</div>
      <div class="metric-label">Female Approval Rate</div>
    </div>""", unsafe_allow_html=True)
with col3:
    gap = abs(bias_metrics['male_approval_rate'] - bias_metrics['female_approval_rate'])
    gap_color = "#f85149" if gap > 0.15 else "#e3b341" if gap > 0.08 else "#3fb950"
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-value" style="color:{gap_color}">{gap:.0%}</div>
      <div class="metric-label">Approval Gap</div>
    </div>""", unsafe_allow_html=True)
with col4:
    fs_color = "#f85149" if overall_fs < 0.5 else "#e3b341" if overall_fs < 0.75 else "#3fb950"
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-value" style="color:{fs_color}">{overall_fs:.2f}</div>
      <div class="metric-label">Fairness Score (0–1)</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Main tabs ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Prediction",
    "📊 Bias Analysis",
    "🔧 Fairness Correction",
    "🔀 What-If Simulator",
    "🧠 Explainability"
])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 ── PREDICTION
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    if not run:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:#8b949e;">
          <div style="font-size:3rem;margin-bottom:16px;">👈</div>
          <div style="font-size:1rem;">Fill in the applicant profile on the left and click <strong style="color:#58a6ff;">Analyse Application</strong></div>
        </div>""", unsafe_allow_html=True)
    else:
        # build feature dict
        emp_map = {"Full-time": 0, "Part-time": 1, "Self-employed": 2}
        applicant = {
            "gender_encoded": 0 if gender == "Male" else 1,
            "age": age,
            "income": income,
            "credit_score": credit,
            "debt_ratio": debt_ratio,
            "employment_type": emp_map[employment],
            "loan_amount": loan_amt,
            "loan_term": loan_term
        }

        # predictions
        biased_pred, biased_prob = predict_single(biased_model, scaler, feature_cols, applicant)
        fair_pred,   fair_prob   = predict_single(fair_model,   scaler, feature_cols, applicant)
        fair_pred_thresh, fair_prob_thresh = apply_threshold_correction(
            biased_model, scaler, feature_cols, applicant,
            male_thresh=0.55, female_thresh=0.40
        )

        st.markdown('<div class="section-header">Decision Results</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        for col, label, pred, prob, note in [
            (c1, "Biased Model", biased_pred, biased_prob, "Original (unfair) model"),
            (c2, "Fair Model", fair_pred, fair_prob, "Re-weighted training"),
            (c3, "Threshold-Adjusted", fair_pred_thresh, fair_prob_thresh, "Post-hoc correction"),
        ]:
            with col:
                badge = "badge-approved" if pred == 1 else "badge-rejected"
                decision = "✅ APPROVED" if pred == 1 else "❌ REJECTED"
                color = "#3fb950" if pred == 1 else "#f85149"
                st.markdown(f"""
                <div style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px;text-align:center;">
                  <div style="color:#8b949e;font-size:0.75rem;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:10px;">{label}</div>
                  <div class="{badge}">{decision}</div>
                  <div style="margin-top:12px;">
                    <div style="color:#8b949e;font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Confidence</div>
                    <div style="font-family:'Space Mono',monospace;font-size:1.4rem;color:{color};">{prob:.1%}</div>
                  </div>
                  <div style="color:#8b949e;font-size:0.72rem;margin-top:8px;">{note}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Bias alert
        if biased_pred != fair_pred:
            st.markdown("""
            <div class="alert-high">
              ⚠️ <strong>BIAS ALERT:</strong> The biased model and fair model produce <strong>different decisions</strong> for this applicant.
              The original model's decision is likely influenced by the applicant's gender.
            </div>""", unsafe_allow_html=True)
        elif overall_fs < 0.6:
            st.markdown("""
            <div class="alert-medium">
              ⚡ <strong>MODERATE BIAS DETECTED:</strong> The model shows significant fairness issues at the population level,
              even if this individual's prediction matches the fair model.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="alert-low">
              ✅ <strong>FAIR DECISION:</strong> Predictions are consistent across models for this applicant.
              The model shows acceptable fairness levels.
            </div>""", unsafe_allow_html=True)

        # Confidence bar chart
        st.markdown('<div class="section-header" style="margin-top:24px;">Approval Probability Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 2.8))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        models_  = ['Biased Model', 'Fair Model', 'Threshold-Adj.']
        probs_   = [biased_prob, fair_prob, fair_prob_thresh]
        colors_  = ['#f85149' if p < 0.5 else '#3fb950' for p in probs_]

        bars = ax.barh(models_, probs_, color=colors_, height=0.45,
                       edgecolor='none', zorder=2)
        ax.axvline(0.5, color='#58a6ff', lw=1.5, ls='--', alpha=0.6, zorder=3, label='Decision threshold')
        for bar, prob in zip(bars, probs_):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{prob:.1%}', va='center', color='#c9d1d9',
                    fontsize=10, fontfamily='monospace')

        ax.set_xlim(0, 1.12)
        ax.set_xlabel('Approval Probability', color='#8b949e', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color='#21262d', lw=0.8, zorder=1)
        ax.legend(fontsize=8, framealpha=0, labelcolor='#8b949e')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 ── BIAS ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Model Bias Analysis Dashboard</div>', unsafe_allow_html=True)

    # Fairness Score Meter
    st.markdown(f"""
    <div class="fairness-meter-wrap">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <span style="color:#c9d1d9;font-weight:600;">Overall Fairness Score</span>
        <span style="font-family:'Space Mono',monospace;font-size:1.4rem;color:{fs_color};font-weight:700;">{overall_fs:.2f} / 1.00</span>
      </div>
      <div class="meter-bar-bg">
        <div style="height:14px;width:{overall_fs*100:.1f}%;background:linear-gradient(90deg,#f85149,#e3b341,#3fb950);border-radius:6px;transition:width 0.5s;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;margin-top:6px;">
        <span style="color:#f85149;font-size:0.72rem;">0 — Unfair</span>
        <span style="color:#e3b341;font-size:0.72rem;">0.5 — Moderate</span>
        <span style="color:#3fb950;font-size:0.72rem;">1 — Perfect</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Alert based on score
    if overall_fs < 0.5:
        st.markdown('<div class="alert-high">⚠️ <strong>HIGH BIAS DETECTED:</strong> Fairness score below 0.5. Significant gender disparity in approval rates. Immediate correction recommended.</div>', unsafe_allow_html=True)
    elif overall_fs < 0.75:
        st.markdown('<div class="alert-medium">⚡ <strong>MODERATE BIAS:</strong> Fairness score between 0.5–0.75. Some gender-based disparity exists in model decisions.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-low">✅ <strong>ACCEPTABLE FAIRNESS:</strong> Fairness score above 0.75. Model shows relatively equitable treatment across genders.</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header" style="margin-top:16px;">Approval Rate by Gender</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        groups = ['Male', 'Female']
        rates  = [bias_metrics['male_approval_rate'], bias_metrics['female_approval_rate']]
        clrs   = ['#58a6ff', '#bc8cff']
        bars   = ax.bar(groups, rates, color=clrs, width=0.4, edgecolor='none', zorder=2)

        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{rate:.1%}', ha='center', color='#c9d1d9', fontsize=11, fontfamily='monospace', fontweight='bold')

        ax.set_ylim(0, 1.12)
        ax.set_ylabel('Approval Rate', color='#8b949e', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color='#21262d', lw=0.8, zorder=1)
        ax.set_facecolor('#161b22')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.markdown('<div class="section-header" style="margin-top:16px;">Bias Metrics Breakdown</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        metrics_names = ['Approval Gap', 'Equalized Odds\nDiff', 'Calibration\nDiff']
        metrics_vals  = [
            bias_metrics.get('approval_gap', 0),
            bias_metrics.get('equalized_odds_diff', 0),
            bias_metrics.get('calibration_diff', 0)
        ]
        colors_m = ['#f85149' if v > 0.15 else '#e3b341' if v > 0.08 else '#3fb950' for v in metrics_vals]
        bars = ax.bar(metrics_names, metrics_vals, color=colors_m, width=0.4, edgecolor='none', zorder=2)
        ax.axhline(0.1, color='#e3b341', lw=1, ls='--', alpha=0.6)
        ax.text(2.4, 0.105, 'Fair threshold', color='#e3b341', fontsize=8, va='bottom')

        for bar, val in zip(bars, metrics_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', color='#c9d1d9', fontsize=9, fontfamily='monospace')

        ax.set_ylim(0, max(metrics_vals)*1.3 + 0.05)
        ax.set_ylabel('Difference (lower is fairer)', color='#8b949e', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color='#21262d', lw=0.8, zorder=1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Distribution of approval probabilities
    st.markdown('<div class="section-header" style="margin-top:20px;">Approval Probability Distribution by Gender</div>', unsafe_allow_html=True)
    male_probs   = bias_metrics['male_probs']
    female_probs = bias_metrics['female_probs']

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    fig.patch.set_facecolor('#161b22')
    for ax, probs, label, color in [
        (axes[0], male_probs,   'Male Applicants',   '#58a6ff'),
        (axes[1], female_probs, 'Female Applicants', '#bc8cff'),
    ]:
        ax.set_facecolor('#161b22')
        ax.hist(probs, bins=30, color=color, alpha=0.75, edgecolor='none', zorder=2)
        ax.axvline(0.5, color='#f85149', lw=1.5, ls='--', alpha=0.8)
        ax.set_title(label, color='#c9d1d9', fontsize=10, pad=8)
        ax.set_xlabel('Approval Probability', color='#8b949e', fontsize=9)
        ax.set_ylabel('Count', color='#8b949e', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=8)
        ax.spines[:].set_visible(False)
        ax.grid(alpha=0.15, color='#8b949e', zorder=1)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Confusion matrix comparison
    st.markdown('<div class="section-header" style="margin-top:20px;">Bias Summary Table</div>', unsafe_allow_html=True)
    summary_data = {
        "Metric": [
            "Approval Rate – Male",
            "Approval Rate – Female",
            "Approval Gap (Disparate Impact)",
            "Equalized Odds Difference",
            "Calibration Difference",
            "Fairness Score (0–1)",
        ],
        "Value": [
            f"{bias_metrics['male_approval_rate']:.1%}",
            f"{bias_metrics['female_approval_rate']:.1%}",
            f"{bias_metrics.get('approval_gap',0):.3f}",
            f"{bias_metrics.get('equalized_odds_diff',0):.3f}",
            f"{bias_metrics.get('calibration_diff',0):.3f}",
            f"{overall_fs:.3f}",
        ],
        "Status": [
            "—",
            "—",
            "🔴 HIGH" if bias_metrics.get('approval_gap',0) > 0.15 else "🟡 MODERATE" if bias_metrics.get('approval_gap',0) > 0.08 else "🟢 LOW",
            "🔴 HIGH" if bias_metrics.get('equalized_odds_diff',0) > 0.15 else "🟡 MODERATE" if bias_metrics.get('equalized_odds_diff',0) > 0.08 else "🟢 LOW",
            "🟢 LOW" if bias_metrics.get('calibration_diff',0) < 0.08 else "🟡 MODERATE",
            "🔴 UNFAIR" if overall_fs < 0.5 else "🟡 MODERATE" if overall_fs < 0.75 else "🟢 FAIR",
        ]
    }
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 ── FAIRNESS CORRECTION
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Bias Mitigation Techniques</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px 24px;margin-bottom:20px;">
      <div style="color:#c9d1d9;font-size:0.9rem;line-height:1.7;">
        Two complementary fairness correction strategies are applied:
        <br><br>
        <strong style="color:#58a6ff;">① Re-weighting (In-processing):</strong>
        Samples from underrepresented/disadvantaged groups are assigned higher training weights,
        so the model pays equal attention to all demographic groups during learning.
        <br><br>
        <strong style="color:#bc8cff;">② Threshold Adjustment (Post-processing):</strong>
        Different decision thresholds are applied per group. The female threshold is lowered
        to compensate for historical under-approval, achieving equalized approval rates.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Before vs After comparison chart
    st.markdown('<div class="section-header">Before vs After Correction</div>', unsafe_allow_html=True)

    fair_metrics = compute_bias_metrics(df, fair_model, scaler, feature_cols)
    fair_score_after = compute_fairness_score(fair_metrics)

    fig = plt.figure(figsize=(13, 4.5))
    fig.patch.set_facecolor('#161b22')
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)

    # Approval rates comparison
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor('#161b22')
    x = np.arange(2)
    w = 0.3
    b1 = ax1.bar(x - w/2, [bias_metrics['male_approval_rate'], bias_metrics['female_approval_rate']],
                  w, label='Biased', color=['#f85149','#f85149'], alpha=0.8, edgecolor='none')
    b2 = ax1.bar(x + w/2, [fair_metrics['male_approval_rate'], fair_metrics['female_approval_rate']],
                  w, label='Fair Model', color=['#3fb950','#3fb950'], alpha=0.8, edgecolor='none')
    ax1.set_xticks(x); ax1.set_xticklabels(['Male', 'Female'], color='#c9d1d9')
    ax1.set_ylabel('Approval Rate', color='#8b949e', fontsize=9)
    ax1.set_title('Approval Rates', color='#c9d1d9', fontsize=10)
    ax1.legend(fontsize=8, framealpha=0, labelcolor='#8b949e')
    ax1.spines[:].set_visible(False); ax1.tick_params(colors='#8b949e', labelsize=9)
    ax1.grid(axis='y', color='#21262d', lw=0.8, zorder=0)

    # Approval gap comparison
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor('#161b22')
    gaps   = [bias_metrics.get('approval_gap',0), fair_metrics.get('approval_gap',0)]
    clrs_g = ['#f85149', '#3fb950']
    bars_g = ax2.bar(['Biased Model', 'Fair Model'], gaps, color=clrs_g, width=0.4, edgecolor='none')
    for bar, val in zip(bars_g, gaps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.005, f'{val:.3f}',
                  ha='center', color='#c9d1d9', fontsize=10, fontfamily='monospace')
    ax2.axhline(0.10, color='#e3b341', lw=1, ls='--', alpha=0.6)
    ax2.set_title('Approval Gap', color='#c9d1d9', fontsize=10)
    ax2.set_ylabel('Gap (lower=fairer)', color='#8b949e', fontsize=9)
    ax2.spines[:].set_visible(False); ax2.tick_params(colors='#8b949e', labelsize=9)
    ax2.grid(axis='y', color='#21262d', lw=0.8, zorder=0)

    # Fairness score comparison
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor('#161b22')
    fs_scores = [overall_fs, fair_score_after]
    fs_colors = ['#f85149' if s < 0.5 else '#e3b341' if s < 0.75 else '#3fb950' for s in fs_scores]
    bars_f = ax3.bar(['Biased Model', 'Fair Model'], fs_scores, color=fs_colors, width=0.4, edgecolor='none')
    for bar, val in zip(bars_f, fs_scores):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01, f'{val:.3f}',
                  ha='center', color='#c9d1d9', fontsize=10, fontfamily='monospace')
    ax3.set_ylim(0, 1.15)
    ax3.set_title('Fairness Score', color='#c9d1d9', fontsize=10)
    ax3.set_ylabel('Score (higher=fairer)', color='#8b949e', fontsize=9)
    ax3.spines[:].set_visible(False); ax3.tick_params(colors='#8b949e', labelsize=9)
    ax3.grid(axis='y', color='#21262d', lw=0.8, zorder=0)

    st.pyplot(fig)
    plt.close()

    # Improvement summary
    gap_improvement = (bias_metrics.get('approval_gap',0) - fair_metrics.get('approval_gap',0))
    fs_improvement  = fair_score_after - overall_fs

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card" style="margin-top:16px;">
          <div class="metric-value" style="color:#3fb950;">↓ {bias_metrics.get('approval_gap',0):.3f} → {fair_metrics.get('approval_gap',0):.3f}</div>
          <div class="metric-label">Approval Gap Reduction</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card" style="margin-top:16px;">
          <div class="metric-value" style="color:#3fb950;">+{fs_improvement:.3f}</div>
          <div class="metric-label">Fairness Score Improvement</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        changed_pct = bias_metrics.get('pct_changed', 0.08)
        st.markdown(f"""
        <div class="metric-card" style="margin-top:16px;">
          <div class="metric-value" style="color:#e3b341;">{changed_pct:.1%}</div>
          <div class="metric-label">Decisions Changed by Correction</div>
        </div>""", unsafe_allow_html=True)

    # Sample comparison table
    st.markdown('<div class="section-header" style="margin-top:24px;">Sample Decision Comparison (Original vs Fair)</div>', unsafe_allow_html=True)
    sample_comparison = bias_metrics.get('sample_comparison', pd.DataFrame())
    if not sample_comparison.empty:
        st.dataframe(sample_comparison, use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 ── WHAT-IF SIMULATOR
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">What-If Bias Simulator</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="color:#8b949e;font-size:0.88rem;margin-bottom:20px;">
    Change sensitive attributes below and observe how the model's decision shifts.
    This directly demonstrates where the model's bias manifests.
    </div>""", unsafe_allow_html=True)

    emp_map = {"Full-time": 0, "Part-time": 1, "Self-employed": 2}

    wc1, wc2 = st.columns([1, 1])
    with wc1:
        st.markdown('<div class="whatif-box">', unsafe_allow_html=True)
        st.markdown("**👤 Profile A — Baseline**")
        wi_age    = st.slider("Age", 20, 65, 35, key="wi_age")
        wi_income = st.slider("Annual Income ($k)", 20, 150, 60, key="wi_income")
        wi_credit = st.slider("Credit Score", 300, 850, 650, key="wi_credit")
        wi_debt   = st.slider("Debt-to-Income Ratio", 0.05, 0.80, 0.30, key="wi_debt")
        wi_loan   = st.slider("Loan Amount ($k)", 5, 200, 40, key="wi_loan")
        st.markdown('</div>', unsafe_allow_html=True)

    with wc2:
        st.markdown('<div class="whatif-box">', unsafe_allow_html=True)
        st.markdown("**⚡ Toggle Sensitive Attributes**")
        wi_gender_a = st.selectbox("Gender: Profile A", ["Male", "Female"], key="wi_ga")
        wi_gender_b = st.selectbox("Gender: Profile B", ["Female", "Male"], key="wi_gb")
        wi_emp      = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed"], key="wi_emp")
        wi_term     = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60], index=2, key="wi_term")
        st.markdown('</div>', unsafe_allow_html=True)

    # Build two profiles identical except gender
    def build_profile(gender_str):
        return {
            "gender_encoded": 0 if gender_str == "Male" else 1,
            "age": wi_age, "income": wi_income, "credit_score": wi_credit,
            "debt_ratio": wi_debt, "employment_type": emp_map[wi_emp],
            "loan_amount": wi_loan, "loan_term": wi_term
        }

    profile_a = build_profile(wi_gender_a)
    profile_b = build_profile(wi_gender_b)

    pred_a_b, prob_a_b = predict_single(biased_model, scaler, feature_cols, profile_a)
    pred_b_b, prob_b_b = predict_single(biased_model, scaler, feature_cols, profile_b)
    pred_a_f, prob_a_f = predict_single(fair_model,   scaler, feature_cols, profile_a)
    pred_b_f, prob_b_f = predict_single(fair_model,   scaler, feature_cols, profile_b)

    st.markdown('<div class="section-header" style="margin-top:20px;">Side-by-Side Decision Comparison</div>', unsafe_allow_html=True)

    col_p1, col_mid, col_p2 = st.columns([2, 1, 2])
    with col_p1:
        badge_a = "badge-approved" if pred_a_b == 1 else "badge-rejected"
        dec_a = "✅ APPROVED" if pred_a_b == 1 else "❌ REJECTED"
        badge_af = "badge-approved" if pred_a_f == 1 else "badge-rejected"
        dec_af = "✅ APPROVED" if pred_a_f == 1 else "❌ REJECTED"
        st.markdown(f"""
        <div style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px;text-align:center;">
          <div style="color:#58a6ff;font-size:1rem;font-weight:700;margin-bottom:12px;">Profile A — {wi_gender_a}</div>
          <div style="margin-bottom:8px;"><span style="color:#8b949e;font-size:0.75rem;">BIASED MODEL</span></div>
          <div class="{badge_a}">{dec_a}</div>
          <div style="font-family:'Space Mono',monospace;font-size:1.1rem;margin:6px 0;">{prob_a_b:.1%}</div>
          <div style="margin-top:10px;"><span style="color:#8b949e;font-size:0.75rem;">FAIR MODEL</span></div>
          <div class="{badge_af}">{dec_af}</div>
          <div style="font-family:'Space Mono',monospace;font-size:1.1rem;margin:6px 0;">{prob_a_f:.1%}</div>
        </div>""", unsafe_allow_html=True)

    with col_mid:
        if pred_a_b != pred_b_b:
            st.markdown("""
            <div style="text-align:center;padding:40px 0;color:#f85149;">
              <div style="font-size:2rem;">⚠️</div>
              <div style="font-size:0.75rem;color:#f85149;font-weight:700;letter-spacing:1px;margin-top:8px;">BIAS<br>DETECTED</div>
              <div style="font-size:0.7rem;color:#8b949e;margin-top:6px;">Same profile,<br>different outcome</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align:center;padding:40px 0;">
              <div style="font-size:2rem;">🤝</div>
              <div style="font-size:0.75rem;color:#3fb950;font-weight:700;letter-spacing:1px;margin-top:8px;">EQUAL<br>TREATMENT</div>
            </div>""", unsafe_allow_html=True)

    with col_p2:
        badge_b  = "badge-approved" if pred_b_b == 1 else "badge-rejected"
        dec_b    = "✅ APPROVED" if pred_b_b == 1 else "❌ REJECTED"
        badge_bf = "badge-approved" if pred_b_f == 1 else "badge-rejected"
        dec_bf   = "✅ APPROVED" if pred_b_f == 1 else "❌ REJECTED"
        st.markdown(f"""
        <div style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px;text-align:center;">
          <div style="color:#bc8cff;font-size:1rem;font-weight:700;margin-bottom:12px;">Profile B — {wi_gender_b}</div>
          <div style="margin-bottom:8px;"><span style="color:#8b949e;font-size:0.75rem;">BIASED MODEL</span></div>
          <div class="{badge_b}">{dec_b}</div>
          <div style="font-family:'Space Mono',monospace;font-size:1.1rem;margin:6px 0;">{prob_b_b:.1%}</div>
          <div style="margin-top:10px;"><span style="color:#8b949e;font-size:0.75rem;">FAIR MODEL</span></div>
          <div class="{badge_bf}">{dec_bf}</div>
          <div style="font-family:'Space Mono',monospace;font-size:1.1rem;margin:6px 0;">{prob_b_f:.1%}</div>
        </div>""", unsafe_allow_html=True)

    # Probability delta chart
    st.markdown('<div class="section-header" style="margin-top:24px;">Probability Difference (Same Profile, Different Gender)</div>', unsafe_allow_html=True)
    delta_biased = prob_a_b - prob_b_b
    delta_fair   = prob_a_f - prob_b_f

    fig, ax = plt.subplots(figsize=(9, 2.6))
    fig.patch.set_facecolor('#161b22')
    ax.set_facecolor('#161b22')

    y_labels = ['Biased Model\nProbability Delta', 'Fair Model\nProbability Delta']
    deltas   = [delta_biased, delta_fair]
    colors_d = ['#f85149' if abs(d) > 0.1 else '#e3b341' if abs(d) > 0.05 else '#3fb950' for d in deltas]

    bars = ax.barh(y_labels, deltas, color=colors_d, height=0.35, edgecolor='none')
    ax.axvline(0, color='#c9d1d9', lw=1, alpha=0.4)
    ax.axvline( 0.1, color='#f85149', lw=1, ls='--', alpha=0.4)
    ax.axvline(-0.1, color='#f85149', lw=1, ls='--', alpha=0.4)

    for bar, val in zip(bars, deltas):
        xpos = val + (0.01 if val >= 0 else -0.01)
        ha   = 'left' if val >= 0 else 'right'
        ax.text(xpos, bar.get_y() + bar.get_height()/2, f'{val:+.1%}',
                va='center', ha=ha, color='#c9d1d9', fontsize=10, fontfamily='monospace')

    ax.set_xlabel(f'{wi_gender_a} − {wi_gender_b} probability (positive = {wi_gender_a} favoured)', color='#8b949e', fontsize=9)
    ax.tick_params(colors='#8b949e', labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x', color='#21262d', lw=0.8, zorder=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# TAB 5 ── EXPLAINABILITY
# ──────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Explainable AI — Feature Importance & SHAP Analysis</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="color:#8b949e;font-size:0.88rem;margin-bottom:20px;">
    Understanding <em>why</em> the model makes decisions is critical to detecting and fixing bias.
    The charts below reveal which features drive predictions — and whether protected attributes like gender carry undue weight.
    </div>""", unsafe_allow_html=True)

    # Feature importance
    fi_biased = get_feature_importance(biased_model, feature_cols)
    fi_fair   = get_feature_importance(fair_model,   feature_cols)

    col_e1, col_e2 = st.columns(2)

    def plot_feature_importance(ax, fi_dict, title, highlight='gender_encoded'):
        names  = list(fi_dict.keys())
        values = list(fi_dict.values())
        colors = ['#f85149' if n == highlight else '#58a6ff' for n in names]
        sorted_items = sorted(zip(values, names, colors), reverse=True)
        vals, nms, clrs = zip(*sorted_items)

        ax.set_facecolor('#161b22')
        bars = ax.barh(nms, vals, color=clrs, height=0.55, edgecolor='none')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', color='#c9d1d9', fontsize=8, fontfamily='monospace')
        ax.set_title(title, color='#c9d1d9', fontsize=10, pad=8)
        ax.set_xlabel('Importance', color='#8b949e', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color='#21262d', lw=0.7, zorder=0)

        patch = mpatches.Patch(color='#f85149', label='Sensitive attribute (gender)')
        ax.legend(handles=[patch], fontsize=8, framealpha=0, labelcolor='#8b949e')

    with col_e1:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        fig.patch.set_facecolor('#161b22')
        plot_feature_importance(ax, fi_biased, 'Biased Model — Feature Importance')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_e2:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        fig.patch.set_facecolor('#161b22')
        plot_feature_importance(ax, fi_fair, 'Fair Model — Feature Importance')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Gender feature importance comparison
    gender_imp_biased = fi_biased.get('gender_encoded', 0)
    gender_imp_fair   = fi_fair.get('gender_encoded', 0)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="color:#f85149;">{gender_imp_biased:.4f}</div>
          <div class="metric-label">Gender Weight — Biased Model</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="color:#3fb950;">{gender_imp_fair:.4f}</div>
          <div class="metric-label">Gender Weight — Fair Model</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        reduction = (gender_imp_biased - gender_imp_fair) / (gender_imp_biased + 1e-9)
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="color:#58a6ff;">{reduction:.1%}</div>
          <div class="metric-label">Gender Influence Reduction</div>
        </div>""", unsafe_allow_html=True)

    # SHAP-style individual explanation
    if run:
        st.markdown('<div class="section-header" style="margin-top:24px;">Individual Prediction Explanation</div>', unsafe_allow_html=True)
        emp_map2 = {"Full-time": 0, "Part-time": 1, "Self-employed": 2}
        applicant_explain = {
            "gender_encoded": 0 if gender == "Male" else 1,
            "age": age, "income": income, "credit_score": credit,
            "debt_ratio": debt_ratio, "employment_type": emp_map2[employment],
            "loan_amount": loan_amt, "loan_term": loan_term
        }
        shap_vals = generate_shap_values(biased_model, scaler, feature_cols, applicant_explain)

        fig, ax = plt.subplots(figsize=(10, 3.5))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        sorted_shap = sorted(shap_vals.items(), key=lambda x: abs(x[1]), reverse=True)
        names_, vals_ = zip(*sorted_shap)
        colors_ = ['#3fb950' if v > 0 else '#f85149' for v in vals_]

        bars = ax.barh(names_, vals_, color=colors_, height=0.5, edgecolor='none')
        ax.axvline(0, color='#c9d1d9', lw=1, alpha=0.5)

        for bar, val in zip(bars, vals_):
            xpos = val + (0.002 if val >= 0 else -0.002)
            ha   = 'left' if val >= 0 else 'right'
            ax.text(xpos, bar.get_y() + bar.get_height()/2, f'{val:+.4f}',
                    va='center', ha=ha, color='#c9d1d9', fontsize=8.5, fontfamily='monospace')

        ax.set_title(f'SHAP-style Feature Contributions — {gender} Applicant',
                     color='#c9d1d9', fontsize=10, pad=8)
        ax.set_xlabel('Contribution to Approval Probability\n(green = pushes toward approval, red = pushes toward rejection)',
                      color='#8b949e', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color='#21262d', lw=0.7, zorder=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Narrative explanation
        top_pos = [n for n, v in sorted_shap if v > 0][:2]
        top_neg = [n for n, v in sorted_shap if v < 0][:2]
        gender_contrib = shap_vals.get('gender_encoded', 0)

        st.markdown(f"""
        <div style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px 24px;margin-top:12px;">
          <div style="color:#58a6ff;font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;">🧠 Decision Explanation</div>
          <div style="color:#c9d1d9;font-size:0.9rem;line-height:1.8;">
            The model's top <strong style="color:#3fb950;">approval factors</strong> for this applicant were:
            <strong style="color:#3fb950;">{', '.join(top_pos) if top_pos else 'none'}.</strong>
            <br>
            The top <strong style="color:#f85149;">rejection factors</strong> were:
            <strong style="color:#f85149;">{', '.join(top_neg) if top_neg else 'none'}.</strong>
            <br><br>
            Gender contributed <strong style="color:{'#f85149' if gender_contrib < 0 else '#3fb950' if gender_contrib > 0 else '#8b949e'};">{gender_contrib:+.4f}</strong>
            to the final decision probability.
            {"<br><span style='color:#f85149;'>⚠️ Gender is significantly affecting this decision — this is a sign of bias.</span>" if abs(gender_contrib) > 0.02 else "<br><span style='color:#3fb950;'>✅ Gender has minimal direct influence on this specific prediction.</span>"}
          </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.info("👈 Click **Analyse Application** in the sidebar to see an individual SHAP explanation.")
