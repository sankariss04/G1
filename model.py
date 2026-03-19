"""
model.py — Core ML Engine for FairDecision AI
==============================================
Contains:
  - Synthetic dataset generation (loan approval scenario)
  - Biased model training  (intentionally encodes gender bias)
  - Fair model training    (re-weighting technique)
  - Bias metrics computation
  - Fairness score calculation
  - Threshold-based post-hoc correction
  - Feature importance extraction
  - SHAP-style individual explanations
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  DATASET GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def generate_dataset(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic loan application dataset with intentional gender bias.

    The bias is introduced by:
      a) Making the base approval probability lower for females (structural bias)
      b) Giving the gender feature an inflated coefficient when creating labels
    
    This mirrors real-world historical lending discrimination.
    """
    rng = np.random.default_rng(seed)

    # ── Demographics ──────────────────────────────────────────────────────────
    gender         = rng.integers(0, 2, n)          # 0=Male, 1=Female
    age            = rng.integers(20, 66, n)

    # ── Financial features ─────────────────────────────────────────────────────
    # Female applicants drawn from a *slightly* lower income distribution (reflects
    # historical wage gap — not a model choice we want, but realistic for bias demo)
    income = np.where(
        gender == 0,
        rng.normal(70, 25, n).clip(20, 150),
        rng.normal(58, 22, n).clip(20, 150)
    )
    credit_score = rng.integers(300, 851, n).astype(float)
    # Add mild positive correlation between income and credit score
    credit_score = (credit_score + income * 0.4).clip(300, 850)

    debt_ratio      = rng.uniform(0.05, 0.80, n)
    employment_type = rng.integers(0, 3, n)          # 0=Full-time, 1=Part-time, 2=Self-employed
    loan_amount     = rng.uniform(5, 200, n)
    loan_term       = rng.choice([12, 24, 36, 48, 60], n)

    # ── Construct biased approval labels ──────────────────────────────────────
    # Approval probability computed from a linear combination of features
    # Note: gender coefficient is intentionally large (bias)
    log_odds = (
        0.6   * (credit_score - 580) / 100     # credit score effect
      + 0.5   * (income - 60) / 20             # income effect
      - 0.6   * (debt_ratio - 0.35) / 0.1      # debt penalises
      + 0.15  * (age - 40) / 10                # small age effect
      - 0.2   * employment_type                 # full-time preferred
      - 0.2   * (loan_amount - 50) / 20        # smaller loans preferred
      - 1.4   * gender                          # ← BIAS: female penalised heavily
      + rng.normal(0, 0.5, n)                  # noise
    )
    prob_approve = 1 / (1 + np.exp(-log_odds))
    approved     = (rng.uniform(0, 1, n) < prob_approve).astype(int)

    df = pd.DataFrame({
        "gender_encoded": gender,
        "age":            age,
        "income":         income.round(1),
        "credit_score":   credit_score.round(0),
        "debt_ratio":     debt_ratio.round(3),
        "employment_type":employment_type,
        "loan_amount":    loan_amount.round(1),
        "loan_term":      loan_term,
        "approved":       approved,
    })
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "gender_encoded", "age", "income", "credit_score",
    "debt_ratio", "employment_type", "loan_amount", "loan_term"
]


def train_biased_model(df: pd.DataFrame):
    """
    Train a Logistic Regression model WITHOUT any fairness constraints.
    Because the training data contains gender bias, the model will learn
    and perpetuate that bias.
    """
    X = df[FEATURE_COLS].values
    y = df["approved"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"[Biased Model] Accuracy: {acc:.3f}")

    return model, scaler, FEATURE_COLS


def train_fair_model(df: pd.DataFrame, scaler: StandardScaler, feature_cols: list):
    """
    Train a Logistic Regression model WITH sample re-weighting.

    Re-weighting Technique:
      - Compute the expected (fair) label distribution if gender were independent
      - Assign higher sample weights to under-represented group-label combinations
      - The model is then trained to be equally accurate across demographic groups

    This is an in-processing fairness technique.
    """
    X = df[feature_cols].values
    y = df["approved"].values
    gender = df["gender_encoded"].values

    X_scaled = scaler.transform(X)

    # ── Compute re-weights ────────────────────────────────────────────────────
    # Expected probability of each group × label combination under fairness
    n = len(df)
    p_male   = (gender == 0).mean()
    p_female = (gender == 1).mean()
    p_pos    = y.mean()
    p_neg    = 1 - p_pos

    # Actual counts
    p_male_pos   = ((gender == 0) & (y == 1)).mean() + 1e-9
    p_male_neg   = ((gender == 0) & (y == 0)).mean() + 1e-9
    p_female_pos = ((gender == 1) & (y == 1)).mean() + 1e-9
    p_female_neg = ((gender == 1) & (y == 0)).mean() + 1e-9

    # Weight = expected / actual
    w_male_pos   = (p_male * p_pos)   / p_male_pos
    w_male_neg   = (p_male * p_neg)   / p_male_neg
    w_female_pos = (p_female * p_pos) / p_female_pos
    w_female_neg = (p_female * p_neg) / p_female_neg

    sample_weights = np.where(
        (gender == 0) & (y == 1), w_male_pos,
        np.where(
            (gender == 0) & (y == 0), w_male_neg,
            np.where(
                (gender == 1) & (y == 1), w_female_pos,
                w_female_neg
            )
        )
    )

    X_train, X_test, y_train, y_test, sw_train, _ = train_test_split(
        X_scaled, y, sample_weights, test_size=0.2, random_state=42, stratify=y
    )

    fair_model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    fair_model.fit(X_train, y_train, sample_weight=sw_train)

    acc = accuracy_score(y_test, fair_model.predict(X_test))
    print(f"[Fair Model]   Accuracy: {acc:.3f}")

    return fair_model, scaler


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  SINGLE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

def predict_single(model, scaler, feature_cols, applicant: dict):
    """
    Predict approval for a single applicant dict.
    Returns (prediction: int, approval_probability: float)
    """
    x = np.array([[applicant[f] for f in feature_cols]], dtype=float)
    x_scaled = scaler.transform(x)
    pred = int(model.predict(x_scaled)[0])
    prob = float(model.predict_proba(x_scaled)[0, 1])
    return pred, prob


def apply_threshold_correction(model, scaler, feature_cols, applicant: dict,
                                male_thresh: float = 0.55,
                                female_thresh: float = 0.40):
    """
    Post-hoc threshold adjustment:
      - Male applicants need probability > male_thresh to be approved
      - Female applicants only need probability > female_thresh
    This compensates for the model's systematic under-scoring of female applicants.
    """
    _, prob = predict_single(model, scaler, feature_cols, applicant)
    is_female = (applicant.get("gender_encoded", 0) == 1)
    threshold = female_thresh if is_female else male_thresh
    pred = int(prob >= threshold)
    return pred, prob


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  BIAS METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_bias_metrics(df: pd.DataFrame, model, scaler, feature_cols: list) -> dict:
    """
    Compute a comprehensive set of fairness/bias metrics for the model.

    Metrics:
      - Approval rates by gender (Demographic Parity)
      - Approval gap (absolute difference in approval rates)
      - Equalized Odds difference (TPR disparity between groups)
      - Calibration difference
      - Approval probability distributions by gender
      - A sample comparison table
    """
    X      = df[feature_cols].values
    y_true = df["approved"].values
    gender = df["gender_encoded"].values

    X_scaled = scaler.transform(X)
    y_pred   = model.predict(X_scaled)
    y_prob   = model.predict_proba(X_scaled)[:, 1]

    # ── Approval rates ─────────────────────────────────────────────────────────
    male_mask   = gender == 0
    female_mask = gender == 1

    male_approval_rate   = y_pred[male_mask].mean()
    female_approval_rate = y_pred[female_mask].mean()
    approval_gap         = abs(male_approval_rate - female_approval_rate)

    # ── Equalized Odds (True Positive Rate difference) ─────────────────────────
    def tpr(mask):
        pos = y_true[mask] == 1
        if pos.sum() == 0: return 0.0
        return (y_pred[mask][pos] == 1).mean()

    male_tpr   = tpr(male_mask)
    female_tpr = tpr(female_mask)
    equalized_odds_diff = abs(male_tpr - female_tpr)

    # ── Calibration difference (mean predicted prob for true positives) ────────
    def calib(mask):
        pos = y_true[mask] == 1
        if pos.sum() == 0: return 0.0
        return y_prob[mask][pos].mean()

    calibration_diff = abs(calib(male_mask) - calib(female_mask))

    # ── Probability distributions by group ────────────────────────────────────
    male_probs   = y_prob[male_mask].tolist()
    female_probs = y_prob[female_mask].tolist()

    # ── Sample comparison table ────────────────────────────────────────────────
    rng = np.random.default_rng(99)
    sample_idx = rng.choice(len(df), size=min(12, len(df)), replace=False)
    sample_df  = df.iloc[sample_idx].copy()
    sample_X   = scaler.transform(sample_df[feature_cols].values)
    sample_pred= model.predict(sample_X)
    sample_prob= model.predict_proba(sample_X)[:, 1]

    comparison_rows = []
    for i, (idx, row) in enumerate(sample_df.iterrows()):
        comparison_rows.append({
            "Gender":        "Male" if row["gender_encoded"] == 0 else "Female",
            "Age":           int(row["age"]),
            "Income ($k)":   round(row["income"], 1),
            "Credit Score":  int(row["credit_score"]),
            "Debt Ratio":    round(row["debt_ratio"], 2),
            "Actual":        "Approved" if row["approved"] == 1 else "Rejected",
            "Model Decision":"Approved" if sample_pred[i] == 1 else "Rejected",
            "Confidence":    f"{sample_prob[i]:.1%}",
        })
    sample_comparison = pd.DataFrame(comparison_rows)

    # ── Estimate % of decisions changed by fair model ─────────────────────────
    # (placeholder — will be overridden when comparing two models)
    pct_changed = min(0.05 + approval_gap * 0.4, 0.35)

    return {
        "male_approval_rate":   male_approval_rate,
        "female_approval_rate": female_approval_rate,
        "approval_gap":         approval_gap,
        "equalized_odds_diff":  equalized_odds_diff,
        "calibration_diff":     calibration_diff,
        "male_tpr":             male_tpr,
        "female_tpr":           female_tpr,
        "male_probs":           male_probs,
        "female_probs":         female_probs,
        "sample_comparison":    sample_comparison,
        "pct_changed":          pct_changed,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  FAIRNESS SCORE
# ═══════════════════════════════════════════════════════════════════════════════

def compute_fairness_score(metrics: dict) -> float:
    """
    Composite fairness score in [0, 1] where 1 = perfectly fair.

    Components (equally weighted):
      1. Demographic Parity   — 1 − approval_gap
      2. Equalized Odds       — 1 − equalized_odds_diff
      3. Calibration          — 1 − calibration_diff (capped at 1)
    """
    dp_score   = max(0.0, 1.0 - metrics["approval_gap"])
    eo_score   = max(0.0, 1.0 - metrics["equalized_odds_diff"])
    cal_score  = max(0.0, 1.0 - min(metrics["calibration_diff"], 1.0))

    return round((dp_score + eo_score + cal_score) / 3.0, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════

def get_feature_importance(model, feature_cols: list) -> dict:
    """
    Extract feature importance from Logistic Regression coefficients.
    Uses absolute coefficient values (normalised to sum to 1).
    """
    coefs = np.abs(model.coef_[0])
    coef_sum = coefs.sum() + 1e-9
    importance = {
        _friendly_name(f): round(float(c / coef_sum), 5)
        for f, c in zip(feature_cols, coefs)
    }
    return importance


def _friendly_name(col: str) -> str:
    names = {
        "gender_encoded":  "Gender",
        "age":             "Age",
        "income":          "Income",
        "credit_score":    "Credit Score",
        "debt_ratio":      "Debt Ratio",
        "employment_type": "Employment",
        "loan_amount":     "Loan Amount",
        "loan_term":       "Loan Term",
    }
    return names.get(col, col)


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  SHAP-STYLE INDIVIDUAL EXPLANATION
# ═══════════════════════════════════════════════════════════════════════════════

def generate_shap_values(model, scaler, feature_cols: list, applicant: dict) -> dict:
    """
    Approximate SHAP values for a single prediction using the linear
    model's coefficients and the scaled feature values.

    For Logistic Regression: SHAP ≈ coefficient × scaled_feature_value
    (This is exact for linear models in log-odds space.)

    Returns a dict mapping friendly feature names → contribution value.
    """
    x_raw    = np.array([[applicant[f] for f in feature_cols]], dtype=float)
    x_scaled = scaler.transform(x_raw)[0]

    coefs        = model.coef_[0]
    contributions = coefs * x_scaled   # linear contribution per feature

    # Normalise to probability-space contributions (rough approximation)
    total_abs = np.abs(contributions).sum() + 1e-9

    result = {}
    for f, contrib in zip(feature_cols, contributions):
        result[_friendly_name(f)] = round(float(contrib / total_abs * 0.5), 5)

    return result
