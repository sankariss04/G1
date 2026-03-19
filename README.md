# ⚖️ FairDecision AI
## Bias Detection, Correction & Explainable Decision System

A complete interactive prototype demonstrating how AI models can be biased,
how to detect that bias, correct it, and explain every decision transparently.

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
# Place all files in a folder, e.g. fairdecision_ai/
cd fairdecision_ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
fairdecision_ai/
├── app.py            ← Streamlit UI (all 5 tabs)
├── model.py          ← ML engine: dataset, training, metrics, explainability
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

---

## 🧩 Module Overview

### `model.py`

| Function | Purpose |
|---|---|
| `generate_dataset()` | Creates 2,000 synthetic loan applications with intentional gender bias |
| `train_biased_model()` | Trains LogisticRegression without fairness constraints |
| `train_fair_model()` | Trains LogisticRegression with **sample re-weighting** |
| `predict_single()` | Returns prediction + probability for one applicant |
| `apply_threshold_correction()` | Post-hoc: lower threshold for female applicants |
| `compute_bias_metrics()` | Approval rates, gap, equalized odds, calibration diff |
| `compute_fairness_score()` | Composite 0–1 fairness score |
| `get_feature_importance()` | Coefficient-based feature importance |
| `generate_shap_values()` | Approximate SHAP values (linear model) |

### `app.py` — 5 Interactive Tabs

| Tab | Contents |
|---|---|
| 🎯 Prediction | Run any applicant through biased, fair, and threshold-adjusted models |
| 📊 Bias Analysis | Approval rates, fairness score meter, distribution plots, bias summary |
| 🔧 Fairness Correction | Before/after charts, improvement metrics, sample comparison table |
| 🔀 What-If Simulator | Same profile, different gender — see bias in action |
| 🧠 Explainability | Feature importance comparison + SHAP-style individual explanation |

---

## 🔬 How the Bias Works

The synthetic dataset introduces bias at two levels:

1. **Data level**: Female applicants are drawn from a slightly lower income
   distribution (mirroring real-world wage gap data).

2. **Label level**: A large negative coefficient (`-0.8`) is applied to the
   gender feature when generating approval decisions. This means female
   applicants are systematically rejected at higher rates, even when their
   financial profiles are identical to male applicants.

---

## 🛠 Fairness Techniques Demonstrated

### In-Processing: Sample Re-weighting
Samples from under-represented group-label combinations receive higher training
weights. The model learns to be equally accurate across demographic groups.

### Post-Processing: Threshold Adjustment
A lower decision threshold is applied for female applicants, compensating for
the model's systematic under-scoring bias.

---

## 📊 Sample Results (typical run)

| Metric | Biased Model | Fair Model |
|---|---|---|
| Male Approval Rate | ~72% | ~65% |
| Female Approval Rate | ~38% | ~58% |
| Approval Gap | ~0.34 | ~0.07 |
| Fairness Score | ~0.45 | ~0.82 |
| Gender Feature Weight | ~18% | ~4% |

---

## 💡 Key Concepts

- **Demographic Parity**: Equal approval rates across groups
- **Equalized Odds**: Equal True Positive Rates across groups
- **Calibration**: Predicted probabilities match actual outcomes equally across groups
- **Disparate Impact**: When one group is approved at less than 80% of the rate of another (4/5 rule)
- **SHAP Values**: Feature contributions explaining individual predictions

---

## 🎓 Use Cases

- College final project / competition demo
- AI ethics classroom demonstration
- Fairness in ML workshop material
- Hiring / lending bias awareness training

---

## 📦 Dependencies

- `streamlit` — Interactive web UI
- `scikit-learn` — Logistic Regression, preprocessing
- `pandas` / `numpy` — Data manipulation
- `matplotlib` — Charts and visualisations
- `scipy` — Statistical utilities

> No SHAP or Fairlearn installation required — the project implements
> lightweight equivalents natively for zero-friction setup.
