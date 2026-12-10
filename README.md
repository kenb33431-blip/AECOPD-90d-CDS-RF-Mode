# Interpretable Machine Learning Model for Predicting 90-Day Post-Discharge Depressive Symptoms in AECOPD Patients

This repository provides the reproducible Python analysis scripts and environment dependencies for developing, internally validating, temporally validating, and interpreting the Random Forest model predicting 90-day post-discharge clinically significant depressive symptoms (90-day CDS, defined as HADS-D ≥ 8) in patients with acute exacerbation of chronic obstructive pulmonary disease (AECOPD).

## 1. Repository Contents

| File | Description |
| :--- | :--- |
| `Figure 2A.py` | Leak-free 70:30 stratified hold-out split (development cohort N = 438; train n = 306, sealed test n = 132), in-fold 5-fold CV hyperparameter tuning, 1,000-bootstrap 95% CIs, internal hold-out ROC curves, and performance metrics table. |
| `Figure 2B.py` | 10×5 repeated stratified cross-validation ROC curves (N = 438) across five candidate models (RF, LR, SVM, LightGBM, XGBoost) with paired DeLong and paired bootstrap comparisons. |
| `Figure 2C and_Figure 3.py` | Unified single-source-of-truth script generating the temporal validation ROC curve (N = 168), internal and temporal calibration curves, Decision Curve Analysis (DCA), and performance/audit outputs. |
| `Figure 4.py` | Exact Random Forest TreeSHAP feature attribution on the predicted probability scale (`model_output="raw"`, `tree_path_dependent`), producing global Top-5 bar and beeswarm plots (N = 438) and summary tables. |
| `Figure 5.py` | Predictor importance ranking (Mean \|SHAP\|) and cumulative 5-fold CV AUROC curve across top candidate features (N = 438). |
| `Figure 6.py` | Publication-ready static risk-screening calculator mockup for the top 5 predictors (SII, mMRC Grade, NAR, Admission TyG-like Index, and Arterial PaCO₂) with development OOF-locked Youden cutoff and individualized exact TreeSHAP attribution. |
| `requirements.txt` | Python package dependencies required to reproduce the analysis environment. |

## 2. Environment Setup

Python 3.9+ is recommended. Install all required packages via:

```bash
pip install -r requirements.txt
