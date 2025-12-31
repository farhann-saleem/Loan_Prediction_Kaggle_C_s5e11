# Kaggle Playground S5E11 — Loan Payback (ROC-AUC)

Predicting the probability that a loan will be paid back for **Kaggle Playground Series — Season 5, Episode 11**.
Primary metric: **ROC-AUC**. Best single-model CV: ~**0.922** (stable, low overfit).
My kaggle profile https://www.kaggle.com/chaudaryfarhan/code .
Notebook code: https://www.kaggle.com/code/chaudaryfarhan/loan-prediction


---

## 🚀 Overview

This repo contains a reproducible pipeline to:

* Explore the dataset (EDA)
* Engineer risk-aware features
* Train a LightGBM baseline
* Generate a Kaggle-ready `submission.csv`

Goal: iterate daily to push **ROC-AUC → 0.93+** via better features, CV, and blending.

---

## 📦 Data

* Competition: *Playground Series — S5E11*
* Access: `/kaggle/input/playground-series-s5e11/`
* License: Apache 2.0

> **Note:** Raw data not included in repo.

---

## 📊 Metric

* **ROC-AUC** on the test set (probability ranking)
* Optimizes for probability ranking accuracy (not 0/1 classification)

---

## 🤍 Approach

1. **EDA:** class balance (~80/20), numeric distributions, categorical summaries
2. **Feature Engineering:**

   * `income_to_loan_ratio = annual_income / (loan_amount + 1)`
   * `debt_credit_ratio = debt_to_income_ratio * (850 - credit_score)`
   * `loan_to_income_log = log1p(loan_amount / (annual_income + 1))`
   * `credit_income_ratio = credit_score / (annual_income + 1)`
   * `interest_to_income = interest_rate / (annual_income / 1000)`
   * Split `grade_subgrade` → numeric `grade` + `sub_grade`
3. **Encoding:** Label encode categorical features
4. **Model:** LightGBM (`binary`, `metric=auc`, early stopping)
5. **Validation:** Stratified 80/20 holdout; moving to 5-fold CV
6. **Submission:** Predict probabilities for `loan_paid_back`

---

## 🗂️ Repo Structure

```
Loan_Prediction/
├─ Data/
│  ├─ train.csv              # Training dataset
│  ├─ test.csv               # Test dataset
│  └─ sample_submission.csv  # Sample submission format
├─ Notebook/
│  └─ loan-prediction.ipynb  # Complete Kaggle notebook with EDA, feature engineering, and model training
├─ Results/
│  └─ submission.csv         # Final predictions for Kaggle submission
└─ readme.md                 # Project documentation
```

> **Note:** This project was originally developed in a Kaggle notebook environment. To convert the notebook from Kaggle paths to local paths, run `convert_notebook.bat` (Windows) or execute `convert_notebook_simple.py` directly with Python. The conversion script will:
> - Replace `/kaggle/input/playground-series-s5e11/` with `../Data/`
> - Replace `/kaggle/working/` with `../Results/`
> - Remove Kaggle-specific boilerplate code
> - Clear all execution outputs for a fresh local start

---

## ⚙️ Setup

### Converting the Notebook (Important!)

The notebook was originally created on Kaggle with Kaggle-specific paths. To use it locally:

**Windows:**
```bash
convert_notebook.bat
```

**Mac/Linux or Manual:**
```bash
python convert_notebook_simple.py
```

This will automatically:
- ✅ Convert all data paths from Kaggle to local format
- ✅ Remove Kaggle boilerplate code
- ✅ Clear execution outputs

### Local Environment

1. Clone this repository
2. Run the conversion script above (one-time only)
3. Place the competition dataset files in the `Data/` folder:
   - `train.csv`
   - `test.csv`  
   - `sample_submission.csv`
4. Install required packages:
   ```bash
   pip install pandas numpy scikit-learn lightgbm matplotlib seaborn
   ```
5. Open `Notebook/loan-prediction.ipynb` in Jupyter/VS Code
6. Run all cells to generate predictions
7. Final submission will be saved in `Results/submission.csv`

### Running on Kaggle

If you want to run this on Kaggle:
1. Upload the notebook to Kaggle
2. Replace data paths back to Kaggle format:
   - Change `../Data/` to `/kaggle/input/playground-series-s5e11/`
   - Change `../Results/` to `/kaggle/working/`
3. Add competition dataset via **Add Data → Competition**
4. Run all cells

---

## ▶️ Quick Start

Simply open and run the complete notebook:

```
Notebook/loan-prediction.ipynb
```

The notebook includes:
* **Data Loading:** Load train.csv and test.csv from the Data/ folder
* **EDA:** Exploratory data analysis with visualizations
* **Feature Engineering:** Creating risk-aware features (income ratios, debt metrics, etc.)
* **Label Encoding:** Categorical variable transformations
* **Model Training:** LightGBM classifier with stratified train/validation split
* **Prediction & Submission:** Generate predictions and save to Results/submission.csv

All code is organized sequentially in the single notebook for easy reproducibility.

---

## 📈 Results

* Validation ROC-AUC: **0.9217**
* Training ROC-AUC: **0.9333**
* Overfit gap: **0.0116**
* Public LB: ~**0.921** (position ~800+)

---

## 🗓️ 10-Day Plan to Improve to 0.93+

1. **Day 1-2:** Add Stratified K-Fold CV (5-10 folds)
2. **Day 3-4:** Engineer more ratios & interactions
3. **Day 5:** Target/Frequency encode categorical variables
4. **Day 6-7:** Blend LightGBM, CatBoost, XGBoost
5. **Day 8:** Hyperparameter tuning (Optuna)
6. **Day 9:** Probability calibration
7. **Day 10:** Final ensemble & CV validation

---

## 🪪 License

* **Code:** MIT
* **Data:** Apache 2.0 (per competition)

---

## 🙌 Credits

* Kaggle & Google LLC (competition sponsor)
* Authors: Yao Yan, Walter Reade, Elizabeth Park — *Predicting Loan Payback, 2025*
