# Gym Member Churn Prediction

End-to-end supervised machine learning project predicting gym membership cancellation (`Churn`) from behavioral, demographic, and contract features across 4,000 member records (26.5% churn rate).

## What Was Upgraded from v1 (Colab Prototype)
- **Fixed evaluation bugs:** Evaluates the actual `GridSearchCV` `best_estimator_` (instead of an untuned loop variable) and computes **ROC-AUC** and **PR-AUC** using predicted probabilities (`predict_proba`) rather than hard `0/1` class labels.
- **Fixed swapped visualization labels:** Corrected inverted `Stayed (0)` vs. `Cancelled (1)` legends in EDA histograms and decision tree plots.
- **Added behavioral feature engineering (`src/features.py`):**
  - `freq_drop`: current-month minus historical class frequency (captures sudden engagement drop-off)
  - `freq_ratio`: smoothed ratio of current vs. lifetime attendance
  - `spend_per_month`: normalized monthly ancillary spending
  - `contract_remaining_ratio`: fraction of contract remaining
  - `is_new_member`: early-tenure risk flag (`Lifetime <= 2` months)
- **Multi-model benchmarking (`src/train.py`):** Compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** inside `scikit-learn` `Pipeline`s using 5-fold `StratifiedKFold` cross-validation.
- **Interactive Streamlit demo (`app.py`)** + **automated unit tests (`tests/test_features.py`)**.

## Quickstart

### 1. Local Training & Streamlit Demo
```bash
pip install -r requirements.txt
python -m src.train --data path/to/gym_churn_us.csv --out artifacts
streamlit run app.py
```

### 2. Google Colab (Zero Setup)
Open `notebooks/gym_churn_upgraded.ipynb` directly in Google Colab (**File → Open notebook → GitHub → `msmolich/gym-churn-prediction`**) and click **Runtime → Run all**. The notebook automatically loads `gym_churn_us.csv` from public mirrors (or a local copy if present) with no Google Drive mount required.

### 3. Run Unit Tests
```bash
python -m unittest discover -s tests
```

## Project Structure
```text
gym-churn-prediction/
├── app.py                          # Streamlit churn risk predictor UI
├── notebooks/
│   └── gym_churn_upgraded.ipynb    # Clean, bug-fixed Colab notebook
├── src/
│   ├── features.py                 # Schema validation & feature engineering
│   └── train.py                    # 4-model CV benchmark & artifact export
├── tests/
│   └── test_features.py            # Unit tests for features & edge cases
└── requirements.txt
```
