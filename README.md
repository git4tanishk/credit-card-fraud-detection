# Credit Card Fraud Detection

End-to-end supervised classification pipeline and Streamlit inference interface for detecting fraudulent credit card transactions under severe class imbalance.

## Problem Statement

The dataset contains 284,807 European credit card transactions across 30 numeric features (`Time`, `V1`-`V28`, `Amount`) and a binary target (`Class`), where only 492 transactions (0.172%) are fraudulent. At this imbalance ratio, a naive classifier predicting every transaction as legitimate achieves 99.83% accuracy while catching zero fraud. The objective is to maximize fraud detection (Recall and PR-AUC) on unseen data without generating excessive false alarms or leaking synthetic samples into evaluation.

## Repository Structure

```text
credit-card-approval/
├── data/
│   └── sample_test.csv          # 25 stratified test rows (15 legitimate, 10 fraud)
├── models/
│   ├── fraud_pipeline.pkl       # Winning preprocessing + classifier pipeline
│   └── metrics.json             # Holdout test metrics and confusion matrices
├── src/
│   ├── __init__.py
│   ├── config.py                # Paths, random seed (42), and feature definitions
│   ├── train.py                 # Leak-free split, SMOTE, training, and evaluation
│   └── predict.py               # Artifact loading and thresholded scoring helpers
├── app.py                       # Streamlit web application
├── requirements.txt             # Pinned Python dependencies
├── .gitignore                   # Excludes raw dataset, virtual env, and cache files
└── README.md
```

## Engineering Decisions

- **Leak-free SMOTE placement:** Data is split into stratified 80/20 train and test sets before any preprocessing or resampling. `SMOTE` is wrapped inside `imblearn.pipeline.Pipeline`, so synthetic minority rows are generated strictly from training data and never touch the holdout test set.
- **PR-AUC and Recall over Accuracy:** Because legitimate transactions make up 99.83% of records, accuracy is uninformative. Models are compared using Precision, Recall, F1-Score, ROC-AUC, and PR-AUC (`average_precision_score`), with PR-AUC used to select the production model because it focuses on minority-class precision across all probability thresholds.
- **Selective scaling of `Time` and `Amount`:** Features `V1` through `V28` are already PCA components on comparable scales. A `ColumnTransformer` applies `StandardScaler` exclusively to `Time` and `Amount` while passing `V1`-`V28` through unchanged.

## Test Set Results

Evaluated on the untouched 20% stratified holdout set (56,962 transactions, 98 fraudulent):

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.0580 | 0.9184 | 0.1092 | 0.9699 | 0.7249 |
| Random Forest (Selected) | 0.5526 | 0.8571 | 0.6720 | 0.9828 | 0.8274 |

## Setup and Run

1. Place the Kaggle dataset (`creditcard.csv`) at `data/creditcard.csv`.

2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Train and evaluate both models, export `data/sample_test.csv`, and save artifacts to `models/`:

```bash
python -m src.train
```

4. Launch the Streamlit application:

```bash
streamlit run app.py
```
