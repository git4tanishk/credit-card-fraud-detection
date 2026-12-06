import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PATH,
    FEATURE_COLS,
    METRICS_PATH,
    MODEL_PATH,
    PCA_COLS,
    RANDOM_STATE,
    SAMPLE_PATH,
    SCALE_COLS,
    TARGET_COL,
)


def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download creditcard.csv from Kaggle and place it there."
        )

    df = pd.read_csv(csv_path)
    missing_count = int(df.isna().sum().sum())
    if missing_count > 0:
        raise ValueError(f"Dataset contains {missing_count} missing values.")

    return df[FEATURE_COLS], df[TARGET_COL]


def build_pipeline(classifier) -> Pipeline:
    # V1-V28 are already PCA-transformed; only Time and Amount need scaling.
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), SCALE_COLS),
            ("pca", "passthrough", PCA_COLS),
        ]
    )

    # Putting SMOTE inside imblearn Pipeline ensures synthetic samples are only
    # generated from training data and never leak into validation or test sets.
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", classifier),
        ]
    )


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def export_sample_test(X_test: pd.DataFrame, y_test: pd.Series, output_path: str) -> None:
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values

    legit_sample = test_df[test_df[TARGET_COL] == 0].sample(n=15, random_state=RANDOM_STATE)
    fraud_sample = test_df[test_df[TARGET_COL] == 1].sample(n=10, random_state=RANDOM_STATE)

    sample_df = pd.concat([legit_sample, fraud_sample], axis=0)
    sample_df = sample_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(output_path, index=False)


def main() -> None:
    X, y = load_dataset(DATA_PATH)

    # Split before any scaling or oversampling so test metrics stay unbiased.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }

    trained_pipelines = {}
    results = {}
    for name, clf in candidates.items():
        pipeline = build_pipeline(clf)
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        results[name] = evaluate_model(pipeline, X_test, y_test)
        print(f"{name}: PR-AUC={results[name]['pr_auc']:.4f}, Recall={results[name]['recall']:.4f}, Precision={results[name]['precision']:.4f}")

    # Rank models by PR-AUC since extreme class imbalance makes accuracy misleading.
    best_name = max(results, key=lambda name: results[name]["pr_auc"])

    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_pipelines[best_name], MODEL_PATH)

    metrics_payload = {
        "best_model": best_name,
        "test_rows": int(len(y_test)),
        "test_fraud_rows": int(y_test.sum()),
        "models": results,
    }
    Path(METRICS_PATH).write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    export_sample_test(X_test, y_test, SAMPLE_PATH)
    print(f"Saved winning pipeline ({best_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
