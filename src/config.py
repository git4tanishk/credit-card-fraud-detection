DATA_PATH = "data/creditcard.csv"
SAMPLE_PATH = "data/sample_test.csv"
MODEL_PATH = "models/fraud_pipeline.pkl"
METRICS_PATH = "models/metrics.json"

RANDOM_STATE = 42

SCALE_COLS = ["Time", "Amount"]
PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLS = ["Time"] + PCA_COLS + ["Amount"]
TARGET_COL = "Class"

# Features with the strongest separation between legitimate and fraudulent transactions.
TOP_PCA_COLS = ["V14", "V17", "V12", "V10", "V4"]
