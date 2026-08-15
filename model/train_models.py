"""
train_models.py
----------------
Trains 5 classification models (Logistic Regression, Decision Tree, KNN,
Gaussian Naive Bayes, Random Forest) on the UCI Dry Bean Dataset, evaluates
each on a held-out test split, and persists everything the Streamlit app
needs at inference time:

  model/saved_models/scaler.pkl          -> StandardScaler fitted on train split
  model/saved_models/label_encoder.pkl   -> LabelEncoder for the 7 bean classes
  model/saved_models/<model_name>.pkl    -> one fitted classifier per model
  model/metrics.json                     -> evaluation metrics for every model
  test_data.csv                          -> held-out test split (raw features
                                             + true label), used both as the
                                             assignment's required test_data.csv
                                             and as the sample file to upload
                                             into the Streamlit app.

Run from the project root:
    python model/train_models.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Dry_Bean_Dataset.csv"
SAVED_MODELS_DIR = ROOT_DIR / "model" / "saved_models"
METRICS_PATH = ROOT_DIR / "model" / "metrics.json"
TEST_DATA_PATH = ROOT_DIR / "test_data.csv"

TARGET_COL = "Class"

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12, random_state=RANDOM_STATE
    ),
    "kNN": KNeighborsClassifier(n_neighbors=9),
    "Naive Bayes": GaussianNB(),
    "Random Forest (Ensemble)": RandomForestClassifier(
        n_estimators=150, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
    ),
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def evaluate(model, X_test_scaled, y_test, n_classes: int) -> dict:
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)

    if n_classes == 2:
        auc = roc_auc_score(y_test, y_proba[:, 1])
    else:
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc": auc,
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_test, y_pred),
    }


def main():
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    feature_cols = [c for c in df.columns if c != TARGET_COL]

    X = df[feature_cols]
    y_raw = df[TARGET_COL]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    n_classes = len(label_encoder.classes_)

    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = train_test_split(
        X, y, y_raw, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}
    for name, model in MODELS.items():
        print(f"Training {name} ...")
        model.fit(X_train_scaled, y_train)
        metrics = evaluate(model, X_test_scaled, y_test, n_classes)
        results[name] = metrics
        print(f"  -> {metrics}")

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        with open(SAVED_MODELS_DIR / f"{safe_name}.pkl", "wb") as f:
            pickle.dump(model, f)

    with open(SAVED_MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(SAVED_MODELS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    with open(SAVED_MODELS_DIR / "feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # Persist the held-out test split as the required test_data.csv (raw,
    # unscaled feature values + true class label -- exactly what a user
    # would upload into the Streamlit app).
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_raw_test.values
    test_df.to_csv(TEST_DATA_PATH, index=False)

    print(f"\nSaved {len(test_df)} test rows to {TEST_DATA_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print("\n=== Comparison Table ===")
    print(f"{'Model':<25}{'Accuracy':>10}{'AUC':>10}{'Precision':>12}{'Recall':>10}{'F1':>10}{'MCC':>10}")
    for name, m in results.items():
        print(
            f"{name:<25}{m['accuracy']:>10.4f}{m['auc']:>10.4f}"
            f"{m['precision']:>12.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['mcc']:>10.4f}"
        )


if __name__ == "__main__":
    main()
