from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_cicids2017_binary_subset.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "random_forest_cicids.pkl"
PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "metrics_random_forest.json"
DEFAULT_TARGET_COLUMNS = ("Binary_Label", "Label", "label", "target", "class")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(data_path: Path) -> pd.DataFrame:
    """Load the cleaned CICIDS dataset and remove any non-finite values."""
    df = pd.read_csv(data_path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=0).reset_index(drop=False)
    return df


def detect_target_column(df: pd.DataFrame) -> str:
    for column_name in DEFAULT_TARGET_COLUMNS:
        if column_name in df.columns:
            return column_name
    raise ValueError(
        f"Could not find a target column. Looked for: {', '.join(DEFAULT_TARGET_COLUMNS)}"
    )


def prepare_features_and_target(df: pd.DataFrame, target_column: str):
    """Split the dataset into features and target, preserving the original labels."""
    feature_columns = [column for column in df.columns if column not in {target_column, "index"}]
    X = df[feature_columns]
    y_original = df[target_column]

    if pd.api.types.is_numeric_dtype(y_original):
        y_encoded = y_original.astype(int)
        label_encoder = None
        class_mapping = None
    else:
        label_encoder = LabelEncoder()
        y_encoded = pd.Series(label_encoder.fit_transform(y_original), index=y_original.index)
        class_mapping = {int(index): str(label) for index, label in enumerate(label_encoder.classes_)}

    return X, y_original, y_encoded, label_encoder, class_mapping


def split_data(X, y_original, y_encoded):
    """Create a stratified train/test split when possible."""
    split_kwargs = dict(test_size=TEST_SIZE, random_state=RANDOM_STATE)
    if y_encoded.nunique() > 1:
        split_kwargs["stratify"] = y_encoded

    try:
        return train_test_split(X, y_original, y_encoded, **split_kwargs)
    except ValueError:
        split_kwargs.pop("stratify", None)
        return train_test_split(X, y_original, y_encoded, **split_kwargs)


def build_model() -> RandomForestClassifier:
    """Create a solid baseline RandomForest configuration."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def get_positive_class_probability(model, X_test: pd.DataFrame, positive_class=1) -> np.ndarray:
    """Return the probability for the positive class, regardless of class ordering."""
    if not hasattr(model, "predict_proba"):
        raise AttributeError("The model does not support predict_proba().")

    class_list = list(model.classes_)
    if positive_class in class_list:
        positive_index = class_list.index(positive_class)
    else:
        positive_index = len(class_list) - 1
    return model.predict_proba(X_test)[:, positive_index]


def evaluate_model(model, X_test: pd.DataFrame, y_test_encoded: pd.Series):
    """Compute classification metrics for the test split."""
    y_pred = model.predict(X_test)
    y_proba = get_positive_class_probability(model, X_test, positive_class=1)

    metrics = {
        "accuracy": accuracy_score(y_test_encoded, y_pred),
        "precision": precision_score(y_test_encoded, y_pred, zero_division=0),
        "recall": recall_score(y_test_encoded, y_pred, zero_division=0),
        "f1_score": f1_score(y_test_encoded, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test_encoded, y_proba),
    }

    return y_pred, y_proba, metrics


def save_artifacts(
    model,
    metrics: dict,
    X_test: pd.DataFrame,
    y_test_original: pd.Series,
    y_pred,
    y_proba,
    class_mapping,
    target_column: str,
):
    """Persist the trained model, predictions, and metrics to disk."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with MODEL_PATH.open("wb") as model_handle:
        pickle.dump(model, model_handle)

    if class_mapping is not None:
        predicted_labels = pd.Series(y_pred).map(class_mapping)
    else:
        predicted_labels = pd.Series(y_pred)
    true_labels = y_test_original

    predictions_df = pd.DataFrame(
        {
            "original_index": X_test.index,
            "true_label": true_labels.values,
            "predicted_label": predicted_labels.values,
            "predicted_probability": y_proba,
        }
    )
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    metrics_payload = {
        **metrics,
        "model_path": str(MODEL_PATH),
        "predictions_path": str(PREDICTIONS_PATH),
        "target_column": target_column,
        "class_mapping": class_mapping,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "model_params": model.get_params(),
    }

    with METRICS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find dataset: {DATA_PATH}")

    df = load_data(DATA_PATH)
    target_column = detect_target_column(df)
    X, y_original, y_encoded, _, class_mapping = prepare_features_and_target(df, target_column)

    X_train, X_test, y_train_original, y_test_original, y_train_encoded, y_test_encoded = split_data(
        X,
        y_original,
        y_encoded,
    )

    model = build_model()
    model.fit(X_train, y_train_encoded)

    y_pred, y_proba, metrics = evaluate_model(model, X_test, y_test_encoded)

    print("Test metrics")
    print(f"Accuracy:  {metrics['accuracy']:.6f}")
    print(f"Precision: {metrics['precision']:.6f}")
    print(f"Recall:    {metrics['recall']:.6f}")
    print(f"F1-score:  {metrics['f1_score']:.6f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.6f}")

    save_artifacts(
        model=model,
        metrics=metrics,
        X_test=X_test,
        y_test_original=y_test_original,
        y_pred=y_pred,
        y_proba=y_proba,
        class_mapping=class_mapping,
        target_column=target_column,
    )

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved predictions to: {PREDICTIONS_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()