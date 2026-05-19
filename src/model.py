"""
SUV Car Purchase Prediction — Model Utilities
Reusable helper functions for training, evaluation, and inference.
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, confusion_matrix
)


# ── Data ─────────────────────────────────────────────────────────────────────

def load_data(path: str = "data/Social_Network_Ads.csv") -> pd.DataFrame:
    """Load and return the Social Network Ads dataset."""
    df = pd.read_csv(path)
    print(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def preprocess(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """
    Split and scale the dataset.

    Returns
    -------
    X_train, X_test, y_train, y_test (scaled), scaler
    """
    from sklearn.model_selection import train_test_split

    X = df[["Age", "EstimatedSalary"]].values
    y = df["Purchased"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    return X_train_sc, X_test_sc, y_train, y_test, scaler


# ── Training ──────────────────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train, **kwargs) -> LogisticRegression:
    """Train a Logistic Regression model with optional kwargs."""
    defaults = dict(random_state=42, max_iter=1000, C=1.0, solver="lbfgs")
    defaults.update(kwargs)
    model = LogisticRegression(**defaults)
    model.fit(X_train, y_train)
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, model_name: str = "Model") -> dict:
    """Print and return a dict of evaluation metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Not Purchased', 'Purchased'])}")

    return metrics


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(model, scaler, model_dir: str = "models") -> None:
    """Save model and scaler to disk."""
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model,  os.path.join(model_dir, "model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    print(f"✅ Saved model and scaler to '{model_dir}/'")


def load_model(model_dir: str = "models"):
    """Load saved model and scaler from disk."""
    model  = joblib.load(os.path.join(model_dir, "model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    return model, scaler


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(age: int, salary: int, model_dir: str = "models") -> dict:
    """
    Predict whether a person will purchase an SUV.

    Parameters
    ----------
    age    : int  — person's age
    salary : int  — estimated annual salary in USD
    model_dir : str — directory containing saved model files

    Returns
    -------
    dict with keys: prediction (0/1), probability, label
    """
    model, scaler = load_model(model_dir)
    X = scaler.transform([[age, salary]])
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])
    label = "Will Purchase" if pred == 1 else "Will NOT Purchase"

    return {"prediction": pred, "probability": round(prob, 4), "label": label}


# ── CLI convenience ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SUV Purchase Predictor")
    parser.add_argument("--age",    type=int, required=True, help="Age of the person")
    parser.add_argument("--salary", type=int, required=True, help="Estimated annual salary")
    args = parser.parse_args()

    result = predict(args.age, args.salary)
    emoji = "✅" if result["prediction"] == 1 else "❌"
    print(f"\n{emoji}  {result['label']}")
    print(f"   Probability: {result['probability']*100:.1f}%")
