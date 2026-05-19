"""
tests/test_model.py — Unit tests for the SUV Purchase Prediction pipeline.
Run: pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal synthetic dataset with the same schema as Social_Network_Ads.csv."""
    np.random.seed(42)
    n = 100
    ages      = np.random.randint(18, 65, n)
    salaries  = np.random.randint(15_000, 150_000, n)
    purchased = ((ages > 40) & (salaries > 60_000)).astype(int)
    return pd.DataFrame({
        "User ID":         np.arange(1, n + 1),
        "Gender":          np.random.choice(["Male", "Female"], n),
        "Age":             ages,
        "EstimatedSalary": salaries,
        "Purchased":       purchased,
    })


@pytest.fixture
def trained_pipeline(sample_df):
    """Return a fitted (scaler, model) pair."""
    X = sample_df[["Age", "EstimatedSalary"]].values
    y = sample_df["Purchased"].values
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    model  = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_sc, y)
    return scaler, model


# ── Data Tests ────────────────────────────────────────────────────────────────

class TestDataLoading:
    def test_columns_present(self, sample_df):
        required = {"User ID", "Gender", "Age", "EstimatedSalary", "Purchased"}
        assert required.issubset(set(sample_df.columns))

    def test_no_missing_values(self, sample_df):
        assert sample_df.isnull().sum().sum() == 0

    def test_target_is_binary(self, sample_df):
        assert set(sample_df["Purchased"].unique()).issubset({0, 1})

    def test_age_range(self, sample_df):
        assert sample_df["Age"].between(18, 100).all()

    def test_salary_positive(self, sample_df):
        assert (sample_df["EstimatedSalary"] > 0).all()


# ── Preprocessing Tests ───────────────────────────────────────────────────────

class TestPreprocessing:
    def test_scaler_output_shape(self, sample_df):
        X = sample_df[["Age", "EstimatedSalary"]].values
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        assert X_sc.shape == X.shape

    def test_scaler_mean_approx_zero(self, sample_df):
        X = sample_df[["Age", "EstimatedSalary"]].values
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        assert np.allclose(X_sc.mean(axis=0), 0, atol=1e-10)

    def test_scaler_std_approx_one(self, sample_df):
        X = sample_df[["Age", "EstimatedSalary"]].values
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        assert np.allclose(X_sc.std(axis=0), 1, atol=1e-10)


# ── Model Tests ───────────────────────────────────────────────────────────────

class TestModel:
    def test_model_trains(self, trained_pipeline, sample_df):
        scaler, model = trained_pipeline
        assert hasattr(model, "coef_")

    def test_predictions_are_binary(self, trained_pipeline, sample_df):
        scaler, model = trained_pipeline
        X = sample_df[["Age", "EstimatedSalary"]].values
        preds = model.predict(scaler.transform(X))
        assert set(preds).issubset({0, 1})

    def test_probability_shape(self, trained_pipeline, sample_df):
        scaler, model = trained_pipeline
        X = sample_df[["Age", "EstimatedSalary"]].values
        probs = model.predict_proba(scaler.transform(X))
        assert probs.shape == (len(X), 2)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_accuracy_above_threshold(self, trained_pipeline, sample_df):
        from sklearn.metrics import accuracy_score
        scaler, model = trained_pipeline
        X = sample_df[["Age", "EstimatedSalary"]].values
        y = sample_df["Purchased"].values
        preds = model.predict(scaler.transform(X))
        acc = accuracy_score(y, preds)
        assert acc >= 0.65, f"Accuracy too low: {acc:.2f}"

    def test_single_prediction(self, trained_pipeline):
        scaler, model = trained_pipeline
        X_sample = scaler.transform([[35, 50000]])
        pred = model.predict(X_sample)
        prob = model.predict_proba(X_sample)
        assert pred.shape == (1,)
        assert prob.shape == (1, 2)
        assert 0.0 <= prob[0, 1] <= 1.0

    def test_older_high_earner_more_likely_to_buy(self, trained_pipeline):
        """Older high-earner should have higher purchase probability than young low-earner."""
        scaler, model = trained_pipeline
        young_low  = model.predict_proba(scaler.transform([[22,  20000]]))[0][1]
        older_high = model.predict_proba(scaler.transform([[55, 120000]]))[0][1]
        assert older_high >= young_low
