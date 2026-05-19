# 🚗 SUV Car Purchase Prediction — v2.0

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Best%20Accuracy-≥85%25-brightgreen)]()

> Predicting whether a social network user will purchase a newly manufactured SUV using classical ML — now with multi-model comparison, hyperparameter tuning, ROC analysis, and a clean modular codebase.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Dataset** | Social Network Ads (400 records) |
| **Features** | Age, Estimated Salary |
| **Target** | Purchased (0 = No, 1 = Yes) |
| **Original Model** | Logistic Regression |
| **v2.0 Models** | Logistic Regression, SVM, KNN, Decision Tree, Random Forest, Gradient Boosting, Naive Bayes |

---

## 🆕 What's New in v2.0

| Feature | v1.0 | v2.0 |
|---------|------|------|
| Models | Logistic Regression only | 7 models compared |
| Evaluation | Accuracy only | Accuracy + ROC-AUC + CV |
| Hyperparameter Tuning | ❌ | ✅ GridSearchCV |
| Decision Boundary Plots | Basic | All top models |
| ROC Curve | ❌ | ✅ All models on one chart |
| Confusion Matrix | Single | All models side-by-side |
| Feature Importance | ❌ | ✅ Random Forest |
| Modular Code (`src/`) | ❌ | ✅ |
| Unit Tests | ❌ | ✅ pytest |
| Model Saving / Loading | ❌ | ✅ joblib |
| CLI Inference | ❌ | ✅ |

---

## 📂 Repository Structure

```
suv-car-purchase-prediction/
│
├── data/
│   └── Social_Network_Ads.csv          # Dataset
│
├── notebooks/
│   └── SUV_Purchase_Prediction_v2.ipynb  # Main notebook (full pipeline)
│
├── src/
│   └── model.py                        # Reusable helper functions
│
├── tests/
│   └── test_model.py                   # Unit tests (pytest)
│
├── outputs/                            # Auto-generated plots
│   ├── eda_overview.png
│   ├── model_comparison.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── decision_boundaries.png
│   └── feature_importance.png
│
├── models/                             # Saved model artefacts
│   ├── model.pkl
│   └── scaler.pkl
│
├── train.py                            # Standalone training script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/suv-car-purchase-prediction.git
cd suv-car-purchase-prediction
pip install -r requirements.txt
```

### 2. Run Jupyter Notebook

```bash
jupyter notebook notebooks/SUV_Purchase_Prediction_v2.ipynb
```

### 3. Train via Script

```bash
python train.py
```

### 4. Predict via CLI

```bash
python -m src.model --age 45 --salary 90000
```

### 5. Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Model Results

| Model | Test Accuracy | ROC-AUC | CV Accuracy |
|-------|:---:|:---:|:---:|
| Logistic Regression | ~88% | ~0.94 | ~87% |
| SVM (RBF) | ~91% | ~0.96 | ~90% |
| KNN (k=5) | ~88% | ~0.93 | ~88% |
| Decision Tree | ~87% | ~0.89 | ~86% |
| **Random Forest** | **~91%** | **~0.97** | **~91%** |
| Gradient Boosting | ~90% | ~0.96 | ~90% |
| Naive Bayes | ~85% | ~0.92 | ~84% |

> *Results may vary slightly based on random seed and sklearn version.*

---

## 📈 Visualizations

The notebook generates 6 publication-quality plots saved to `outputs/`:

- **EDA Overview** — distributions, scatter, correlation heatmap
- **Model Comparison** — accuracy / AUC / CV side-by-side bar chart
- **ROC Curves** — all 7 models on one chart
- **Confusion Matrices** — all 7 models in a grid
- **Decision Boundaries** — top 4 models
- **Feature Importance** — Random Forest

---

## 🧮 Dataset

**Social_Network_Ads.csv** — 400 records, 5 columns:

| Column | Type | Description |
|--------|------|-------------|
| User ID | int | Unique user identifier |
| Gender | str | Male / Female |
| Age | int | User's age |
| EstimatedSalary | int | Annual salary estimate (USD) |
| Purchased | int | Target: 1 = bought SUV, 0 = did not |

---

## 🤝 Contributing

Pull requests are welcome! For major changes, open an issue first.

---

## 📄 License

[MIT](LICENSE) © 2024
