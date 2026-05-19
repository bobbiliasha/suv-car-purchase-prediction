"""
train.py — Train and save the SUV Purchase Prediction model.
Usage: python train.py
"""

from src.model import load_data, preprocess, train_logistic_regression, evaluate, save_model


def main():
    print("🚗  SUV Car Purchase Prediction — Training Pipeline")
    print("=" * 55)

    df = load_data("data/Social_Network_Ads.csv")
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    model = train_logistic_regression(X_train, y_train, C=1.0)

    metrics = evaluate(model, X_test, y_test, model_name="Logistic Regression")

    save_model(model, scaler)

    print("\n✅ Training complete!")
    print(f"   Test Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"   ROC-AUC Score : {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
