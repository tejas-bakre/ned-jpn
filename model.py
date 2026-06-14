import os
import numpy as np
import pandas as pd
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import joblib

logger     = logging.getLogger(__name__)
MODELS_DIR = "models"
CLASS_NAMES = ["Home Win", "Draw", "Away Win"]


def train(X: pd.DataFrame, y: np.ndarray, feature_cols: list):
    os.makedirs(MODELS_DIR, exist_ok=True)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0,
    )
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)

    # 5-fold CV accuracy
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy")
    logger.info(f"CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    # Hold out 20% for precision/recall/F1 report
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_val)

    print("\n Classification Report (20% hold-out) ")
    report = classification_report(y_val, y_pred, target_names=CLASS_NAMES, digits=3)
    for line in report.splitlines():
        print(f"    {line}")

    # Refit on full dataset now that we've reported
    model.fit(X_scaled, y)

    # Feature importance from the underlying XGBoost estimator
    # CalibratedClassifierCV wraps multiple estimators, average their importances
    importances = np.mean([
        est.estimator.feature_importances_
        for est in model.calibrated_classifiers_
    ], axis=0)

    fi = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
    print("\n Feature Importance (top 10) ")
    for feat, score in fi.head(10).items():
        bar = "█" * int(score * 300)
        print(f"    {feat:<28}  {score:.4f}  {bar}")

    print(f"\n  CV Accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    joblib.dump(model,  f"{MODELS_DIR}/model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    logger.info("Model saved.")
    return model, scaler


def load():
    return joblib.load(f"{MODELS_DIR}/model.pkl"), joblib.load(f"{MODELS_DIR}/scaler.pkl")


def saved() -> bool:
    return os.path.exists(f"{MODELS_DIR}/model.pkl")


def predict(model, scaler, row: pd.DataFrame) -> dict:
    probs     = model.predict_proba(scaler.transform(row))[0]
    predicted = int(np.argmax(probs))
    labels    = {0: "Netherlands Win", 1: "Draw", 2: "Japan Win"}
    return {
        "predicted_outcome": labels[predicted],
        "confidence":        round(float(probs[predicted]), 4),
        "probabilities": {
            "Netherlands Win": round(float(probs[0]), 4),
            "Draw":            round(float(probs[1]), 4),
            "Japan Win":       round(float(probs[2]), 4),
        },
    }
