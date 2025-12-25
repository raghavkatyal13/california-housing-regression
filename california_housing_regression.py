"""
Finance/Real Estate | Regression - California Housing
Goal: Predict median house value from neighborhood stats.

This script:
- Loads sklearn California Housing dataset
- Saves dataset to data/california_housing.csv
- Trains multiple regression models with cross-validation
- Picks best baseline by RMSE (lower is better)
- Improves it using GridSearchCV
- Evaluates on test set
- Saves outputs (metrics + plots + CV results)

Run:
python california_housing_regression.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)


def save_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    ensure_dirs()

    # 1) Load dataset (sklearn)
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target  # Median house value in $100,000 units

    print("Dataset: California Housing (sklearn)")
    print("Rows, Cols:", X.shape)
    print("Features:", list(X.columns))
    print("Target:", y.name, "(median house value in $100,000 units)\n")

    # 2) Save dataset to CSV (so you can upload data with code)
    df = X.copy()
    df["target"] = y
    csv_path = os.path.join("data", "california_housing.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to: {csv_path}\n")

    # 3) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # 4) Multiple models (like Iris example, but for regression)
    models = {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(random_state=42))
        ]),
        "Lasso": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Lasso(random_state=42, max_iter=20000))
        ]),
        "SVR_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", SVR(kernel="rbf"))
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42)
    }

    # 5) Cross-validated comparison
    # RMSE lower is better; scoring returns NEG values so we convert sign.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "r2": "r2"
    }

    rows = []
    for name, model in models.items():
        out = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "model": name,
            "cv_rmse_mean": float((-out["test_neg_rmse"]).mean()),
            "cv_mae_mean": float((-out["test_neg_mae"]).mean()),
            "cv_r2_mean": float(out["test_r2"].mean())
        })

    results_df = pd.DataFrame(rows).sort_values("cv_rmse_mean", ascending=True)
    print("Cross-validated model comparison (sorted by RMSE):")
    print(results_df.to_string(index=False), "\n")

    results_df.to_csv(os.path.join("outputs", "cv_results.csv"), index=False)

    # 6) Pick best model by CV RMSE
    best_name = results_df.iloc[0]["model"]
    best_baseline = models[best_name]
    print(f"Best baseline model: {best_name}\n")

    # 7) Improve performance with tuning (GridSearchCV)
    if best_name == "SVR_RBF":
        param_grid = {
            "reg__C": [1, 10, 50],
            "reg__gamma": ["scale", 0.1, 0.01],
            "reg__epsilon": [0.05, 0.1, 0.2]
        }
        tuned = GridSearchCV(
            best_baseline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )

    elif best_name == "RandomForest":
        param_grid = {
            "n_estimators": [300, 500],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        }
        tuned = GridSearchCV(
            best_baseline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )

    elif best_name == "Ridge":
        param_grid = {"reg__alpha": [0.1, 1, 10, 50]}
        tuned = GridSearchCV(
            best_baseline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )

    elif best_name == "GradientBoosting":
        param_grid = {
            "n_estimators": [200, 400],
            "learning_rate": [0.05, 0.1],
            "max_depth": [2, 3]
        }
        tuned = GridSearchCV(
            best_baseline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )

    else:  # Lasso
        param_grid = {"reg__alpha": [0.0005, 0.001, 0.01, 0.1]}
        tuned = GridSearchCV(
            best_baseline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )

    print("Tuning best model with GridSearchCV...")
    tuned.fit(X_train, y_train)
    best_params = tuned.best_params_
    best_cv_rmse = float(-tuned.best_score_)
    print("Best params:", best_params)
    print("Best CV RMSE:", best_cv_rmse, "\n")

    # 8) Final test evaluation
    final_model = tuned.best_estimator_
    final_model.fit(X_train, y_train)
    y_pred = final_model.predict(X_test)

    test_mae = float(mean_absolute_error(y_test, y_pred))
    test_rmse = rmse(y_test, y_pred)
    test_r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "best_model": best_name,
        "best_params": best_params,
        "best_cv_rmse": best_cv_rmse,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2
    }

    print("Test metrics:")
    print(f"  MAE : {test_mae:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  R2  : {test_r2:.4f}")

    save_json(os.path.join("outputs", "final_metrics.json"), metrics)

    # 9) Plot: Predicted vs Actual
    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.title("Predicted vs Actual (Test Set)")
    plt.xlabel("Actual target")
    plt.ylabel("Predicted target")
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "pred_vs_actual.png"), dpi=200)
    plt.close()

    # 10) Plot: Residuals histogram
    residuals = y_test - y_pred
    plt.figure()
    plt.hist(residuals, bins=30)
    plt.title("Residuals Histogram (Test Set)")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "residuals_hist.png"), dpi=200)
    plt.close()

    print("\nSaved outputs to /outputs:")
    print("- cv_results.csv")
    print("- final_metrics.json")
    print("- pred_vs_actual.png")
    print("- residuals_hist.png")


if __name__ == "__main__":
    main()
