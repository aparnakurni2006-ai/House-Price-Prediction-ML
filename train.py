"""Train and evaluate house-price regression models."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_DIR = ROOT / "models"
TARGET = "price_inr"

def main():
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.08, random_state=42
        ),
    }

    results = []
    best_name, best_pipeline, best_rmse = None, None, float("inf")
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocess", preprocess), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)
        results.append({"Model": name, "MAE_INR": round(mae, 2),
                        "RMSE_INR": round(rmse, 2), "R2": round(r2, 4)})
        print(f"{name}: MAE=₹{mae:,.0f} | RMSE=₹{rmse:,.0f} | R²={r2:.3f}")
        if rmse < best_rmse:
            best_name, best_pipeline, best_rmse = name, pipeline, rmse

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, MODEL_DIR / "house_price_model.joblib")
    pd.DataFrame(results).sort_values("RMSE_INR").to_csv(
        MODEL_DIR / "evaluation_results.csv", index=False
    )
    (MODEL_DIR / "best_model.txt").write_text(
        f"Best model selected by lowest test RMSE: {best_name}\n",
        encoding="utf-8"
    )
    print(f"\nSaved best model: {best_name}")
    print(f"Saved model and metrics in: {MODEL_DIR}")

if __name__ == "__main__":
    main()
