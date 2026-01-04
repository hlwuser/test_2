import json
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error


def evaluate_model(data_path: Path, model_path: Path, metrics_path: Path) -> None:
    """
    Evaluates trained model on test data and saves metrics.
    """

    # Load processed data
    df = pd.read_csv(data_path)

    X = df.drop("price", axis=1)
    y = df["price"]

    # Same split as training (important)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Load trained model
    model = joblib.load(model_path)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5

    metrics = {
        "r2_score": r2,
        "mse": mse,
        "rmse": rmse
    }

    # Create metrics directory
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    # Save metrics
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("✅ Evaluation completed")
    print(f"R2 Score : {r2:.4f}")
    print(f"MSE      : {mse:.2f}")
    print(f"RMSE     : {rmse:.2f}")
    print(f"📊 Metrics saved at: {metrics_path}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    DATA_PATH = PROJECT_ROOT / "data" / "processed" / "housing_processed.csv"
    MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
    METRICS_PATH = PROJECT_ROOT / "metrics" / "metrics.json"

    evaluate_model(DATA_PATH, MODEL_PATH, METRICS_PATH)
