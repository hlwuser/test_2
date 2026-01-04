# experiment.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import yaml
from pathlib import Path
import dagshub

from sklearn.model_selection import train_test_split

import dagshub
dagshub.init(repo_owner='newpcmine123', repo_name='test_new', mlflow=True)
import mlflow
import mlflow.sklearn
def load_params(params_path: Path) -> dict:
    """Load training parameters from params.yaml"""
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    return params
# Set experiment name
mlflow.set_experiment("model-training")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "housing_processed.csv"
PARAMS_PATH = PROJECT_ROOT / "params.yaml"
CONSTANTPATH = PROJECT_ROOT / "constants.yaml"
df = pd.read_csv(PROCESSED_DATA_PATH)
X = df.drop("price", axis=1)
y = df["price"]
params = load_params(CONSTANTPATH)
test_size = params["test_sixe"]
random_state = params["randomstate"]
    # Train-test split (controlled by params.yaml)
X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
)



# Experiment with different hyperparameters
experiments = [
    {'n_estimators': 50, 'max_depth': 5, 'min_samples_split': 2},
    {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 5},
    {'n_estimators': 200, 'max_depth': 15, 'min_samples_split': 10},
]

for i, params in enumerate(experiments):
    with mlflow.start_run(run_name=f"experiment_{i+1}"):
        print(f"\n=== Experiment {i+1} ===")
        
        # Log parameters
        mlflow.log_params(params)
        
        # Train model
        model = RandomForestClassifier(**params, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        print(f"Run ID: {mlflow.active_run().info.run_id}")