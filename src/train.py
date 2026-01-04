import pandas as pd
import joblib
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import yaml
import pickle
import json
import os



   


    # Save model







def train():
   
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    DATA_PATH = PROJECT_ROOT / "data" / "processed" / "housing_processed.csv"
    MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
    PARAMS_PATH = PROJECT_ROOT / "params.yaml"
    CONSTANTS=PROJECT_ROOT/"constants.yaml"
    df = pd.read_csv(DATA_PATH)

    X = df.drop("price", axis=1)
    y = df["price"]
    def load_yaml(path):
     with open(path, 'r') as f:
        return yaml.safe_load(f)
    test_size=load_yaml(CONSTANTS)["test_sixe"]
    random_state=load_yaml(CONSTANTS)["randomstate"]
    # Train-test split (controlled by params.yaml)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )  
    # Load data
 
    params=load_yaml(PARAMS_PATH)["train"]
    # Train with best parameters
    with mlflow.start_run(run_name="final_model"):
        model = RandomForestClassifier(**params, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        accuracy = model.score(X_test, y_test)
        
        # Log to MLflow
        mlflow.log_params(params)
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")
        
        # Save model locally for DVC
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
                
        print(f"Final model trained! Accuracy: {accuracy:.4f}")
        print(f"Model saved to models/model.pkl")
        
        return accuracy

if __name__ == '__main__':
    train()