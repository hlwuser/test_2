import dagshub
import mlflow
from mlflow.tracking import MlflowClient
import yaml

# ✅ CONNECT TO DAGSHUB MLFLOW
dagshub.init(
    repo_owner="newpcmine123",
    repo_name="test_new",
    mlflow=True
)

client = MlflowClient()

EXPERIMENT_NAME = "model-training"

# 1️⃣ Get experiment safely
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    raise RuntimeError(f"Experiment '{EXPERIMENT_NAME}' not found")

experiment_id = experiment.experiment_id

# 2️⃣ Get best run
runs = client.search_runs(
    experiment_ids=[experiment_id],
    order_by=["metrics.accuracy DESC"],
    max_results=1
)

if not runs:
    raise RuntimeError("No runs found in experiment")

best_run = runs[0]

print("Best Run ID:", best_run.info.run_id)
print("Best Accuracy:", best_run.data.metrics["accuracy"])

# 3️⃣ Convert params from string → correct types
def cast_params(params: dict) -> dict:
    return {
        "n_estimators": int(params["n_estimators"]),
        "max_depth": int(params["max_depth"]),
        "min_samples_split": int(params["min_samples_split"]),
    }

best_params = cast_params(best_run.data.params)

# 4️⃣ Load existing params.yaml safely
try:
    with open("params.yaml", "r") as f:
        params_yaml = yaml.safe_load(f) or {}
except FileNotFoundError:
    params_yaml = {}

params_yaml["train"] = best_params

# 5️⃣ Save updated params.yaml
with open("params.yaml", "w") as f:
    yaml.dump(params_yaml, f, sort_keys=False)

print("✅ Best parameters written to params.yaml")
