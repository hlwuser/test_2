# select_best_model.py
import mlflow
from mlflow.tracking import MlflowClient
import yaml
client = MlflowClient()

# Get experiment
experiment = client.get_experiment_by_name("model-training")
experiment_id = experiment.experiment_id

# Get all runs
runs = client.search_runs(
    experiment_ids=[experiment_id],
    order_by=["metrics.accuracy DESC"],
    max_results=1
)

best_run = runs[0]
best_run_id = best_run.info.run_id
best_accuracy = best_run.data.metrics['accuracy']

print(f"Best Run ID: {best_run_id}")
print(f"Best Accuracy: {best_accuracy:.4f}")

# Save best parameters to params.yaml
best_params = best_run.data.params
with open('params.yaml', 'w') as f:
    yaml.dump({'train': best_params}, f)

print("Best parameters saved to params.yaml")