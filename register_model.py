import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

with mlflow.start_run(run_name="register-optimix-mmm") as run:
    mlflow.log_artifact("mmm_model.pkl", artifact_path="model")
    run_id = run.info.run_id

client = MlflowClient()
try:
    client.create_registered_model("optimix-mmm")
except Exception:
    pass

result = client.create_model_version(
    name="optimix-mmm",
    source=f"runs:/{run_id}/model",
    run_id=run_id,
)
print(f"Registered optimix-mmm version {result.version} from run {run_id}")
