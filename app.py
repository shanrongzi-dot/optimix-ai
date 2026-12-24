"""FastAPI web service for OptiMix.AI budget optimization.

Endpoints:
- GET  /health    -> service status check
- POST /optimize  -> optimal channel budget allocation for a given budget

Run with: uvicorn app:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000/docs to try it out.

The trained model and the heavy ML imports (LightweightMMM, JAX, MLflow)
are loaded lazily on the first /optimize call and then cached, so:
- /health and input validation work even without mmm_model.pkl, and
- the test suite / CI can import this module without the ML stack or
  the model file (which is not committed to git).
When new data arrives: rerun pipeline.py, replace mmm_model.pkl, and
restart this service -- no code changes needed.
"""

import os
import pickle
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

app = FastAPI(title="OptiMix.AI")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Record path/status/latency of every request in Neon app_requests."""
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    try:
        import psycopg2

        conn = psycopg2.connect(os.environ["NEON_URL"])
        with conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO app_requests(path, status, latency_ms) VALUES (%s, %s, %s)",
                (request.url.path, response.status_code, latency_ms),
            )
        conn.close()
    except Exception:
        pass  # Monitoring must never break a normal request.
    return response


PRICES = [0.1, 0.11, 0.12]
# No hard-coded feasible budget range here: it depends on the current
# data, prices and optimization horizon (for the present simulated data
# it is roughly 4.22-6.34, around the historical total of 5.28). The
# optimizer itself is the source of truth -- if it cannot find a feasible
# allocation it returns success=False, and /optimize turns that into a
# 400 below. That way new data or a new model version needs no code edit.
# Model/data locations come from the environment so the same image can
# run locally (defaults below) and on a server, where the model file and
# data directory are mounted in and MODEL_PATH / DATA_DIR point at them.
# The image itself contains code only -- no mmm_model.pkl, no data/.
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "mmm_model.pkl"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
# Optional S3 delivery: when MODEL_S3_BUCKET is set, the model and data
# files are downloaded from S3 on first use (EC2 IAM role provides the
# credentials -- no keys in code). Without it, local/mounted files are used.
MODEL_S3_BUCKET = os.environ.get("MODEL_S3_BUCKET")
MODEL_S3_PREFIX = os.environ.get("MODEL_S3_PREFIX", "")


def _download_from_s3():
    if not MODEL_S3_BUCKET:
        return
    import boto3

    s3 = boto3.client("s3")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    s3.download_file(
        MODEL_S3_BUCKET, f"{MODEL_S3_PREFIX}mmm_model.pkl", str(MODEL_PATH)
    )
    for name in ("mmm_data.csv", "media_costs.csv"):
        s3.download_file(
            MODEL_S3_BUCKET, f"{MODEL_S3_PREFIX}{name}", str(DATA_DIR / name)
        )


_state = None


def _load_state():
    """Load data, model and optimizer once, on first use."""
    global _state
    if _state is None:
        # Importing model first applies the LightweightMMM shims.
        import model  # noqa: F401
        from data import load_data, prepare_data
        from optimization import optimize_budget

        _download_from_s3()
        media_data, extra_features, target, costs = load_data(data_dir=DATA_DIR)
        prepared_data = prepare_data(media_data, extra_features, target, costs)
        # utils.load_model() is just pickle.load() through TensorFlow's
        # gfile; loading with pickle directly keeps TensorFlow out.
        with MODEL_PATH.open("rb") as model_file:
            mmm = pickle.load(model_file)
        _state = (mmm, prepared_data, optimize_budget)
    return _state


class OptimizeRequest(BaseModel):
    budget: float = Field(default=5.28, gt=0)


@app.get("/health")
def health():
    # return {"status": "ok"}
    return {"status": "ok", "version": "1.2"}


@app.post("/optimize")
def optimize(request: OptimizeRequest):
    try:
        mmm, prepared_data, optimize_budget = _load_state()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model or data file not available on the server: {exc}",
        ) from exc

    solution = optimize_budget(
        model=mmm,
        prepared_data=prepared_data,
        budget=request.budget,
        prices=PRICES,
    )
    if isinstance(solution, (tuple, list)):
        solution = solution[0]
    if not bool(getattr(solution, "success", True)):
        raise HTTPException(
            status_code=400,
            detail=(
                "The optimizer could not find a feasible allocation for "
                f"budget {request.budget} with the current data and model; "
                "the budget is likely outside the feasible range for this "
                "optimization horizon."
            ),
        )
    allocation = getattr(solution, "x", solution)
    return {
        "budget": request.budget,
        "allocation": [float(value) for value in allocation],
        "success": True,
    }
