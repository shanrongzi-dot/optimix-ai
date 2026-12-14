"""FastAPI web service for OptiMix.AI budget optimization.

Loads the trained MMM model once at startup and serves:
- GET  /health    -> service status check
- POST /optimize  -> optimal channel budget allocation for a given budget

Run with: uvicorn app:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000/docs to try it out.
"""

import pickle

from fastapi import FastAPI
from pydantic import BaseModel

# Importing model first applies the LightweightMMM compatibility shims.
import model  # noqa: F401

from data import load_data, prepare_data
from optimization import optimize_budget

app = FastAPI(title="OptiMix.AI")

# Load data and the trained model once, when the service starts.
# When new data arrives: rerun pipeline.py, replace mmm_model.pkl,
# and restart this service -- no code changes needed.
media_data, extra_features, target, costs = load_data()
prepared_data = prepare_data(media_data, extra_features, target, costs)
# utils.load_model() is just pickle.load() through TensorFlow's gfile;
# loading with pickle directly keeps TensorFlow out of the image.
with open("mmm_model.pkl", "rb") as _model_file:
    mmm = pickle.load(_model_file)

PRICES = [0.1, 0.11, 0.12]


class OptimizeRequest(BaseModel):
    budget: float = 5.28


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/optimize")
def optimize(request: OptimizeRequest):
    solution = optimize_budget(
        model=mmm,
        prepared_data=prepared_data,
        budget=request.budget,
        prices=PRICES,
    )
    if isinstance(solution, (tuple, list)):
        solution = solution[0]
    allocation = getattr(solution, "x", solution)
    return {
        "budget": request.budget,
        "allocation": [float(value) for value in allocation],
        "success": bool(getattr(solution, "success", True)),
    }
