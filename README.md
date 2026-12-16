OptiMix.AI
Marketing mix modeling (MMM) budget optimization service. Given a total budget, it returns the optimal allocation across media channels.
Architecture
Training pipeline (Prefect) -> MLflow tracking & Model Registry -> FastAPI service (/health, /optimize) -> Docker image -> GitHub Actions CI/CD (test, build, smoke test, push to GHCR) -> deployment on AWS EC2 (container with mounted model/data).
The Docker image contains code and dependencies only. The trained model file and data are delivered separately and mounted into the container at startup, so the model can be updated without rebuilding the image.
Run from the published image
docker pull ghcr.io/shanrongzi-dot/optimix:latest
docker run -d --name optimix -p 8000:8000 \
  -v /path/to/mmm_model.pkl:/model/mmm_model.pkl \
  -v /path/to/data:/model/data \
  -e MODEL_PATH=/model/mmm_model.pkl \
  -e DATA_DIR=/model/data \
  ghcr.io/shanrongzi-dot/optimix:latest
curl localhost:8000/health
curl -X POST localhost:8000/optimize -H 'Content-Type: application/json' -d '{"budget": 5.28}'
Without the mounted model/data, /health works but /optimize returns 503.
Run locally
pip install -r requirements.txt
python pipeline.py        # train + log to MLflow
uvicorn app:app --port 8000
Tests
pytest
CI/CD
Every push to main runs tests, builds the Docker image, smoke-tests /health, and pushes to GHCR with tags sha-<commit> and latest.