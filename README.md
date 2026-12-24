# OptiMix.AI

Marketing budget optimization powered by Bayesian Marketing Mix Modeling (MMM).
Last-touch attribution undervalues hard-to-measure channels (influencer, brand, offline);
OptiMix estimates channel ROI from aggregate time-series data and recommends a budget
allocation that maximizes expected return.

**Live API:** https://optimix-ai.duckdns.org/docs
**Health:** https://optimix-ai.duckdns.org/health

## What it does

- `POST /optimize` — input a total budget, get the recommended allocation per channel
- Streamlit product frontend — budget input, allocation chart, and an LLM layer that
  explains the recommendation in plain language and answers what-if questions
  (what-if always recalculates through `/optimize`; the LLM never does the math)

## Architecture

```
Prefect pipeline (validate → load → train → evaluate → register → optimize)
        │  MLflow experiment tracking + Model Registry (champion/challenger)
        ▼
Model artifact in S3 ──► FastAPI service (Docker, EC2, HTTPS via Caddy)
                              │  request/model metrics
                              ▼
                        Neon Postgres ──► Grafana dashboards
```

- **Training:** modular pipeline with data validation gates; bad data stops at validate.
  Scheduled monthly retrain; new versions register as challenger, champion switches manually.
- **Serving:** containerized FastAPI; image built, smoke-tested and pushed to GHCR by
  GitHub Actions on every push to main (lint → tests → build → smoke → push).
- **Deploy:** one command on EC2 (`~/deploy.sh`) pulls the new image, restarts, verifies
  `/health` + `/optimize`; previous image kept for rollback (`~/deploy.sh previous`).
- **Monitoring:** app latency/errors and model ROI/contribution/drift in Grafana.
  For batch MMM, validation in the pipeline matters more than drift dashboards.

## Load test (2026-12-24, single t3.small instance)

| Tier | Requests | Concurrency | Success | Median | p95 | Max |
|---|---|---|---|---|---|---|
| Sequential | 10 | 1 | 10/10 (100%) | 3.26s | 5.45s | 5.45s |
| Concurrent | 50 | 10 | 9/50 (18%) | 17.57s | 21.89s | 21.89s |
| Concurrent | 100 | 50 | 0/100 (0%) | – | – | – |

`/optimize` is CPU-bound (~3.3s per call). A single instance saturates under
concurrency. Known fixes, in order: result caching for repeated budgets,
multiple uvicorn workers, async job queue. Service recovered automatically after the test.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload          # API on :8000
streamlit run streamlit_app.py    # product frontend
make test && make lint
```

## Stack

Python · Bayesian MMM · FastAPI · Prefect · MLflow · Docker · GitHub Actions ·
AWS EC2/S3 · GHCR · Caddy (HTTPS) · Neon Postgres · Grafana · Streamlit · Gemini LLM
