"""Endpoint tests for the OptiMix.AI FastAPI service.

These tests do not need mmm_model.pkl or the heavy ML stack: the normal
/optimize case replaces _load_state with a fake optimizer, and the
validation cases are rejected before any model loading happens.
That is what lets the same tests run in GitHub Actions CI, where the
model file is not present (it is not committed to git).
"""

from types import SimpleNamespace

from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    # assert response.json() == {"status": "ok"}
    assert response.json() == {"status": "ok", "version": "1.2"}


def test_optimize_normal_budget(monkeypatch):
    def fake_optimize_budget(model, prepared_data, budget, prices):
        assert budget == 5.28
        assert prices == app_module.PRICES
        return SimpleNamespace(x=[12.80, 15.42, 19.20], success=True)

    monkeypatch.setattr(
        app_module,
        "_load_state",
        lambda: (object(), {}, fake_optimize_budget),
    )
    response = client.post("/optimize", json={"budget": 5.28})
    assert response.status_code == 200
    body = response.json()
    assert body["budget"] == 5.28
    assert body["allocation"] == [12.80, 15.42, 19.20]
    assert body["success"] is True


def test_optimize_negative_budget_is_422():
    response = client.post("/optimize", json={"budget": -5})
    assert response.status_code == 422


def test_optimize_string_budget_is_422():
    response = client.post("/optimize", json={"budget": "abc"})
    assert response.status_code == 422


def test_optimize_infeasible_budget_is_400(monkeypatch):
    # There is no hard-coded budget cap in app.py: feasibility depends on
    # the current data/model, so the optimizer decides. Here a fake
    # optimizer reports success=False, as the real one does for a budget
    # outside the feasible range, and the endpoint must answer 400 --
    # never pass the meaningless allocation through as a 200.
    def fake_optimize_budget(model, prepared_data, budget, prices):
        return SimpleNamespace(x=[19.20, 19.20, 19.20], success=False)

    monkeypatch.setattr(
        app_module,
        "_load_state",
        lambda: (object(), {}, fake_optimize_budget),
    )
    response = client.post("/optimize", json={"budget": 1000})
    assert response.status_code == 400
    assert "feasible" in response.json()["detail"]
