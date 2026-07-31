import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_api_root():
    res = client.get("/")
    assert res.status_code == 200
    assert "Running" in res.json()["message"]

def test_predict_action_endpoint():
    payload = {
        "loss_streak": 2,
        "level_number": 15,
        "time_in_session_min": 12.5,
        "has_purchased_before": 0,
        "payer_intent_score": 0.75
    }
    res = client.post("/predict-action", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "action_id" in data
    assert 0 <= data["action_id"] < 4
