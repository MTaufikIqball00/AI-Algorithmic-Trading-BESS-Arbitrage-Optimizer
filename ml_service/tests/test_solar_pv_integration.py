"""
Integration tests for Solar PV endpoints in FastAPI ML service.
"""
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
import os
import sys

# Ensure ml_service and repo root are in path
ml_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
repo_dir = os.path.dirname(ml_dir)
if ml_dir not in sys.path:
    sys.path.insert(0, ml_dir)
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

from service import app

client = TestClient(app)


def test_solar_pv_health_endpoint():
    resp = client.get("/solar_pv/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["module"] == "solar_pv"


def test_solar_pv_generate_synthetic_endpoint(tmp_path):
    target_csv = str(tmp_path / "test_syn.csv")
    resp = client.post("/solar_pv/generate-synthetic", json={
        "days": 5,
        "include_soiling": False,
        "include_anomalies": False,
        "save_path": target_csv
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert os.path.exists(target_csv)


def test_solar_pv_coupled_dispatch_endpoint():
    resp = client.post("/solar_pv/bess/coupled-dispatch", json={
        "solar_power_mw": 50.0,
        "site_load_mw": 10.0,
        "current_soc": 0.50,
        "requested_bess_power_mw": -30.0,
        "interconnection_limit_mw": 100.0,
        "bess_capacity_mwh": 100.0,
        "bess_max_charge_mw": 50.0,
        "bess_max_discharge_mw": 50.0,
        "soc_min": 0.05,
        "soc_max": 0.95,
        "eta_charge": 0.94
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["solar_available_mw"] == 50.0
    assert data["solar_to_load_mw"] == 10.0
    assert data["solar_to_bess_charge_mw"] > 0.0
    assert not data["constraint_violated"]


def test_solar_pv_summary_endpoint():
    resp = client.get("/solar_pv/summary?model_type=xgboost")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert "forecast" in data
    assert "soiling" in data
    assert "degradation" in data
    assert "maintenance" in data
    assert "coupled_dispatch_example" in data


def test_solar_pv_multi_asset_and_lstm_endpoints():
    # 1. List available PV assets (Plant 1 & Plant 2)
    assets_resp = client.get("/solar_pv/assets")
    assert assets_resp.status_code == 200
    assets = assets_resp.json()["assets"]
    ids = {a["asset_id"] for a in assets}
    assert "Gandikota_Plant_1" in ids
    assert "Gandikota_Plant_2" in ids

    # 2. Fetch Plant 2 summary directly
    p2_resp = client.get("/solar_pv/summary?model_type=xgboost&asset_id=Gandikota_Plant_2")
    assert p2_resp.status_code == 200
    p2_data = p2_resp.json()
    assert p2_data["asset_id"] == "Gandikota_Plant_2"
    assert len(p2_data["forecast"]["points"]) == 96

    # 3. Fetch PyTorch LSTM forecast model on Plant 1
    lstm_resp = client.get("/solar_pv/summary?model_type=pytorch_lstm&asset_id=Gandikota_Plant_1")
    assert lstm_resp.status_code == 200
    lstm_data = lstm_resp.json()
    assert lstm_data["asset_id"] == "Gandikota_Plant_1"
    assert "pytorch_lstm_metadata" in lstm_data
    assert lstm_data["pytorch_lstm_metadata"].get("metrics", {}).get("r2_score", 0.0) > 0.5


def test_solar_pv_custom_csv_import_roundtrip():
    dates = pd.date_range("2024-06-01", periods=24, freq="1h", tz="UTC")
    hours = np.arange(24)
    pw = np.maximum(0.0, 500.0 * np.sin(((hours - 6) / 12.0) * np.pi))
    df_csv = pd.DataFrame({
        "timestamp": [d.isoformat() for d in dates],
        "power": pw,
        "irradiance": pw * 1.4,
    }).to_csv(index=False)

    test_asset_id = "pytest_temp_solar_array"
    expected_csv = os.path.join(repo_dir, "data", "datasets", "pv_imported", f"{test_asset_id}.csv")
    try:
        imp_resp = client.post("/solar_pv/import", json={
            "csv_content": df_csv,
            "asset_id": test_asset_id,
        })
        assert imp_resp.status_code == 200
        imp_data = imp_resp.json()
        assert imp_data["status"] == "success"
        assert imp_data["asset_id"] == test_asset_id
        assert imp_data["imported_records"] == 24

        assets_resp = client.get("/solar_pv/assets")
        ids = {a["asset_id"] for a in assets_resp.json()["assets"]}
        assert test_asset_id in ids
    finally:
        if os.path.exists(expected_csv):
            os.remove(expected_csv)

