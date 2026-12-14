"""
Unit and integration tests for ML Service (Forecaster, BessEnv, PPO).
"""
import pytest
import numpy as np
import pandas as pd
from forecaster.feature_engineering import engineer_features, FEATURE_COLUMNS
from forecaster.xgboost_model import PriceForecaster
from rl.bess_env import BessEnv
from rl.ppo_agent import PPOAgent

@pytest.fixture
def sample_market_df():
    # 300 hours of deterministic synthetic test data
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=300, freq="1h")
    prices = 50.0 + 30.0 * np.sin(np.linspace(0, 20 * np.pi, 300)) + rng.normal(0, 3, 300)
    return pd.DataFrame({
        "timestamp": dates.strftime("%Y-%m-%dT%H:00:00Z"),
        "price_actual": prices,
        "price_day_ahead": prices * 0.95,
        "system_load_mw": 20000 + 5000 * np.sin(np.linspace(0, 20 * np.pi, 300)),
        "solar_gen_mw": np.maximum(0, 10000 * np.sin(np.linspace(0, 20 * np.pi, 300))),
        "wind_gen_mw": 3000 + 500 * np.cos(np.linspace(0, 20 * np.pi, 300)),
        "temperature_c": 18.0 + 5.0 * np.sin(np.linspace(0, 20 * np.pi, 300)),
        "data_quality": "VALID"
    })

def test_feature_engineering_no_future_leakage(sample_market_df):
    df_feat = engineer_features(sample_market_df)
    for col in FEATURE_COLUMNS:
        assert col in df_feat.columns, f"Missing feature {col}"
    # Lag 1 must equal shifted price
    assert df_feat.iloc[5]['price_lag_1'] == df_feat.iloc[4]['price_actual']
    assert df_feat.iloc[25]['price_lag_24'] == df_feat.iloc[1]['price_actual']

def test_bess_env_physics_and_constraints(sample_market_df):
    env = BessEnv(df=sample_market_df, e_nom_mwh=100.0, p_max_mw=50.0, soc_min=0.05, soc_max=0.95, eta_ch=0.90, eta_dis=0.90)
    obs = env.reset()
    assert obs.shape == (9,)
    assert env.soc == 0.50

    # Charge at full power
    next_obs, reward, done, info = env.step(-1.0)
    assert info['action_mw'] < 0 # negative power = charging
    assert env.soc > 0.50 # SoC must increase
    assert env.soc <= 0.95 # must not exceed max

    # Discharge test
    next_obs, reward, done, info = env.step(1.0)
    assert info['action_mw'] > 0 # positive power = discharging
    assert info['revenue'] > 0 # must generate revenue when price is positive

    # Extreme discharge: cannot drain below soc_min (0.05)
    for _ in range(10):
        env.step(1.0)
    assert env.soc >= 0.05, f"SoC breached lower bound: {env.soc}"

def test_ppo_agent_action_bounds():
    agent = PPOAgent()
    dummy_obs = np.random.randn(9).astype(np.float32)
    action, log_prob, val = agent.select_action(dummy_obs)
    assert -1.0 <= action <= 1.0, f"Action {action} outside [-1.0, 1.0]"
    assert isinstance(log_prob, float)
    assert isinstance(val, float)


def test_bess_env_hybrid_solar_mode_constraints():
    # Create 48h synthetic dataset with high midday solar peaking above POI limit (25 MW)
    dates = pd.date_range("2024-06-01", periods=48, freq="1h")
    hours = np.arange(48) % 24
    solar_mw = np.where((hours >= 8) & (hours <= 16), 35.0 * np.sin(((hours - 7) / 10.0) * np.pi), 0.0)
    prices = np.where((hours >= 10) & (hours <= 15), 10.0, np.where((hours >= 17) & (hours <= 21), 130.0, 45.0))
    df_hybrid = pd.DataFrame({
        "timestamp": dates.strftime("%Y-%m-%dT%H:00:00Z"),
        "price_actual": prices,
        "price_day_ahead": prices,
        "solar_gen_mw": solar_mw,
        "hour": hours,
        "dow": 2,
    })

    env = BessEnv(
        df=df_hybrid,
        e_nom_mwh=100.0,
        p_max_mw=50.0,
        hybrid_solar_mode=True,
        poi_limit_mw=20.0,
        site_load_mw=5.0,
        solar_scale_mw=35.0,
    )
    obs = env.reset()
    assert obs.shape == (12,)

    # Step through midday hour (idx 12: solar=35 MW, load=5 MW -> surplus=30 MW > POI 20 MW)
    env.reset(start_idx=12)
    next_obs, _reward, _done, info = env.step(-0.6)  # Charge 30 MW from surplus solar
    assert next_obs.shape == (12,)
    assert info["solar_to_bess_mw"] > 0.0
    assert env.total_solar_captured_mwh > 0.0
    assert 0.05 <= env.soc <= 0.95


def test_ppo_agent_load_best_available(tmp_path):
    agent = PPOAgent(state_dim=9, action_dim=1, model_dir=str(tmp_path))
    assert agent.load_best_available() is None
    agent.save("ppo_bess_best.pt")

    restored = PPOAgent(state_dim=9, action_dim=1, model_dir=str(tmp_path))
    loaded = restored.load_best_available()
    assert loaded == "ppo_bess_best.pt"
    assert restored.loaded_weights == "ppo_bess_best.pt"


def test_fastapi_rl_and_copilot_endpoints(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import service as ml_svc
    from copilot import explain_telemetry

    # Isolate PPO saves inside tmp_path so test artifacts don't mutate repo weights
    monkeypatch.setattr(ml_svc.ppo_agent, "model_dir", str(tmp_path))
    monkeypatch.setattr(ml_svc.hybrid_ppo_agent, "model_dir", str(tmp_path))

    with TestClient(ml_svc.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert "ppo_weights_loaded" in h.json()

        tr = client.post("/rl/train", json={
            "episodes": 2,
            "steps_per_episode": 48,
            "hybrid_solar_mode": True,
            "poi_limit_mw": 25.0,
        })
        assert tr.status_code == 200
        tr_data = tr.json()
        assert tr_data["status"] == "success"
        assert tr_data["state_dim"] == 12
        assert len(tr_data["history"]) == 2

        act = client.post("/rl/act", json={
            "soc": 0.45,
            "current_price": 18.0,
            "ahead_prices": [20.0, 95.0, 130.0],
            "hybrid_solar_mode": True,
            "solar_mw": 24.0,
            "poi_limit_mw": 25.0,
        })
        assert act.status_code == 200
        act_data = act.json()
        assert act_data["action_type"] in ("CHARGE", "DISCHARGE", "IDLE")
        assert -50.0 <= act_data["recommended_power_mw"] <= 50.0

        ev = client.post("/rl/evaluate", json={
            "eval_days": 3,
            "hybrid_solar_mode": True,
            "poi_limit_mw": 25.0,
        })
        assert ev.status_code == 200
        ev_data = ev.json()
        assert ev_data["hybrid_solar_mode"] is True
        assert len(ev_data["baselines"]) == 3

        # Co-Pilot deterministic fallback test
        monkeypatch.delenv("LLM_API_BASE_URL", raising=False)
        cp = client.post("/copilot/explain", json={
            "domain": "solar_om",
            "question": "Why is annual degradation withheld?",
            "context": {"asset_id": "Gandikota_Plant_1", "degradation": {"status": "INSUFFICIENT_DATA_DURATION", "data_duration_days": 34.0}},
        })
        assert cp.status_code == 200
        cp_data = cp.json()
        assert cp_data["read_only_enforced"] is True
        assert cp_data["provider"] == "deterministic_fallback"
        assert "365" in cp_data["answer"]

        # Co-Pilot optional OpenAI/Ollama HTTP adapter test via monkeypatch
        monkeypatch.setenv("LLM_API_BASE_URL", "http://mock-ollama.local/v1")
        monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")

        class MockResp:
            status_code = 200
            def json(self):
                return {"choices": [{"message": {"content": "Mock Qwen summary.\n- Inverter FAULT_TRIPPED inspection required."}}]}

        import copilot as copilot_mod
        monkeypatch.setattr(copilot_mod.httpx, "post", lambda *args, **kwargs: MockResp())
        llm_res = explain_telemetry("solar_om", "Summarize faults", {"asset_id": "Gandikota_Plant_1"})
        assert llm_res["provider"] == "llm_openai_compatible"
        assert llm_res["model"] == "qwen2.5:7b"
        assert llm_res["read_only_enforced"] is True


def test_recursive_multistep_forecast_future_timestamps_and_lag_updates(sample_market_df, tmp_path):
    fc = PriceForecaster(model_dir=str(tmp_path))
    fc.train(sample_market_df)
    preds = fc.predict(sample_market_df, horizon=24)

    assert len(preds) == 24
    last_observed = pd.to_datetime(sample_market_df["timestamp"].max(), utc=True)

    for idx, item in enumerate(preds):
        assert item["step_ahead"] == idx + 1
        pred_ts = pd.to_datetime(item["timestamp"], utc=True)
        expected_ts = last_observed + pd.Timedelta(hours=idx + 1)
        assert pred_ts > last_observed
        assert pred_ts == expected_ts
        assert item["lower_bound_80"] <= item["predicted_price"] <= item["upper_bound_80"]

    width_step_1 = preds[0]["upper_bound_80"] - preds[0]["lower_bound_80"]
    width_step_24 = preds[-1]["upper_bound_80"] - preds[-1]["lower_bound_80"]
    assert width_step_24 > width_step_1


def test_recursive_forecast_lag_propagation_no_lookahead(sample_market_df, tmp_path):
    fc = PriceForecaster(model_dir=str(tmp_path))
    fc.train(sample_market_df)

    cutoff = 240
    df_prefix_a = sample_market_df.iloc[:cutoff].copy()
    df_mutated_future = sample_market_df.copy()
    df_mutated_future.loc[cutoff:, "price_actual"] = 9999.0
    df_prefix_b = df_mutated_future.iloc[:cutoff].copy()

    preds_a = fc.predict(df_prefix_a, horizon=6)
    preds_b = fc.predict(df_prefix_b, horizon=6)
    assert preds_a == preds_b

    # Spy on fc.model.predict to verify recursive lag updates step-by-step
    captured_features = []
    raw_preds = []
    orig_predict = fc.model.predict

    def spy_predict(X):
        captured_features.append(X.iloc[0].to_dict())
        out = orig_predict(X)
        raw_preds.append(float(out[0]))
        return out

    fc.model.predict = spy_predict
    fc.predict(df_prefix_a, horizon=6)

    last_actual = float(df_prefix_a["price_actual"].iloc[-1])
    assert captured_features[0]["price_lag_1"] == pytest.approx(last_actual)
    assert captured_features[1]["price_lag_1"] == pytest.approx(raw_preds[0])
    assert captured_features[1]["price_lag_2"] == pytest.approx(last_actual)
    assert captured_features[2]["price_lag_1"] == pytest.approx(raw_preds[1])
    assert captured_features[2]["price_lag_2"] == pytest.approx(raw_preds[0])

    # Verify end-to-end shock propagation into steps 1 & 2 without tree-leaf saturation
    class _LinearStub:
        def predict(self, X):
            row = X.iloc[0]
            return np.array([
                0.5 * float(row["price_lag_1"])
                + 0.3 * float(row["price_lag_2"])
                + 0.2 * float(row["price_roll_mean_24"])
            ])

    fc.model = _LinearStub()
    preds_lin_a = fc.predict(df_prefix_a, horizon=6)
    df_shocked = df_prefix_a.copy()
    df_shocked.loc[df_shocked.index[-1], "price_actual"] = 250.0
    preds_shocked = fc.predict(df_shocked, horizon=6)
    assert preds_shocked[0]["predicted_price"] > preds_lin_a[0]["predicted_price"]
    assert preds_shocked[1]["predicted_price"] > preds_lin_a[1]["predicted_price"]


def test_fastapi_forecast_predict_recursive_horizon(monkeypatch, tmp_path, sample_market_df):
    from fastapi.testclient import TestClient
    import service as ml_svc

    csv_path = tmp_path / "market_sample.csv"
    sample_market_df.to_csv(csv_path, index=False)

    isolated_fc = PriceForecaster(model_dir=str(tmp_path))
    isolated_fc.train(sample_market_df)
    monkeypatch.setattr(ml_svc, "forecaster", isolated_fc)

    with TestClient(ml_svc.app) as client:
        resp = client.post(
            "/forecast/predict",
            json={"dataset_path": str(csv_path), "horizon": 24},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["horizon_hours"] == 24
        preds = body["predictions"]
        assert len(preds) == 24
        assert preds[0]["step_ahead"] == 1
        assert preds[-1]["step_ahead"] == 24
        last_dt = pd.to_datetime(sample_market_df["timestamp"].max(), utc=True)
        assert pd.to_datetime(preds[0]["timestamp"], utc=True) > last_dt
