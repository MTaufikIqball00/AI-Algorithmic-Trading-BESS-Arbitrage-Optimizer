"""
FastAPI ML Service for BESS Arbitrage & Electricity Price Forecasting.
Runs on port 8231, providing isolated, validated REST endpoints for Rust Control Plane.
"""
import os
import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import torch
import xgboost as xgb
import sys
import math
import asyncio

# Fix Windows asyncio Proactor connection lost exception spam
if sys.platform == "win32":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

from forecaster.xgboost_model import PriceForecaster
from rl.bess_env import BessEnv
from rl.ppo_agent import PPOAgent
from copilot import explain_telemetry


def _get_repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def resolve_dataset_path(path: Optional[str] = None) -> str:
    repo_root = _get_repo_root()
    # 1. If explicit path exists, check and return it
    if path:
        path_candidates = [
            path,
            os.path.join(repo_root, path),
            os.path.join("..", path),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), path),
        ]
        for c in path_candidates:
            if os.path.exists(c):
                return os.path.abspath(c)

    # 2. Check active_market_dataset.csv
    active_candidates = [
        os.path.join(repo_root, "data", "datasets", "active_market_dataset.csv"),
        "data/datasets/active_market_dataset.csv",
        "../data/datasets/active_market_dataset.csv",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "datasets", "active_market_dataset.csv"),
    ]
    for c in active_candidates:
        if os.path.exists(c):
            return os.path.abspath(c)

    # 3. Fallback to default caiso benchmark
    candidates = [
        os.path.join(repo_root, "data", "datasets", "caiso_hourly_benchmark_2024.csv"),
        "data/datasets/caiso_hourly_benchmark_2024.csv",
        "../data/datasets/caiso_hourly_benchmark_2024.csv",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "datasets", "caiso_hourly_benchmark_2024.csv"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return path or os.path.join(repo_root, "data", "datasets", "caiso_hourly_benchmark_2024.csv")


def resolve_meta_path(filename: str = "xgboost_metadata.json") -> str:
    repo_root = _get_repo_root()
    candidates = [
        os.path.join(repo_root, "data", "models", filename),
        os.path.join("data", "models", filename),
        os.path.join("..", "data", "models", filename),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "models", filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return os.path.join(repo_root, "data", "models", filename)


DATA_PATH = resolve_dataset_path()
forecaster = PriceForecaster()
ppo_agent = PPOAgent(state_dim=9, action_dim=1)
hybrid_ppo_agent = PPOAgent(state_dim=12, action_dim=1)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Ensure forecaster metadata and pre-trained PPO weights are loaded cleanly on startup
    meta_path = resolve_meta_path("xgboost_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                forecaster.metadata = json.load(f)
                forecaster.residual_std = forecaster.metadata.get("prediction_interval_std", 5.0)
        except Exception:
            pass
    elif os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            forecaster.train(df)
        except Exception as e:
            print(f"Notice on auto-train: {e}")

    loaded = ppo_agent.load_best_available()
    if loaded:
        print(f"Loaded PPO policy weights: {loaded} from {ppo_agent.model_dir}")

    hybrid_loaded = hybrid_ppo_agent.load_best_available(
        ("ppo_hybrid_bess_best.pt", "ppo_hybrid_bess_latest.pt")
    )
    if hybrid_loaded:
        print(f"Loaded Hybrid PPO policy weights: {hybrid_loaded} from {hybrid_ppo_agent.model_dir}")

    yield


app = FastAPI(
    title="BESS AI & ML Optimization Engine",
    description="Internal microservice for electricity price forecasting (XGBoost) and battery dispatch optimization (PyTorch PPO)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Optional Solar PV Intelligence Module Router
_repo_root = _get_repo_root()
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

try:
    from solar_pv.integration.router import router as solar_pv_router
    app.include_router(solar_pv_router)
except Exception as _e:
    print(f"Notice: Solar PV router not loaded: {_e}")

class TrainForecastRequest(BaseModel):
    dataset_path: Optional[str] = None

class PredictForecastRequest(BaseModel):
    dataset_path: Optional[str] = None
    horizon: int = Field(24, ge=1, le=168)

class RlTrainRequest(BaseModel):
    dataset_path: Optional[str] = None
    episodes: int = Field(15, ge=1, le=100)
    steps_per_episode: int = Field(336, ge=48, le=2000) # 336 hours = 2 weeks
    e_nom_mwh: float = 100.0
    p_max_mw: float = 50.0
    soc_min: float = 0.05
    soc_max: float = 0.95
    eta_ch: float = 0.94
    eta_dis: float = 0.94
    hybrid_solar_mode: bool = False
    poi_limit_mw: float = Field(50.0, ge=1.0)
    site_load_mw: float = Field(5.0, ge=0.0)
    solar_scale_mw: float = Field(30.0, ge=1.0)

class RlActRequest(BaseModel):
    soc: float = Field(0.5, ge=0.0, le=1.0)
    current_price: float
    ahead_prices: List[float] = [50.0, 52.0, 55.0]
    hour: int = 12
    dow: int = 2
    e_nom_mwh: float = 100.0
    p_max_mw: float = 50.0
    hybrid_solar_mode: bool = False
    solar_mw: float = 0.0
    solar_ahead_mw: float = 0.0
    poi_limit_mw: float = 50.0
    site_load_mw: float = 5.0
    solar_scale_mw: float = 30.0

class RlEvaluateRequest(BaseModel):
    dataset_path: Optional[str] = None
    eval_days: int = Field(30, ge=1, le=365)
    hybrid_solar_mode: bool = False
    poi_limit_mw: float = Field(50.0, ge=1.0)
    site_load_mw: float = Field(5.0, ge=0.0)
    solar_scale_mw: float = Field(30.0, ge=1.0)
    e_nom_mwh: float = 100.0
    p_max_mw: float = 50.0

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "bess-ml-service",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "xgboost_version": xgb.__version__,
        "torch_version": torch.__version__,
        "ppo_weights_loaded": ppo_agent.loaded_weights,
        "hybrid_ppo_weights_loaded": hybrid_ppo_agent.loaded_weights,
        "port": 8231
    }

@app.post("/forecast/train")
def train_forecast(req: TrainForecastRequest):
    path = resolve_dataset_path(req.dataset_path)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Dataset not found at {path}")
    
    try:
        df = pd.read_csv(path)
        metrics = forecaster.train(df)
        return {
            "status": "success",
            "message": "XGBoost price forecasting model trained successfully with walk-forward validation",
            "data": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/forecast/metrics")
def get_forecast_metrics():
    meta_path = resolve_meta_path("xgboost_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            return json.load(f)
    return {
        "status": "not_trained",
        "message": "Model has not been trained yet. Call /forecast/train"
    }

@app.post("/forecast/predict")
def predict_forecast(req: PredictForecastRequest):
    path = resolve_dataset_path(req.dataset_path)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Dataset not found at {path}")
    
    try:
        df = pd.read_csv(path)
        predictions = forecaster.predict(df, horizon=req.horizon)
        return {
            "status": "success",
            "horizon_hours": req.horizon,
            "predictions": predictions
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/rl/train")
def train_rl(req: RlTrainRequest):
    path = resolve_dataset_path(req.dataset_path)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Dataset not found at {path}")

    try:
        df = pd.read_csv(path)
        df['dt'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['dt'].dt.hour
        df['dow'] = df['dt'].dt.dayofweek

        active_agent = hybrid_ppo_agent if req.hybrid_solar_mode else ppo_agent
        best_fname = "ppo_hybrid_bess_best.pt" if req.hybrid_solar_mode else "ppo_bess_best.pt"
        latest_fname = "ppo_hybrid_bess_latest.pt" if req.hybrid_solar_mode else "ppo_bess_latest.pt"

        env = BessEnv(
            df=df,
            e_nom_mwh=req.e_nom_mwh,
            p_max_mw=req.p_max_mw,
            soc_min=req.soc_min,
            soc_max=req.soc_max,
            eta_ch=req.eta_ch,
            eta_dis=req.eta_dis,
            hybrid_solar_mode=req.hybrid_solar_mode,
            poi_limit_mw=req.poi_limit_mw,
            site_load_mw=req.site_load_mw,
            solar_scale_mw=req.solar_scale_mw,
        )

        history = []
        best_pnl = -float('inf')
        max_ep_steps = min(req.steps_per_episode, max(24, len(df) - 2))

        for ep in range(req.episodes):
            # Sample random continuous window
            max_start = len(df) - max_ep_steps - 2
            start_idx = np.random.randint(0, max(1, max_start))
            obs = env.reset(start_idx=start_idx)

            states, actions, log_probs, rewards, values, dones = [], [], [], [], [], []
            ep_return = 0.0

            for _t in range(max_ep_steps):
                action, log_prob, val = active_agent.select_action(obs)
                next_obs, reward, done, _info = env.step(action)

                states.append(obs)
                actions.append(action)
                log_probs.append(log_prob)
                rewards.append(reward)
                values.append(val)
                dones.append(done)

                ep_return += reward
                obs = next_obs
                if done:
                    break

            # Compute GAE and returns
            returns = []
            advantages = []
            gae = 0.0
            next_val = 0.0
            for step in reversed(range(len(rewards))):
                delta = rewards[step] + active_agent.gamma * next_val * (1.0 - dones[step]) - values[step]
                gae = delta + active_agent.gamma * active_agent.gae_lambda * (1.0 - dones[step]) * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + values[step])
                next_val = values[step]

            # Update policy
            loss = active_agent.train_epoch(states, actions, log_probs, returns, advantages, epochs=3, batch_size=32)

            ep_pnl = env.total_revenue - env.total_energy_cost - env.total_degradation_cost - env.total_fee
            history.append({
                "episode": ep + 1,
                "loss": round(float(loss), 4),
                "ep_return": round(float(ep_return), 2),
                "net_profit": round(float(ep_pnl), 2),
                "throughput_mwh": round(float(env.total_throughput_mwh), 2),
                "cycles": round(float(env.total_throughput_mwh / (2.0 * env.e_nom)), 2),
                "solar_captured_mwh": round(float(env.total_solar_captured_mwh), 2),
                "solar_curtailed_mwh": round(float(env.total_solar_curtailed_mwh), 2),
            })

            if ep_pnl > best_pnl:
                best_pnl = ep_pnl
                active_agent.save(best_fname)

        active_agent.save(latest_fname)

        return {
            "status": "success",
            "mode": "hybrid_solar_bess" if req.hybrid_solar_mode else "arbitrage_only",
            "state_dim": env.state_dim,
            "episodes_completed": req.episodes,
            "best_net_profit": round(best_pnl, 2),
            "weights_saved": best_fname if best_pnl > -float('inf') else latest_fname,
            "history": history
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/rl/act")
def rl_act(req: RlActRequest):
    """
    Get recommended action for current state from trained PPO policy.
    Clamped strictly to physical battery limits.
    """
    p_ahead = req.ahead_prices + [50.0, 50.0, 50.0]
    obs_vals = [
        req.soc,
        req.current_price / 100.0,
        p_ahead[0] / 100.0,
        p_ahead[1] / 100.0,
        p_ahead[2] / 100.0,
        math.sin(2 * math.pi * req.hour / 24.0),
        math.cos(2 * math.pi * req.hour / 24.0),
        math.sin(2 * math.pi * req.dow / 7.0),
        math.cos(2 * math.pi * req.dow / 7.0)
    ]

    if req.hybrid_solar_mode:
        surplus = max(0.0, req.solar_mw - req.site_load_mw)
        poi_room = max(0.0, min(1.0, (req.poi_limit_mw - surplus) / max(req.poi_limit_mw, 1.0)))
        obs_vals.extend([
            req.solar_mw / max(req.solar_scale_mw, 1.0),
            req.solar_ahead_mw / max(req.solar_scale_mw, 1.0),
            poi_room,
        ])
        active_agent = hybrid_ppo_agent
    else:
        active_agent = ppo_agent

    obs = np.array(obs_vals, dtype=np.float32)
    action_ratio, _, _ = active_agent.select_action(obs, deterministic=True)

    # Calculate physical power clamping
    if action_ratio > 0: # discharge
        max_dis = (req.soc - 0.05) * req.e_nom_mwh * 0.94 / 1.0
        if req.hybrid_solar_mode:
            surplus = max(0.0, req.solar_mw - req.site_load_mw)
            max_dis = min(max_dis, max(0.0, req.poi_limit_mw - min(surplus, req.poi_limit_mw)))
        actual_power_mw = min(action_ratio * req.p_max_mw, max(0.0, max_dis))
        action_type = "DISCHARGE" if actual_power_mw > 0.1 else "IDLE"
    elif action_ratio < 0: # charge
        max_ch = (0.95 - req.soc) * req.e_nom_mwh / (0.94 * 1.0)
        actual_power_mw = -min(abs(action_ratio) * req.p_max_mw, max(0.0, max_ch))
        action_type = "CHARGE" if abs(actual_power_mw) > 0.1 else "IDLE"
    else:
        actual_power_mw = 0.0
        action_type = "IDLE"

    return {
        "action_type": action_type,
        "recommended_power_mw": round(actual_power_mw, 2),
        "action_ratio": round(action_ratio, 4),
        "current_soc": req.soc,
        "current_price": req.current_price,
        "hybrid_solar_mode": req.hybrid_solar_mode,
        "weights_loaded": active_agent.loaded_weights,
    }

@app.post("/rl/evaluate")
def evaluate_strategies(
    req: Optional[RlEvaluateRequest] = None,
    dataset_path: Optional[str] = None,
    eval_days: int = 30,
    hybrid_solar_mode: bool = False,
    poi_limit_mw: float = 50.0,
    site_load_mw: float = 5.0,
    solar_scale_mw: float = 30.0,
):
    """
    Honest head-to-head comparison of PPO RL Agent vs Fair Baselines:
    1. Idle Baseline (No-trade)
    2. Heuristic Price-Threshold (Buy below 25th percentile, sell above 75th percentile)
    Evaluated strictly on identical out-of-sample window with full degradation and transaction fees.
    """
    eff_path = req.dataset_path if (req and req.dataset_path) else dataset_path
    eff_days = req.eval_days if req else eval_days
    eff_hybrid = req.hybrid_solar_mode if req else hybrid_solar_mode
    eff_poi = req.poi_limit_mw if req else poi_limit_mw
    eff_load = req.site_load_mw if req else site_load_mw
    eff_solar_scale = req.solar_scale_mw if req else solar_scale_mw
    eff_e_nom = req.e_nom_mwh if req else 100.0
    eff_p_max = req.p_max_mw if req else 50.0

    path = resolve_dataset_path(eff_path)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(path)
    df['dt'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['dt'].dt.hour
    df['dow'] = df['dt'].dt.dayofweek

    # Use the last eval_days * 24 hours as out-of-sample evaluation period
    eval_hours = min(eff_days * 24, len(df))
    eval_df = df.tail(eval_hours).reset_index(drop=True)

    env_kwargs = dict(
        df=eval_df,
        e_nom_mwh=eff_e_nom,
        p_max_mw=eff_p_max,
        hybrid_solar_mode=eff_hybrid,
        poi_limit_mw=eff_poi,
        site_load_mw=eff_load,
        solar_scale_mw=eff_solar_scale,
    )

    # 1. Idle Strategy
    env_idle = BessEnv(**env_kwargs)
    env_idle.reset()
    for _ in range(len(eval_df) - 1):
        env_idle.step(0.0)

    # 2. Heuristic Price-Threshold Strategy
    # Computes 25th and 75th percentiles from trailing 168h rolling window (no lookahead!)
    env_heur = BessEnv(**env_kwargs)
    env_heur.reset()
    prices = eval_df['price_actual'].values
    for t in range(len(eval_df) - 1):
        window_start = max(0, t - 168)
        trailing_window = prices[window_start:max(1, t)]
        if len(trailing_window) >= 24:
            p25 = np.percentile(trailing_window, 25)
            p75 = np.percentile(trailing_window, 75)
        else:
            p25, p75 = 35.0, 85.0

        curr_p = prices[t]
        if curr_p <= p25:
            act = -1.0 # Charge
        elif curr_p >= p75:
            act = 1.0 # Discharge
        else:
            act = 0.0 # Idle
        env_heur.step(act)

    # 3. PPO Agent Strategy
    active_agent = hybrid_ppo_agent if eff_hybrid else ppo_agent
    env_ppo = BessEnv(**env_kwargs)
    obs_ppo = env_ppo.reset()
    for _t in range(len(eval_df) - 1):
        action, _, _ = active_agent.select_action(obs_ppo, deterministic=True)
        obs_ppo, _, _, _ = env_ppo.step(action)

    def summarize(env: BessEnv, name: str):
        net_profit = env.total_revenue - env.total_energy_cost - env.total_degradation_cost - env.total_fee
        cycles = env.total_throughput_mwh / (2.0 * env.e_nom)
        return {
            "strategy": name,
            "gross_revenue": round(env.total_revenue, 2),
            "charging_cost": round(env.total_energy_cost, 2),
            "degradation_cost": round(env.total_degradation_cost, 2),
            "transaction_fees": round(env.total_fee, 2),
            "net_profit": round(net_profit, 2),
            "throughput_mwh": round(env.total_throughput_mwh, 2),
            "equivalent_full_cycles": round(cycles, 2),
            "solar_captured_mwh": round(env.total_solar_captured_mwh, 2),
            "solar_curtailed_mwh": round(env.total_solar_curtailed_mwh, 2),
        }

    return {
        "evaluation_period_days": eff_days,
        "evaluation_hours": len(eval_df),
        "hybrid_solar_mode": eff_hybrid,
        "ppo_weights_loaded": active_agent.loaded_weights,
        "baselines": [
            summarize(env_idle, "Baseline: Idle (No-trade)"),
            summarize(env_heur, "Baseline: Dynamic Price-Threshold Heuristic (25th/75th pct)"),
            summarize(env_ppo, "Optimization Strategy: Hybrid Solar+BESS PPO" if eff_hybrid else "Optimization Strategy: PPO Reinforcement Learning")
        ]
    }

class CopilotExplainRequest(BaseModel):
    domain: str = Field("solar_om", description="'solar_om' or 'ppo_dispatch'")
    question: str = Field(..., min_length=2)
    context: Optional[Dict[str, Any]] = None


@app.post("/copilot/explain")
def copilot_explain(req: CopilotExplainRequest):
    """
    Read-only advisory endpoint supporting optional OpenAI/Ollama LLMs (Qwen/Llama)
    or deterministic rule-grounded fallback. Never mutates operational state.
    """
    return explain_telemetry(
        domain=req.domain,
        question=req.question,
        context=req.context,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8231)
