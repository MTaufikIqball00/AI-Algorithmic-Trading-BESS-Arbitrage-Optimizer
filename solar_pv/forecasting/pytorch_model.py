"""
PyTorch Sequential Deep Learning (LSTM) Forecaster for Solar PV Generation.
Uses causal sliding sequence windows, train-only normalization (zero leakage),
strict 70/15/15 chronological splits, and night-zero physical clamping.
"""
import os
import json
import inspect
from datetime import datetime
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from ..features.engineering import PVFeatureEngineer, PV_FEATURE_COLUMNS
from .time_series import ChronologicalSplitter
from .evaluation import ForecastEvaluator
from .baseline import SolarBaselineForecaster
from ..config.defaults import PVSystemConfig


class SolarLSTMNet(nn.Module):
    """Lightweight 2-layer LSTM regressor for multi-step causal PV sequences."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


class PVPyTorchLSTMForecaster:
    """
    PyTorch LSTM forecaster for photovoltaic power output with honest out-of-sample benchmarking.
    """

    def __init__(
        self,
        config: Optional[PVSystemConfig] = None,
        model_dir: str = "data/models/solar_pv",
        seq_len: int = 12,
    ):
        self.config = config or PVSystemConfig()
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.seq_len = seq_len
        self.device = torch.device("cpu")
        self.feature_engineer = PVFeatureEngineer(self.config)
        self.model: Optional[SolarLSTMNet] = None
        self.metadata: Dict[str, Any] = {}
        self.residual_std: float = 15.0
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_scale: float = 1000.0
        self.features_used: List[str] = []

    def _build_causal_sequences(self, x_norm: np.ndarray) -> np.ndarray:
        """Build causal sliding windows ending at each timestep t (uses indices <= t only)."""
        n_rows, n_feats = x_norm.shape
        seqs = np.zeros((n_rows, self.seq_len, n_feats), dtype=np.float32)
        for i in range(n_rows):
            start = i - self.seq_len + 1
            if start >= 0:
                seqs[i] = x_norm[start : i + 1]
            else:
                pad_len = -start
                seqs[i, :pad_len] = x_norm[0]
                seqs[i, pad_len:] = x_norm[0 : i + 1]
        return seqs

    def train(
        self,
        df_raw: pd.DataFrame,
        target_col: str = "power",
        epochs: int = 35,
        batch_size: int = 64,
        learning_rate: float = 3e-3,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

        df_feat = self.feature_engineer.engineer_features(df_raw)
        available_features = [col for col in PV_FEATURE_COLUMNS if col in df_feat.columns]
        self.features_used = available_features

        df_clean = df_feat.dropna(subset=available_features + [target_col]).reset_index(drop=True)
        if len(df_clean) < 100:
            raise ValueError(f"Insufficient data rows ({len(df_clean)}) after lag generation for LSTM training.")

        train_df, val_df, test_df = ChronologicalSplitter.train_val_test_split(df_clean)
        n_train = len(train_df)
        n_val = len(val_df)

        x_all = df_clean[available_features].to_numpy(dtype=np.float32)
        y_all = df_clean[target_col].to_numpy(dtype=np.float32)

        # Fit normalization strictly on training slice to prevent lookahead leakage
        self.x_mean = np.mean(x_all[:n_train], axis=0)
        self.x_std = np.where(np.std(x_all[:n_train], axis=0) < 1e-6, 1.0, np.std(x_all[:n_train], axis=0))
        self.y_scale = max(float(np.percentile(y_all[:n_train], 99)), 100.0)

        x_norm = (x_all - self.x_mean) / self.x_std
        seqs = self._build_causal_sequences(x_norm)

        x_train_seq = torch.tensor(seqs[:n_train], dtype=torch.float32)
        y_train_t = torch.tensor(y_all[:n_train] / self.y_scale, dtype=torch.float32)

        val_end = n_train + n_val
        x_val_seq = torch.tensor(seqs[n_train:val_end], dtype=torch.float32)
        y_val_t = torch.tensor(y_all[n_train:val_end] / self.y_scale, dtype=torch.float32)

        x_test_seq = torch.tensor(seqs[val_end:], dtype=torch.float32)
        y_test_np = y_all[val_end:].astype(np.float64)

        self.model = SolarLSTMNet(input_dim=len(available_features), hidden_dim=64, num_layers=2, dropout=0.1).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        criterion = nn.SmoothL1Loss()

        train_loader = DataLoader(TensorDataset(x_train_seq, y_train_t), batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        patience = 8
        stale_epochs = 0

        for _ in range(epochs):
            self.model.train()
            for bx, by in train_loader:
                optimizer.zero_grad()
                preds = self.model(bx)
                loss = criterion(preds, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_preds = self.model(x_val_seq)
                val_loss = float(criterion(val_preds, y_val_t).item())

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        self.model.load_state_dict(best_state)
        self.model.eval()

        with torch.no_grad():
            y_pred_scaled = self.model(x_test_seq).numpy()
        y_pred_test = y_pred_scaled.astype(np.float64) * self.y_scale

        # Enforce nighttime zero physical clamp
        if "solar_elevation_deg" in test_df.columns:
            y_pred_test = np.where(test_df["solar_elevation_deg"].values <= 0.0, 0.0, y_pred_test)
        y_pred_test = np.maximum(0.0, y_pred_test)

        residuals = y_test_np - y_pred_test
        self.residual_std = float(np.std(residuals))

        lower_80 = np.maximum(0.0, y_pred_test - 1.282 * self.residual_std)
        upper_80 = y_pred_test + 1.282 * self.residual_std

        model_metrics = ForecastEvaluator.evaluate(
            y_true=y_test_np,
            y_pred=y_pred_test,
            lower_interval_80=lower_80,
            upper_interval_80=upper_80,
            capacity_kw=self.config.rated_dc_power_kw,
        )

        baselines = SolarBaselineForecaster.evaluate_all_baselines(
            test_df=test_df,
            target_col=target_col,
            capacity_kw=self.config.rated_dc_power_kw,
        )

        baseline_mae = baselines["night_zero_seasonal_naive"]["mae"]
        improvement_pct = round(((baseline_mae - model_metrics["mae"]) / max(1e-4, baseline_mae)) * 100.0, 2)

        self.metadata = {
            "model_type": "PyTorchLSTMRegressor",
            "model_version": "solar_pv_lstm_v1.0",
            "training_timestamp": datetime.utcnow().isoformat() + "Z",
            "features_used": available_features,
            "seq_len": self.seq_len,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "metrics": model_metrics,
            "baseline_comparisons": baselines,
            "improvement_over_baseline_pct": improvement_pct,
            "prediction_interval_std_kw": round(self.residual_std, 3),
            "hyperparameters": {
                "hidden_dim": 64,
                "num_layers": 2,
                "seq_len": self.seq_len,
                "epochs_max": epochs,
                "learning_rate": learning_rate,
                "random_seed": random_seed,
            },
        }

        model_file = os.path.join(self.model_dir, "solar_lstm_model.pt")
        meta_file = os.path.join(self.model_dir, "solar_lstm_metadata.json")
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "x_mean": self.x_mean.tolist(),
                "x_std": self.x_std.tolist(),
                "y_scale": self.y_scale,
                "seq_len": self.seq_len,
                "features_used": self.features_used,
            },
            model_file,
        )
        with open(meta_file, "w") as f:
            json.dump(self.metadata, f, indent=2)

        return self.metadata

    def _load_from_disk(self):
        model_file = os.path.join(self.model_dir, "solar_lstm_model.pt")
        meta_file = os.path.join(self.model_dir, "solar_lstm_metadata.json")
        if not (os.path.exists(model_file) and os.path.exists(meta_file)):
            raise RuntimeError("PyTorch LSTM PV model has not been trained yet. Call train() first.")

        with open(meta_file, "r") as f:
            self.metadata = json.load(f)
        self.residual_std = float(self.metadata.get("prediction_interval_std_kw", 15.0))

        load_kwargs: Dict[str, Any] = {"map_location": self.device}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_kwargs["weights_only"] = False
        ckpt = torch.load(model_file, **load_kwargs)
        self.features_used = ckpt["features_used"]
        self.seq_len = int(ckpt.get("seq_len", self.seq_len))
        self.x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
        self.y_scale = float(ckpt["y_scale"])

        self.model = SolarLSTMNet(input_dim=len(self.features_used), hidden_dim=64, num_layers=2, dropout=0.1).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict(self, df_raw: pd.DataFrame, horizon: int = 24) -> List[Dict[str, Any]]:
        if self.model is None or self.x_mean is None or self.x_std is None:
            self._load_from_disk()

        assert self.model is not None and self.x_mean is not None and self.x_std is not None
        df_feat = self.feature_engineer.engineer_features(df_raw)
        features = self.features_used or self.metadata.get("features_used", PV_FEATURE_COLUMNS)

        diffs = df_feat["dt"].diff().dt.total_seconds().dropna() if "dt" in df_feat.columns else pd.Series(dtype=float)
        median_sec = float(diffs.median()) if len(diffs) > 0 else 3600.0
        if median_sec <= 0 or np.isnan(median_sec):
            median_sec = 3600.0
        dt_hours = median_sec / 3600.0
        interval_minutes = max(1, int(round(median_sec / 60.0)))

        x_full = df_feat[features].fillna(0.0).to_numpy(dtype=np.float32)
        x_norm = (x_full - self.x_mean) / self.x_std
        seqs = self._build_causal_sequences(x_norm)

        recent_seqs = torch.tensor(seqs[-horizon:], dtype=torch.float32)
        recent_slice = df_feat.iloc[-horizon:].copy().reset_index(drop=True)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(recent_seqs).numpy().astype(np.float64) * self.y_scale

        if "solar_elevation_deg" in recent_slice.columns:
            preds = np.where(recent_slice["solar_elevation_deg"].values <= 0.0, 0.0, preds)
        preds = np.maximum(0.0, preds)

        results: List[Dict[str, Any]] = []
        std = self.residual_std
        for i, row in recent_slice.iterrows():
            pred_p = float(preds[i])
            is_night = pred_p <= 0.001
            energy_kwh = pred_p * dt_hours

            results.append({
                "timestamp": str(row["timestamp"]),
                "interval_minutes": interval_minutes,
                "predicted_power_kw": round(pred_p, 2),
                "predicted_energy_kwh": round(energy_kwh, 2),
                "lower_bound_80": round(0.0 if is_night else max(0.0, pred_p - 1.282 * std), 2),
                "upper_bound_80": round(0.0 if is_night else pred_p + 1.282 * std, 2),
                "lower_bound_95": round(0.0 if is_night else max(0.0, pred_p - 1.960 * std), 2),
                "upper_bound_95": round(0.0 if is_night else pred_p + 1.960 * std, 2),
                "solar_elevation_deg": round(float(row.get("solar_elevation_deg", 0.0)), 1),
                "model_version": self.metadata.get("model_version", "solar_pv_lstm_v1.0"),
            })

        return results
