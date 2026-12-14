"""
XGBoost electricity price forecaster with walk-forward chronological evaluation,
prediction intervals, and persistence baseline comparison.
"""
import os
import json
import math
import numpy as np
import pandas as pd
import xgboost as xgb
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple, List
from .feature_engineering import engineer_features, FEATURE_COLUMNS

class PriceForecaster:
    def __init__(self, config_model_dir_or_path: str = "data/models", model_dir: str = "data/models"):
        # Resolve model_dir canonically relative to repo root unless absolute
        target_dir = model_dir if model_dir != "data/models" else config_model_dir_or_path
        if os.path.isabs(target_dir):
            chosen = target_dir
        else:
            repo_cand = os.path.abspath(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", target_dir)
            )
            candidates = [
                repo_cand,
                target_dir,
                os.path.join("..", target_dir),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", target_dir),
            ]
            chosen = repo_cand
            for c in candidates:
                if os.path.exists(c):
                    chosen = os.path.abspath(c)
                    break
        self.model_dir = chosen
        os.makedirs(self.model_dir, exist_ok=True)
        self.model = None
        self.metadata = {}
        self.residual_std = 5.0 # default fallback uncertainty

    def train(self, df_raw: pd.DataFrame) -> Dict[str, Any]:
        """
        Train XGBoost on chronological split:
        - 70% Train
        - 15% Validation (for early stopping)
        - 15% Out-of-Sample Test (for honest benchmark metrics)
        """
        df_feat = engineer_features(df_raw)
        # Drop rows with NaN from lags (first 168 rows)
        df_clean = df_feat.dropna(subset=FEATURE_COLUMNS + ['price_actual']).reset_index(drop=True)
        
        n = len(df_clean)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        train_df = df_clean.iloc[:train_end]
        val_df = df_clean.iloc[train_end:val_end]
        test_df = df_clean.iloc[val_end:]

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df['price_actual']

        X_val = val_df[FEATURE_COLUMNS]
        y_val = val_df['price_actual']

        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df['price_actual']

        # XGBoost Regressor
        self.model = xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=4,
            early_stopping_rounds=30
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        # Evaluate on out-of-sample Test Set
        y_pred_test = self.model.predict(X_test)
        residuals = y_test.values - y_pred_test
        self.residual_std = float(np.std(residuals))

        # Test metrics
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        # Non-zero safe MAPE
        non_zero_mask = np.abs(y_test.values) > 1.0
        mape = float(np.mean(np.abs(residuals[non_zero_mask] / y_test.values[non_zero_mask])) * 100.0)

        # Baseline 1: Lag-1 Persistence (y_pred = price_lag_1)
        res_p1 = y_test.values - test_df['price_lag_1'].values
        mae_p1 = float(np.mean(np.abs(res_p1)))
        rmse_p1 = float(np.sqrt(np.mean(res_p1 ** 2)))

        # Baseline 2: Lag-24 Seasonal Naive (y_pred = price_lag_24)
        res_p24 = y_test.values - test_df['price_lag_24'].values
        mae_p24 = float(np.mean(np.abs(res_p24)))
        rmse_p24 = float(np.sqrt(np.mean(res_p24 ** 2)))

        # Feature importances
        importance_dict = dict(zip(FEATURE_COLUMNS, [float(x) for x in self.model.feature_importances_]))
        sorted_importance = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))

        self.metadata = {
            "model_type": "XGBoost Regressor",
            "version": "1.0.0",
            "trained_at": datetime.utcnow().isoformat() + "Z",
            "samples_train": len(train_df),
            "samples_val": len(val_df),
            "samples_test": len(test_df),
            "test_metrics": {
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape_percent": round(mape, 2),
                "residual_std": round(self.residual_std, 2)
            },
            "baseline_comparisons": {
                "persistence_lag1": { "mae": round(mae_p1, 2), "rmse": round(rmse_p1, 2) },
                "seasonal_naive_lag24": { "mae": round(mae_p24, 2), "rmse": round(rmse_p24, 2) },
                "improvement_vs_naive_percent": round((1.0 - mae / mae_p24) * 100.0, 1)
            },
            "feature_importance": sorted_importance,
            "prediction_interval_std": round(self.residual_std, 2)
        }

        # Save model and metadata
        model_path = os.path.join(self.model_dir, "xgboost_price_model.json")
        meta_path = os.path.join(self.model_dir, "xgboost_metadata.json")
        self.model.save_model(model_path)
        with open(meta_path, "w") as f:
            json.dump(self.metadata, f, indent=2)

        return self.metadata

    @staticmethod
    def _build_recursive_step_features(
        next_dt: pd.Timestamp,
        price_history: List[float],
        da_history: List[float],
        load_history: List[float],
        solar_history: List[float],
        temp_history: List[float],
    ) -> Tuple[Dict[str, float], float, float, float, float]:
        """
        Build a strictly causal 20-feature dictionary for a single future timestamp t+k
        using only historical actuals and prior-step recursive predictions.
        """
        def lag(buf: List[float], k: int, fallback: float) -> float:
            if not buf:
                return fallback
            return float(buf[-k]) if len(buf) >= k else float(buf[0])

        p1 = lag(price_history, 1, 50.0)
        p2 = lag(price_history, 2, p1)
        p3 = lag(price_history, 3, p2)
        p24 = lag(price_history, 24, p1)
        p48 = lag(price_history, 48, p24)
        p168 = lag(price_history, 168, p48)

        win24 = np.array(price_history[-24:], dtype=float) if price_history else np.array([50.0])
        win168 = np.array(price_history[-168:], dtype=float) if price_history else win24
        roll_mean_24 = float(np.mean(win24))
        roll_std_24 = float(np.std(win24, ddof=1)) if len(win24) >= 2 else 0.0
        roll_min_24 = float(np.min(win24))
        roll_max_24 = float(np.max(win24))
        roll_mean_168 = float(np.mean(win168))

        da_val = float(da_history[-24]) if len(da_history) >= 24 else p24
        load_lag24 = float(load_history[-24]) if len(load_history) >= 24 else (
            float(load_history[-1]) if load_history else 25000.0
        )
        solar_lag24 = float(solar_history[-24]) if len(solar_history) >= 24 else (
            float(solar_history[-1]) if solar_history else 0.0
        )
        temp_val = float(temp_history[-24]) if len(temp_history) >= 24 else (
            float(temp_history[-1]) if temp_history else 20.0
        )

        hour = int(next_dt.hour)
        dow = int(next_dt.dayofweek)
        feat_row = {
            "price_lag_1": p1,
            "price_lag_2": p2,
            "price_lag_3": p3,
            "price_lag_24": p24,
            "price_lag_48": p48,
            "price_lag_168": p168,
            "price_roll_mean_24": roll_mean_24,
            "price_roll_std_24": roll_std_24,
            "price_roll_min_24": roll_min_24,
            "price_roll_max_24": roll_max_24,
            "price_roll_mean_168": roll_mean_168,
            "price_day_ahead": da_val,
            "system_load_mw_lag24": load_lag24,
            "solar_gen_mw_lag24": solar_lag24,
            "temperature_c": temp_val,
            "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
            "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
            "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
            "is_weekend": 1.0 if dow >= 5 else 0.0,
        }
        return feat_row, da_val, load_lag24, solar_lag24, temp_val

    def predict(self, df_raw: pd.DataFrame, horizon: int = 24) -> List[Dict[str, Any]]:
        """
        Generate forecast for the specified horizon with uncertainty bounds.
        Returns list of {timestamp, predicted_price, lower_bound_80, upper_bound_80, lower_bound_95, upper_bound_95}.
        """
        if self.model is None:
            model_path = os.path.join(self.model_dir, "xgboost_price_model.json")
            if not os.path.exists(model_path):
                for alt in ["../data/models/xgboost_price_model.json", "data/models/xgboost_price_model.json"]:
                    if os.path.exists(alt):
                        model_path = os.path.abspath(alt)
                        self.model_dir = os.path.dirname(model_path)
                        break
            if os.path.exists(model_path):
                self.model = xgb.XGBRegressor()
                self.model.load_model(model_path)
                meta_path = os.path.join(self.model_dir, "xgboost_metadata.json")
                if os.path.exists(meta_path):
                    with open(meta_path, "r") as f:
                        self.metadata = json.load(f)
                        self.residual_std = self.metadata.get("prediction_interval_std", 5.0)
            else:
                self.train(df_raw)

        df_feat = engineer_features(df_raw)
        latest_rows = df_feat.tail(horizon).copy()
        
        X = latest_rows[FEATURE_COLUMNS].ffill().fillna(0)
        preds = self.model.predict(X)

        results = []
        std = self.residual_std
        for i, (_, row) in enumerate(latest_rows.iterrows()):
            pred_val = float(preds[i])
            results.append({
                "timestamp": str(row['timestamp']),
                "predicted_price": round(pred_val, 2),
                "lower_bound_80": round(pred_val - 1.28 * std, 2),
                "upper_bound_80": round(pred_val + 1.28 * std, 2),
                "lower_bound_95": round(pred_val - 1.96 * std, 2),
                "upper_bound_95": round(pred_val + 1.96 * std, 2),
                "day_ahead_price": round(float(row.get('price_day_ahead', pred_val)), 2)
            })

        return results
