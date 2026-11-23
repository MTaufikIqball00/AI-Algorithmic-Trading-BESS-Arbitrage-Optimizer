"""
Gymnasium-compatible Battery Energy Storage System (BESS) Environment.
Features physically grounded state transitions, non-linear round-trip efficiency losses,
cell degradation cost modeling, and hard action constraint projection.
"""
import math
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

class BessEnv:
    def __init__(
        self,
        df: pd.DataFrame,
        e_nom_mwh: float = 100.0,
        p_max_mw: float = 50.0,
        soc_min: float = 0.05,
        soc_max: float = 0.95,
        eta_ch: float = 0.94,
        eta_dis: float = 0.94,
        cell_cost_per_mwh: float = 120000.0,
        cycle_life_nominal: float = 5000.0,
        transaction_fee_per_mwh: float = 0.50,
        dt_hours: float = 1.0,
        initial_soc: float = 0.50,
        hybrid_solar_mode: bool = False,
        poi_limit_mw: float = 50.0,
        site_load_mw: float = 5.0,
        solar_curtailment_penalty_per_mwh: float = 5.0,
        solar_scale_mw: float = 30.0,
    ):
        self.df = df.reset_index(drop=True)
        self.n_steps = len(df)
        self.e_nom = e_nom_mwh
        self.p_max = p_max_mw
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.eta_ch = eta_ch
        self.eta_dis = eta_dis
        self.eta_rt = eta_ch * eta_dis
        self.cell_cost_per_mwh = cell_cost_per_mwh
        self.cycle_life_nominal = cycle_life_nominal
        self.deg_cost_per_mwh_throughput = cell_cost_per_mwh / (2.0 * cycle_life_nominal)
        self.fee_per_mwh = transaction_fee_per_mwh
        self.dt = dt_hours
        self.initial_soc = initial_soc

        # Co-located Solar PV + BESS hybrid dispatch configuration
        self.hybrid_solar_mode = hybrid_solar_mode
        self.poi_limit_mw = max(1.0, float(poi_limit_mw))
        self.site_load_mw = max(0.0, float(site_load_mw))
        self.solar_curtailment_penalty_per_mwh = max(0.0, float(solar_curtailment_penalty_per_mwh))
        self.solar_scale_mw = max(1.0, float(solar_scale_mw))
        self._solar_series_mw = self._prepare_site_solar_series()

        self.current_idx = 0
        self.soc = initial_soc
        self.total_revenue = 0.0
        self.total_energy_cost = 0.0
        self.total_degradation_cost = 0.0
        self.total_fee = 0.0
        self.total_throughput_mwh = 0.0
        self.total_solar_captured_mwh = 0.0
        self.total_solar_curtailed_mwh = 0.0
        self.total_curtailment_penalty = 0.0
        self.constraint_violations = 0

        # Base state dimensions (9): [soc, price, forecast_1..3, hour_sin, hour_cos, dow_sin, dow_cos]
        # Hybrid mode appends (3): [solar_now_norm, solar_ahead_proxy_norm, poi_headroom_ratio] -> 12
        self.state_dim = 12 if self.hybrid_solar_mode else 9
        self.action_dim = 1  # continuous [-1.0, 1.0]

    def _prepare_site_solar_series(self) -> np.ndarray:
        """
        Extract non-negative solar generation in MW, dynamically scaling grid-wide
        aggregates (e.g., CAISO 13,000 MW) down to co-located plant scale.
        """
        if "solar_mw" in self.df.columns:
            raw = pd.to_numeric(self.df["solar_mw"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        elif "solar_gen_mw" in self.df.columns:
            raw = pd.to_numeric(self.df["solar_gen_mw"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        elif "power" in self.df.columns:
            raw = (pd.to_numeric(self.df["power"], errors="coerce").fillna(0.0).clip(lower=0.0) / 1000.0).to_numpy(dtype=np.float64)
        else:
            raw = np.zeros(self.n_steps, dtype=np.float64)

        raw_max = float(np.max(raw)) if len(raw) > 0 else 0.0
        threshold = max(self.solar_scale_mw * 3.0, self.poi_limit_mw * 3.0)
        if raw_max > threshold and raw_max > 0.0:
            raw = raw * (self.solar_scale_mw / raw_max)
        return raw

    def reset(self, start_idx: int = 0) -> np.ndarray:
        self.current_idx = start_idx
        self.soc = self.initial_soc
        self.total_revenue = 0.0
        self.total_energy_cost = 0.0
        self.total_degradation_cost = 0.0
        self.total_fee = 0.0
        self.total_throughput_mwh = 0.0
        self.total_solar_captured_mwh = 0.0
        self.total_solar_curtailed_mwh = 0.0
        self.total_curtailment_penalty = 0.0
        self.constraint_violations = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        row = self.df.iloc[self.current_idx]
        price = float(row['price_actual'])

        # Lags / Day-Ahead info cleared prior to operating day
        p_ahead_1 = float(self.df.iloc[min(self.current_idx + 1, self.n_steps - 1)]['price_day_ahead'])
        p_ahead_2 = float(self.df.iloc[min(self.current_idx + 2, self.n_steps - 1)]['price_day_ahead'])
        p_ahead_3 = float(self.df.iloc[min(self.current_idx + 3, self.n_steps - 1)]['price_day_ahead'])

        hour = row.get('hour', 0) if 'hour' in row else 12
        dow = row.get('dow', 0) if 'dow' in row else 2

        base_obs = [
            self.soc,
            price / 100.0,  # normalized price
            p_ahead_1 / 100.0,
            p_ahead_2 / 100.0,
            p_ahead_3 / 100.0,
            math.sin(2 * math.pi * hour / 24.0),
            math.cos(2 * math.pi * hour / 24.0),
            math.sin(2 * math.pi * dow / 7.0),
            math.cos(2 * math.pi * dow / 7.0),
        ]

        if self.hybrid_solar_mode:
            solar_now = float(self._solar_series_mw[self.current_idx]) if self.current_idx < len(self._solar_series_mw) else 0.0
            # Strictly causal diurnal persistence proxy (t - 23h) so zero future leakage occurs
            lag_idx = self.current_idx - 23
            solar_ahead_proxy = float(self._solar_series_mw[lag_idx]) if lag_idx >= 0 else solar_now
            surplus_solar = max(0.0, solar_now - self.site_load_mw)
            poi_headroom_ratio = max(0.0, min(1.0, (self.poi_limit_mw - surplus_solar) / self.poi_limit_mw))
            base_obs.extend([
                solar_now / self.solar_scale_mw,
                solar_ahead_proxy / self.solar_scale_mw,
                poi_headroom_ratio,
            ])

        return np.array(base_obs, dtype=np.float32)

    def step(self, action: float) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Action in [-1.0, 1.0]:
        - Negative: Charging request (ratio of P_max)
        - Positive: Discharging request (ratio of P_max)
        - Zero: Idle
        """
        row = self.df.iloc[self.current_idx]
        price = float(row['price_actual'])
        solar_mw = (
            float(self._solar_series_mw[self.current_idx])
            if self.hybrid_solar_mode and self.current_idx < len(self._solar_series_mw)
            else 0.0
        )

        # Hard projection onto physical constraints
        action_mw = float(np.clip(action, -1.0, 1.0)) * self.p_max

        revenue = 0.0
        energy_cost = 0.0
        actual_power = 0.0
        throughput = 0.0
        solar_to_bess = 0.0
        curtailed_mw = 0.0

        if self.hybrid_solar_mode:
            solar_to_load = min(solar_mw, self.site_load_mw)
            surplus_solar = max(0.0, solar_mw - solar_to_load)

            if action_mw > 0:  # Discharging subject to SoC & POI interconnection limit
                max_dis_power = (self.soc - self.soc_min) * self.e_nom * self.eta_dis / self.dt
                solar_export_base = min(surplus_solar, self.poi_limit_mw)
                poi_room = max(0.0, self.poi_limit_mw - solar_export_base)
                actual_power = max(0.0, min(action_mw, max_dis_power, poi_room))

                energy_dispatched = actual_power * self.dt
                internal_energy_used = energy_dispatched / self.eta_dis if self.eta_dis > 0 else 0.0
                self.soc -= internal_energy_used / self.e_nom

                revenue = energy_dispatched * price
                throughput = energy_dispatched
                curtailed_mw = max(0.0, surplus_solar - solar_export_base)

            elif action_mw < 0:  # Charging: prioritize behind-the-meter surplus solar before grid import
                req_charge_power = abs(action_mw)
                max_ch_power = (self.soc_max - self.soc) * self.e_nom / (self.eta_ch * self.dt)
                actual_charge_mag = max(0.0, min(req_charge_power, max_ch_power))
                actual_power = -actual_charge_mag

                solar_to_bess = min(surplus_solar, actual_charge_mag)
                grid_charge_power = max(0.0, actual_charge_mag - solar_to_bess)

                remaining_solar = max(0.0, surplus_solar - solar_to_bess)
                solar_to_grid = min(remaining_solar, self.poi_limit_mw)
                curtailed_mw = max(0.0, remaining_solar - solar_to_grid)

                energy_absorbed = actual_charge_mag * self.dt
                self.soc += (energy_absorbed * self.eta_ch) / self.e_nom

                energy_cost = (grid_charge_power * self.dt) * price
                throughput = energy_absorbed
            else:
                solar_to_grid = min(surplus_solar, self.poi_limit_mw)
                curtailed_mw = max(0.0, surplus_solar - solar_to_grid)
        else:
            if action_mw > 0:  # Discharging
                max_dis_power = (self.soc - self.soc_min) * self.e_nom * self.eta_dis / self.dt
                actual_power = max(0.0, min(action_mw, max_dis_power))

                energy_dispatched = actual_power * self.dt  # MWh delivered to grid
                internal_energy_used = energy_dispatched / self.eta_dis if self.eta_dis > 0 else 0
                self.soc -= internal_energy_used / self.e_nom

                revenue = energy_dispatched * price
                throughput = energy_dispatched

            elif action_mw < 0:  # Charging
                req_charge_power = abs(action_mw)
                max_ch_power = (self.soc_max - self.soc) * self.e_nom / (self.eta_ch * self.dt)
                actual_power = -max(0.0, min(req_charge_power, max_ch_power))

                energy_absorbed = abs(actual_power) * self.dt  # MWh drawn from grid
                energy_stored = energy_absorbed * self.eta_ch
                self.soc += energy_stored / self.e_nom

                energy_cost = energy_absorbed * price
                throughput = energy_absorbed

        # Clamp SoC to numerical precision limits
        self.soc = float(np.clip(self.soc, self.soc_min, self.soc_max))

        # Degradation cost, grid fees & hybrid solar curtailment metrics
        deg_cost = throughput * self.deg_cost_per_mwh_throughput
        fee = throughput * self.fee_per_mwh
        solar_captured_mwh = solar_to_bess * self.dt
        curtailed_mwh = curtailed_mw * self.dt
        curtailment_penalty = curtailed_mwh * self.solar_curtailment_penalty_per_mwh if self.hybrid_solar_mode else 0.0

        step_net_profit = revenue - energy_cost - deg_cost - fee

        self.total_revenue += revenue
        self.total_energy_cost += energy_cost
        self.total_degradation_cost += deg_cost
        self.total_fee += fee
        self.total_throughput_mwh += throughput
        self.total_solar_captured_mwh += solar_captured_mwh
        self.total_solar_curtailed_mwh += curtailed_mwh
        self.total_curtailment_penalty += curtailment_penalty

        self.current_idx += 1
        done = (self.current_idx >= self.n_steps - 1)

        info = {
            "step": self.current_idx,
            "price": price,
            "action_mw": actual_power,
            "soc": self.soc,
            "revenue": revenue,
            "energy_cost": energy_cost,
            "deg_cost": deg_cost,
            "fee": fee,
            "net_profit": step_net_profit,
            "total_pnl": self.total_revenue - self.total_energy_cost - self.total_degradation_cost - self.total_fee,
            "throughput_mwh": self.total_throughput_mwh,
            "equivalent_full_cycles": self.total_throughput_mwh / (2.0 * self.e_nom),
            "solar_mw": round(solar_mw, 3),
            "solar_to_bess_mw": round(solar_to_bess, 3),
            "curtailed_mw": round(curtailed_mw, 3),
            "total_solar_captured_mwh": round(self.total_solar_captured_mwh, 2),
            "total_solar_curtailed_mwh": round(self.total_solar_curtailed_mwh, 2),
        }

        # Reward shapes policy toward net profit minus unnecessary solar curtailment
        reward = (step_net_profit - curtailment_penalty) / 100.0  # scale for stable RL gradients

        next_obs = self._get_obs() if not done else np.zeros(self.state_dim, dtype=np.float32)
        return next_obs, reward, done, info
