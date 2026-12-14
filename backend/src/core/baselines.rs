use crate::models::battery::BatteryConfig;
use crate::models::market::MarketPoint;

/// Minimum price spread ($/MWh) needed to break even after round-trip losses,
/// cell degradation throughput cost, and exchange transaction fees.
pub fn compute_breakeven_spread(config: &BatteryConfig, reference_buy_price: f64) -> f64 {
    let eta_rt = (config.eta_charge * config.eta_discharge).clamp(0.01, 1.0);
    let deg_rate = if config.cycle_life_nominal > 0.0 {
        config.cell_replacement_cost_per_mwh / (2.0 * config.cycle_life_nominal)
    } else {
        0.0
    };
    let marginal_cycle_cost =
        ((1.0 + eta_rt) * (deg_rate + config.transaction_fee_per_mwh)) / eta_rt;
    let conversion_loss_carry = reference_buy_price.max(0.0) * (1.0 / eta_rt - 1.0);
    marginal_cycle_cost + conversion_loss_carry
}

pub struct ThresholdHeuristic {
    pub buy_pct: f64,
    pub sell_pct: f64,
    pub min_profit_spread: Option<f64>,
}

impl ThresholdHeuristic {
    pub fn new(buy_pct: f64, sell_pct: f64) -> Self {
        Self {
            buy_pct,
            sell_pct,
            min_profit_spread: None,
        }
    }

    pub fn with_min_spread(buy_pct: f64, sell_pct: f64, min_profit_spread: Option<f64>) -> Self {
        Self {
            buy_pct,
            sell_pct,
            min_profit_spread,
        }
    }

    /// Compute action using trailing rolling window of prices to guarantee ZERO FUTURE LEAKAGE
    pub fn decide(&self, current_idx: usize, dataset: &[MarketPoint], max_power_mw: f64) -> f64 {
        let default_cfg = BatteryConfig {
            power_mw: max_power_mw,
            ..Default::default()
        };
        self.decide_with_config(current_idx, dataset, &default_cfg)
    }

    /// Compute causal trailing-quantile decision gated by economic breakeven spread.
    pub fn decide_with_config(
        &self,
        current_idx: usize,
        dataset: &[MarketPoint],
        config: &BatteryConfig,
    ) -> f64 {
        if current_idx == 0 {
            return 0.0;
        }

        // Trailing window: up to 168 hours (1 week) strictly in the past
        let window_start = current_idx.saturating_sub(168);
        let mut past_prices: Vec<f64> = dataset[window_start..current_idx]
            .iter()
            .map(|p| p.price_actual)
            .collect();

        if past_prices.len() < 24 {
            let min_p = past_prices.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_p = past_prices.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let trailing_spread = (max_p - min_p).max(0.0);
            let required_spread = self
                .min_profit_spread
                .unwrap_or_else(|| compute_breakeven_spread(config, min_p.max(0.0)))
                .max(0.0);
            if trailing_spread < required_spread {
                return 0.0;
            }
            let curr_p = dataset[current_idx].price_actual;
            if curr_p < 35.0 {
                return -config.power_mw; // Charge
            } else if curr_p > 85.0 {
                return config.power_mw; // Discharge
            } else {
                return 0.0;
            }
        }

        past_prices.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = past_prices.len();
        let buy_idx = ((self.buy_pct / 100.0) * (n - 1) as f64).round() as usize;
        let sell_idx = ((self.sell_pct / 100.0) * (n - 1) as f64).round() as usize;

        let buy_threshold = past_prices[buy_idx];
        let sell_threshold = past_prices[sell_idx];
        let required_spread = self
            .min_profit_spread
            .unwrap_or_else(|| compute_breakeven_spread(config, buy_threshold.max(0.0)))
            .max(0.0);

        if (sell_threshold - buy_threshold) < required_spread {
            return 0.0; // Narrow spread below economic breakeven hurdle -> preserve cycle life
        }

        let current_price = dataset[current_idx].price_actual;

        if current_price <= buy_threshold {
            -config.power_mw // Charge
        } else if current_price >= sell_threshold {
            config.power_mw // Discharge
        } else {
            0.0 // Idle
        }
    }
}
