use backend::core::backtester::BacktestEngine;
use backend::core::baselines::compute_breakeven_spread;
use backend::models::battery::BatteryConfig;
use backend::models::market::MarketPoint;
use backend::models::strategy::{BacktestRequest, StrategyType};

fn sample_data() -> Vec<MarketPoint> {
    (0..100)
        .map(|i| {
            let p = 40.0 + 30.0 * (i as f64 * 0.2).sin();
            MarketPoint {
                timestamp: format!("2024-01-01T{:02}:00:00Z", i % 24),
                market_id: "CAISO_SP15".to_string(),
                price_actual: p,
                price_day_ahead: p * 0.98,
                system_load_mw: 22000.0,
                solar_gen_mw: 5000.0,
                wind_gen_mw: 2000.0,
                temperature_c: 20.0,
                data_quality: "VALID".to_string(),
            }
        })
        .collect()
}

#[test]
fn test_backtest_determinism_and_baselines() {
    let data = sample_data();
    let req = BacktestRequest {
        strategy: StrategyType::ThresholdHeuristic,
        start_index: 0,
        end_index: Some(100),
        initial_soc: 0.50,
        battery_config: None,
        buy_threshold_pct: Some(25.0),
        sell_threshold_pct: Some(75.0),
        min_profit_spread: None,
        include_live_ppo: None,
    };

    let res1 = BacktestEngine::run(&req, &data).expect("Backtest 1 failed");
    let res2 = BacktestEngine::run(&req, &data).expect("Backtest 2 failed");

    // Deterministic check: exact identical PnL and throughput
    assert_eq!(res1.metrics.net_profit, res2.metrics.net_profit);
    assert_eq!(
        res1.metrics.total_throughput_mwh,
        res2.metrics.total_throughput_mwh
    );
    assert_eq!(
        res1.metrics.equivalent_full_cycles,
        res2.metrics.equivalent_full_cycles
    );

    // Baseline comparisons must be present
    assert_eq!(res1.baseline_comparisons.len(), 3);
    assert_eq!(
        res1.baseline_comparisons[0].strategy_name,
        "Baseline: Idle (No Trade)"
    );
    assert_eq!(res1.baseline_comparisons[0].net_profit, 0.0);
    assert_eq!(res1.baseline_comparisons[0].total_throughput_mwh, 0.0);
}

fn narrow_spread_data() -> Vec<MarketPoint> {
    (0..120)
        .map(|i| {
            // Oscillates strictly between $45/MWh and $55/MWh ($10 spread < ~$30 breakeven)
            let p = if i % 2 == 0 { 45.0 } else { 55.0 };
            MarketPoint {
                timestamp: format!("2024-02-01T{:02}:00:00Z", i % 24),
                market_id: "NARROW_TEST".to_string(),
                price_actual: p,
                price_day_ahead: p,
                system_load_mw: 18000.0,
                solar_gen_mw: 2000.0,
                wind_gen_mw: 1500.0,
                temperature_c: 15.0,
                data_quality: "VALID".to_string(),
            }
        })
        .collect()
}

#[test]
fn test_breakeven_spread_formula_matches_economics() {
    let cfg = BatteryConfig::default();
    let spread = compute_breakeven_spread(&cfg, 30.0);
    // Deg=$12/MWh, Fee=$0.50/MWh, eta_rt=0.8836 -> ~26.64 + 30*(1/0.8836 - 1)=3.95 => ~$30.59/MWh
    assert!(
        spread > 28.0 && spread < 33.0,
        "Expected ~$30.6/MWh breakeven spread, got {}",
        spread
    );
}

#[test]
fn test_breakeven_spread_gate_blocks_narrow_spread_arbitrage() {
    let data = narrow_spread_data();
    let req = BacktestRequest {
        strategy: StrategyType::ThresholdHeuristic,
        start_index: 0,
        end_index: Some(data.len()),
        initial_soc: 0.50,
        battery_config: None,
        buy_threshold_pct: Some(25.0),
        sell_threshold_pct: Some(75.0),
        min_profit_spread: None, // Auto economic breakeven gate (~$32/MWh)
        include_live_ppo: None,
    };

    let res = BacktestEngine::run(&req, &data).expect("Narrow-spread backtest failed");
    // $10 spread < ~$32 breakeven -> ThresholdHeuristic stays IDLE (0 throughput, 0 loss)
    assert_eq!(res.metrics.total_throughput_mwh, 0.0);
    assert_eq!(res.metrics.net_profit, 0.0);

    // ForecastHeuristic in baseline_comparisons[2] must also stay IDLE
    assert_eq!(res.baseline_comparisons[2].total_throughput_mwh, 0.0);
    assert_eq!(res.baseline_comparisons[2].net_profit, 0.0);
}

#[test]
fn test_custom_min_profit_spread_override_enables_trading() {
    let data = narrow_spread_data();
    let req = BacktestRequest {
        strategy: StrategyType::ThresholdHeuristic,
        start_index: 0,
        end_index: Some(data.len()),
        initial_soc: 0.50,
        battery_config: None,
        buy_threshold_pct: Some(25.0),
        sell_threshold_pct: Some(75.0),
        min_profit_spread: Some(5.0), // Override gate below $10 market spread
        include_live_ppo: None,
    };

    let res = BacktestEngine::run(&req, &data).expect("Override spread backtest failed");
    assert!(
        res.metrics.total_throughput_mwh > 0.0,
        "Expected trading when min_profit_spread override ($5) < $10 spread"
    );
}
