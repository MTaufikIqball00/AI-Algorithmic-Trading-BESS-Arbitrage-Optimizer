use backend::api::rl::map_ppo_eval_to_backtest_metrics;
use serde_json::json;

#[test]
fn test_map_ppo_eval_to_backtest_metrics_parses_live_payload() {
    let payload = json!({
        "evaluation_period_days": 30,
        "evaluation_hours": 720,
        "hybrid_solar_mode": false,
        "ppo_weights_loaded": "ppo_bess_best.pt",
        "baselines": [
            {
                "strategy": "Baseline: Idle (No-trade)",
                "gross_revenue": 0.0,
                "charging_cost": 0.0,
                "degradation_cost": 0.0,
                "transaction_fees": 0.0,
                "net_profit": 0.0,
                "throughput_mwh": 0.0,
                "equivalent_full_cycles": 0.0
            },
            {
                "strategy": "Optimization Strategy: PPO Reinforcement Learning",
                "gross_revenue": 14250.5,
                "charging_cost": 4120.25,
                "degradation_cost": 1800.0,
                "transaction_fees": 150.0,
                "net_profit": 8180.25,
                "throughput_mwh": 1500.0,
                "equivalent_full_cycles": 7.5
            }
        ]
    });

    let metrics = map_ppo_eval_to_backtest_metrics(&payload, 720, "Live PyTorch PPO Policy")
        .expect("Expected PPO metrics parsed from /rl/evaluate payload");
    assert_eq!(
        metrics.strategy_name,
        "Live PyTorch PPO Policy (ppo_bess_best.pt)"
    );
    assert_eq!(metrics.total_steps, 720);
    assert!((metrics.gross_revenue - 14250.5).abs() < 1e-6);
    assert!((metrics.charging_cost - 4120.25).abs() < 1e-6);
    assert!((metrics.degradation_cost - 1800.0).abs() < 1e-6);
    assert!((metrics.transaction_fees - 150.0).abs() < 1e-6);
    assert!((metrics.net_profit - 8180.25).abs() < 1e-6);
    assert!((metrics.total_throughput_mwh - 1500.0).abs() < 1e-6);
    assert!((metrics.equivalent_full_cycles - 7.5).abs() < 1e-6);
}

#[test]
fn test_map_ppo_eval_to_backtest_metrics_returns_none_when_missing() {
    let payload = json!({
        "evaluation_hours": 168,
        "baselines": [
            { "strategy": "Baseline: Idle (No-trade)", "net_profit": 0.0 }
        ]
    });
    assert!(map_ppo_eval_to_backtest_metrics(&payload, 168, "Fallback").is_none());
}
