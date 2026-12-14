use backend::core::risk_manager::RiskManager;
use backend::models::battery::BatteryConfig;
use backend::models::order::{OrderSide, OrderSubmitRequest};

#[test]
fn test_kill_switch_blocks_orders() {
    let risk_manager = RiskManager::new();
    let config = BatteryConfig::default();

    let order = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 20.0,
        limit_price: None,
    };

    // Initially active should pass
    let res = risk_manager.validate_order(&order, &config, 0.50);
    assert!(res.passed);

    // Activate Kill-Switch
    risk_manager.set_kill_switch(true);
    let blocked_res = risk_manager.validate_order(&order, &config, 0.50);
    assert!(!blocked_res.passed);
    assert!(blocked_res.reasons[0].contains("Kill-Switch"));
}

#[test]
fn test_inverter_power_rating_limit() {
    let risk_manager = RiskManager::new();
    let config = BatteryConfig {
        power_mw: 50.0,
        ..Default::default()
    };

    let excess_order = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 75.0, // Exceeds 50 MW rating
        limit_price: None,
    };

    let res = risk_manager.validate_order(&excess_order, &config, 0.80);
    assert!(!res.passed);
    assert!(res.reasons[0].contains("exceeds inverter physical rating"));
}

#[test]
fn test_soc_charge_and_discharge_energy_headroom_rejection() {
    let risk_manager = RiskManager::new();
    let config = BatteryConfig::default();

    // At 85% SoC, headroom to 95% is 10 MWh / 0.94 = 10.638 MW for 1h.
    let over_charge = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 25.0,
        limit_price: None,
    };
    let res = risk_manager.validate_order(&over_charge, &config, 0.85);
    assert!(!res.passed);
    assert!(res.reasons.iter().any(|r| r.contains("exceeds available SoC headroom")));

    let safe_charge = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 10.0,
        limit_price: None,
    };
    assert!(risk_manager.validate_order(&safe_charge, &config, 0.85).passed);

    // At 15% SoC, headroom above 5% is 10 MWh * 0.94 = 9.4 MW for 1h.
    let over_discharge = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 20.0,
        limit_price: None,
    };
    let res_dis = risk_manager.validate_order(&over_discharge, &config, 0.15);
    assert!(!res_dis.passed);
    assert!(res_dis.reasons.iter().any(|r| r.contains("exceeds available SoC headroom")));

    let safe_discharge = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 9.0,
        limit_price: None,
    };
    assert!(risk_manager.validate_order(&safe_discharge, &config, 0.15).passed);
}

#[test]
fn test_ramp_rate_limit_rejection() {
    let risk_manager = RiskManager::new();
    let config = BatteryConfig {
        ramp_rate_mw_per_min: 0.5, // max 30 MW per 60-minute interval
        ..Default::default()
    };

    let flip_order = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 25.0,
        limit_price: None,
    };
    // Transition from -20 MW to +25 MW is delta 45 MW > 30 MW limit
    let res = risk_manager.validate_order_with_interval(&flip_order, &config, 0.50, 1.0, -20.0);
    assert!(!res.passed);
    assert!(res.reasons.iter().any(|r| r.contains("ramp-rate limit")));
}

#[test]
fn test_clamp_power_to_headroom() {
    let config = BatteryConfig::default();
    let req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 50.0,
        limit_price: None,
    };
    let clamped = RiskManager::clamp_power_to_headroom(&req, &config, 0.90, 1.0);
    // (0.95 - 0.90) * 100 / 0.94 = 5.3191489...
    assert!((clamped - (5.0 / 0.94)).abs() < 1e-4, "got {}", clamped);
}
