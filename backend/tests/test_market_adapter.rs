use backend::core::market_adapter::{MarketAdapter, PaperTradingAdapter};
use backend::models::battery::BatteryConfig;
use backend::models::order::{OrderSide, OrderStatus, OrderSubmitRequest};

#[test]
fn test_paper_adapter_price_rounding_two_decimals() {
    let adapter = PaperTradingAdapter::default();
    let config = BatteryConfig::default();

    let charge_req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 10.0,
        limit_price: None,
    };
    // 42.33 + 0.15 * 0.1 = 42.345 -> rounded to 2 decimals = 42.35 (old buggy code gave 42.00)
    let order = adapter
        .execute_order(&charge_req, 42.33, &config)
        .expect("Charge order should succeed");
    assert!((order.execution_price - 42.35).abs() < 1e-6, "got {}", order.execution_price);
    assert_eq!(order.status, OrderStatus::Filled);

    let dis_req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 10.0,
        limit_price: None,
    };
    // 87.64 - 0.015 = 87.625 -> rounded to 2 decimals = 87.63 (f64 rounds half away from zero)
    let dis_order = adapter
        .execute_order(&dis_req, 87.64, &config)
        .expect("Discharge order should succeed");
    assert!(
        (dis_order.execution_price - 87.63).abs() < 1e-6,
        "got {}",
        dis_order.execution_price
    );
}

#[test]
fn test_paper_adapter_charge_limit_price_rejection_and_acceptance() {
    let adapter = PaperTradingAdapter::default();
    let config = BatteryConfig::default();

    // Exec price = 30.00 + 0.015 -> 30.02 > limit 25.00 -> rejected
    let rejected_req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 15.0,
        limit_price: Some(25.00),
    };
    let err = adapter
        .execute_order(&rejected_req, 30.00, &config)
        .expect_err("Charge above limit price must be rejected");
    assert!(err.contains("Limit price rejected (Charge)"));

    // Exec price = 30.02 <= limit 35.00 -> filled
    let accepted_req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Charge,
        power_mw: 15.0,
        limit_price: Some(35.00),
    };
    let ok = adapter
        .execute_order(&accepted_req, 30.00, &config)
        .expect("Charge within limit should fill");
    assert_eq!(ok.status, OrderStatus::Filled);
}

#[test]
fn test_paper_adapter_discharge_limit_price_rejection_and_acceptance() {
    let adapter = PaperTradingAdapter::default();
    let config = BatteryConfig::default();

    // Exec price = 80.00 - 0.015 -> 79.99 < limit 90.00 -> rejected
    let rejected_req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 15.0,
        limit_price: Some(90.00),
    };
    let err = adapter
        .execute_order(&rejected_req, 80.00, &config)
        .expect_err("Discharge below limit price must be rejected");
    assert!(err.contains("Limit price rejected (Discharge)"));

    // Exec price = 79.99 >= limit 75.00 -> filled
    let accepted_req = OrderSubmitRequest {
        asset_id: "BESS_1".to_string(),
        side: OrderSide::Discharge,
        power_mw: 15.0,
        limit_price: Some(75.00),
    };
    let ok = adapter
        .execute_order(&accepted_req, 80.00, &config)
        .expect("Discharge above limit should fill");
    assert_eq!(ok.status, OrderStatus::Filled);
}
