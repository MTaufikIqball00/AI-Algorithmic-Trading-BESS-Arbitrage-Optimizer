use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use backend::api::app_router;
use backend::config::AppConfig;
use backend::models::battery::BatteryConfig;
use backend::models::market::MarketPoint;
use backend::state::AppState;
use backend::storage::sqlite_store::SqliteStore;
use serde_json::{json, Value};
use tower::ServiceExt;

fn build_sample_dataset(hours: usize) -> Vec<MarketPoint> {
    (0..hours)
        .map(|i| {
            let hr = (i % 24) as f64;
            let price = 45.0 + 35.0 * ((hr - 12.0) * std::f64::consts::PI / 12.0).sin();
            MarketPoint {
                timestamp: format!("2024-06-{:02}T{:02}:00:00Z", 1 + (i / 24), i % 24),
                market_id: "CAISO_SP15".to_string(),
                price_actual: price,
                price_day_ahead: price * 0.96,
                system_load_mw: 24000.0,
                solar_gen_mw: if (7..=17).contains(&(i % 24)) { 9000.0 } else { 0.0 },
                wind_gen_mw: 2000.0,
                temperature_c: 22.0,
                data_quality: "VALID".to_string(),
            }
        })
        .collect()
}

async fn make_test_app() -> axum::Router {
    let store = SqliteStore::new("sqlite::memory:")
        .await
        .expect("in-memory sqlite store failed");
    // Point to an unused local port to test native Rust offline/fallback handlers
    let state = AppState::new(
        BatteryConfig::default(),
        build_sample_dataset(240),
        store,
        "http://127.0.0.1:59999".to_string(),
    );
    app_router(state)
}

#[test]
fn test_config_resolve_database_url_consolidates_relative_sqlite() {
    let resolved = AppConfig::resolve_database_url(None);
    assert!(resolved.starts_with("sqlite://"));
    assert!(resolved.ends_with("bess_optimizer.db?mode=rwc"));
    assert!(!resolved.contains('\\'));

    assert_eq!(
        AppConfig::resolve_database_url(Some("sqlite::memory:".to_string())),
        "sqlite::memory:"
    );
}

#[tokio::test]
async fn test_sqlite_store_connects_on_resolved_path() {
    let temp_db = std::env::temp_dir().join("bess_resolved_uri_test.db");
    let _ = std::fs::remove_file(&temp_db);
    let uri = format!(
        "sqlite://{}?mode=rwc",
        temp_db.to_string_lossy().replace('\\', "/")
    );
    let resolved = AppConfig::resolve_database_url(Some(uri));
    let store = SqliteStore::new(&resolved)
        .await
        .expect("SqliteStore::new should connect cleanly to resolved Windows/POSIX path");
    let logs = store.get_audit_logs(5).await.expect("Audit log query failed");
    assert!(!logs.is_empty());
    drop(store);
    let _ = std::fs::remove_file(&temp_db);
}

#[tokio::test]
async fn test_health_and_rl_proxy_fallback_routes() {
    let app = make_test_app().await;

    // 1. /api/health
    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let body = to_bytes(health_res.into_body(), usize::MAX).await.unwrap();
    let health_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health_json["status"], "healthy");
    assert_eq!(health_json["connection_mode"], "LIVE_BACKEND");

    // 2. /api/rl/train (native Rust fallback when ML port offline)
    let train_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/rl/train")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({ "episodes": 3, "steps_per_episode": 72, "hybrid_solar_mode": true })
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(train_res.status(), StatusCode::OK);
    let train_json: Value =
        serde_json::from_slice(&to_bytes(train_res.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    assert_eq!(train_json["episodes_completed"], 3);
    assert_eq!(train_json["state_dim"], 12);

    // 3. /api/rl/act
    let act_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/rl/act")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({ "soc": 0.5, "current_price": 20.0, "ahead_prices": [25.0, 95.0] })
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(act_res.status(), StatusCode::OK);
    let act_json: Value =
        serde_json::from_slice(&to_bytes(act_res.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(act_json["action_type"].is_string());

    // 4. /api/rl/evaluate
    let eval_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/rl/evaluate")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "eval_days": 10 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(eval_res.status(), StatusCode::OK);
    let eval_json: Value =
        serde_json::from_slice(&to_bytes(eval_res.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    assert_eq!(eval_json["baselines"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn test_solar_multi_asset_and_copilot_routes() {
    let app = make_test_app().await;

    // 1. /api/solar/assets
    let assets_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/solar/assets")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(assets_res.status(), StatusCode::OK);
    let assets_json: Value =
        serde_json::from_slice(&to_bytes(assets_res.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    let assets = assets_json["assets"].as_array().unwrap();
    assert!(assets.iter().any(|a| a["asset_id"] == "Gandikota_Plant_1"));
    assert!(assets.iter().any(|a| a["asset_id"] == "Gandikota_Plant_2"));

    // 2. /api/solar/summary?asset_id=Gandikota_Plant_2
    let p2_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/solar/summary?asset_id=Gandikota_Plant_2")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(p2_res.status(), StatusCode::OK);
    let p2_json: Value =
        serde_json::from_slice(&to_bytes(p2_res.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(p2_json["asset_id"], "Gandikota_Plant_2");

    // 3. /api/copilot/explain
    let cp_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/copilot/explain")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "domain": "solar_om",
                        "question": "Why is degradation withheld?",
                        "context": { "asset_id": "Gandikota_Plant_2" }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cp_res.status(), StatusCode::OK);
    let cp_json: Value =
        serde_json::from_slice(&to_bytes(cp_res.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(cp_json["read_only_enforced"], true);
    assert!(cp_json["answer"].as_str().unwrap().contains("365"));
}
