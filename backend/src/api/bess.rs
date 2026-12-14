use crate::models::battery::BatteryConfig;
use crate::state::AppState;
use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use serde_json::json;

pub async fn get_bess_config(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.battery_config.read().await;
    Json(cfg.clone()).into_response()
}

pub async fn update_bess_config(
    State(state): State<AppState>,
    Json(new_config): Json<BatteryConfig>,
) -> impl IntoResponse {
    if !new_config.capacity_mwh.is_finite()
        || new_config.capacity_mwh <= 0.0
        || !new_config.power_mw.is_finite()
        || new_config.power_mw <= 0.0
        || !new_config.soc_min.is_finite()
        || !new_config.soc_max.is_finite()
        || new_config.soc_min < 0.0
        || new_config.soc_max > 1.0
        || new_config.soc_min >= new_config.soc_max
        || !new_config.eta_charge.is_finite()
        || new_config.eta_charge <= 0.0
        || new_config.eta_charge > 1.0
        || !new_config.eta_discharge.is_finite()
        || new_config.eta_discharge <= 0.0
        || new_config.eta_discharge > 1.0
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "Invalid battery configuration: ensure capacity_mwh > 0, power_mw > 0, 0 <= soc_min < soc_max <= 1, and 0 < eta <= 1."
            })),
        )
            .into_response();
    }

    {
        let mut cfg = state.battery_config.write().await;
        *cfg = new_config.clone();
    }
    let clamped_soc = {
        let mut twin = state.twin.lock().await;
        twin.update_config(new_config);
        twin.soc
    };
    Json(json!({
        "status": "success",
        "message": "Battery asset configuration updated successfully",
        "clamped_soc": (clamped_soc * 10000.0).round() / 10000.0
    }))
    .into_response()
}

pub async fn get_bess_telemetry(State(state): State<AppState>) -> impl IntoResponse {
    let twin = state.twin.lock().await;
    let telemetry = twin.get_state();
    Json(telemetry).into_response()
}

pub async fn reset_bess_twin(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.battery_config.read().await.clone();
    let mut twin = state.twin.lock().await;
    *twin = crate::core::battery_twin::BatteryDigitalTwin::new(cfg, 0.50);
    Json(json!({
        "status": "success",
        "message": "Battery digital twin state reset to 50% SoC"
    }))
    .into_response()
}
