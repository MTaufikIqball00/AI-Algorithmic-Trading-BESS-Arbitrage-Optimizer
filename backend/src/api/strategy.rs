use crate::core::backtester::BacktestEngine;
use crate::models::strategy::{BacktestRequest, StrategyType};
use crate::state::AppState;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::Deserialize;
use serde_json::json;

pub async fn run_backtest(
    State(state): State<AppState>,
    Json(request): Json<BacktestRequest>,
) -> impl IntoResponse {
    let cfg = state.battery_config.read().await.clone();
    let mut effective_req = request.clone();
    if effective_req.battery_config.is_none() {
        effective_req.battery_config = Some(cfg.clone());
    }

    let want_ppo_row =
        request.include_live_ppo.unwrap_or(false) || request.strategy == StrategyType::PpoRl;

    let (bt_result, eval_hours, rust_ppo_fallback) = {
        let dataset = state.dataset.read().await;
        let start_idx = effective_req.start_index.min(dataset.len().saturating_sub(1));
        let end_idx = effective_req
            .end_index
            .unwrap_or(dataset.len())
            .min(dataset.len());
        let hours = end_idx.saturating_sub(start_idx).max(24);

        let fallback = if want_ppo_row && !dataset.is_empty() && start_idx < end_idx {
            let mut ppo_req = effective_req.clone();
            ppo_req.strategy = StrategyType::PpoRl;
            BacktestEngine::run(&ppo_req, &dataset).ok().map(|r| {
                let mut m = r.metrics;
                m.strategy_name = "PyTorch PPO Policy (Rust Fallback)".to_string();
                m
            })
        } else {
            None
        };

        (BacktestEngine::run(&effective_req, &dataset), hours, fallback)
    };

    match bt_result {
        Ok(mut response) => {
            if want_ppo_row {
                let eval_days = (eval_hours / 24).max(1);
                if let Some(live_ppo) =
                    crate::api::rl::fetch_live_ppo_evaluation(&state, eval_days, &cfg).await
                {
                    response.baseline_comparisons.push(live_ppo);
                } else if let Some(fb) = rust_ppo_fallback {
                    response.baseline_comparisons.push(fb);
                }
            }
            // Save run record to SQLite store
            let _ = state.store.save_backtest(&response).await;
            Json(response).into_response()
        }
        Err(err) => (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response(),
    }
}

#[derive(Deserialize)]
pub struct SensitivityQuery {
    pub param: Option<String>,
}

pub async fn get_sensitivity_analysis(
    State(state): State<AppState>,
    Query(params): Query<SensitivityQuery>,
) -> impl IntoResponse {
    let dataset = state.dataset.read().await;
    let param_name = params
        .param
        .unwrap_or_else(|| "round_trip_efficiency".to_string());
    let response = BacktestEngine::sensitivity_analysis(&dataset, &param_name);
    Json(response).into_response()
}
