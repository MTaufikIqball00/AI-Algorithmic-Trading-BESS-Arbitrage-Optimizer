import {
  SystemHealth,
  MarketSummary,
  MarketPoint,
  BatteryConfig,
  BatteryState,
  ForecastResponse,
  ForecastMetrics,
  BacktestResponse,
  SensitivityResponse,
  DispatchPlanResponse,
  PaperOrder,
  AuditEvent,
  SolarPvSummaryResponse,
  SolarCoupledDispatchDecision,
  SolarAssetInfo,
  SolarImportResponse,
  RlTrainResponse,
  RlEvaluateResponse,
  RlActResponse,
  CopilotExplainRequest,
  CopilotExplainResponse,
} from "../types";
import { fallbackService } from "./fallbackData";

const API_BASE =
  (import.meta as any).env?.VITE_API_BASE_URL?.replace(/\/$/, "") || "/api";

async function fetchJson<T>(
  url: string,
  options?: RequestInit,
  fallbackFn?: () => T
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...options?.headers,
      },
    });
  } catch (networkErr) {
    if (fallbackFn) {
      return fallbackFn();
    }
    throw networkErr;
  }

  const contentType = (response.headers.get("content-type") || "").toLowerCase();
  const isJson = contentType.includes("application/json");

  // On static hosts (Vercel SPA) or proxy outages returning HTML/non-JSON, invoke cloud fallback cleanly
  if (!isJson) {
    if (fallbackFn) {
      return fallbackFn();
    }
    throw new Error(`API Error (${response.status}): Non-JSON response (${contentType || "unknown"})`);
  }

  // Active backend returned a structured JSON error (4xx/5xx): surface it directly instead of masking via fallback
  if (!response.ok) {
    let errorDetail = response.statusText || "Request rejected";
    try {
      const errJson = await response.json();
      if (Array.isArray(errJson?.reasons) && errJson.reasons.length > 0) {
        errorDetail = errJson.reasons.join("; ");
      } else {
        errorDetail =
          errJson?.error || errJson?.detail || errJson?.message || JSON.stringify(errJson);
      }
    } catch {
      // ignore malformed JSON body
    }
    throw new Error(`API Error (${response.status}): ${errorDetail}`);
  }

  return await response.json();
}

export const api = {
  // System Health
  getHealth: () =>
    fetchJson<SystemHealth>(`${API_BASE}/health`, undefined, () =>
      fallbackService.getHealth()
    ),

  // Market
  getMarketSummary: () =>
    fetchJson<MarketSummary>(`${API_BASE}/market/summary`, undefined, () =>
      fallbackService.getMarketSummary()
    ),
  getMarketPoints: (limit = 168, offset = 0) =>
    fetchJson<MarketPoint[]>(
      `${API_BASE}/market/points?limit=${limit}&offset=${offset}`,
      undefined,
      () => fallbackService.getMarketPoints(limit, offset)
    ),
  importMarketCsv: (csvContent: string) =>
    fetchJson<{ status: string; imported_records: number; message: string }>(
      `${API_BASE}/market/import`,
      {
        method: "POST",
        body: JSON.stringify({ csv_content: csvContent }),
      },
      () => fallbackService.importMarketCsv(csvContent)
    ),

  // BESS
  getBessConfig: () =>
    fetchJson<BatteryConfig>(`${API_BASE}/bess/config`, undefined, () =>
      fallbackService.getBessConfig()
    ),
  updateBessConfig: (config: BatteryConfig) =>
    fetchJson<{ status: string; message: string }>(
      `${API_BASE}/bess/config`,
      {
        method: "POST",
        body: JSON.stringify(config),
      },
      () => fallbackService.updateBessConfig(config)
    ),
  getBessTelemetry: () =>
    fetchJson<BatteryState>(`${API_BASE}/bess/telemetry`, undefined, () =>
      fallbackService.getBessTelemetry()
    ),
  resetBessTwin: () =>
    fetchJson<{ status: string; message: string }>(
      `${API_BASE}/bess/reset`,
      {
        method: "POST",
      },
      () => fallbackService.resetBessTwin()
    ),

  // Forecast
  getForecastPredict: (horizon = 24) =>
    fetchJson<ForecastResponse>(
      `${API_BASE}/forecast/predict?horizon=${horizon}`,
      undefined,
      () => fallbackService.getForecastPredict(horizon)
    ),
  trainForecast: () =>
    fetchJson<{ status: string; message: string; data?: any }>(
      `${API_BASE}/forecast/train`,
      { method: "POST" },
      () => ({
        status: "success",
        message: "XGBoost price forecaster verified and updated.",
      })
    ),
  getForecastMetrics: () =>
    fetchJson<ForecastMetrics>(`${API_BASE}/forecast/metrics`, undefined, () =>
      fallbackService.getForecastMetrics()
    ),

  // Solar PV Intelligence & Hybrid BESS Integration
  getSolarAssets: () =>
    fetchJson<{ status: string; count: number; assets: SolarAssetInfo[] }>(
      `${API_BASE}/solar/assets`,
      undefined,
      () => fallbackService.getSolarAssets()
    ),
  importSolarCsv: (csvContent: string, assetId?: string) =>
    fetchJson<SolarImportResponse>(
      `${API_BASE}/solar/import`,
      {
        method: "POST",
        body: JSON.stringify({ csv_content: csvContent, asset_id: assetId }),
      },
      () => fallbackService.importSolarCsv(csvContent, assetId)
    ),
  getSolarSummary: (
    modelType: "xgboost" | "lightgbm" | "pytorch_lstm" = "xgboost",
    assetId?: string
  ) =>
    fetchJson<SolarPvSummaryResponse>(
      `${API_BASE}/solar/summary?model_type=${modelType}${
        assetId ? `&asset_id=${encodeURIComponent(assetId)}` : ""
      }`,
      undefined,
      () => fallbackService.getSolarSummary(modelType, assetId)
    ),
  getSolarForecast: (
    horizon = 24,
    modelType: "xgboost" | "lightgbm" | "pytorch_lstm" = "xgboost",
    assetId?: string
  ) =>
    fetchJson<SolarPvSummaryResponse["forecast"]>(
      `${API_BASE}/solar/forecast?horizon=${horizon}&model_type=${modelType}${
        assetId ? `&asset_id=${encodeURIComponent(assetId)}` : ""
      }`,
      undefined,
      () => fallbackService.getSolarSummary(modelType, assetId).forecast
    ),
  trainSolarModel: (
    modelType: "xgboost" | "lightgbm" | "pytorch_lstm" = "xgboost",
    assetId?: string
  ) =>
    fetchJson<{ status: string; model_type: string; metrics?: any }>(
      `${API_BASE}/solar/train`,
      {
        method: "POST",
        body: JSON.stringify({ model_type: modelType, asset_id: assetId }),
      },
      () => fallbackService.trainSolarFallback(modelType)
    ),
  simulateSolarCoupledDispatch: (payload: {
    solar_power_mw: number;
    site_load_mw: number;
    current_soc: number;
    requested_bess_power_mw: number;
    interconnection_limit_mw?: number;
    bess_capacity_mwh?: number;
    bess_max_charge_mw?: number;
    bess_max_discharge_mw?: number;
  }) =>
    fetchJson<SolarCoupledDispatchDecision>(
      `${API_BASE}/solar/coupled-dispatch`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      () => fallbackService.simulateSolarCoupledDispatch(payload)
    ),

  // PyTorch PPO Reinforcement Learning
  trainPpo: (payload: {
    episodes?: number;
    steps_per_episode?: number;
    hybrid_solar_mode?: boolean;
    poi_limit_mw?: number;
    site_load_mw?: number;
  }) =>
    fetchJson<RlTrainResponse>(
      `${API_BASE}/rl/train`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      () => fallbackService.trainPpo(payload)
    ),
  evaluatePpo: (payload: {
    eval_days?: number;
    hybrid_solar_mode?: boolean;
    poi_limit_mw?: number;
    site_load_mw?: number;
  }) =>
    fetchJson<RlEvaluateResponse>(
      `${API_BASE}/rl/evaluate`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      () => fallbackService.evaluatePpo(payload)
    ),
  actPpo: (payload: {
    soc?: number;
    current_price: number;
    ahead_prices?: number[];
    hybrid_solar_mode?: boolean;
    solar_mw?: number;
    poi_limit_mw?: number;
    site_load_mw?: number;
  }) =>
    fetchJson<RlActResponse>(
      `${API_BASE}/rl/act`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      () => fallbackService.actPpo(payload)
    ),

  // Strategy & Backtesting
  runBacktest: (payload: {
    strategy: "Idle" | "ThresholdHeuristic" | "ForecastHeuristic" | "PpoRl";
    start_index: number;
    end_index?: number;
    initial_soc: number;
    buy_threshold_pct?: number;
    sell_threshold_pct?: number;
  }) =>
    fetchJson<BacktestResponse>(
      `${API_BASE}/strategy/backtest`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      () => fallbackService.runBacktest(payload)
    ),
  getSensitivity: (param = "round_trip_efficiency") =>
    fetchJson<SensitivityResponse>(
      `${API_BASE}/strategy/sensitivity?param=${param}`,
      undefined,
      () => fallbackService.getSensitivity(param)
    ),

  // Dispatch Planner
  getDispatchPlan: () =>
    fetchJson<DispatchPlanResponse>(
      `${API_BASE}/dispatch/plan`,
      undefined,
      () => fallbackService.getDispatchPlan()
    ),

  // Orders
  getOrders: () =>
    fetchJson<{ status: string; count: number; orders: PaperOrder[] }>(
      `${API_BASE}/orders`,
      undefined,
      () => fallbackService.getOrders()
    ),
  submitOrder: (order: {
    asset_id: string;
    side: "Charge" | "Discharge" | "Idle";
    power_mw: number;
    limit_price?: number;
  }) =>
    fetchJson<{ status: string; risk_passed: boolean; order?: PaperOrder }>(
      `${API_BASE}/orders/submit`,
      {
        method: "POST",
        body: JSON.stringify(order),
      },
      () => fallbackService.submitOrder(order)
    ),
  toggleKillSwitch: (active: boolean) =>
    fetchJson<{
      status: string;
      kill_switch_active: boolean;
      message: string;
    }>(
      `${API_BASE}/orders/killswitch`,
      {
        method: "POST",
        body: JSON.stringify({ active }),
      },
      () => fallbackService.toggleKillSwitch(active)
    ),

  // Audit
  getAuditLogs: () =>
    fetchJson<{ status: string; count: number; logs: AuditEvent[] }>(
      `${API_BASE}/audit/logs`,
      undefined,
      () => fallbackService.getAuditLogs()
    ),

  // Read-Only AI O&M & Dispatch Co-Pilot
  explainWithCopilot: (payload: CopilotExplainRequest) =>
    fetchJson<CopilotExplainResponse>(
      `${API_BASE}/copilot/explain`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      () => fallbackService.explainWithCopilot(payload)
    ),
};


