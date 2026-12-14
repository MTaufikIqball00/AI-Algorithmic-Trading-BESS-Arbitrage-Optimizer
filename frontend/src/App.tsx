import React, { useState, useEffect, useCallback, lazy, Suspense } from "react";
import { Header } from "./components/Header";
import { api } from "./services/api";

const OverviewTab = lazy(() =>
  import("./components/OverviewTab").then((m) => ({ default: m.OverviewTab }))
);
const MarketTab = lazy(() =>
  import("./components/MarketTab").then((m) => ({ default: m.MarketTab }))
);
const SolarPvTab = lazy(() =>
  import("./components/SolarPvTab").then((m) => ({ default: m.SolarPvTab }))
);
const BatteryTwinTab = lazy(() =>
  import("./components/BatteryTwinTab").then((m) => ({
    default: m.BatteryTwinTab,
  }))
);
const StrategyLabTab = lazy(() =>
  import("./components/StrategyLabTab").then((m) => ({
    default: m.StrategyLabTab,
  }))
);
const DispatchPlannerTab = lazy(() =>
  import("./components/DispatchPlannerTab").then((m) => ({
    default: m.DispatchPlannerTab,
  }))
);
const BacktestingTab = lazy(() =>
  import("./components/BacktestingTab").then((m) => ({
    default: m.BacktestingTab,
  }))
);
const OrdersTab = lazy(() =>
  import("./components/OrdersTab").then((m) => ({ default: m.OrdersTab }))
);
const DataSourcesTab = lazy(() =>
  import("./components/DataSourcesTab").then((m) => ({
    default: m.DataSourcesTab,
  }))
);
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
} from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [summary, setSummary] = useState<MarketSummary | null>(null);
  const [marketPoints, setMarketPoints] = useState<MarketPoint[]>([]);
  const [config, setConfig] = useState<BatteryConfig | null>(null);
  const [telemetry, setTelemetry] = useState<BatteryState | null>(null);
  const [dispatchPlan, setDispatchPlan] = useState<DispatchPlanResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [forecastMetrics, setForecastMetrics] = useState<ForecastMetrics | null>(null);
  const [solarSummary, setSolarSummary] = useState<SolarPvSummaryResponse | null>(null);
  const [backtestResult, setBacktestResult] = useState<BacktestResponse | null>(null);
  const [sensitivity, setSensitivity] = useState<SensitivityResponse | null>(null);
  const [orders, setOrders] = useState<PaperOrder[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditEvent[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadDashboardData = useCallback(async () => {
    try {
      setErrorMsg(null);

      const [
        h,
        sum,
        pts,
        cfg,
        tel,
        plan,
        fc,
        fcMetrics,
        ordResp,
        auditResp,
        sensResp,
        solResp,
      ] = await Promise.all([
        api.getHealth().catch(() => null),
        api.getMarketSummary().catch(() => null),
        api.getMarketPoints(168, 0).catch(() => []),
        api.getBessConfig().catch(() => null),
        api.getBessTelemetry().catch(() => null),
        api.getDispatchPlan().catch(() => null),
        api.getForecastPredict(24).catch(() => null),
        api.getForecastMetrics().catch(() => null),
        api.getOrders().catch(() => ({ status: "err", count: 0, orders: [] })),
        api.getAuditLogs().catch(() => ({ status: "err", count: 0, logs: [] })),
        api.getSensitivity("round_trip_efficiency").catch(() => null),
        api.getSolarSummary("xgboost").catch(() => null),
      ]);

      if (h) setHealth(h);
      if (sum) setSummary(sum);
      if (pts) setMarketPoints(pts);
      if (cfg) setConfig(cfg);
      if (tel) setTelemetry(tel);
      if (plan) setDispatchPlan(plan);
      if (fc) setForecast(fc);
      if (fcMetrics) setForecastMetrics(fcMetrics);
      if (ordResp?.orders) setOrders(ordResp.orders);
      if (auditResp?.logs) setAuditLogs(auditResp.logs);
      if (sensResp) setSensitivity(sensResp);
      if (solResp) setSolarSummary(solResp);

      // Trigger automatic initial backtest to populate charts
      api
        .runBacktest({
          strategy: "ThresholdHeuristic",
          start_index: 0,
          end_index: 720,
          initial_soc: 0.50,
          buy_threshold_pct: 25.0,
          sell_threshold_pct: 75.0,
          include_live_ppo: true,
        })
        .then((bt) => setBacktestResult(bt))
        .catch(() => {});
    } catch (e: any) {
      setErrorMsg(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchInitialData = useCallback(async () => {
    setLoading(true);
    await loadDashboardData();
  }, [loadDashboardData]);

  useEffect(() => {
    const bootTimer = setTimeout(() => {
      void loadDashboardData();
    }, 0);
    // Poll telemetry every 10 seconds
    const interval = setInterval(() => {
      api.getBessTelemetry().then((tel) => setTelemetry(tel)).catch(() => {});
      api.getHealth().then((h) => setHealth(h)).catch(() => {});
    }, 10000);
    return () => {
      clearTimeout(bootTimer);
      clearInterval(interval);
    };
  }, [loadDashboardData]);

  // Action Handlers
  const handleToggleKillSwitch = async (active: boolean) => {
    try {
      const resp = await api.toggleKillSwitch(active);
      if (health) {
        setHealth({
          ...health,
          risk_controls: {
            ...health.risk_controls,
            emergency_kill_switch: resp.kill_switch_active,
          },
        });
      }
      const logs = await api.getAuditLogs();
      setAuditLogs(logs.logs);
    } catch (e: any) {
      alert(`Kill-switch error: ${e.message}`);
    }
  };

  const handleTrainModel = async () => {
    await api.trainForecast();
    const [fc, metrics] = await Promise.all([
      api.getForecastPredict(24),
      api.getForecastMetrics(),
    ]);
    setForecast(fc);
    setForecastMetrics(metrics);
  };

  const handleImportCsv = async (csvContent: string) => {
    await api.importMarketCsv(csvContent);
    try {
      await api.trainForecast();
    } catch (e) {
      console.warn("Notice on auto-train after import:", e);
    }
    await fetchInitialData();
  };

  const handleUpdateConfig = async (newCfg: BatteryConfig) => {
    await api.updateBessConfig(newCfg);
    setConfig(newCfg);
    const [plan, tel] = await Promise.all([
      api.getDispatchPlan(),
      api.getBessTelemetry(),
    ]);
    setDispatchPlan(plan);
    setTelemetry(tel);
  };

  const handleResetTwin = async () => {
    await api.resetBessTwin();
    const tel = await api.getBessTelemetry();
    setTelemetry(tel);
  };

  const handleRunBacktest = async (
    strategy: "Idle" | "ThresholdHeuristic" | "ForecastHeuristic" | "PpoRl",
    startIdx: number,
    endIdx?: number,
    options?: { minProfitSpread?: number; includeLivePpo?: boolean }
  ) => {
    const res = await api.runBacktest({
      strategy,
      start_index: startIdx,
      end_index: endIdx,
      initial_soc: 0.50,
      buy_threshold_pct: 25.0,
      sell_threshold_pct: 75.0,
      min_profit_spread: options?.minProfitSpread,
      include_live_ppo: options?.includeLivePpo,
    });
    setBacktestResult(res);
  };

  const handleFetchSensitivity = async (param: string) => {
    const res = await api.getSensitivity(param);
    setSensitivity(res);
  };

  const handleSubmitOrder = async (order: {
    asset_id: string;
    side: "Charge" | "Discharge" | "Idle";
    power_mw: number;
    limit_price?: number;
  }): Promise<PaperOrder | undefined> => {
    const resp = await api.submitOrder(order);
    const [ordResp, tel, auditResp] = await Promise.all([
      api.getOrders(),
      api.getBessTelemetry(),
      api.getAuditLogs(),
    ]);
    setOrders(ordResp.orders);
    setTelemetry(tel);
    setAuditLogs(auditResp.logs);
    return resp.order;
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-cyan-500 selection:text-slate-950">
      <Header
        health={health}
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        onToggleKillSwitch={handleToggleKillSwitch}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 lg:p-8">
        {errorMsg && (
          <div className="mb-6 p-4 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-300 text-xs">
            <span className="font-bold">Backend Connection Notice: </span>
            {errorMsg} (Please ensure backend is started on port 8230).
          </div>
        )}

        {loading ? (
          <div className="h-96 flex flex-col items-center justify-center space-y-3">
            <div className="w-8 h-8 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin" />
            <p className="text-xs text-slate-400">Loading BESS Optimizer Data...</p>
          </div>
        ) : (
          <Suspense
            fallback={
              <div className="h-64 flex flex-col items-center justify-center space-y-2">
                <div className="w-6 h-6 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin" />
                <p className="text-xs text-slate-400">Loading module...</p>
              </div>
            }
          >
            {activeTab === "overview" && (
              <OverviewTab
                summary={summary}
                telemetry={telemetry}
                config={config}
                dispatchPlan={dispatchPlan}
                onRefresh={fetchInitialData}
                onTriggerBacktest={() => setActiveTab("backtesting")}
                onResetTwin={handleResetTwin}
              />
            )}

            {activeTab === "market" && (
              <MarketTab
                marketPoints={marketPoints}
                forecast={forecast}
                metrics={forecastMetrics}
                onTrainModel={handleTrainModel}
                onImportCsv={handleImportCsv}
              />
            )}

            {activeTab === "solar" && (
              <SolarPvTab
                solarSummary={solarSummary}
                onRefreshSolar={async (modelType, assetId) => {
                  const s = await api.getSolarSummary(modelType, assetId).catch(() => null);
                  if (s) setSolarSummary(s);
                }}
              />
            )}

            {activeTab === "battery" && (
              <BatteryTwinTab
                config={config}
                telemetry={telemetry}
                onUpdateConfig={handleUpdateConfig}
                onResetTwin={handleResetTwin}
              />
            )}

            {activeTab === "strategy" && <StrategyLabTab />}

            {activeTab === "dispatch" && (
              <DispatchPlannerTab dispatchPlan={dispatchPlan} />
            )}

            {activeTab === "backtesting" && (
              <BacktestingTab
                backtestResult={backtestResult}
                sensitivity={sensitivity}
                onRunBacktest={handleRunBacktest}
                onFetchSensitivity={handleFetchSensitivity}
              />
            )}

            {activeTab === "orders" && (
              <OrdersTab
                orders={orders}
                config={config}
                telemetry={telemetry}
                killSwitchActive={health?.risk_controls.emergency_kill_switch ?? false}
                onSubmitOrder={handleSubmitOrder}
                onToggleKillSwitch={handleToggleKillSwitch}
              />
            )}

            {activeTab === "datasources" && (
              <DataSourcesTab summary={summary} auditLogs={auditLogs} />
            )}
          </Suspense>
        )}
      </main>

      <footer className="border-t border-slate-800 bg-slate-900/60 py-3 text-center text-xs text-slate-500">
        AI Algorithmic Trading & BESS Arbitrage Optimizer • Production-Grade Energy Trading Terminal
      </footer>
    </div>
  );
}

export default App;
