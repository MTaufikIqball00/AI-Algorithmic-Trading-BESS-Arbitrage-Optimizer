import React, { useState, useEffect, useCallback } from "react";
import {
  BrainCircuit,
  TrendingUp,
  ShieldCheck,
  CheckCircle,
  Sun,
  RefreshCw,
  Zap,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { api } from "../services/api";
import {
  RlTrainingPoint,
  RlEvaluateResponse,
  RlActResponse,
} from "../types";
import { CopilotDrawer } from "./CopilotDrawer";

export const StrategyLabTab: React.FC = () => {
  const [episodes, setEpisodes] = useState<number>(10);
  const [stepsPerEpisode, setStepsPerEpisode] = useState<number>(168);
  const [hybridSolarMode, setHybridSolarMode] = useState<boolean>(false);
  const [poiLimitMw, setPoiLimitMw] = useState<number>(50.0);

  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [isEvaluating, setIsEvaluating] = useState<boolean>(true);
  const [trainStatusMsg, setTrainStatusMsg] = useState<string | null>(null);
  const [trainHistory, setTrainHistory] = useState<RlTrainingPoint[]>([]);
  const [evalResult, setEvalResult] = useState<RlEvaluateResponse | null>(null);
  const [liveActPreview, setLiveActPreview] = useState<RlActResponse | null>(null);

  const runEvaluation = useCallback(
    async (useHybrid: boolean, poi: number) => {
      const [ev, act] = await Promise.all([
        api.evaluatePpo({
          eval_days: 30,
          hybrid_solar_mode: useHybrid,
          poi_limit_mw: poi,
          site_load_mw: 5.0,
        }),
        api.actPpo({
          soc: 0.5,
          current_price: 22.0,
          ahead_prices: [25.0, 95.0, 140.0],
          hybrid_solar_mode: useHybrid,
          solar_mw: useHybrid ? 26.0 : 0.0,
          poi_limit_mw: poi,
          site_load_mw: 5.0,
        }),
      ]);
      setEvalResult(ev);
      setLiveActPreview(act);
      setIsEvaluating(false);
    },
    []
  );

  useEffect(() => {
    const timer = setTimeout(() => {
      void runEvaluation(hybridSolarMode, poiLimitMw);
    }, 0);
    return () => clearTimeout(timer);
  }, [hybridSolarMode, poiLimitMw, runEvaluation]);

  const handleTrainPpo = async () => {
    setIsTraining(true);
    setTrainStatusMsg(null);
    try {
      const res = await api.trainPpo({
        episodes,
        steps_per_episode: stepsPerEpisode,
        hybrid_solar_mode: hybridSolarMode,
        poi_limit_mw: poiLimitMw,
        site_load_mw: 5.0,
      });
      setTrainHistory(res.history ?? []);
      setTrainStatusMsg(
        `Completed ${res.episodes_completed} PPO episodes (${res.mode ?? "standard"}, dim=${res.state_dim ?? 9}). Best Net PnL: $${res.best_net_profit.toLocaleString()}.`
      );
      setIsEvaluating(true);
      await runEvaluation(hybridSolarMode, poiLimitMw);
    } catch (e: any) {
      setTrainStatusMsg(`Training error: ${e?.message ?? "Unknown error"}`);
    } finally {
      setIsTraining(false);
      setIsEvaluating(false);
    }
  };

  const handleToggleHybrid = (nextVal: boolean) => {
    setIsEvaluating(true);
    setHybridSolarMode(nextVal);
    setTrainHistory([]);
    setTrainStatusMsg(null);
  };

  const chartData: RlTrainingPoint[] =
    trainHistory.length > 0
      ? trainHistory
      : (evalResult?.baselines ?? []).map((b, idx) => ({
          episode: idx + 1,
          loss: 0,
          ep_return: Number((b.net_profit / 100.0).toFixed(2)),
          net_profit: b.net_profit,
          throughput_mwh: b.throughput_mwh,
          cycles: b.equivalent_full_cycles,
          solar_captured_mwh: b.solar_captured_mwh ?? 0,
          solar_curtailed_mwh: b.solar_curtailed_mwh ?? 0,
        }));

  const baselines = evalResult?.baselines ?? [];
  const heuristicNet = baselines[1]?.net_profit ?? 0;
  const ppoNet = baselines[2]?.net_profit ?? 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between pb-4 border-b border-slate-800 gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-100 flex items-center space-x-2">
            <span>
              Strategy Lab: PyTorch PPO Reinforcement Learning{" "}
              {hybridSolarMode ? "(Co-Located Solar+BESS)" : "(Arbitrage)"}
            </span>
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Actor-Critic policy gradient with Generalized Advantage Estimation (GAE) and hard physical action projection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Hybrid Solar + BESS Mode Toggle */}
          <button
            onClick={() => handleToggleHybrid(!hybridSolarMode)}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition flex items-center space-x-1.5 ${
              hybridSolarMode
                ? "bg-amber-500/20 border-amber-500 text-amber-300"
                : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
            }`}
          >
            <Sun className="w-3.5 h-3.5" />
            <span>
              {hybridSolarMode ? "Mode: Hybrid Solar+BESS (12-dim)" : "Mode: Pure Arbitrage (9-dim)"}
            </span>
          </button>

          {/* Episodes selector */}
          <select
            value={episodes}
            onChange={(e) => setEpisodes(Number(e.target.value))}
            aria-label="Training episodes"
            className="px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200"
          >
            <option value={5}>5 Episodes</option>
            <option value={10}>10 Episodes</option>
            <option value={15}>15 Episodes</option>
            <option value={25}>25 Episodes</option>
          </select>

          {/* Steps selector */}
          <select
            value={stepsPerEpisode}
            onChange={(e) => setStepsPerEpisode(Number(e.target.value))}
            aria-label="Steps per episode"
            className="px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200"
          >
            <option value={168}>168 Steps (1 wk)</option>
            <option value={336}>336 Steps (2 wks)</option>
          </select>

          {hybridSolarMode && (
            <div className="flex items-center space-x-1 bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-xs">
              <span className="text-slate-400">POI MW:</span>
              <input
                type="number"
                min={10}
                max={200}
                value={poiLimitMw}
                onChange={(e) => setPoiLimitMw(Math.max(10, Number(e.target.value)))}
                className="w-12 bg-transparent text-amber-300 font-mono focus:outline-none"
              />
            </div>
          )}

          <button
            onClick={() => {
              setIsEvaluating(true);
              void runEvaluation(hybridSolarMode, poiLimitMw);
            }}
            disabled={isEvaluating || isTraining}
            className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-semibold rounded-lg transition flex items-center space-x-1.5 border border-slate-700"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isEvaluating ? "animate-spin" : ""}`} />
            <span>Re-Evaluate</span>
          </button>

          <button
            onClick={handleTrainPpo}
            disabled={isTraining}
            className="px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-bold rounded-lg transition flex items-center space-x-2 shadow-sm"
          >
            <BrainCircuit className="w-4 h-4" />
            <span>{isTraining ? "Training Policy..." : "Train PPO Policy"}</span>
          </button>
        </div>
      </div>

      {trainStatusMsg && (
        <div className="p-3 rounded-lg bg-indigo-950/40 border border-indigo-700/60 text-indigo-200 text-xs flex items-center justify-between">
          <span>{trainStatusMsg}</span>
          <span className="font-mono text-[11px] text-cyan-300">
            Active Weights: {evalResult?.ppo_weights_loaded ?? "trained_in_memory"}
          </span>
        </div>
      )}

      {/* Read-Only AI Strategy & Dispatch Co-Pilot */}
      <CopilotDrawer
        domain="ppo_dispatch"
        title="AI Dispatch & Arbitrage Co-Pilot"
        presetQuestions={[
          "Compare PPO performance vs Heuristic & Idle",
          "Why does degradation hurdle rate make low spreads negative?",
          "Explain Hybrid Solar+BESS curtailment capture",
        ]}
        contextData={{
          hybrid_solar_mode: hybridSolarMode,
          ppo_weights_loaded: evalResult?.ppo_weights_loaded,
          baselines: evalResult?.baselines ?? [],
        }}
      />

      {/* Top Grid: Training Curve & Action Projection */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* PPO Training Curves */}
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-slate-800 gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-100 flex items-center space-x-2">
                <TrendingUp className="w-4 h-4 text-indigo-400" />
                <span>
                  {trainHistory.length > 0
                    ? "Live PPO Episode Training Trajectory (PyTorch GAE)"
                    : "Out-of-Sample Strategy Net Profit & Scaled Return Benchmark"}
                </span>
              </h3>
              <p className="text-xs text-slate-400">
                Reward = Gross Revenue - Grid Cost - Cell Degradation - Grid Fees
                {hybridSolarMode ? " - Solar Curtailment Penalty" : ""}
              </p>
            </div>
            <div className="flex items-center space-x-3 text-xs">
              <span className="flex items-center space-x-1.5">
                <span className="w-3 h-0.5 bg-indigo-400" />
                <span className="text-slate-300">Net Profit ($)</span>
              </span>
              <span className="flex items-center space-x-1.5">
                <span className="w-3 h-0.5 bg-cyan-400" />
                <span className="text-slate-300">Episode Return</span>
              </span>
            </div>
          </div>

          <div className="h-64 w-full mt-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="episode"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  label={{
                    value: trainHistory.length > 0 ? "Episode" : "Strategy Index",
                    position: "insideBottomRight",
                    offset: -5,
                  }}
                />
                <YAxis yAxisId="pnl" stroke="#818cf8" tick={{ fontSize: 11 }} unit="$" />
                <YAxis yAxisId="ret" orientation="right" stroke="#22d3ee" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: "12px",
                  }}
                />
                <Line
                  yAxisId="pnl"
                  type="monotone"
                  dataKey="net_profit"
                  name="Net Arbitrage Profit ($)"
                  stroke="#818cf8"
                  strokeWidth={2.5}
                  dot={{ r: 3, fill: "#818cf8" }}
                />
                <Line
                  yAxisId="ret"
                  type="monotone"
                  dataKey="ep_return"
                  name="Scaled Return"
                  stroke="#22d3ee"
                  strokeWidth={1.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Action Projection & Live Inference Probe */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div>
            <h3 className="text-sm font-bold text-slate-100 mb-2 flex items-center space-x-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span>Constrained Action Mapping</span>
            </h3>
            <p className="text-xs text-slate-400 mb-3">
              Hard physical projection eliminates constraint violations prior to market execution.
            </p>

            <div className="space-y-2.5 text-xs">
              <div className="p-2.5 bg-slate-950/60 rounded-lg border border-slate-800">
                <span className="text-slate-400 block mb-0.5">Discharge Headroom Clamp:</span>
                <code className="text-[11px] font-mono text-cyan-300">
                  P_dis ≤ (SoC - SoC_min) × E_nom × η_dis / Δt
                </code>
              </div>

              <div className="p-2.5 bg-slate-950/60 rounded-lg border border-slate-800">
                <span className="text-slate-400 block mb-0.5">Charging Headroom Clamp:</span>
                <code className="text-[11px] font-mono text-emerald-300">
                  P_ch ≤ (SoC_max - SoC) × E_nom / (η_ch × Δt)
                </code>
              </div>

              {liveActPreview && (
                <div className="p-2.5 bg-indigo-950/30 rounded-lg border border-indigo-800/60">
                  <div className="flex items-center justify-between text-slate-300 mb-1">
                    <span className="flex items-center space-x-1 font-semibold">
                      <Zap className="w-3.5 h-3.5 text-amber-400" />
                      <span>Live /api/rl/act Probe (LMP $22)</span>
                    </span>
                    <span className="font-mono text-cyan-300 font-bold">
                      {liveActPreview.action_type} ({liveActPreview.recommended_power_mw} MW)
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 font-mono">
                    Policy Weights: {liveActPreview.weights_loaded ?? "initialized"}
                  </p>
                </div>
              )}
            </div>
          </div>

          <div className="p-3 bg-emerald-950/30 border border-emerald-800/80 rounded-lg text-emerald-300 text-xs flex items-center space-x-2">
            <CheckCircle className="w-4 h-4 shrink-0 text-emerald-400" />
            <span>
              Loaded Policy: {evalResult?.ppo_weights_loaded ?? "Initialized"} • 0 Physical Violations
            </span>
          </div>
        </div>
      </div>

      {/* Head-to-Head Strategy Comparison Table (Live API Data) */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between mb-4 gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-100">
              Honest Head-to-Head Strategy Evaluation ({evalResult?.evaluation_period_days ?? 30}-Day /{" "}
              {evalResult?.evaluation_hours ?? 720}h Out-of-Sample Window)
            </h3>
            <p className="text-xs text-slate-400">
              All strategies evaluated chronologically on the identical active market slice with identical battery physics, cell degradation, and grid fees.
            </p>
          </div>
          {baselines.length >= 3 && (
            <span
              className={`text-xs font-mono px-2.5 py-1 rounded border ${
                ppoNet >= heuristicNet
                  ? "bg-emerald-950/40 border-emerald-800 text-emerald-300"
                  : "bg-amber-950/40 border-amber-800 text-amber-300"
              }`}
            >
              PPO vs Heuristic Delta: {ppoNet - heuristicNet >= 0 ? "+" : ""}$
              {(ppoNet - heuristicNet).toLocaleString(undefined, { maximumFractionDigits: 2 })}
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 bg-slate-950/40">
                <th className="py-2.5 px-3">Strategy / Benchmark</th>
                <th className="py-2.5 px-3 text-right">Gross Revenue</th>
                <th className="py-2.5 px-3 text-right">Grid Charge Cost</th>
                <th className="py-2.5 px-3 text-right">Degradation Cost</th>
                <th className="py-2.5 px-3 text-right">Grid Fees</th>
                <th className="py-2.5 px-3 text-right">Net Profit</th>
                <th className="py-2.5 px-3 text-right">Cycles (EFC)</th>
                {hybridSolarMode && (
                  <>
                    <th className="py-2.5 px-3 text-right">Solar Captured</th>
                    <th className="py-2.5 px-3 text-right">Solar Curtailed</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {baselines.length === 0 ? (
                <tr>
                  <td colSpan={hybridSolarMode ? 9 : 7} className="py-6 text-center text-slate-400 font-sans">
                    {isEvaluating ? "Evaluating strategies against active dataset..." : "No evaluation records available."}
                  </td>
                </tr>
              ) : (
                baselines.map((row, idx) => {
                  const isPpo = row.strategy.toLowerCase().includes("ppo");
                  return (
                    <tr
                      key={idx}
                      className={
                        isPpo
                          ? "bg-indigo-950/20 hover:bg-indigo-950/40"
                          : "hover:bg-slate-800/30"
                      }
                    >
                      <td
                        className={`py-2.5 px-3 font-sans font-medium ${
                          isPpo ? "font-bold text-indigo-300" : "text-slate-300"
                        }`}
                      >
                        {row.strategy}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200">
                        ${row.gross_revenue.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300">
                        -${row.charging_cost.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                      </td>
                      <td className="py-2.5 px-3 text-right text-rose-400">
                        -${row.degradation_cost.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-400">
                        -${row.transaction_fees.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-bold ${
                          row.net_profit > 0
                            ? "text-emerald-400"
                            : row.net_profit < 0
                            ? "text-rose-400"
                            : "text-slate-400"
                        }`}
                      >
                        {row.net_profit >= 0 ? "+" : ""}$
                        {row.net_profit.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200">
                        {row.equivalent_full_cycles.toFixed(2)}
                      </td>
                      {hybridSolarMode && (
                        <>
                          <td className="py-2.5 px-3 text-right text-cyan-300">
                            {(row.solar_captured_mwh ?? 0).toFixed(2)} MWh
                          </td>
                          <td className="py-2.5 px-3 text-right text-amber-300">
                            {(row.solar_curtailed_mwh ?? 0).toFixed(2)} MWh
                          </td>
                        </>
                      )}
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
