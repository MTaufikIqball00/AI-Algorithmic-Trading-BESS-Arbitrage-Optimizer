import React, { useState } from "react";
import { Bot, Send, ShieldCheck, Sparkles, X } from "lucide-react";
import { api } from "../services/api";
import { CopilotExplainResponse } from "../types";

interface CopilotDrawerProps {
  domain: "solar_om" | "ppo_dispatch";
  title: string;
  presetQuestions: string[];
  contextData: Record<string, any>;
}

export const CopilotDrawer: React.FC<CopilotDrawerProps> = ({
  domain,
  title,
  presetQuestions,
  contextData,
}) => {
  const [isOpen, setIsOpen] = useState(false);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<CopilotExplainResponse | null>(null);
  const [lastAsked, setLastAsked] = useState<string>("");

  const handleAsk = async (promptText: string) => {
    const clean = promptText.trim();
    if (!clean) return;
    setLoading(true);
    setLastAsked(clean);
    try {
      const res = await api.explainWithCopilot({
        domain,
        question: clean,
        context: contextData,
      });
      setResponse(res);
      setQuestion("");
    } finally {
      setLoading(false);
    }
  };

  if (!isOpen) {
    return (
      <button
        onClick={() => setIsOpen(true)}
        className="px-3 py-1.5 rounded-lg bg-indigo-950/60 hover:bg-indigo-900/70 border border-indigo-700/70 text-indigo-200 text-xs font-semibold transition flex items-center space-x-1.5"
      >
        <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
        <span>AI Co-Pilot</span>
      </button>
    );
  }

  return (
    <div className="bg-slate-900 border border-indigo-700/70 rounded-xl p-5 space-y-4 shadow-lg">
      <div className="flex items-start justify-between gap-3 pb-3 border-b border-slate-800">
        <div className="flex items-center space-x-2.5">
          <div className="p-2 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-indigo-300">
            <Bot className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h3 className="text-sm font-bold text-slate-100">{title}</h3>
              <span className="px-2 py-0.5 text-[10px] font-bold rounded bg-emerald-950/70 text-emerald-300 border border-emerald-800">
                READ-ONLY ADVISORY
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Optional Qwen/Llama LLM or deterministic rule-grounded explainer. Cannot alter battery or grid controls.
            </p>
          </div>
        </div>
        <button
          onClick={() => setIsOpen(false)}
          aria-label="Close AI Co-Pilot"
          className="p-1 text-slate-400 hover:text-slate-200 rounded"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Preset prompts */}
      <div className="flex flex-wrap gap-2">
        {presetQuestions.map((preset) => (
          <button
            key={preset}
            onClick={() => void handleAsk(preset)}
            disabled={loading}
            className="px-2.5 py-1 rounded-md bg-slate-950 hover:bg-slate-800 border border-slate-700 text-[11px] text-slate-300 transition disabled:opacity-50 text-left"
          >
            {preset}
          </button>
        ))}
      </div>

      {/* Custom prompt input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void handleAsk(question);
        }}
        className="flex items-center space-x-2"
      >
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about inverter faults, 365-day gate, PPO profits, or curtailment..."
          className="flex-1 px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
        />
        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-bold flex items-center space-x-1.5"
        >
          <Send className="w-3.5 h-3.5" />
          <span>{loading ? "Analyzing..." : "Ask"}</span>
        </button>
      </form>

      {/* Response Panel */}
      {response && (
        <div className="bg-slate-950/90 border border-slate-800 rounded-lg p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="text-slate-400">
              Query: <span className="text-slate-200 font-medium">{lastAsked}</span>
            </span>
            <span className="font-mono text-cyan-300">
              {response.provider} ({response.model})
            </span>
          </div>
          <p className="text-xs text-slate-200 leading-relaxed whitespace-pre-line">
            {response.answer}
          </p>
          {response.key_points?.length > 0 && (
            <ul className="space-y-1 text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">
              {response.key_points.map((pt, i) => (
                <li key={i}>• {pt}</li>
              ))}
            </ul>
          )}
          <div className="flex items-center space-x-1.5 text-[10px] text-emerald-400/90 pt-1">
            <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
            <span>{response.safety_notice}</span>
          </div>
        </div>
      )}
    </div>
  );
};
