import React from "react";
import { ShieldAlert, ShieldCheck, Signpost } from "lucide-react";
import type { SafetyTelemetry, SignalTelemetry } from "../types";

interface Props {
  safety: SafetyTelemetry;
  signals: SignalTelemetry[];
}

export const WaysideSignsHud: React.FC<Props> = ({ safety, signals }) => {
  const sig = safety.active_main_signal;
  const isRed = sig === "red_signal";
  const isYellow = sig === "yellow_signal" || sig === "double_yellow_signal" || sig === "semaphore_signal" || sig === "dark_signal";
  const isDoubleYellow = sig === "double_yellow_signal";
  const isGreen = sig === "green_signal";

  return (
    <div className="flex flex-1 flex-col rounded-xl border border-etcs-border bg-etcs-panel p-3.5 shadow-lg">
      <div className="mb-2.5 flex items-center justify-between">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-widest text-slate-400">
          <Signpost className="h-3.5 w-3.5 text-cyan-400" />
          Wayside Signals & Signs
        </span>
        <span className="text-[10px] text-slate-500">24-Class ONNX</span>
      </div>

      {/* Main-line Signal Aspect Head */}
      <div className="mb-3 flex items-center gap-3 rounded-lg border border-etcs-border/70 bg-etcs-card p-2.5">
        <div className="flex flex-col items-center gap-1.5 rounded-full border border-slate-600 bg-[#050a12] px-2 py-2">
          <span
            className={`h-3.5 w-3.5 rounded-full ${
              isRed ? "bg-red-500 shadow-[0_0_12px_#ef4444]" : "bg-red-950/70"
            }`}
          />
          <span
            className={`h-3.5 w-3.5 rounded-full ${
              isYellow ? "bg-amber-400 shadow-[0_0_12px_#fbbf24]" : "bg-amber-950/60"
            }`}
          />
          <span
            className={`h-3.5 w-3.5 rounded-full ${
              isGreen
                ? "bg-emerald-400 shadow-[0_0_12px_#34d399]"
                : isDoubleYellow
                ? "bg-amber-400 shadow-[0_0_10px_#fbbf24]"
                : "bg-emerald-950/60"
            }`}
          />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">
            Main-Line Aspect
          </div>
          <div
            className={`truncate text-sm font-bold ${
              isRed
                ? "text-red-400"
                : isYellow
                ? "text-amber-300"
                : isGreen
                ? "text-emerald-300"
                : "text-slate-300"
            }`}
          >
            {sig ? sig.replace(/_/g, " ").toUpperCase() : "NO ACTIVE SIGNAL"}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            {isRed
              ? "SPAD Protection Armed"
              : isYellow
              ? "Caution — Target 40 km/h"
              : isGreen
              ? "Proceed at Line Speed"
              : "Horizon Foveated ROI Active"}
          </div>
        </div>
      </div>

      {/* Neighboring Line (NLine) Anti-False-Brake Indicator */}
      <div className="mb-2.5 rounded-lg border border-slate-700/70 bg-slate-900/60 px-2.5 py-2">
        <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <span className="flex items-center gap-1">
            <ShieldCheck className="h-3.5 w-3.5 text-cyan-400" />
            Adjacent Track (NLine)
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[9px] text-cyan-300">
            FILTERED
          </span>
        </div>
        {safety.ignored_nline_signals.length > 0 ? (
          <div className="mt-1 flex flex-wrap gap-1">
            {safety.ignored_nline_signals.map((name, idx) => (
              <span
                key={`${name}-${idx}`}
                className="rounded border border-slate-600 bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300"
              >
                {name} (ignored)
              </span>
            ))}
          </div>
        ) : (
          <p className="mt-1 text-[11px] text-slate-500">
            No adjacent-track signal conflicts.
          </p>
        )}
      </div>

      {/* Detected Wayside Signs List */}
      <div className="flex-1 space-y-1.5 overflow-y-auto">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          Active Detections ({signals.length})
        </div>
        {signals.length === 0 ? (
          <div className="rounded-lg border border-dashed border-etcs-border/60 p-3 text-center text-xs text-slate-500">
            Scanning wayside corridor...
          </div>
        ) : (
          signals.map((s) => (
            <div
              key={s.track_id}
              className="flex items-center justify-between rounded-md border border-etcs-border/60 bg-etcs-card px-2.5 py-1.5 text-xs"
            >
              <span className="flex items-center gap-1.5 truncate font-medium text-slate-200">
                <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                {s.name.replace(/_/g, " ")}
              </span>
              <span className="ml-2 shrink-0 text-[11px] text-cyan-300 tabular-nums">
                {Math.round(s.confidence * 100)}%
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  );
};