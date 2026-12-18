import React from "react";
import { CloudRain, RotateCcw, SplitSquareHorizontal } from "lucide-react";
import type { BrakingTelemetry, RobustnessPoint, TrackTelemetry, WeatherTelemetry } from "../types";

interface Props {
  weather: WeatherTelemetry;
  track: TrackTelemetry;
  braking: BrakingTelemetry;
  history: RobustnessPoint[];
  onChange: (body: Record<string, unknown>) => void;
}

const PRESETS: { label: string; values: Record<string, number> }[] = [
  { label: "Clear Day", values: { fog: 0, rain: 0, snow: 0, dust: 0, vibration: 0, low_light: 0 } },
  { label: "Dense Fog", values: { fog: 0.78, rain: 0, snow: 0, dust: 0, vibration: 0.1, low_light: 0.15 } },
  { label: "Heavy Rain", values: { fog: 0.25, rain: 0.85, snow: 0, dust: 0, vibration: 0.2, low_light: 0.2 } },
  { label: "Blizzard / Ice", values: { fog: 0.45, rain: 0, snow: 0.9, dust: 0, vibration: 0.2, low_light: 0.25 } },
  { label: "Iranian Sandstorm", values: { fog: 0.15, rain: 0, snow: 0, dust: 0.85, vibration: 0.35, low_light: 0.1 } },
  { label: "Tunnel Night", values: { fog: 0.15, rain: 0, snow: 0, dust: 0, vibration: 0.25, low_light: 0.88 } },
];

const SLIDERS: { key: keyof WeatherTelemetry; label: string; color: string }[] = [
  { key: "fog", label: "Depth Fog / Mist", color: "text-slate-200" },
  { key: "rain", label: "Slanted Rain", color: "text-sky-300" },
  { key: "snow", label: "Snow / Rail Ice", color: "text-cyan-200" },
  { key: "dust", label: "Dust / Sandstorm", color: "text-amber-300" },
  { key: "vibration", label: "Cab Vibration", color: "text-purple-300" },
  { key: "low_light", label: "Low-Light / Tunnel", color: "text-indigo-300" },
];

export const WeatherLabPanel: React.FC<Props> = ({
  weather,
  track,
  braking,
  history,
  onChange,
}) => {
  const buildPolyline = (getter: (p: RobustnessPoint) => number) => {
    if (history.length < 2) return "";
    return history
      .map((pt, i) => {
        const x = (i / (history.length - 1)) * 280;
        const y = 74 - (Math.min(100, Math.max(0, getter(pt))) / 100) * 66;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  return (
    <div className="space-y-3">
      {/* Header + Presets */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <CloudRain className="h-4 w-4 text-cyan-400" />
          <span className="text-xs font-semibold text-slate-200">
            TRR 2026 Adverse Weather Stress-Test Lab
          </span>
          <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-mono text-cyan-300">
            DOI: 10.1177/03611981261448537
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => onChange({ split_preview: !weather.split_preview })}
            className={`flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition ${
              weather.split_preview
                ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                : "border-etcs-border bg-etcs-card text-slate-300 hover:border-slate-500"
            }`}
          >
            <SplitSquareHorizontal className="h-3.5 w-3.5" />
            Split Ref
          </button>
          <button
            onClick={() => onChange(PRESETS[0].values)}
            className="flex items-center gap-1 rounded-md border border-etcs-border bg-etcs-card px-2 py-1 text-[11px] text-slate-300 hover:border-slate-500"
          >
            <RotateCcw className="h-3 w-3" /> Reset
          </button>
        </div>
      </div>

      {/* Quick Scenario Buttons */}
      <div className="flex flex-wrap gap-1.5">
        {PRESETS.map((p) => (
          <button
            key={p.label}
            onClick={() => onChange(p.values)}
            className="rounded-md border border-etcs-border bg-etcs-card px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-cyan-400/70 hover:bg-cyan-500/10"
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Sliders + Live Robustness Telemetry Chart */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        <div className="grid grid-cols-2 gap-x-4 gap-y-2.5 sm:grid-cols-3 lg:col-span-7">
          {SLIDERS.map((s) => {
            const val = Number(weather[s.key] ?? 0);
            return (
              <div key={s.key} className="rounded-lg border border-etcs-border/60 bg-etcs-card/70 p-2">
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className={`font-medium ${s.color}`}>{s.label}</span>
                  <span className="font-mono text-slate-300 tabular-nums">
                    {Math.round(val * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={val}
                  onChange={(e) => onChange({ [s.key]: parseFloat(e.target.value) })}
                  className="h-1.5 w-full cursor-pointer"
                />
              </div>
            );
          })}
        </div>

        {/* Live Robustness Chart + Adhesion Coupling */}
        <div className="flex flex-col justify-between rounded-lg border border-etcs-border/70 bg-etcs-card p-2.5 lg:col-span-5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-slate-300">Live Robustness Monitor</span>
            <label className="flex cursor-pointer items-center gap-1.5 text-[10px] text-slate-300">
              <input
                type="checkbox"
                checked={weather.couple_adhesion}
                onChange={(e) => onChange({ couple_adhesion: e.target.checked })}
                className="rounded accent-cyan-400"
              />
              Couple Rail μ ({braking.adhesion_mu.toFixed(2)})
            </label>
          </div>

          <svg viewBox="0 0 280 80" className="my-1.5 h-20 w-full rounded bg-[#05101e] p-1">
            <line x1="0" y1="40" x2="280" y2="40" stroke="#162d47" strokeDasharray="3 3" />
            <polyline
              fill="none"
              stroke="#f59e0b"
              strokeWidth="1.8"
              points={buildPolyline((p) => p.severity)}
            />
            <polyline
              fill="none"
              stroke="#34d399"
              strokeWidth="2"
              points={buildPolyline((p) => p.railConfPct)}
            />
          </svg>

          <div className="grid grid-cols-3 gap-1.5 text-center text-[10px]">
            <div className="rounded bg-[#061322] py-1">
              <div className="text-amber-400">Severity</div>
              <div className="font-mono text-xs font-bold text-slate-100 tabular-nums">
                {weather.severity_pct.toFixed(0)}%
              </div>
            </div>
            <div className="rounded bg-[#061322] py-1">
              <div className="text-emerald-400">Rail Conf</div>
              <div className="font-mono text-xs font-bold text-slate-100 tabular-nums">
                {Math.round(track.rail_conf * 100)}%
              </div>
            </div>
            <div className="rounded bg-[#061322] py-1">
              <div className="text-rose-400">Conf Drop</div>
              <div className="font-mono text-xs font-bold text-slate-100 tabular-nums">
                -{track.confidence_drop_pct.toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};