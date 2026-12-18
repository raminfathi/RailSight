import React from "react";
import { AlertTriangle, Gauge } from "lucide-react";
import type { BrakingTelemetry } from "../types";

interface Props {
  braking: BrakingTelemetry;
  profileCode: string;
  brakedWeightPct: number;
  autoBrakeSim: boolean;
  onChange: (body: Record<string, unknown>) => void;
}

const PROFILES = [
  { code: "URBAN_TRAM", label: "Urban Tram", sub: "λ=140% · Fast Brake" },
  { code: "PASSENGER_EXPRESS", label: "Mainline Passenger", sub: "λ=115% · UIC-P" },
  { code: "FREIGHT_HEAVY", label: "Heavy Freight", sub: "λ=70% · UIC-G" },
];

export const TrainPhysicsPanel: React.FC<Props> = ({
  braking,
  profileCode,
  brakedWeightPct,
  autoBrakeSim,
  onChange,
}) => {
  const total = Math.max(1, braking.stopping_distance_m);
  const reactPct = (braking.reaction_distance_m / total) * 100;
  const buildupPct = (braking.buildup_distance_m / total) * 100;
  const brakePct = (braking.braking_distance_m / total) * 100;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-cyan-400" />
          <span className="text-xs font-semibold text-slate-200">
            UIC Longitudinal Braking Physics
          </span>
          {braking.adhesion_limited && (
            <span className="flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
              <AlertTriangle className="h-3 w-3" /> Adhesion Limited (μ={braking.adhesion_mu.toFixed(2)})
            </span>
          )}
        </div>

        <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-300">
          <input
            type="checkbox"
            checked={autoBrakeSim}
            onChange={(e) => onChange({ auto_brake_sim: e.target.checked })}
            className="rounded accent-cyan-400"
          />
          Auto Emergency Braking
        </label>
      </div>

      {/* Train Presets */}
      <div className="grid grid-cols-3 gap-2">
        {PROFILES.map((p) => (
          <button
            key={p.code}
            onClick={() => onChange({ profile_code: p.code })}
            className={`rounded-lg border px-2.5 py-1.5 text-left transition ${
              profileCode === p.code
                ? "border-cyan-400 bg-cyan-500/15 text-cyan-200"
                : "border-etcs-border bg-etcs-card text-slate-300 hover:border-slate-500"
            }`}
          >
            <div className="text-xs font-semibold">{p.label}</div>
            <div className="text-[10px] text-slate-400">{p.sub}</div>
          </button>
        ))}
      </div>

      {/* Live Controls */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-lg border border-etcs-border/60 bg-etcs-card/70 p-2.5">
          <div className="mb-1 flex justify-between text-[11px]">
            <span className="text-slate-300">Train Speed</span>
            <span className="font-mono font-bold text-cyan-300 tabular-nums">
              {braking.speed_kmh.toFixed(0)} km/h
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={160}
            step={2}
            value={braking.speed_kmh}
            onChange={(e) => onChange({ speed_kmh: parseFloat(e.target.value) })}
            className="h-1.5 w-full cursor-pointer"
          />
        </div>

        <div className="rounded-lg border border-etcs-border/60 bg-etcs-card/70 p-2.5">
          <div className="mb-1 flex justify-between text-[11px]">
            <span className="text-slate-300">Track Gradient</span>
            <span
              className={`font-mono font-bold tabular-nums ${
                braking.gradient_permille < 0
                  ? "text-rose-400"
                  : braking.gradient_permille > 0
                  ? "text-emerald-300"
                  : "text-slate-200"
              }`}
            >
              {braking.gradient_permille > 0 ? "+" : ""}
              {braking.gradient_permille.toFixed(0)} ‰
            </span>
          </div>
          <input
            type="range"
            min={-28}
            max={28}
            step={1}
            value={braking.gradient_permille}
            onChange={(e) => onChange({ gradient_permille: parseFloat(e.target.value) })}
            className="h-1.5 w-full cursor-pointer"
          />
        </div>

        <div className="rounded-lg border border-etcs-border/60 bg-etcs-card/70 p-2.5">
          <div className="mb-1 flex justify-between text-[11px]">
            <span className="text-slate-300">Braked Weight (λ)</span>
            <span className="font-mono font-bold text-slate-200 tabular-nums">
              {Math.round(brakedWeightPct)}%
            </span>
          </div>
          <input
            type="range"
            min={55}
            max={150}
            step={5}
            value={brakedWeightPct}
            onChange={(e) => onChange({ braked_weight_pct: parseFloat(e.target.value) })}
            className="h-1.5 w-full cursor-pointer"
          />
        </div>
      </div>

      {/* Stopping Distance Breakdown Bar */}
      <div className="rounded-lg border border-etcs-border/70 bg-etcs-card p-2.5">
        <div className="mb-1.5 flex items-center justify-between text-[11px]">
          <span className="text-slate-300">
            Total Stopping Distance:{" "}
            <strong className="font-mono text-cyan-300">
              {braking.stopping_distance_m.toFixed(1)} m
            </strong>{" "}
            ({braking.stopping_time_s.toFixed(1)} s)
          </span>
          <span className="font-mono text-slate-400">
            a_eff = {braking.effective_decel_mps2.toFixed(2)} m/s²
          </span>
        </div>

        <div className="flex h-3 w-full overflow-hidden rounded-full bg-[#061322]">
          <div style={{ width: `${reactPct}%` }} className="bg-sky-400" title="Reaction Distance" />
          <div style={{ width: `${buildupPct}%` }} className="bg-amber-400" title="Pneumatic Buildup" />
          <div style={{ width: `${brakePct}%` }} className="bg-rose-500" title="Full Braking" />
        </div>

        <div className="mt-1.5 flex flex-wrap gap-4 text-[10px] text-slate-400 tabular-nums">
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-sky-400" /> Reaction: {braking.reaction_distance_m.toFixed(1)}m
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> Pneumatic Buildup: {braking.buildup_distance_m.toFixed(1)}m
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-rose-500" /> Braking: {braking.braking_distance_m.toFixed(1)}m
          </span>
        </div>
      </div>
    </div>
  );
};