import React from "react";
import type { BrakingTelemetry, SafetyTelemetry } from "../types";

interface Props {
  braking: BrakingTelemetry;
  safety: SafetyTelemetry;
  maxScale?: number;
}

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function describeArc(cx: number, cy: number, r: number, startDeg: number, endDeg: number) {
  if (Math.abs(endDeg - startDeg) < 0.2) return "";
  const start = polarToCartesian(cx, cy, r, startDeg);
  const end = polarToCartesian(cx, cy, r, endDeg);
  const largeArc = endDeg - startDeg > 180 ? 1 : 0;
  return `M ${start.x} ${start.y} A ${r} ${r} 0 ${largeArc} 1 ${end.x} ${end.y}`;
}

export const EtcsDmiGauge: React.FC<Props> = ({ braking, safety, maxScale = 160 }) => {
  const cx = 120;
  const cy = 120;
  const radius = 92;
  const startAngle = -135;
  const sweepAngle = 270;

  const speedToDeg = (v: number) =>
    startAngle + (Math.min(maxScale, Math.max(0, v)) / maxScale) * sweepAngle;

  const speedDeg = speedToDeg(braking.speed_kmh);
  const permDeg = speedToDeg(safety.permitted_speed_kmh);

  const needleColor =
    safety.level === "EMERGENCY_BRAKE"
      ? "#ef4444"
      : safety.overspeed || safety.level === "WARNING"
      ? "#f59e0b"
      : "#e2e8f0";

  const permittedArcColor =
    safety.level === "EMERGENCY_BRAKE"
      ? "#ef4444"
      : safety.overspeed
      ? "#f59e0b"
      : "#38bdf8";

  const ticks = Array.from({ length: maxScale / 10 + 1 }, (_, i) => i * 10);
  const needleTip = polarToCartesian(cx, cy, 74, speedDeg);
  const needleTail = polarToCartesian(cx, cy, 18, speedDeg + 180);

  return (
    <div className="rounded-xl border border-etcs-border bg-etcs-panel p-3.5 shadow-lg">
      <div className="mb-1 flex items-center justify-between">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-slate-400">
          ETCS DMI · Speedometer
        </span>
        <span
          className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
            safety.level === "EMERGENCY_BRAKE"
              ? "bg-red-500/20 text-red-400 animate-pulse"
              : safety.level === "WARNING"
              ? "bg-amber-500/20 text-amber-300"
              : "bg-emerald-500/15 text-emerald-300"
          }`}
        >
          {safety.level === "EMERGENCY_BRAKE" ? "EB ACTIVE" : safety.level}
        </span>
      </div>

      <svg viewBox="0 0 240 218" className="mx-auto w-full max-w-[235px]">
        {/* Background track ring */}
        <path
          d={describeArc(cx, cy, radius, startAngle, startAngle + sweepAngle)}
          fill="none"
          stroke="#152b46"
          strokeWidth="10"
          strokeLinecap="round"
        />

        {/* Permitted speed arc (ERA ERTMS style) */}
        <path
          d={describeArc(cx, cy, radius, startAngle, permDeg)}
          fill="none"
          stroke={permittedArcColor}
          strokeWidth="10"
          strokeLinecap="round"
          opacity={0.85}
        />

        {/* Overspeed intervention arc */}
        {braking.speed_kmh > safety.permitted_speed_kmh && (
          <path
            d={describeArc(cx, cy, radius, permDeg, speedDeg)}
            fill="none"
            stroke="#ef4444"
            strokeWidth="10"
            strokeLinecap="round"
          />
        )}

        {/* Permitted speed hook marker */}
        {(() => {
          const pOuter = polarToCartesian(cx, cy, radius + 6, permDeg);
          const pInner = polarToCartesian(cx, cy, radius - 9, permDeg);
          return (
            <line
              x1={pInner.x}
              y1={pInner.y}
              x2={pOuter.x}
              y2={pOuter.y}
              stroke="#fbbf24"
              strokeWidth="3"
              strokeLinecap="round"
            />
          );
        })()}

        {/* Scale ticks and labels */}
        {ticks.map((val) => {
          const deg = speedToDeg(val);
          const major = val % 20 === 0;
          const p1 = polarToCartesian(cx, cy, radius - 10, deg);
          const p2 = polarToCartesian(cx, cy, radius - (major ? 20 : 15), deg);
          const lbl = polarToCartesian(cx, cy, radius - 31, deg);
          return (
            <g key={val}>
              <line
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke={major ? "#cbd5e1" : "#475569"}
                strokeWidth={major ? 2 : 1}
              />
              {major && (
                <text
                  x={lbl.x}
                  y={lbl.y + 3.5}
                  textAnchor="middle"
                  className="fill-slate-300 text-[10px] font-medium tabular-nums"
                >
                  {val}
                </text>
              )}
            </g>
          );
        })}

        {/* Needle */}
        <line
          x1={needleTail.x}
          y1={needleTail.y}
          x2={needleTip.x}
          y2={needleTip.y}
          stroke={needleColor}
          strokeWidth="3.5"
          strokeLinecap="round"
        />

        {/* Digital center hub */}
        <circle cx={cx} cy={cy} r="28" fill="#071525" stroke={needleColor} strokeWidth="2.5" />
        <text
          x={cx}
          y={cy + 4}
          textAnchor="middle"
          className="fill-white text-[22px] font-bold tabular-nums"
        >
          {Math.round(braking.speed_kmh)}
        </text>
        <text x={cx} y={cy + 17} textAnchor="middle" className="fill-slate-400 text-[9px]">
          km/h
        </text>

        {/* Bottom permitted speed readout */}
        <text x={cx} y="206" textAnchor="middle" className="fill-amber-300 text-[11px] font-semibold tabular-nums">
          V_perm: {Math.round(safety.permitted_speed_kmh)} km/h
        </text>
      </svg>

      {/* Key ETCS Safety KPIs */}
      <div className="mt-2 grid grid-cols-3 gap-1.5 text-center">
        <div className="rounded-lg bg-etcs-card p-2 border border-etcs-border/60">
          <div className="text-[10px] text-slate-400">S_stop</div>
          <div className="text-sm font-bold text-cyan-300 tabular-nums">
            {braking.stopping_distance_m.toFixed(0)}m
          </div>
        </div>
        <div className="rounded-lg bg-etcs-card p-2 border border-etcs-border/60">
          <div className="text-[10px] text-slate-400">TTC</div>
          <div
            className={`text-sm font-bold tabular-nums ${
              safety.ttc_s !== null && safety.ttc_s <= 4
                ? "text-red-400"
                : safety.ttc_s !== null
                ? "text-amber-300"
                : "text-slate-400"
            }`}
          >
            {safety.ttc_s !== null ? `${safety.ttc_s.toFixed(1)}s` : "—"}
          </div>
        </div>
        <div className="rounded-lg bg-etcs-card p-2 border border-etcs-border/60">
          <div className="text-[10px] text-slate-400">Margin</div>
          <div
            className={`text-sm font-bold tabular-nums ${
              safety.safety_margin_m !== null && safety.safety_margin_m < 0
                ? "text-red-400"
                : safety.safety_margin_m !== null && safety.safety_margin_m < 35
                ? "text-amber-300"
                : "text-emerald-300"
            }`}
          >
            {safety.safety_margin_m !== null
              ? `${safety.safety_margin_m >= 0 ? "+" : ""}${safety.safety_margin_m.toFixed(0)}m`
              : "SAFE"}
          </div>
        </div>
      </div>
    </div>
  );
};