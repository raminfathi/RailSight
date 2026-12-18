import React, { useEffect, useRef } from "react";
import type {
  BrakingTelemetry,
  ObstacleTelemetry,
  SafetyTelemetry,
  TrackTelemetry,
  VirtualHazardTelemetry,
} from "../types";

interface Props {
  track: TrackTelemetry;
  braking: BrakingTelemetry;
  safety: SafetyTelemetry;
  obstacles: ObstacleTelemetry[];
  virtualHazard: VirtualHazardTelemetry;
}

const GAUGE_HALF = 0.7175;
const FOULING_HALF = 2.35;

export const BevRadar: React.FC<Props> = ({
  track,
  braking,
  safety,
  obstacles,
  virtualHazard,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const padTop = 34;
    const padBot = 52;
    const usableH = h - padTop - padBot;
    const cx = w / 2;

    const maxRangeM = 180;
    const latSpanM = 9.5;
    const pxPerMX = (w - 36) / (2 * latSpanM);

    const mToPx = (latM: number, distM: number): [number, number] => [
      cx + latM * pxPerMX,
      h - padBot - (Math.min(maxRangeM, Math.max(-5, distM)) / maxRangeM) * usableH,
    ];

    // Prepare sorted curved centerline [(lat, dist)] ascending by dist
    const curvePts: [number, number][] = [[0, 0]];
    if (track.valid && track.bev_centerline_m.length > 0) {
      const sorted = [...track.bev_centerline_m].sort((a, b) => a[1] - b[1]);
      for (const [lat, dist] of sorted) {
        if (dist > 2 && dist <= maxRangeM) {
          curvePts.push([lat * 0.75, dist]);
        }
      }
    }
    const lastCurveLat = curvePts[curvePts.length - 1][0];
    if (curvePts[curvePts.length - 1][1] < maxRangeM) {
      curvePts.push([lastCurveLat, maxRangeM]);
    }

    const curveLatAt = (d: number): number => {
      if (d <= 0) return 0;
      for (let i = 1; i < curvePts.length; i++) {
        const [lat0, d0] = curvePts[i - 1];
        const [lat1, d1] = curvePts[i];
        if (d <= d1 && d1 > d0) {
          const t = (d - d0) / (d1 - d0);
          return lat0 + t * (lat1 - lat0);
        }
      }
      return lastCurveLat;
    };

    // Clear cockpit radar canvas
    ctx.fillStyle = "#061322";
    ctx.fillRect(0, 0, w, h);

    // Distance rings
    ctx.strokeStyle = "#162d47";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, SFMono-Regular, monospace";
    ctx.fillStyle = "#64748b";
    for (const d of [25, 50, 75, 100, 125, 150, 175]) {
      const [, gy] = mToPx(0, d);
      ctx.beginPath();
      ctx.moveTo(10, gy);
      ctx.lineTo(w - 10, gy);
      ctx.stroke();
      ctx.fillText(`${d}m`, 12, gy - 3);
    }

    // Helper to draw filled curved corridor between dStart and dEnd
    const fillCorridor = (halfW: number, dStart: number, dEnd: number, fill: string) => {
      if (dEnd <= dStart) return;
      const steps = 22;
      ctx.beginPath();
      for (let i = 0; i <= steps; i++) {
        const d = dStart + ((dEnd - dStart) * i) / steps;
        const [x, y] = mToPx(curveLatAt(d) - halfW, d);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = steps; i >= 0; i--) {
        const d = dStart + ((dEnd - dStart) * i) / steps;
        const [x, y] = mToPx(curveLatAt(d) + halfW, d);
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };

    // 1. Fouling corridor (±2.35m)
    fillCorridor(FOULING_HALF, 0, maxRangeM, "rgba(30, 58, 95, 0.28)");

    // 2. Live Stopping Distance (S_stop) Braking Zone along curved rails!
    const sStopVis = Math.min(maxRangeM, braking.stopping_distance_m);
    const stopFill =
      safety.level === "EMERGENCY_BRAKE"
        ? "rgba(239, 68, 68, 0.35)"
        : safety.level === "WARNING"
        ? "rgba(245, 158, 11, 0.30)"
        : "rgba(16, 185, 129, 0.22)";
    fillCorridor(GAUGE_HALF + 0.45, 0, sStopVis, stopFill);

    // 3. Draw curved rails (±0.7175m)
    const drawRail = (offset: number, color: string, widthPx: number, dash: number[] = []) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = widthPx;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i <= 28; i++) {
        const d = (maxRangeM * i) / 28;
        const [x, y] = mToPx(curveLatAt(d) + offset, d);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    drawRail(-FOULING_HALF, "rgba(56, 189, 248, 0.35)", 1, [4, 4]);
    drawRail(FOULING_HALF, "rgba(56, 189, 248, 0.35)", 1, [4, 4]);
    const railColor = track.valid ? "#7dd3fc" : "#475569";
    drawRail(-GAUGE_HALF, railColor, 2.2);
    drawRail(GAUGE_HALF, railColor, 2.2);

    // 4. Stopping distance horizontal marker bar
    if (braking.stopping_distance_m > 2) {
      const sLat = curveLatAt(sStopVis);
      const [sx1, sy] = mToPx(sLat - 2.6, sStopVis);
      const [sx2] = mToPx(sLat + 2.6, sStopVis);
      const barCol =
        safety.level === "EMERGENCY_BRAKE"
          ? "#ef4444"
          : safety.level === "WARNING"
          ? "#fbbf24"
          : "#34d399";
      ctx.strokeStyle = barCol;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(sx1, sy);
      ctx.lineTo(sx2, sy);
      ctx.stroke();

      ctx.fillStyle = barCol;
      ctx.font = "bold 10px ui-monospace, SFMono-Regular, monospace";
      const beyond = braking.stopping_distance_m > maxRangeM;
      ctx.fillText(
        beyond ? `S_stop ${braking.stopping_distance_m.toFixed(0)}m ↑` : `S_stop ${braking.stopping_distance_m.toFixed(0)}m`,
        Math.min(w - 95, Math.max(40, sx2 + 4)),
        Math.max(padTop + 10, sy + 3)
      );
    }

    // 5. Camera visible track horizon line
    if (track.valid && track.max_visible_distance_m > 5) {
      const vd = Math.min(maxRangeM, track.max_visible_distance_m);
      const [, vy] = mToPx(0, vd);
      ctx.save();
      ctx.strokeStyle = "rgba(52, 211, 153, 0.45)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(42, vy);
      ctx.lineTo(w - 14, vy);
      ctx.stroke();
      ctx.restore();
    }

    // 6. Plot Confirmed Obstacles
    for (const obs of obstacles) {
      if (obs.distance_m === null || obs.lateral_m === null) continue;
      const d = Math.min(maxRangeM - 3, Math.max(2, obs.distance_m));
      const lat = Math.max(-latSpanM + 0.8, Math.min(latSpanM - 0.8, curveLatAt(d) + obs.lateral_m));
      const [ox, oy] = mToPx(lat, d);

      const col =
        obs.zone === "ON_RAIL" ? "#ef4444" : obs.zone === "FOULING_ZONE" ? "#f59e0b" : "#94a3b8";
      ctx.beginPath();
      ctx.arc(ox, oy, obs.zone === "ON_RAIL" ? 7 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.font = "bold 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillText(`${obs.name} ${obs.distance_m.toFixed(0)}m`, Math.min(w - 86, ox + 9), oy + 3);
    }

    // 7. Plot Virtual Hazard Target if active
    if (virtualHazard.active) {
      const d = Math.min(maxRangeM - 3, Math.max(3, virtualHazard.distance_m));
      const lat = curveLatAt(d) + virtualHazard.lateral_m;
      const [vx, vy] = mToPx(lat, d);
      const col = virtualHazard.zone === "ON_RAIL" ? "#ff3b5c" : "#fbbf24";

      ctx.save();
      ctx.translate(vx, vy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = col;
      ctx.fillRect(-7, -7, 14, 14);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(-7, -7, 14, 14);
      ctx.restore();

      ctx.fillStyle = col;
      ctx.font = "bold 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillText(`SIM ${virtualHazard.distance_m.toFixed(0)}m`, Math.min(w - 72, vx + 12), vy + 3);
    }

    // 8. Ego Locomotive graphic at bottom
    const [tx1, ty1] = mToPx(-1.55, 7);
    const [tx2, ty2] = mToPx(1.55, -5);
    ctx.fillStyle = "#0ea5e9";
    ctx.strokeStyle = "#e0f2fe";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(tx1, ty1, tx2 - tx1, ty2 - ty1, 5);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "bold 10px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "center";
    ctx.fillText("EGO LOCOMOTIVE (1435mm)", cx, h - 12);
    ctx.textAlign = "left";
  }, [track, braking, safety, obstacles, virtualHazard]);

  const beyondSight =
    track.valid &&
    track.max_visible_distance_m > 10 &&
    braking.stopping_distance_m > track.max_visible_distance_m;

  return (
    <div className="flex h-full flex-col rounded-xl border border-etcs-border bg-etcs-panel p-3 shadow-lg">
      <div className="mb-2 flex items-center justify-between">
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-widest text-slate-300">
            BEV Radar · 1435mm
          </div>
          <div className="text-[10px] text-slate-400">
            Curved Frenet Projection
          </div>
        </div>
        <span
          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
            track.valid ? "bg-emerald-500/15 text-emerald-300" : "bg-slate-700 text-slate-400"
          }`}
        >
          {track.valid ? `VIS ${track.max_visible_distance_m.toFixed(0)}m` : "NO LOCK"}
        </span>
      </div>

      {beyondSight && (
        <div className="mb-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] font-medium text-amber-300">
          S_stop ({braking.stopping_distance_m.toFixed(0)}m) exceeds visual track horizon ({track.max_visible_distance_m.toFixed(0)}m)
        </div>
      )}

      <div className="relative flex-1 overflow-hidden rounded-lg border border-etcs-border/80 bg-[#061322]">
        <canvas ref={canvasRef} width={275} height={510} className="h-full w-full object-contain" />
      </div>

      <div className="mt-2 flex items-center justify-between text-[10px] text-slate-400">
        <span className="flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-red-500" /> On-Rail
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-amber-400" /> Fouling
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-emerald-400" /> S_stop
        </span>
      </div>
    </div>
  );
};