import React, { useState } from "react";
import {
  Activity,
  AlertOctagon,
  CloudRain,
  Crosshair,
  Database,
  Eye,
  Film,
  Gauge,
  Pause,
  Play,
  ShieldCheck,
  TrainFront,
  Wifi,
  WifiOff,
} from "lucide-react";
import { BevRadar } from "./components/BevRadar";
import { EtcsDmiGauge } from "./components/EtcsDmiGauge";
import { IncidentLogPanel } from "./components/IncidentLogPanel";
import { TrainPhysicsPanel } from "./components/TrainPhysicsPanel";
import { WaysideSignsHud } from "./components/WaysideSignsHud";
import { WeatherLabPanel } from "./components/WeatherLabPanel";
import { useRailSight } from "./hooks/useRailSight";

type TabId = "weather" | "physics" | "incidents" | "clips";

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export default function App() {
  const {
    telemetry,
    connected,
    videos,
    videoCatalog,
    incidents,
    robustnessHistory,
    selectVideo,
    updatePlayback,
    seekVideo,
    updateTrain,
    updateWeather,
    setVirtualHazard,
    clearIncidents,
  } = useRailSight();

  const [activeTab, setActiveTab] = useState<TabId>("clips");
  const [scrubValue, setScrubValue] = useState<number | null>(null);

  const level = telemetry?.safety.level ?? "CLEAR";
  const bannerStyle =
    level === "EMERGENCY_BRAKE"
      ? "border-red-500/80 bg-red-600/20 text-red-200 animate-pulse"
      : level === "WARNING"
      ? "border-amber-500/80 bg-amber-500/20 text-amber-200"
      : "border-emerald-500/40 bg-emerald-500/10 text-emerald-200";

  const displayedPct = scrubValue ?? telemetry?.video_progress_pct ?? 0;

  return (
    <div className="flex min-h-screen flex-col bg-etcs-bg text-slate-100">
      {/* TOP COCKPIT HEADER & SAFETY BANNER */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-etcs-border bg-etcs-panel px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-400/40 bg-cyan-500/15">
            <TrainFront className="h-5 w-5 text-cyan-300" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-bold tracking-wide text-white">RailSight</h1>
              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300">
                ETCS ADAS v1.1
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Cab-View Perception · 1435mm Depth · TRR 2026 Weather Lab
            </p>
          </div>
        </div>

        {/* Central Safety State Banner */}
        <div
          className={`flex min-w-[290px] max-w-xl flex-1 items-center justify-center gap-2 rounded-lg border px-3.5 py-1.5 text-xs font-bold tracking-wide ${bannerStyle}`}
        >
          {level === "CLEAR" ? (
            <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
          ) : (
            <AlertOctagon className="h-4 w-4 shrink-0" />
          )}
          <span className="truncate">
            {telemetry
              ? `${level.replace("_", " ")} — ${telemetry.safety.reason}`
              : "CONNECTING TO COCKPIT TELEMETRY..."}
          </span>
        </div>

        {/* Video Selector & Perf Status */}
        <div className="flex items-center gap-2">
          {videos.length > 0 && (
            <select
              value={telemetry?.video_name ?? videos[0]}
              onChange={(e) => selectVideo(e.target.value)}
              className="rounded-md border border-etcs-border bg-etcs-card px-2 py-1 text-xs text-slate-200 outline-none focus:border-cyan-400"
            >
              {videos.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          )}

          <button
            onClick={() => updatePlayback({ paused: !telemetry?.paused })}
            className="flex items-center gap-1 rounded-md border border-etcs-border bg-etcs-card px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-cyan-400"
          >
            {telemetry?.paused ? (
              <Play className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <Pause className="h-3.5 w-3.5 text-amber-300" />
            )}
            {telemetry?.paused ? "Play" : "Pause"}
          </button>

          <div className="hidden items-center gap-2 rounded-md border border-etcs-border bg-[#061322] px-2.5 py-1 font-mono text-[11px] text-slate-300 tabular-nums xl:flex">
            <Activity className="h-3.5 w-3.5 text-cyan-400" />
            <span>{telemetry?.perf.video_fps.toFixed(0) ?? 0} FPS</span>
            <span className="text-slate-600">|</span>
            <span>AI {telemetry?.perf.ai_hz.toFixed(1) ?? 0}Hz</span>
          </div>

          <span
            className={`flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-semibold ${
              connected ? "bg-emerald-500/15 text-emerald-300" : "bg-rose-500/20 text-rose-300"
            }`}
          >
            {connected ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
            {connected ? "LIVE" : "OFFLINE"}
          </span>
        </div>
      </header>

      {/* MAIN 3-COLUMN ETCS COCKPIT */}
      <main className="grid flex-1 grid-cols-1 gap-3 p-3 lg:grid-cols-12">
        {/* LEFT COLUMN: ETCS DMI Speedometer + Wayside Signals HUD */}
        <section className="flex flex-col gap-3 lg:col-span-3">
          {telemetry && (
            <>
              <EtcsDmiGauge braking={telemetry.braking} safety={telemetry.safety} />
              <WaysideSignsHud safety={telemetry.safety} signals={telemetry.signals} />
            </>
          )}
        </section>

        {/* CENTER COLUMN: Live Cab-View Video + Scrubber + Interactive Tabs */}
        <section className="flex flex-col gap-3 lg:col-span-6">
          <div className="overflow-hidden rounded-xl border border-etcs-border bg-black shadow-xl">
            <div className="relative aspect-video w-full bg-[#040c16]">
              <img
                src="/api/stream"
                alt="RailSight Cab-View ADAS Feed"
                className="h-full w-full object-contain"
              />
              {telemetry && (
                <div className="pointer-events-none absolute left-2.5 top-2.5 flex items-center gap-2 rounded-md bg-black/65 px-2.5 py-1 font-mono text-[11px] text-slate-200 backdrop-blur-sm">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      telemetry.track.valid ? "bg-emerald-400" : "bg-amber-400"
                    }`}
                  />
                  <span>TRACK LOCK {telemetry.track.track_lock_pct.toFixed(0)}%</span>
                  <span className="text-slate-500">|</span>
                  <span>SEG {telemetry.perf.seg_ms.toFixed(0)}ms</span>
                  <span className="text-slate-500">|</span>
                  <span>SIG {telemetry.perf.sig_ms.toFixed(0)}ms</span>
                </div>
              )}
            </div>

            {/* Interactive Video Timeline Scrubber */}
            <div className="flex items-center gap-2.5 border-t border-etcs-border/80 bg-[#061322] px-3 py-1.5">
              <button
                onClick={() => updatePlayback({ paused: !telemetry?.paused })}
                className="text-slate-300 hover:text-cyan-300"
                title={telemetry?.paused ? "Play" : "Pause"}
              >
                {telemetry?.paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
              </button>
              <span className="w-10 font-mono text-[10px] text-slate-400 tabular-nums">
                {fmtTime(telemetry?.current_time_s ?? 0)}
              </span>
              <input
                type="range"
                min={0}
                max={99.5}
                step={0.5}
                value={displayedPct}
                onChange={(e) => setScrubValue(parseFloat(e.target.value))}
                onMouseUp={() => {
                  if (scrubValue !== null) {
                    seekVideo(scrubValue);
                    setScrubValue(null);
                  }
                }}
                onTouchEnd={() => {
                  if (scrubValue !== null) {
                    seekVideo(scrubValue);
                    setScrubValue(null);
                  }
                }}
                className="h-1.5 flex-1 cursor-pointer"
              />
              <span className="w-10 text-right font-mono text-[10px] text-slate-400 tabular-nums">
                {fmtTime(telemetry?.duration_s ?? 0)}
              </span>
            </div>

            {/* Quick Action Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-etcs-border bg-etcs-panel px-3 py-2">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() =>
                    setVirtualHazard({
                      active: !telemetry?.virtual_hazard.active,
                      distance_m: 115,
                      zone: "ON_RAIL",
                      label: "fallen_tree_sim",
                    })
                  }
                  className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-semibold transition ${
                    telemetry?.virtual_hazard.active
                      ? "border-red-400 bg-red-500/25 text-red-200"
                      : "border-rose-500/50 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20"
                  }`}
                >
                  <Crosshair className="h-3.5 w-3.5" />
                  {telemetry?.virtual_hazard.active
                    ? `Clear Sim Hazard (${telemetry.virtual_hazard.distance_m.toFixed(0)}m)`
                    : "Inject Virtual Hazard"}
                </button>

                <button
                  onClick={() => updatePlayback({ show_outside: !telemetry?.show_outside })}
                  className={`flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] transition ${
                    telemetry?.show_outside
                      ? "border-cyan-400 bg-cyan-500/15 text-cyan-200"
                      : "border-etcs-border bg-etcs-card text-slate-300"
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" /> Outside Boxes
                </button>
              </div>

              <div className="flex items-center gap-2 text-[11px] text-slate-300">
                <span>Camera FOV:</span>
                <input
                  type="range"
                  min={42}
                  max={85}
                  step={1}
                  value={telemetry?.fov_deg ?? 60}
                  onChange={(e) => updatePlayback({ fov_deg: parseFloat(e.target.value) })}
                  className="h-1.5 w-24 cursor-pointer"
                />
                <span className="w-7 font-mono text-cyan-300 tabular-nums">
                  {Math.round(telemetry?.fov_deg ?? 60)}°
                </span>
              </div>
            </div>
          </div>

          {/* Interactive 4-Tab Engineering Console */}
          <div className="flex flex-1 flex-col rounded-xl border border-etcs-border bg-etcs-panel shadow-lg">
            <div className="flex flex-wrap border-b border-etcs-border px-2 pt-1.5">
              {[
                { id: "clips" as TabId, label: `Scenarios (${videoCatalog.length})`, icon: Film },
                { id: "weather" as TabId, label: "Weather Lab (TRR)", icon: CloudRain },
                { id: "physics" as TabId, label: "Braking (UIC)", icon: Gauge },
                { id: "incidents" as TabId, label: `JRU Log (${incidents.length})`, icon: Database },
              ].map((t) => {
                const Icon = t.icon;
                const active = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    onClick={() => setActiveTab(t.id)}
                    className={`flex items-center gap-1.5 border-b-2 px-3 py-2 text-xs font-semibold transition ${
                      active
                        ? "border-cyan-400 text-cyan-300"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {t.label}
                  </button>
                );
              })}
            </div>

            <div className="flex-1 p-3.5">
              {activeTab === "clips" && (
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-200">
                      Cab-View Test Scenarios (sample_data/)
                    </span>
                    <span className="text-[11px] text-slate-400">
                      Click any scenario to switch live feed & reset trackers
                    </span>
                  </div>
                  {videoCatalog.length === 0 ? (
                    <div className="rounded-lg border border-dashed border-etcs-border p-6 text-center text-xs text-slate-400">
                      Place multiple Cab-View .mp4 files inside <code>sample_data/</code> to compare scenarios.
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                      {videoCatalog.map((clip, idx) => {
                        const isActive = telemetry?.video_name === clip.filename;
                        return (
                          <button
                            key={clip.filename}
                            onClick={() => selectVideo(clip.filename)}
                            className={`group overflow-hidden rounded-lg border text-left transition ${
                              isActive
                                ? "border-cyan-400 bg-cyan-500/10 ring-1 ring-cyan-400/50"
                                : "border-etcs-border bg-etcs-card hover:border-slate-500"
                            }`}
                          >
                            <div className="relative aspect-video w-full overflow-hidden bg-[#040c16]">
                              <img
                                src={clip.thumb_url}
                                alt={clip.label}
                                className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                              />
                              <span className="absolute left-1.5 top-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-200">
                                #{idx + 1}
                              </span>
                              <span className="absolute bottom-1.5 right-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] text-slate-200 tabular-nums">
                                {fmtTime(clip.duration_s)}
                              </span>
                              {isActive && (
                                <span className="absolute right-1.5 top-1.5 rounded bg-cyan-500 px-1.5 py-0.5 text-[9px] font-bold uppercase text-slate-950">
                                  ACTIVE
                                </span>
                              )}
                            </div>
                            <div className="p-2">
                              <div className="truncate text-xs font-semibold text-slate-100">
                                {clip.label}
                              </div>
                              <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                                {clip.width}×{clip.height} · {clip.fps} FPS
                              </div>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {telemetry && activeTab === "weather" && (
                <WeatherLabPanel
                  weather={telemetry.weather}
                  track={telemetry.track}
                  braking={telemetry.braking}
                  history={robustnessHistory}
                  onChange={updateWeather}
                />
              )}
              {telemetry && activeTab === "physics" && (
                <TrainPhysicsPanel
                  braking={telemetry.braking}
                  profileCode={telemetry.train_profile}
                  brakedWeightPct={telemetry.braked_weight_pct}
                  autoBrakeSim={telemetry.auto_brake_sim}
                  onChange={updateTrain}
                />
              )}
              {activeTab === "incidents" && (
                <IncidentLogPanel incidents={incidents} onClear={clearIncidents} />
              )}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: Curved 2D Tesla-Style BEV Radar */}
        <section className="lg:col-span-3">
          {telemetry && (
            <BevRadar
              track={telemetry.track}
              braking={telemetry.braking}
              safety={telemetry.safety}
              obstacles={telemetry.obstacles}
              virtualHazard={telemetry.virtual_hazard}
            />
          )}
        </section>
      </main>
    </div>
  );
}