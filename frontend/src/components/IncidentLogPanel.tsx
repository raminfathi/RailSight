import React, { useState } from "react";
import { Camera, Database, Download, Trash2, X } from "lucide-react";
import type { IncidentRecord } from "../types";

interface Props {
  incidents: IncidentRecord[];
  onClear: () => void;
}

export const IncidentLogPanel: React.FC<Props> = ({ incidents, onClear }) => {
  const [selectedSnap, setSelectedSnap] = useState<IncidentRecord | null>(null);

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
          <Database className="h-4 w-4 text-cyan-400" />
          ETCS JRU Black-Box Event Recorder ({incidents.length})
        </div>
        <div className="flex items-center gap-1.5">
          <a
            href="/api/incidents/export.csv"
            download="RailSight_JRU_Audit_Report.csv"
            className="flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 text-[11px] font-medium text-cyan-300 hover:bg-cyan-500/20"
          >
            <Download className="h-3 w-3" /> Export JRU CSV
          </a>
          <a
            href="/api/incidents/export.json"
            download="RailSight_JRU_Audit_Report.json"
            className="flex items-center gap-1 rounded-md border border-etcs-border bg-etcs-card px-2 py-1 text-[11px] text-slate-300 hover:border-slate-500"
          >
            JSON
          </a>
          {incidents.length > 0 && (
            <button
              onClick={onClear}
              className="flex items-center gap-1 rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-500/20"
            >
              <Trash2 className="h-3 w-3" /> Clear
            </button>
          )}
        </div>
      </div>

      {incidents.length === 0 ? (
        <div className="rounded-lg border border-dashed border-etcs-border p-6 text-center text-xs text-slate-400">
          No safety incidents recorded yet. Trigger a Virtual Hazard or encounter a rail hazard to capture JRU Black-Box snapshots.
        </div>
      ) : (
        <div className="max-h-48 overflow-y-auto rounded-lg border border-etcs-border/70">
          <table className="w-full text-left text-[11px]">
            <thead className="sticky top-0 bg-etcs-card text-[10px] uppercase text-slate-400">
              <tr>
                <th className="px-2.5 py-1.5">Time (UTC)</th>
                <th className="px-2 py-1.5">Level</th>
                <th className="px-2 py-1.5">Reason</th>
                <th className="px-2 py-1.5">Speed / S_stop</th>
                <th className="px-2 py-1.5">Weather</th>
                <th className="px-2 py-1.5 text-right">Snapshot</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-etcs-border/50 bg-[#061322]">
              {incidents.map((inc) => (
                <tr key={inc.id} className="hover:bg-etcs-card/60">
                  <td className="px-2.5 py-1.5 font-mono text-slate-400">
                    {inc.timestamp_utc.slice(11, 19)}
                  </td>
                  <td className="px-2 py-1.5">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                        inc.severity === "EMERGENCY_BRAKE"
                          ? "bg-red-500/20 text-red-400"
                          : "bg-amber-500/20 text-amber-300"
                      }`}
                    >
                      {inc.severity === "EMERGENCY_BRAKE" ? "EB" : "WARN"}
                    </span>
                  </td>
                  <td className="max-w-[230px] truncate px-2 py-1.5 text-slate-200" title={inc.reason}>
                    {inc.reason}
                  </td>
                  <td className="px-2 py-1.5 font-mono text-slate-300 tabular-nums">
                    {inc.speed_kmh.toFixed(0)} km/h · {inc.stopping_distance_m.toFixed(0)}m
                  </td>
                  <td className="px-2 py-1.5 font-mono text-slate-400 tabular-nums">
                    {inc.weather_severity_pct.toFixed(0)}% (μ={inc.adhesion_mu.toFixed(2)})
                  </td>
                  <td className="px-2 py-1.5 text-right">
                    {inc.snapshot_file && (
                      <button
                        onClick={() => setSelectedSnap(inc)}
                        className="inline-flex items-center gap-1 rounded bg-cyan-500/15 px-2 py-0.5 text-[10px] font-medium text-cyan-300 hover:bg-cyan-500/25"
                      >
                        <Camera className="h-3 w-3" /> View
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selectedSnap && selectedSnap.snapshot_file && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
          onClick={() => setSelectedSnap(null)}
        >
          <div
            className="max-w-3xl overflow-hidden rounded-xl border border-etcs-border bg-etcs-panel shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-etcs-border px-4 py-2.5">
              <div>
                <div className="text-xs font-bold text-white">{selectedSnap.reason}</div>
                <div className="text-[11px] text-slate-400">
                  {selectedSnap.timestamp_utc} · Frame #{selectedSnap.frame_index} · V={selectedSnap.speed_kmh} km/h · S_stop={selectedSnap.stopping_distance_m}m
                </div>
              </div>
              <button
                onClick={() => setSelectedSnap(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <img
              src={`/api/snapshots/${selectedSnap.snapshot_file}`}
              alt="Incident snapshot"
              className="w-full"
            />
          </div>
        </div>
      )}
    </div>
  );
};