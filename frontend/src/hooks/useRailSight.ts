import { useCallback, useEffect, useRef, useState } from "react";
import type { IncidentRecord, RobustnessPoint, TelemetryPacket, VideoItem } from "../types";

async function postJson(url: string, body: Record<string, unknown>) {
  await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function useRailSight() {
  const [telemetry, setTelemetry] = useState<TelemetryPacket | null>(null);
  const [connected, setConnected] = useState(false);
  const [videos, setVideos] = useState<string[]>([]);
  const [videoCatalog, setVideoCatalog] = useState<VideoItem[]>([]);
  const [incidents, setIncidents] = useState<IncidentRecord[]>([]);
  const [robustnessHistory, setRobustnessHistory] = useState<RobustnessPoint[]>([]);
  const wsRef = useRef<WebSocket | null>(null);

  const refreshVideos = useCallback(async () => {
    try {
      const res = await fetch("/api/videos");
      if (res.ok) {
        const data = await res.json();
        setVideos(data.videos ?? []);
        setVideoCatalog(data.catalog ?? []);
      }
    } catch {
      /* ignore while reconnecting */
    }
  }, []);

  const refreshIncidents = useCallback(async () => {
    try {
      const res = await fetch("/api/incidents?limit=30");
      if (res.ok) {
        const data = await res.json();
        setIncidents(data.incidents ?? []);
      }
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    refreshVideos();
    refreshIncidents();
    const id = window.setInterval(refreshIncidents, 4000);
    return () => window.clearInterval(id);
  }, [refreshVideos, refreshIncidents]);

  useEffect(() => {
    let closed = false;
    let retryTimer: number | undefined;

    function connect() {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/telemetry`);
      wsRef.current = ws;

      ws.onopen = () => setConnected(true);
      ws.onmessage = (evt) => {
        try {
          const pkt = JSON.parse(evt.data) as TelemetryPacket;
          setTelemetry(pkt);
          setRobustnessHistory((prev) => {
            const next = [
              ...prev,
              {
                severity: pkt.weather.severity_pct,
                railConfPct: Math.round(pkt.track.rail_conf * 100),
              },
            ];
            return next.length > 65 ? next.slice(next.length - 65) : next;
          });
        } catch {
          /* ignore */
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (!closed) {
          retryTimer = window.setTimeout(connect, 1500);
        }
      };
      ws.onerror = () => ws.close();
    }

    connect();
    return () => {
      closed = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      wsRef.current?.close();
    };
  }, []);

  const selectVideo = useCallback((filename: string) => postJson("/api/videos/select", { filename }), []);
  const updatePlayback = useCallback((body: Record<string, unknown>) => postJson("/api/playback", body), []);
  const seekVideo = useCallback((seek_pct: number) => postJson("/api/playback", { seek_pct }), []);
  const updateTrain = useCallback((body: Record<string, unknown>) => postJson("/api/train", body), []);
  const updateWeather = useCallback((body: Record<string, unknown>) => postJson("/api/weather", body), []);
  const setVirtualHazard = useCallback((body: Record<string, unknown>) => postJson("/api/virtual-hazard", body), []);
  const clearIncidents = useCallback(async () => {
    await fetch("/api/incidents", { method: "DELETE" });
    setIncidents([]);
  }, []);

  return {
    telemetry,
    connected,
    videos,
    videoCatalog,
    incidents,
    robustnessHistory,
    refreshVideos,
    refreshIncidents,
    selectVideo,
    updatePlayback,
    seekVideo,
    updateTrain,
    updateWeather,
    setVirtualHazard,
    clearIncidents,
  };
}