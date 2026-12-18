"""
RailSight — v1.1 FastAPI Backend Server.
Includes:
  - Multi-clip video catalog + auto-generated thumbnails (/api/videos, /api/videos/{name}/thumb)
  - Smooth timeline seeking (/api/playback { seek_pct })
  - Formal ETCS JRU (Juridical Recording Unit) CSV & JSON Audit Report export
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import csv
from dataclasses import asdict
import io
import json
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .engine import PROJECT_ROOT, RailSightEngine
from .physics.braking import TRAIN_PROFILES


engine = RailSightEngine()


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.start()
    yield
    engine.stop()


app = FastAPI(
    title="RailSight — Cab-View ADAS & Adverse Weather Lab API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class VideoSelectReq(BaseModel):
    filename: str


class PlaybackReq(BaseModel):
    paused: Optional[bool] = None
    show_outside: Optional[bool] = None
    fov_deg: Optional[float] = None
    seek_pct: Optional[float] = None


class TrainUpdateReq(BaseModel):
    profile_code: Optional[str] = None
    speed_kmh: Optional[float] = None
    gradient_permille: Optional[float] = None
    braked_weight_pct: Optional[float] = None
    auto_brake_sim: Optional[bool] = None


class WeatherUpdateReq(BaseModel):
    fog: Optional[float] = None
    rain: Optional[float] = None
    snow: Optional[float] = None
    dust: Optional[float] = None
    vibration: Optional[float] = None
    low_light: Optional[float] = None
    couple_adhesion: Optional[bool] = None
    split_preview: Optional[bool] = None


class VirtualHazardReq(BaseModel):
    active: bool
    distance_m: float = 110.0
    zone: str = "ON_RAIL"
    label: str = "virtual_obstacle"


@app.get("/api/stream")
async def video_stream():
    async def frame_generator():
        while True:
            jpg = engine.get_latest_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.045)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = engine.get_latest_telemetry()
            if data:
                await websocket.send_json(data)
            await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        pass


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.1.0", "telemetry_ready": bool(engine.get_latest_telemetry())}


@app.get("/api/config/profiles")
def get_profiles():
    return {"profiles": [asdict(p) for p in TRAIN_PROFILES.values()]}


@app.get("/api/videos")
def list_videos():
    catalog = engine.list_video_catalog()
    return {
        "videos": [item["filename"] for item in catalog],
        "catalog": catalog,
    }


@app.get("/api/videos/{filename}/thumb")
def get_video_thumb(filename: str):
    jpg = engine.get_video_thumbnail(filename)
    if jpg is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=300"})


@app.post("/api/videos/select")
def select_video(req: VideoSelectReq):
    if not engine.select_video(req.filename):
        raise HTTPException(status_code=404, detail="Video not found in sample_data/")
    return {"ok": True, "selected": req.filename}


@app.post("/api/playback")
def update_playback(req: PlaybackReq):
    engine.set_playback(
        paused=req.paused,
        show_outside=req.show_outside,
        fov_deg=req.fov_deg,
        seek_pct=req.seek_pct,
    )
    return {"ok": True}


@app.post("/api/train")
def update_train(req: TrainUpdateReq):
    engine.update_train_params(req.model_dump(exclude_none=True))
    return {"ok": True}


@app.post("/api/weather")
def update_weather(req: WeatherUpdateReq):
    engine.update_weather(req.model_dump(exclude_none=True))
    return {"ok": True}


@app.post("/api/virtual-hazard")
def update_virtual_hazard(req: VirtualHazardReq):
    engine.set_virtual_hazard(
        active=req.active,
        distance_m=req.distance_m,
        zone=req.zone,
        label=req.label,
    )
    return {"ok": True}


@app.get("/api/incidents")
def list_incidents(limit: int = 30):
    return {"incidents": engine.event_store.list_recent(limit=limit)}


@app.get("/api/incidents/export.csv")
def export_incidents_csv():
    rows = engine.event_store.list_recent(limit=500)
    fieldnames = [
        "id", "timestamp_utc", "frame_index", "severity", "trigger_type", "reason",
        "speed_kmh", "permitted_speed_kmh", "stopping_distance_m",
        "hazard_distance_m", "ttc_s", "adhesion_mu", "weather_severity_pct", "snapshot_file",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in fieldnames})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="RailSight_JRU_Audit_Report.csv"'},
    )


@app.get("/api/incidents/export.json")
def export_incidents_json():
    rows = engine.event_store.list_recent(limit=500)
    payload = json.dumps({"system": "RailSight ETCS ADAS v1.1", "jru_incidents": rows}, indent=2)
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="RailSight_JRU_Audit_Report.json"'},
    )


@app.delete("/api/incidents")
def clear_incidents():
    engine.event_store.clear_all()
    return {"ok": True}


@app.get("/api/snapshots/{filename}")
def get_snapshot(filename: str):
    snap_dir = engine.event_store.snapshots_dir.resolve()
    target = (snap_dir / filename).resolve()
    if not target.exists() or target.parent != snap_dir:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(str(target), media_type="image/jpeg")


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")