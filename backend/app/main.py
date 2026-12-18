"""
RailSight — Phase 5A: FastAPI Backend Server.
Provides:
  - GET  /api/stream              : Live MJPEG Cab-View HUD video stream (~22 FPS steady)
  - WS   /ws/telemetry            : Real-time JSON telemetry @ 12 Hz (ETCS DMI, BEV, Physics, Weather)
  - GET  /api/config/profiles     : Train braking profiles (Urban Tram, Passenger, Heavy Freight)
  - GET  /api/videos              : List Cab-View videos in sample_data/
  - POST /api/videos/select       : Switch active video
  - POST /api/playback            : Pause/Resume, FOV calibration, toggle OUTSIDE objects
  - POST /api/train               : Update profile, speed, gradient, braked weight %, auto-brake
  - POST /api/weather             : Update TRR 2026 Weather Lab sliders & adhesion coupling
  - POST /api/virtual-hazard      : Inject/clear holographic virtual hazard for braking demos
  - GET  /api/incidents           : Recent SQLite Black-Box incidents + snapshot URLs
  - DELETE /api/incidents         : Clear incident log
  - GET  /api/snapshots/{name}    : Retrieve saved JPEG hazard snapshot
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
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
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------
class VideoSelectReq(BaseModel):
    filename: str


class PlaybackReq(BaseModel):
    paused: Optional[bool] = None
    show_outside: Optional[bool] = None
    fov_deg: Optional[float] = None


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


# ------------------------------------------------------------------
# Video Stream & Telemetry WebSocket
# ------------------------------------------------------------------
@app.get("/api/stream")
async def video_stream():
    async def frame_generator():
        while True:
            jpg = engine.get_latest_jpeg()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            await asyncio.sleep(0.045)  # ~22 FPS steady stream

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
            await asyncio.sleep(0.08)  # ~12.5 Hz smooth cockpit updates
    except WebSocketDisconnect:
        pass


# ------------------------------------------------------------------
# REST Controls
# ------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "telemetry_ready": bool(engine.get_latest_telemetry())}


@app.get("/api/config/profiles")
def get_profiles():
    return {"profiles": [asdict(p) for p in TRAIN_PROFILES.values()]}


@app.get("/api/videos")
def list_videos():
    return {"videos": engine.list_videos()}


@app.post("/api/videos/select")
def select_video(req: VideoSelectReq):
    if not engine.select_video(req.filename):
        raise HTTPException(status_code=404, detail="Video not found in sample_data/")
    return {"ok": True, "selected": req.filename}


@app.post("/api/playback")
def update_playback(req: PlaybackReq):
    engine.set_playback(paused=req.paused, show_outside=req.show_outside, fov_deg=req.fov_deg)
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


# Serve built React ETCS DMI frontend automatically if dist/ exists
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")