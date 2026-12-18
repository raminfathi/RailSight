# RailSight — Cab-View Railway ADAS, ETCS DMI & Adverse Weather Stress-Test Lab

[![CI](https://img.shields.io/badge/CI-passing-10b981?style=flat-square)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_Optimized-005ced?style=flat-square)](https://onnxruntime.ai)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React_%2B_TypeScript-61dafb?style=flat-square&logo=react&logoColor=black)](frontend/)
[![TRR 2026 Paper](https://img.shields.io/badge/TRR_2026-10.1177%2F03611981261448537-f59e0b?style=flat-square)](https://doi.org/10.1177/03611981261448537)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

**RailSight** is an open-source, CPU-friendly **Cab-View Railway Perception, Safety Engineering, and Adverse Weather Evaluation Platform**. Built on research published in *Transportation Research Record (TRR / SAGE, 2026)*, it fuses real-time dual-model ONNX computer vision with **1435 mm standard-gauge monocular depth estimation**, **UIC longitudinal braking physics**, **SPAD-aware signal supervision**, and an interactive **ETCS DMI-inspired web cockpit**.

> Companion railway engineering project to **[RailGuard Pro]** *(Go / Fyne / SQLite railway dispatching & train braking simulator)*.

![RailSight ETCS DMI Cockpit](docs/assets/cockpit-demo.png)

---

## Key Engineering Modules

1. **Zero-PyTorch Dual-ONNX Perception & Temporal Stabilization**
   - Runs **Track & Obstacle Segmentation** (8 classes: `Rail`, `beside_Rail`, `Obstacle`, `Person`, `Train`, `Animal`, `Vehicle`, `Motorcycle/Bicycle`) and **Wayside Signals & Signs Detection** (24 classes) purely on **CPU via ONNX Runtime**.
   - **Ego-Track Isolation + Curved Spline Stabilization:** Connected-component anchor filtering isolates only the ego track (eliminating parallel-track bleed), followed by Median + Savitzky-Golay (order 3) + EMA smoothing to hug tight curves and switches.
   - **Foveated Horizon-ROI Signal Inference:** Crops the upper-middle horizon corridor for sharper distant signal detection with zero extra CPU cost.
   - **Hungarian Multi-Object Tracking + Temporal Persistence:** Eliminates single-frame false positives via confirmation windows (`min_hits`) and EMA distance smoothing.

2. **Self-Calibrating 1435 mm Monocular Depth & Curved 2D BEV Radar**
   - Exploits the invariant physical railway gauge ($G = 1.435\text{ m}$) with a weighted linear perspective width model $W_{\text{px}}(y)$ to estimate longitudinal distance and lateral track offset without manual 4-point homography calibration:
     $$Z(y) = \frac{f_x \cdot 1.435}{W_{\text{px}}(y)}, \qquad X_m = \frac{x - x_c(y)}{W_{\text{px}}(y)} \cdot 1.435$$
   - Fuses `Rail` + `beside_Rail` segmentation masks with UIC kinematic clearance envelopes (`ON_RAIL` / `FOULING_ZONE` / `OUTSIDE`) and projects obstacles onto a **Tesla-style Curved 2D Bird's-Eye View (BEV) Radar**.

3. **UIC Longitudinal Braking Physics & 3-Level Safety FSM**
   - Computes live total stopping distance accounting for reaction latency, pneumatic brake cylinder buildup, braked weight percentage ($\lambda$), track gradient ($i\;\text{‰}$), and wheel-rail adhesion ($\mu$):
     $$S_{\text{stop}} = v \cdot t_r + v \cdot \frac{t_b}{2} + \frac{v^2}{2 \cdot a_{\text{eff}}(\lambda, \mu, i)}, \qquad a_{\text{eff}} = \min(a_{\text{nom}}(\lambda),\; \mu g \eta_{\text{WSP}}) + g \cdot \frac{i}{1000}$$
   - Includes **3 railway vehicle presets** (`Urban Tram`, `Mainline Passenger`, `Heavy Freight`), live **Time-to-Collision (TTC)**, **Beyond-Sight-Distance warnings**, and an interactive **AR Virtual Hazard Injector**.
   - **SPAD Protection vs. `NLine` Anti-False-Brake Filtering:** Triggers `EMERGENCY_BRAKE` on main-line red signals (`Red_Signal`) while explicitly filtering out neighboring-track red signals (`Red_NLine`) to prevent false emergency interventions.

4. **TRR 2026 Adverse Weather Stress-Test Lab (Vision + Physics Coupled)**
   - Real-time procedural **Depth-Aware Exponential Fog**, **Slanted Rain**, **Drifting Snow**, **Iranian Corridor Sandstorm/Dust**, **Cab Vibration**, and **Low-Light Tunnel Transitions** with **Split-Screen Clean Reference** mode and live **Confidence Drop Sparklines**.
   - **Physics Coupling:** Turning up Rain or Snow simultaneously degrades camera perception *and* lowers railhead wheel-rail adhesion ($\mu$), visibly extending the braking zone $S_{\text{stop}}$ on the BEV radar.

5. **ETCS DMI Cockpit & SQLite Black-Box Recorder**
   - ERA ERTMS-inspired dark-slate cockpit featuring an SVG circular speedometer (`V_perm` arc & overspeed intervention), Signal Aspect Head, and automatic **SQLite Black-Box logging** with JPEG hazard snapshots.

---

## System Architecture

```mermaid
flowchart LR
    V[Cab-View Video] --> W[TRR 2026 Weather Lab]
    W --> AI[Background AI Thread<br/>ONNX Runtime CPU]
    W --> HUD[Video & HUD Loop ~24 FPS]
    AI --> SEG[RailSeg ONNX +<br/>Curved 1435mm Geometry]
    AI --> SIG[SignalDet ONNX<br/>Foveated Horizon ROI]
    SEG --> TRK[Hungarian Tracker +<br/>Temporal Persistence]
    SIG --> TRK
    TRK --> FSM[UIC Braking Physics &<br/>3-Level Safety FSM]
    W -. Adhesion μ .-> FSM
    FSM --> DB[(SQLite Black-Box<br/>+ Snapshots)]
    FSM --> WS[WebSocket Telemetry]
    HUD --> MJPEG[MJPEG Stream]
    WS --> DMI[React + TS<br/>ETCS DMI & BEV Radar]
    MJPEG --> DMI
```

---

## Quick Start

### 1. Clone & Prepare Models
Place exported `.onnx` + `.meta.json` models in `models/` (available under **GitHub Releases**) and a Cab-View `.mp4` video in `sample_data/`.

*(To export your own YOLOv8/YOLOv11 `.pt` weights to CPU-optimized ONNX:)*
```bash
python scripts/export_onnx.py --weights weights/rail_seg.pt --imgsz 640 --out models/rail_seg.onnx
python scripts/export_onnx.py --weights weights/signals_det.pt --imgsz 640 --out models/signals.onnx
```

### 2. Run Locally (Single Server)
```bash
# Backend dependencies (no PyTorch required at runtime!)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# Build React + TypeScript ETCS DMI frontend
cd frontend && npm ci && npm run build && cd ..

# Launch RailSight (serves both API and ETCS DMI on port 8000)
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.

### 3. Run with Docker
```bash
docker compose up --build
```

### 4. Run Unit Tests
```bash
python backend/tests/test_railsight_core.py
```

---

## Academic Citation (TRR / SAGE, 2026)

If you use RailSight or its adverse weather evaluation concepts in academic work, please cite:

```bibtex
@article{railsight_trr_2026,
  title     = {Enhancing Rail Obstacle Detection Systems: Optimizing Accuracy in Adverse Weather Conditions},
  journal   = {Transportation Research Record},
  publisher = {SAGE Publications},
  year      = {2026},
  doi       = {10.1177/03611981261448537}
}
```
*(Note: Update author field with your exact TRR publication metadata.)*

---

## License
Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.
```