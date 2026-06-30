# 🎥 Live Monitoring System — Human & Vehicle Detection

Real-time detection using **YOLOv8 + FastAPI** backend and a **pure HTML** dashboard frontend.

---

## 📁 Project Structure

```
monitoring-system/
├── backend/
│   ├── main.py           ← FastAPI server + YOLOv8 detection
│   └── requirements.txt
└── frontend/
    └── index.html        ← Dashboard (open in browser)
```

---

## ⚙️ Backend Setup

### 1. Prerequisites
- Python 3.9+
- pip

### 2. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

> YOLOv8 (`ultralytics`) will auto-download `yolov8n.pt` on first run.

### 3. Configure your camera URL
In `main.py`, line 16:
```python
CAMERA_URL = "https://pixous-time.pixous.info/TAHDCO_111_SAL_NAM_10_2024_OTHW_0250"
```
Replace with your stream URL if it changes.

### 4. Run the backend
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Backend runs at: `http://localhost:8000`

---

## 🖥️ Frontend Setup

Just open `frontend/index.html` in any browser. No build step needed.

```bash
# Option 1: Open directly
open frontend/index.html

# Option 2: Serve with Python (recommended to avoid CORS issues)
cd frontend
python -m http.server 3000
# Then open http://localhost:3000
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/status` | GET | Current counts + stream status |
| `/history` | GET | Last 60 detection data points |
| `/snapshot` | GET | Latest annotated frame (base64) |
| `/ws` | WebSocket | Live stream + real-time detections |

---

## 🎛️ Configuration (main.py)

| Variable | Default | Description |
|----------|---------|-------------|
| `YOLO_MODEL` | `yolov8n.pt` | Model size: n/s/m/l/x (bigger = more accurate but slower) |
| `FRAME_SKIP` | `2` | Process every Nth frame (higher = faster, less accurate) |
| `JPEG_QUALITY` | `60` | Stream quality (1-100) |
| `HISTORY_SIZE` | `60` | Number of data points to keep |

### Model sizes (accuracy vs speed tradeoff):
- `yolov8n.pt` — Nano, fastest, good for CPU
- `yolov8s.pt` — Small, balanced
- `yolov8m.pt` — Medium, best accuracy (needs GPU recommended)

---

## 🚨 Alert Thresholds
Set in the dashboard's **Alert thresholds** panel. Alerts fire when:
- Human count ≥ threshold
- Vehicle count ≥ threshold

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| Stream not opening | Check camera URL is accessible from server |
| Slow detection | Increase `FRAME_SKIP`, use `yolov8n.pt`, or add GPU |
| CORS error | Run frontend via `python -m http.server` instead of file:// |
| WebSocket fails | Make sure backend is running on port 8000 |
