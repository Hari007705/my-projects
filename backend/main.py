"""
Real-time Human & Vehicle Detection Backend
FastAPI + YOLOv8 + OpenCV
"""

import cv2
import asyncio
import base64
import time
import threading
from collections import deque
from datetime import datetime
from typing import List

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

# ──────────────────────────────────────────
# Config
# ──────────────────────────────────────────
#CAMERA_URL = "https://pixous-time.pixous.info/TAHDCO_111_SAL_NAM_10_2024_OTHW_0250"
CAMERA_URL = 0
YOLO_MODEL  = "yolov8n.pt"   # yolov8n (fast) | yolov8s | yolov8m (accurate)
FRAME_SKIP  = 2              # process every Nth frame for speed
JPEG_QUALITY = 60            # lower = faster streaming
HISTORY_SIZE = 60            # keep last 60 data points (~1 min at 1fps)

# YOLO class IDs we care about
PERSON_CLASS   = 0
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ──────────────────────────────────────────
# App & State
# ──────────────────────────────────────────
app = FastAPI(title="Monitoring System API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class DetectionState:
    def __init__(self):
        self.human_count    = 0
        self.vehicle_count  = 0
        self.vehicle_types  = {}
        self.fps            = 0.0
        self.stream_active  = False
        self.last_frame_b64 = ""
        self.history: deque = deque(maxlen=HISTORY_SIZE)
        self.lock = threading.Lock()

state = DetectionState()
model = None

# ──────────────────────────────────────────
# Detection Thread
# ──────────────────────────────────────────
def load_model():
    global model
    print("[INFO] Loading YOLOv8 model...")
    model = YOLO(YOLO_MODEL)
    print("[INFO] Model loaded.")

def detection_loop():
    global state
    cap = cv2.VideoCapture(CAMERA_URL)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open stream: {CAMERA_URL}")
        state.stream_active = False
        return

    print("[INFO] Stream opened successfully.")
    frame_count = 0
    fps_timer   = time.time()
    fps_frames  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed. Reconnecting...")
            time.sleep(2)
            cap.release()
            cap = cv2.VideoCapture(CAMERA_URL)
            continue

        frame_count += 1
        fps_frames  += 1

        # FPS calculation every second
        now = time.time()
        if now - fps_timer >= 1.0:
            with state.lock:
                state.fps = round(fps_frames / (now - fps_timer), 1)
            fps_frames = 0
            fps_timer  = now

        # Skip frames for performance
        if frame_count % FRAME_SKIP != 0:
            continue

        # ── YOLO inference ──
        results = model(frame, verbose=False, conf=0.4)[0]
        boxes   = results.boxes

        humans   = 0
        vehicles = 0
        v_types  = {}

        annotated = frame.copy()

        for box in boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls_id == PERSON_CLASS:
                humans += 1
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 100), 2)
                cv2.putText(annotated, f"Person {conf:.2f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 100), 1)

            elif cls_id in VEHICLE_CLASSES:
                vehicles += 1
                label = VEHICLE_CLASSES[cls_id]
                v_types[label] = v_types.get(label, 0) + 1
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (66, 133, 244), 2)
                cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (66, 133, 244), 1)

        # Overlay stats on frame
        cv2.putText(annotated, f"Humans: {humans}  Vehicles: {vehicles}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(annotated, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Encode to JPEG → base64
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        b64 = base64.b64encode(buf).decode("utf-8")

        with state.lock:
            state.human_count    = humans
            state.vehicle_count  = vehicles
            state.vehicle_types  = v_types
            state.stream_active  = True
            state.last_frame_b64 = b64
            state.history.append({
                "ts":       datetime.now().strftime("%H:%M:%S"),
                "humans":   humans,
                "vehicles": vehicles,
            })

    cap.release()


# ──────────────────────────────────────────
# Startup
# ──────────────────────────────────────────
@app.on_event("startup")
def startup():
    load_model()
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()


# ──────────────────────────────────────────
# REST Endpoints
# ──────────────────────────────────────────
@app.get("/status")
def get_status():
    with state.lock:
        return {
            "stream_active":  state.stream_active,
            "human_count":    state.human_count,
            "vehicle_count":  state.vehicle_count,
            "vehicle_types":  state.vehicle_types,
            "fps":            state.fps,
            "timestamp":      datetime.now().isoformat(),
        }

@app.get("/history")
def get_history():
    with state.lock:
        return {"history": list(state.history)}

@app.get("/snapshot")
def get_snapshot():
    with state.lock:
        return {
            "image_b64": state.last_frame_b64,
            "timestamp": datetime.now().isoformat(),
        }


# ──────────────────────────────────────────
# WebSocket — live stream
# ──────────────────────────────────────────
connected_clients: List[WebSocket] = []

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            with state.lock:
                payload = {
                    "frame":         state.last_frame_b64,
                    "human_count":   state.human_count,
                    "vehicle_count": state.vehicle_count,
                    "vehicle_types": state.vehicle_types,
                    "fps":           state.fps,
                    "stream_active": state.stream_active,
                    "timestamp":     datetime.now().strftime("%H:%M:%S"),
                    "history":       list(state.history)[-10:],  # last 10 pts
                }
            await websocket.send_json(payload)
            await asyncio.sleep(0.5)   # ~2fps to client
    except WebSocketDisconnect:
        connected_clients.remove(websocket)
