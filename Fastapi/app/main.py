from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime
import json, shutil, uuid
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import OUTPUT_DIR, MAX_VIDEO_SECONDS
from .inference import InferenceEngine

engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = InferenceEngine()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    yield

app = FastAPI(title="Night-Time Vehicle Make & Model Detection API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

@app.get("/")
def root():
    return {"name": app.title, "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": engine is not None, "classification_threshold": 0.70}

@app.post("/api/v1/detect/image")
async def detect_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload a valid image file.")
    data = await file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "The uploaded image could not be decoded.")
    run_id = f"image_{uuid.uuid4().hex[:10]}"
    run_dir = OUTPUT_DIR / run_id
    annotated, records = engine.detect_frame(frame, run_dir, file.filename or "image")
    annotated_path = run_dir / "annotated.jpg"
    cv2.imwrite(str(annotated_path), annotated)
    report_path = run_dir / "detections.json"
    report_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return {"run_id": run_id, "source": file.filename, "detection_count": len(records),
            "annotated_image_url": f"/outputs/{run_id}/annotated.jpg", "detections": records,
            "report_url": f"/outputs/{run_id}/detections.json"}

@app.post("/api/v1/detect/video")
async def detect_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(400, "Unsupported video format.")
    run_id = f"video_{uuid.uuid4().hex[:10]}"
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    input_path = run_dir / f"input{suffix}"
    input_path.write_bytes(await file.read())
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise HTTPException(400, "Could not open uploaded video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = frame_count / fps if fps else 0
    if duration > MAX_VIDEO_SECONDS:
        cap.release()
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(413, "Video must be 60 seconds or shorter.")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path = run_dir / "annotated.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    records, frame_index = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            seconds = frame_index / fps
            if frame_index % max(1, int(fps // 2)) == 0:
                annotated, frame_records = engine.detect_frame(frame, run_dir, file.filename or "video", seconds)
                records.extend(frame_records)
            else:
                annotated = frame
            writer.write(annotated)
            frame_index += 1
    finally:
        cap.release(); writer.release()
    (run_dir / "detections.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return {"run_id": run_id, "duration_seconds": round(duration, 2), "detection_events": len(records),
            "annotated_video_url": f"/outputs/{run_id}/annotated.mp4", "detections": records,
            "report_url": f"/outputs/{run_id}/detections.json"}

@app.websocket("/api/v1/live")
async def live_feed(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_bytes()  
            frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "Invalid JPEG frame"}); continue
            session_dir = OUTPUT_DIR / "live"
            annotated, records = engine.detect_frame(frame, session_dir, "live")
            ok, encoded = cv2.imencode(".jpg", annotated)
            await websocket.send_json({"detections": records, "annotated_jpeg_base64": __import__('base64').b64encode(encoded).decode() if ok else None})
    except WebSocketDisconnect:
        return

