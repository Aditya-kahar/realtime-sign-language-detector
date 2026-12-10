from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.model import CLASSES, SignLanguagePredictor
from app.smoothing import PredictionSmoother

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

predictor: SignLanguagePredictor | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global predictor
    predictor = SignLanguagePredictor(MODELS_DIR)
    yield
    predictor = None


app = FastAPI(
    title="Real-Time Sign Language Detector",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> JSONResponse:
    ready = predictor.is_ready if predictor else False
    return JSONResponse(
        {
            "ready": ready,
            "backend": predictor.backend if predictor else "none",
            "error": predictor.load_error if predictor else "Predictor not initialized",
            "classes": [c.upper() for c in CLASSES],
        }
    )


@app.post("/api/collect/{letter}")
async def collect(letter: str, request: Request) -> JSONResponse:
    letter = letter.lower()
    if letter not in CLASSES:
        return JSONResponse({"ok": False}, status_code=400)
    out = BASE_DIR / "data" / "own" / letter
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{time.time_ns()}.jpg").write_bytes(await request.body())
    return JSONResponse({"ok": True, "count": len(list(out.glob("*.jpg")))})

@app.post("/api/predict-image")
async def predict_image(request: Request) -> JSONResponse:
    """Single-image prediction endpoint for verifying dataset images directly."""
    if predictor is None or not predictor.is_ready:
        return JSONResponse(
            {"error": predictor.load_error if predictor else "Model not loaded."},
            status_code=503,
        )

    image_bytes = await request.body()
    if not image_bytes:
        return JSONResponse({"error": "Empty image payload."}, status_code=400)

    t0 = time.perf_counter()
    try:
        result = await asyncio.to_thread(predictor.predict, image_bytes)
    except Exception as exc:
        return JSONResponse({"error": f"Inference error: {exc}"}, status_code=400)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return JSONResponse(
        {
            "raw_label": result["label"],
            "raw_confidence": round(result["confidence"], 4),
            "smoothed_label": result["label"],
            "smoothed_confidence": round(result["confidence"], 4),
            "dwell_progress": 0.0,
            "top3": result["top3"],
            "latency_ms": round(latency_ms, 1),
            "backend": result["backend"],
        }
    )


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket) -> None:
    await websocket.accept()
    smoother = PredictionSmoother()

    if predictor is None or not predictor.is_ready:
        await websocket.send_json(
            {
                "type": "error",
                "message": predictor.load_error if predictor else "Model not loaded.",
            }
        )

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = payload.get("type")
                if msg_type == "no_hand":
                    smoother.reset_hand()
                    await websocket.send_json({"type": "idle"})
                elif msg_type == "reset":
                    smoother.reset_hand()
                elif msg_type == "config":
                    smoother.configure(
                        confidence_threshold=payload.get("confidence_threshold"),
                        dwell_frames=payload.get("dwell_frames"),
                        window_size=payload.get("window_size"),
                    )
                continue

            image_bytes = message.get("bytes")
            if not image_bytes:
                continue

            if predictor is None or not predictor.is_ready:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": predictor.load_error if predictor else "Model not loaded.",
                    }
                )
                continue

            t0 = time.perf_counter()
            try:
                raw_pred = await asyncio.to_thread(predictor.predict, image_bytes)
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": f"Inference error: {exc}"})
                continue

            latency_ms = (time.perf_counter() - t0) * 1000.0
            smoothed = smoother.update(raw_pred["label"], raw_pred["confidence"])

            await websocket.send_json(
                {
                    "type": "prediction",
                    "raw_label": smoothed.raw_label,
                    "raw_confidence": round(smoothed.raw_confidence, 4),
                    "smoothed_label": smoothed.smoothed_label,
                    "smoothed_confidence": round(smoothed.smoothed_confidence, 4),
                    "committed_letter": smoothed.committed_letter,
                    "dwell_progress": round(smoothed.dwell_progress, 3),
                    "top3": raw_pred["top3"],
                    "latency_ms": round(latency_ms, 1),
                    "backend": raw_pred["backend"],
                }
            )
    except WebSocketDisconnect:
        pass
