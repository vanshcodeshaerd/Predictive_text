import os
import uvicorn
from fastapi import FastAPI, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

_cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Global state
_engine = None
_status = "Offline"


class LearnRequest(BaseModel):
    user: str = "user_1"
    word: str

def background_load():
    global _engine, _status
    _status = "Loading"
    try:
        from engine import PredictionEngine
        print("[API] Starting DAA Engine Load...")
        _engine = PredictionEngine()
        _status = "Ready"
        print("[API] Engine is Ready!")
    except Exception as e:
        _status = f"Error: {e}"
        print(f"[API] Error: {e}")

# Trigger load on server start
@app.on_event("startup")
async def startup_event():
    import threading
    threading.Thread(target=background_load, daemon=True).start()

@app.get("/health")
async def health():
    return {"status": "ok", "engine": _status, "ready": _status == "Ready"}

@app.get("/predict")
async def predict(q: str = Query(""), user: str = "user_1"):
    if _status != "Ready":
        return {"suggestions": [], "status": _status}

    # CPU-bound inference runs in a thread to avoid blocking the event loop.
    preds = await run_in_threadpool(_engine.predict, q, user, 5)
    return {
        "suggestions": [
            {"word": s.word, "source": s.source, "score": round(s.total_score, 4)}
            for s in preds
        ]
    }


@app.post("/learn")
async def learn(payload: LearnRequest):
    if _status != "Ready":
        return {"status": _status}

    await run_in_threadpool(_engine.learn, payload.user, payload.word)
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8888")),
        log_level="info",
    )
