"""FastAPI app serving the sports prediction dashboard API."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import elo, predictions, edges, backtest

app = FastAPI(title="Sports Prediction API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(elo.router, prefix="/api")
app.include_router(predictions.router, prefix="/api")
app.include_router(edges.router, prefix="/api")
app.include_router(backtest.router, prefix="/api")


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


# Serve static frontend in production
static_dir = Path(__file__).parent.parent / "web" / "dist"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
