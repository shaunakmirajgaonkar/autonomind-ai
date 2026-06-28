"""
AutonoMind AI — FastAPI application entry point.
Handles WebSocket streaming, REST API, and serves the single-page frontend.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

load_dotenv()  # must run before importing config

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from agents.orchestrator import AgentOrchestrator
from api.routes import router
from config import settings
from memory.manager import MemoryManager
from utils.logger import logger
from workflows.engine import WorkflowEngine

# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AutonoMind AI",
    description="Multi-Agent Autonomous Intelligence Platform",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global singletons ────────────────────────────────────────────────────────

orchestrator = AgentOrchestrator()
memory_manager = MemoryManager()
workflow_engine = WorkflowEngine(orchestrator, memory_manager)

_log = logger.bind(component="app")


# ─── WebSocket connection manager ─────────────────────────────────────────────

class ConnectionManager:
    def __init__(self) -> None:
        self._active: Dict[str, WebSocket] = {}

    async def connect(self, ws: WebSocket, session_id: str) -> None:
        await ws.accept()
        self._active[session_id] = ws
        _log.info("ws_connected", session_id=session_id, total=len(self._active))

    def disconnect(self, session_id: str) -> None:
        self._active.pop(session_id, None)
        _log.info("ws_disconnected", session_id=session_id)

    async def send(self, session_id: str, data: dict) -> None:
        ws = self._active.get(session_id)
        if ws:
            try:
                await ws.send_json(data)
            except Exception:
                self.disconnect(session_id)


ws_manager = ConnectionManager()


# ─── WebSocket endpoint ───────────────────────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
    await ws_manager.connect(websocket, session_id)

    async def callback(event: dict) -> None:
        await ws_manager.send(session_id, event)

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "")

            if msg_type == "run_task":
                task = data.get("task", "").strip()
                if not task:
                    await ws_manager.send(session_id, {"type": "error", "error": "Task cannot be empty"})
                    continue

                agents = data.get("agents", ["planner", "researcher", "coder", "analyst"])
                # Ensure planner is always present
                if "planner" not in agents:
                    agents = ["planner"] + agents
                config = data.get("config", {})

                asyncio.create_task(
                    workflow_engine.run(
                        task=task,
                        agent_names=agents,
                        config=config,
                        session_id=session_id,
                        callback=callback,
                    )
                )

            elif msg_type == "stop_task":
                workflow_engine.stop(session_id)

            elif msg_type == "ping":
                await ws_manager.send(session_id, {"type": "pong"})

            else:
                _log.warning("unknown_ws_message", type=msg_type)

    except WebSocketDisconnect:
        ws_manager.disconnect(session_id)
        workflow_engine.stop(session_id)
    except Exception as exc:
        _log.error("ws_error", session_id=session_id, error=str(exc))
        ws_manager.disconnect(session_id)


# ─── REST API ─────────────────────────────────────────────────────────────────

app.include_router(router, prefix="/api")


# ─── Static files & SPA ───────────────────────────────────────────────────────

frontend_dir = Path(__file__).parent.parent / "frontend"
static_dir = frontend_dir / "static"
static_dir.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend() -> str:
    index = frontend_dir / "index.html"
    if index.exists():
        return index.read_text()
    return "<h1>AutonoMind AI — place frontend/index.html here</h1>"


# ─── Lifecycle ────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup() -> None:
    await memory_manager.initialize()
    await orchestrator.initialize()
    _log.info("autonomind_ready", host=settings.host, port=settings.port)


@app.on_event("shutdown")
async def shutdown() -> None:
    await memory_manager.close()
    _log.info("autonomind_shutdown")


# ─── Dev entrypoint ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        reload=True,
    )
