"""
REST API routes — agents, sessions, memory, configuration, health.
All heavy work is delegated to the orchestrator / memory manager imported at request time.
"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse

from api.models import (
    ConfigRequest, DocumentRequest, SearchRequest,
    AgentResponse, HealthResponse,
)

router = APIRouter()


# ── Dependency helpers ────────────────────────────────────────────────────────

def _orch():
    from main import orchestrator
    return orchestrator

def _mem():
    from main import memory_manager
    return memory_manager


# ── Agents ────────────────────────────────────────────────────────────────────

@router.get("/agents", tags=["agents"], summary="List all agents and their current status")
async def list_agents():
    return {"agents": _orch().list_agents()}


@router.get("/agents/{name}", tags=["agents"], summary="Get details of a specific agent")
async def get_agent(name: str):
    agent = _orch().get_agent(name)
    if not agent:
        raise HTTPException(404, f"Agent '{name}' not found")
    return agent.to_dict()


@router.post("/agents/reset", tags=["agents"], summary="Reset all agents (clear conversation memory)")
async def reset_agents():
    _orch().reset_all()
    return {"message": "All agents reset", "status": "ok"}


@router.get("/agents/status/all", tags=["agents"], summary="Full orchestrator status")
async def orchestrator_status():
    return _orch().get_status()


# ── Sessions ──────────────────────────────────────────────────────────────────

@router.get("/sessions", tags=["sessions"], summary="List recent sessions")
async def list_sessions(limit: int = 20):
    return {"sessions": _mem().list_sessions(limit), "total": len(_mem()._sessions)}


@router.get("/sessions/{session_id}", tags=["sessions"], summary="Get full session by ID")
async def get_session(session_id: str):
    session = _mem().get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session '{session_id}' not found")
    return session


@router.delete("/sessions/{session_id}", tags=["sessions"], summary="Delete a session")
async def delete_session(session_id: str):
    _mem().delete_session(session_id)
    return {"message": f"Session {session_id} deleted"}


# ── Memory / RAG ──────────────────────────────────────────────────────────────

@router.post("/memory/search", tags=["memory"], summary="Semantic search over the knowledge base")
async def search_memory(req: SearchRequest):
    results = await _mem().vector_search(req.query, req.top_k)
    return {"results": results, "query": req.query, "count": len(results)}


@router.post("/memory/documents", tags=["memory"], summary="Add a text document to the knowledge base")
async def add_document(req: DocumentRequest):
    doc_id = await _mem().add_document(req.content, req.metadata, req.doc_id)
    return {"doc_id": doc_id, "chars": len(req.content), "status": "indexed"}


@router.post("/memory/upload", tags=["memory"], summary="Upload a file (.txt .md .py .csv .json)")
async def upload_file(file: UploadFile = File(...)):
    allowed = {".txt", ".md", ".py", ".csv", ".json", ".rst", ".yaml", ".yml"}
    suffix = "." + file.filename.split(".")[-1].lower() if "." in file.filename else ""
    if suffix and suffix not in allowed:
        raise HTTPException(400, f"File type {suffix!r} not supported. Allowed: {sorted(allowed)}")

    content_bytes = await file.read()
    content = content_bytes.decode("utf-8", errors="replace")
    doc_id = await _mem().add_document(
        content=content,
        metadata={"filename": file.filename, "content_type": file.content_type},
    )
    return {"doc_id": doc_id, "filename": file.filename, "chars": len(content), "status": "indexed"}


@router.delete("/memory/documents/{doc_id}", tags=["memory"], summary="Remove a document from the knowledge base")
async def delete_document(doc_id: str):
    await _mem().delete_document(doc_id)
    return {"doc_id": doc_id, "status": "deleted"}


@router.get("/memory/stats", tags=["memory"], summary="Memory system statistics")
async def memory_stats():
    return _mem().get_stats()


# ── Configuration ─────────────────────────────────────────────────────────────

@router.post("/config", tags=["config"], summary="Update LLM provider and model")
async def update_config(req: ConfigRequest):
    _orch().configure(
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
        temperature=req.temperature,
    )
    return {
        "message": "Configuration updated",
        "provider": req.provider,
        "model": req.model,
    }


@router.get("/config/models", tags=["config"], summary="Available models per provider")
async def list_models():
    return {
        "providers": {
            "anthropic": {
                "models": [
                    "claude-opus-4-5",
                    "claude-sonnet-4-5",
                    "claude-3-5-sonnet-20241022",
                    "claude-3-haiku-20240307",
                ],
                "api_key_env": "ANTHROPIC_API_KEY",
            },
            "openai": {
                "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
                "api_key_env": "OPENAI_API_KEY",
            },
            "ollama": {
                "models": ["llama3.1", "mistral", "codellama", "gemma2", "phi3", "deepseek-coder"],
                "api_key_env": None,
            },
        }
    }


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health", tags=["health"], summary="Platform health check", response_model=HealthResponse)
async def health():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "platform": "AutonoMind AI",
        "memory": _mem().get_stats(),
    }
