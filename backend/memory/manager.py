"""
MemoryManager — two-layer memory system.
  Layer 1 (Episodic): JSON session files on disk — every completed run is saved.
  Layer 2 (Semantic): ChromaDB vector store — documents and sessions indexed for RAG.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from utils.logger import logger

_log = logger.bind(component="memory")


class MemoryManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, dict] = {}
        self._chroma = None
        self._collection = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        Path(settings.sessions_dir).mkdir(parents=True, exist_ok=True)
        Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)

        # Load session index
        idx_path = Path(settings.sessions_dir) / "index.json"
        if idx_path.exists():
            self._sessions = json.loads(idx_path.read_text())
        _log.info("sessions_loaded", count=len(self._sessions))

        # ChromaDB
        try:
            import chromadb
            self._chroma = chromadb.PersistentClient(path=settings.chroma_dir)
            self._collection = self._chroma.get_or_create_collection(
                name="autonomind_kb",
                metadata={"hnsw:space": "cosine"},
            )
            _log.info("chromadb_ready", docs=self._collection.count())
        except ImportError:
            _log.warning("chromadb_missing", hint="pip install chromadb")
        except Exception as e:
            _log.warning("chromadb_failed", error=str(e))

    async def close(self) -> None:
        pass  # ChromaDB flushes on its own

    # ── Sessions ──────────────────────────────────────────────────────────────

    async def save_session(
        self,
        session_id: str,
        task: str,
        output: str,
        context: Dict[str, str],
        metadata: Optional[dict] = None,
    ) -> None:
        now = time.time()
        session = {
            "id": session_id,
            "task": task,
            "output": output,
            "context": context,
            "metadata": metadata or {},
            "created_at": now,
            "created_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        }

        # Disk — full session
        path = Path(settings.sessions_dir) / f"{session_id}.json"
        path.write_text(json.dumps(session, indent=2))

        # Index — lightweight summary
        self._sessions[session_id] = {
            "id": session_id,
            "task": task[:120],
            "created_at": now,
            "created_at_iso": session["created_at_iso"],
        }
        idx_path = Path(settings.sessions_dir) / "index.json"
        idx_path.write_text(json.dumps(self._sessions, indent=2))

        # Vector store
        if self._collection and output:
            try:
                doc = f"Task: {task}\n\n{output[:3000]}"
                self._collection.upsert(
                    ids=[session_id],
                    documents=[doc],
                    metadatas=[{"session_id": session_id, "task": task[:200], "ts": str(now)}],
                )
            except Exception as e:
                _log.warning("chroma_upsert_failed", error=str(e))

    def get_session(self, session_id: str) -> Optional[dict]:
        path = Path(settings.sessions_dir) / f"{session_id}.json"
        if path.exists():
            return json.loads(path.read_text())
        return None

    def list_sessions(self, limit: int = 20) -> List[dict]:
        sessions = sorted(self._sessions.values(), key=lambda s: s.get("created_at", 0), reverse=True)
        return sessions[:limit]

    def delete_session(self, session_id: str) -> bool:
        path = Path(settings.sessions_dir) / f"{session_id}.json"
        if path.exists():
            path.unlink()
        if session_id in self._sessions:
            del self._sessions[session_id]
            idx_path = Path(settings.sessions_dir) / "index.json"
            idx_path.write_text(json.dumps(self._sessions, indent=2))
        if self._collection:
            try:
                self._collection.delete(ids=[session_id])
            except Exception:
                pass
        return True

    # ── Vector store (RAG) ────────────────────────────────────────────────────

    async def vector_search(self, query: str, top_k: int = 5) -> List[dict]:
        if not self._collection:
            return [{"error": "Vector search not available — ChromaDB not initialized"}]
        count = self._collection.count()
        if count == 0:
            return [{"message": "Knowledge base is empty. Add documents to enable semantic search."}]
        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(top_k, count),
            )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            return [
                {
                    "document": doc[:800],
                    "metadata": meta,
                    "relevance_score": round(1.0 - dist, 4),
                }
                for doc, meta, dist in zip(docs, metas, distances)
            ]
        except Exception as e:
            _log.error("vector_search_failed", error=str(e))
            return [{"error": str(e)}]

    async def add_document(
        self,
        content: str,
        metadata: Optional[dict] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        if not self._collection:
            raise RuntimeError("ChromaDB not initialized")
        doc_id = doc_id or str(uuid.uuid4())
        self._collection.upsert(
            ids=[doc_id],
            documents=[content],
            metadatas=[metadata or {}],
        )
        return doc_id

    async def delete_document(self, doc_id: str) -> None:
        if self._collection:
            self._collection.delete(ids=[doc_id])

    def get_stats(self) -> dict:
        return {
            "total_sessions": len(self._sessions),
            "vector_docs": self._collection.count() if self._collection else 0,
            "chroma_enabled": self._collection is not None,
            "data_dir": settings.data_dir,
        }
