from __future__ import annotations
import asyncio, time
from abc import ABC
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, List, Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
from config import settings
from utils.logger import logger

class AgentStatus(str, Enum):
    IDLE = "idle"
    THINKING = "thinking"
    EXECUTING = "executing"
    DONE = "done"
    ERROR = "error"

@dataclass
class Message:
    role: str
    content: str
    agent_name: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    def to_api_dict(self):
        return {"role": "user" if self.role in ("user","system","tool") else "assistant", "content": self.content}

@dataclass
class AgentResult:
    agent_name: str
    output: str
    tool_calls: List[dict] = field(default_factory=list)
    tokens_used: int = 0
    duration: float = 0.0
    error: Optional[str] = None
    @property
    def success(self): return self.error is None and bool(self.output)

class BaseAgent(ABC):
    name: str = "Base"
    role: str = "Agent"
    system_prompt: str = "You are a helpful assistant."
    tools: List[dict] = []
    temperature: float = 0.7

    def __init__(self, provider=None, model=None, max_tokens=None):
        self.provider = "ollama"
        self.model = model or settings.default_model
        self.max_tokens = max_tokens or settings.default_max_tokens
        self.status = AgentStatus.IDLE
        self.memory: List[Message] = []
        self._log = logger.bind(agent=self.name)

    async def think(self, task, context="", stream_callback=None):
        self.status = AgentStatus.THINKING
        start = time.time()
        messages = self._build_messages(task, context)
        try:
            result = await self._call_ollama(messages, stream_callback)
            result.duration = round(time.time() - start, 2)
            self.status = AgentStatus.DONE
            self.memory.append(Message(role="assistant", content=result.output, agent_name=self.name))
            return result
        except Exception as exc:
            self.status = AgentStatus.ERROR
            return AgentResult(agent_name=self.name, output="", error=str(exc), duration=round(time.time()-start,2))

    def reset(self):
        self.memory.clear()
        self.status = AgentStatus.IDLE

    def to_dict(self):
        return {"name":self.name,"role":self.role,"provider":"ollama","model":self.model,"status":self.status.value,"memory_turns":len(self.memory)}

    def _build_messages(self, task, context):
        msgs = []
        for m in self.memory[-6:]:
            if m.role in ("user","assistant"):
                msgs.append(m.to_api_dict())
        content = f"Context:\n{context}\n\nTask:\n{task}" if context else task
        msgs.append({"role":"user","content":content})
        return msgs

    async def _call_ollama(self, messages, callback):
        payload = {
            "model": self.model,
            "messages": [{"role":"system","content":self.system_prompt}] + messages,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            full_text = data.get("message", {}).get("content", "")
            if not full_text:
                raise RuntimeError(f"Empty response: {str(data)[:200]}")
            if callback:
                words = full_text.split(" ")
                for i, word in enumerate(words):
                    token = word if i == 0 else " " + word
                    await callback({"type":"agent_token","agent":self.name,"token":token})
                    if i % 10 == 0: await asyncio.sleep(0.005)
            return AgentResult(agent_name=self.name, output=full_text, tokens_used=data.get("eval_count",0))