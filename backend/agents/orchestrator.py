"""
AgentOrchestrator — manages agent lifecycle, configuration, and parallel execution.
Acts as the single access point for all agent operations.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

from agents.base import AgentResult, AgentStatus
from agents.specialized import AGENT_REGISTRY, create_agent
from config import settings
from utils.logger import logger


class AgentOrchestrator:
    """
    Creates, stores, and manages all agents.
    Supports sequential and parallel agent execution.
    """

    def __init__(self) -> None:
        self._agents: Dict[str, Any] = {}
        self._provider = settings.default_provider
        self._model = "phi3"
        self._log = logger.bind(component="orchestrator")

    async def initialize(self) -> None:
        """Boot all agents with default config."""
        for name in AGENT_REGISTRY:
            self._agents[name] = create_agent(name, model=self._model)
        self._log.info("agents_ready", count=len(self._agents), model=self._model)

    # ── Agent access ──────────────────────────────────────────────────────────

    def get_agent(self, name: str):
        return self._agents.get(name.lower())

    def list_agents(self) -> List[dict]:
        return [a.to_dict() for a in self._agents.values()]

    # ── Execution ─────────────────────────────────────────────────────────────

    async def run_agent(
        self,
        agent_name: str,
        task: str,
        context: str = "",
        callback: Optional[Callable[[dict], Any]] = None,
    ) -> AgentResult:
        """Run a single agent on a task."""
        agent = self.get_agent(agent_name)
        if not agent:
            err = f"Agent '{agent_name}' not found"
            if callback:
                await callback({"type": "agent_error", "agent": agent_name, "error": err})
            return AgentResult(agent_name=agent_name, output="", error=err)

        if callback:
            await callback({
                "type": "agent_start",
                "agent": agent.name,
                "role": agent.role,
                "task": task[:200],
            })

        result = await agent.think(task=task, context=context, stream_callback=callback)

        if callback:
            await callback({
                "type": "agent_done",
                "agent": agent.name,
                "success": result.success,
                "tokens": result.tokens_used,
                "duration": result.duration,
                "error": result.error,
            })

        return result

    async def run_parallel(
        self,
        tasks: List[Dict[str, str]],
        callback: Optional[Callable[[dict], Any]] = None,
    ) -> List[AgentResult]:
        """Run multiple independent agent tasks concurrently."""
        coros = [
            self.run_agent(t["agent"], t["task"], t.get("context", ""), callback)
            for t in tasks
        ]
        results = await asyncio.gather(*coros, return_exceptions=True)
        return [
            r if isinstance(r, AgentResult)
            else AgentResult(agent_name=tasks[i]["agent"], output="", error=str(r))
            for i, r in enumerate(results)
        ]

    # ── Configuration ─────────────────────────────────────────────────────────

    def configure(
        self,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> None:
        """Reconfigure all agents with new provider/model."""
        import os
        self._provider = provider
        self._model = model

        if api_key:
            key_map = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
            env_key = key_map.get(provider)
            if env_key:
                os.environ[env_key] = api_key
                # Reload settings
                from config import get_settings
                get_settings.cache_clear()

        # Recreate all agents with new config
        kwargs: dict = {"provider": provider, "model": model}
        if temperature is not None:
            kwargs["temperature"] = temperature

        for name in list(self._agents.keys()):
            self._agents[name] = create_agent(name, model=model)

        self._log.info("reconfigured", provider=provider, model=model)

    def reset_all(self) -> None:
        """Clear all agent memories."""
        for agent in self._agents.values():
            agent.reset()
        self._log.info("all_agents_reset")

    def get_status(self) -> dict:
        return {
            "provider": self._provider,
            "model": self._model,
            "agents": self.list_agents(),
        }
