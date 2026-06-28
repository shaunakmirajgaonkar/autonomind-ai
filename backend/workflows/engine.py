"""
WorkflowEngine — LangGraph-inspired DAG executor for multi-agent pipelines.
Steps are executed in topological order; independent steps run in parallel.
Each session gets its own WorkflowState tracked in memory.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from utils.logger import logger

_log = logger.bind(component="workflow")


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class WorkflowStep:
    id: str
    agent: str
    task: str
    depends_on: List[str] = field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    @property
    def duration(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return round(self.finished_at - self.started_at, 2)
        return None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "agent": self.agent,
            "task": self.task[:120],
            "status": self.status.value,
            "duration": self.duration,
            "error": self.error,
        }


@dataclass
class WorkflowState:
    session_id: str
    task: str
    steps: List[WorkflowStep] = field(default_factory=list)
    context: Dict[str, str] = field(default_factory=dict)  # step_id -> output
    final_output: Optional[str] = None
    stop_requested: bool = False
    created_at: float = field(default_factory=time.time)


class WorkflowEngine:
    """
    Executes multi-agent workflows as directed acyclic graphs (DAGs).
    Each call to run() spawns an async task tracked by session_id.
    """

    def __init__(self, orchestrator, memory_manager) -> None:
        self.orch = orchestrator
        self.memory = memory_manager
        self._active: Dict[str, WorkflowState] = {}

    # ── Public interface ──────────────────────────────────────────────────────

    def stop(self, session_id: str) -> None:
        if session_id in self._active:
            self._active[session_id].stop_requested = True
            _log.info("stop_requested", session_id=session_id)

    async def run(
        self,
        task: str,
        agent_names: List[str],
        config: dict,
        session_id: str,
        callback: Callable[[dict], Any],
    ) -> None:
        state = WorkflowState(session_id=session_id, task=task)
        self._active[session_id] = state

        try:
            await callback({"type": "workflow_start", "session_id": session_id, "task": task})
            _log.info("workflow_start", session_id=session_id, task=task[:80])

            # ── Phase 1: Plan ────────────────────────────────────────────────
            await callback({"type": "phase", "phase": "planning", "message": "Creating execution plan…"})
            steps = await self._plan(task, agent_names, callback)
            state.steps = steps

            await callback({
                "type": "plan_ready",
                "steps": [s.to_dict() for s in steps],
            })

            # ── Phase 2: Execute DAG ─────────────────────────────────────────
            await callback({"type": "phase", "phase": "executing", "message": f"Executing {len(steps)} steps…"})
            await self._execute_dag(state, callback)

            if state.stop_requested:
                await callback({"type": "workflow_stopped", "session_id": session_id})
                return

            # ── Phase 3: Synthesize ──────────────────────────────────────────
            await callback({"type": "phase", "phase": "synthesizing", "message": "Synthesizing final answer…"})
            await self._synthesize(state, callback)

            # ── Phase 4: Persist ─────────────────────────────────────────────
            await self.memory.save_session(
                session_id=session_id,
                task=task,
                output=state.final_output or "",
                context=state.context,
            )

            done_steps = sum(1 for s in state.steps if s.status == StepStatus.DONE)
            await callback({
                "type": "workflow_done",
                "session_id": session_id,
                "output": state.final_output,
                "steps_completed": done_steps,
                "total_steps": len(state.steps),
                "duration": round(time.time() - state.created_at, 2),
            })
            _log.info("workflow_done", session_id=session_id, steps=done_steps)

        except Exception as exc:
            _log.error("workflow_error", session_id=session_id, error=str(exc))
            await callback({"type": "workflow_error", "error": str(exc)})
        finally:
            self._active.pop(session_id, None)

    # ── Planning ──────────────────────────────────────────────────────────────

    async def _plan(
        self,
        task: str,
        agent_names: List[str],
        callback: Callable,
    ) -> List[WorkflowStep]:
        plan_prompt = f"""Task: {task}

Available agents: {", ".join(agent_names)}

Produce ONLY a JSON execution plan with this exact structure:
{{
  "steps": [
    {{"id": "1", "agent": "researcher", "task": "Detailed task description", "depends_on": []}},
    {{"id": "2", "agent": "coder", "task": "Detailed task description", "depends_on": ["1"]}}
  ]
}}

Rules:
- Only use agents listed in "Available agents"
- Maximum 6 steps
- "depends_on" = list of step IDs that must finish first ([] means starts immediately)
- Make each task description specific and self-contained
- Return ONLY the JSON object — no prose, no markdown fences"""

        result = await self.orch.run_agent("planner", plan_prompt, callback=callback)

        if result.success:
            steps = self._parse_plan(result.output)
            if steps:
                return steps

        _log.warning("plan_parse_failed", output=result.output[:200])
        return self._fallback_plan(task, agent_names)

    def _parse_plan(self, text: str) -> List[WorkflowStep]:
        """Extract JSON plan from LLM output."""
        # Find JSON object
        start = text.find("{")
        end = text.rfind("}") + 1
        if start < 0 or end <= start:
            return []
        try:
            data = json.loads(text[start:end])
            steps = []
            for s in data.get("steps", []):
                steps.append(WorkflowStep(
                    id=str(s["id"]),
                    agent=str(s.get("agent", "researcher")).lower(),
                    task=str(s.get("task", "")),
                    depends_on=[str(d) for d in s.get("depends_on", [])],
                ))
            return steps
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

    def _fallback_plan(self, task: str, agent_names: List[str]) -> List[WorkflowStep]:
        """Sequential plan — each agent depends on the previous."""
        steps = []
        prev = None
        for i, agent in enumerate(agent_names):
            sid = str(i + 1)
            steps.append(WorkflowStep(
                id=sid,
                agent=agent,
                task=task,
                depends_on=[prev] if prev else [],
            ))
            prev = sid
        return steps

    # ── DAG execution ─────────────────────────────────────────────────────────

    async def _execute_dag(self, state: WorkflowState, callback: Callable) -> None:
        """Topological execution: run steps as soon as their dependencies are met."""
        step_map = {s.id: s for s in state.steps}
        completed: set = set()

        while True:
            if state.stop_requested:
                break

            # Steps whose dependencies are all satisfied
            ready = [
                s for s in state.steps
                if s.status == StepStatus.PENDING
                and all(dep in completed for dep in s.depends_on)
            ]

            # Steps that can never run (a dependency failed)
            for s in state.steps:
                if s.status == StepStatus.PENDING and s not in ready:
                    blocked_by_failure = any(
                        step_map.get(dep, WorkflowStep("", "", "")).status == StepStatus.FAILED
                        for dep in s.depends_on
                    )
                    if blocked_by_failure:
                        s.status = StepStatus.SKIPPED
                        completed.add(s.id)

            if not ready:
                # Check if anything left to do
                still_pending = [s for s in state.steps if s.status == StepStatus.PENDING]
                if not still_pending:
                    break
                # Avoid spin loop — give a tiny yield
                await asyncio.sleep(0.05)
                continue

            # Build shared context from completed steps
            context_parts = []
            for step in ready:
                for dep in step.depends_on:
                    dep_step = step_map.get(dep)
                    if dep_step and dep_step.result:
                        context_parts.append(f"[{dep_step.agent.upper()} output]:\n{dep_step.result}")
            context = "\n\n".join(context_parts)

            # Mark as running and notify
            for step in ready:
                step.status = StepStatus.RUNNING
                step.started_at = time.time()
                await callback({
                    "type": "step_start",
                    "step_id": step.id,
                    "agent": step.agent,
                    "task": step.task[:150],
                    "total_steps": len(state.steps),
                })

            # Execute ready steps in parallel
            coros = [self._run_step(step, context, callback) for step in ready]
            results = await asyncio.gather(*coros, return_exceptions=True)

            for step, res in zip(ready, results):
                step.finished_at = time.time()
                if isinstance(res, Exception):
                    step.status = StepStatus.FAILED
                    step.error = str(res)
                else:
                    step.status = StepStatus.DONE
                    step.result = res
                    state.context[step.id] = res
                completed.add(step.id)

                await callback({
                    "type": "step_done",
                    **step.to_dict(),
                })

    async def _run_step(self, step: WorkflowStep, context: str, callback: Callable) -> str:
        result = await self.orch.run_agent(
            step.agent, step.task, context=context, callback=callback,
        )
        if result.error:
            raise RuntimeError(result.error)
        return result.output

    # ── Synthesis ─────────────────────────────────────────────────────────────

    async def _synthesize(self, state: WorkflowState, callback: Callable) -> None:
        done_steps = [s for s in state.steps if s.status == StepStatus.DONE and s.result]

        if not done_steps:
            state.final_output = "No agent outputs to synthesize."
            return

        agent_outputs = "\n\n".join(
            f"### {s.agent.upper()} (Step {s.id})\n{s.result}"
            for s in done_steps
        )

        synth_prompt = f"""Original task: {state.task}

Outputs from specialist agents:
{agent_outputs}

Your job: Write a comprehensive, authoritative final response that:
1. Directly and completely answers the original task
2. Integrates the most valuable findings from each agent
3. Resolves any conflicts between agent outputs (explain your reasoning)
4. Is well-structured with headers, bullet points, and examples where helpful
5. Ends with a concise summary or next-steps section

Write the final response now — do not mention the multi-agent process, just deliver the answer:"""

        result = await self.orch.run_agent("planner", synth_prompt, callback=callback)
        state.final_output = result.output or agent_outputs
