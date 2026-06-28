"""
Unit and integration tests for AutonoMind agents and workflows.
Run: pytest tests/ -v
"""
import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.base import AgentResult, AgentStatus
from agents.specialized import (
    PlannerAgent, ResearcherAgent, CoderAgent, AnalystAgent, WriterAgent,
    create_agent, AGENT_REGISTRY,
)
from workflows.engine import WorkflowEngine, WorkflowStep, StepStatus


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def planner():
    return PlannerAgent(provider="anthropic", model="claude-3-haiku-20240307")

@pytest.fixture
def coder():
    return CoderAgent(provider="anthropic", model="claude-3-haiku-20240307")

@pytest.fixture
def mock_orchestrator():
    orch = MagicMock()
    orch.run_agent = AsyncMock(return_value=AgentResult(
        agent_name="planner",
        output='{"steps": [{"id": "1", "agent": "researcher", "task": "Research topic", "depends_on": []}]}',
    ))
    orch.get_agent = MagicMock(return_value=MagicMock(name="planner", role="Planner"))
    orch.list_agents = MagicMock(return_value=[])
    orch.reset_all = MagicMock()
    return orch

@pytest.fixture
def mock_memory():
    mem = MagicMock()
    mem.save_session = AsyncMock()
    mem.vector_search = AsyncMock(return_value=[])
    mem.get_stats = MagicMock(return_value={"total_sessions": 0, "vector_docs": 0})
    return mem


# ─── Agent registry tests ─────────────────────────────────────────────────────

def test_all_agents_in_registry():
    expected = {"planner", "researcher", "coder", "analyst", "writer"}
    assert set(AGENT_REGISTRY.keys()) == expected

def test_create_agent_valid():
    for name in AGENT_REGISTRY:
        agent = create_agent(name)
        assert agent.name
        assert agent.role
        assert agent.system_prompt

def test_create_agent_invalid():
    with pytest.raises(ValueError, match="Unknown agent type"):
        create_agent("nonexistent")

def test_agent_defaults(planner):
    assert planner.status == AgentStatus.IDLE
    assert planner.memory == []
    assert planner.name == "Planner"

def test_agent_reset(planner):
    from agents.base import Message
    planner.memory.append(Message(role="user", content="test"))
    planner.status = AgentStatus.DONE
    planner.reset()
    assert planner.memory == []
    assert planner.status == AgentStatus.IDLE

def test_agent_to_dict(planner):
    d = planner.to_dict()
    assert d["name"] == "Planner"
    assert d["status"] == "idle"
    assert "provider" in d
    assert "model" in d


# ─── Agent message building ────────────────────────────────────────────────────

def test_build_messages_no_context(planner):
    msgs = planner._build_messages("Do something", "")
    assert msgs[-1]["role"] == "user"
    assert "Do something" in msgs[-1]["content"]

def test_build_messages_with_context(planner):
    msgs = planner._build_messages("Do something", "previous output here")
    content = msgs[-1]["content"]
    assert "Context from other agents" in content
    assert "previous output here" in content
    assert "Do something" in content

def test_build_messages_memory_truncation(planner):
    from agents.base import Message
    # Add 15 memory turns — only last 10 should appear
    for i in range(15):
        planner.memory.append(Message(role="user" if i % 2 == 0 else "assistant", content=f"msg {i}"))
    msgs = planner._build_messages("task", "")
    # Last element is the current task; before it at most 10 memory turns
    assert len(msgs) <= 12  # 10 memory + 1 task + possible edge


# ─── Workflow engine tests ────────────────────────────────────────────────────

def test_parse_plan_valid(mock_orchestrator, mock_memory):
    engine = WorkflowEngine(mock_orchestrator, mock_memory)
    text = '{"steps": [{"id": "1", "agent": "researcher", "task": "Do research", "depends_on": []}]}'
    steps = engine._parse_plan(text)
    assert len(steps) == 1
    assert steps[0].id == "1"
    assert steps[0].agent == "researcher"
    assert steps[0].task == "Do research"

def test_parse_plan_with_prose(mock_orchestrator, mock_memory):
    engine = WorkflowEngine(mock_orchestrator, mock_memory)
    text = 'Here is my plan:\n{"steps": [{"id": "1", "agent": "coder", "task": "Write code", "depends_on": []}]}'
    steps = engine._parse_plan(text)
    assert len(steps) == 1
    assert steps[0].agent == "coder"

def test_parse_plan_invalid(mock_orchestrator, mock_memory):
    engine = WorkflowEngine(mock_orchestrator, mock_memory)
    steps = engine._parse_plan("not json at all")
    assert steps == []

def test_fallback_plan(mock_orchestrator, mock_memory):
    engine = WorkflowEngine(mock_orchestrator, mock_memory)
    steps = engine._fallback_plan("My task", ["researcher", "coder", "analyst"])
    assert len(steps) == 3
    assert steps[0].depends_on == []
    assert steps[1].depends_on == ["1"]
    assert steps[2].depends_on == ["2"]

@pytest.mark.asyncio
async def test_workflow_stop(mock_orchestrator, mock_memory):
    engine = WorkflowEngine(mock_orchestrator, mock_memory)
    events = []

    async def cb(e):
        events.append(e)

    # Stop immediately after starting
    from workflows.engine import WorkflowState
    state = WorkflowState(session_id="test-123", task="test")
    engine._active["test-123"] = state
    engine.stop("test-123")
    assert state.stop_requested is True


# ─── Tool executor tests ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_execute_python_code():
    from tools.executor import execute_tool
    result = await execute_tool("execute_code", {"code": "print(2 + 2)", "language": "python"})
    assert "4" in result

@pytest.mark.asyncio
async def test_execute_python_error():
    from tools.executor import execute_tool
    result = await execute_tool("execute_code", {"code": "raise ValueError('test error')", "language": "python"})
    assert "ValueError" in result or "test error" in result

@pytest.mark.asyncio
async def test_read_nonexistent_file():
    from tools.executor import execute_tool
    result = await execute_tool("read_file", {"path": "/nonexistent/path/file.txt"})
    assert "not found" in result.lower() or "error" in result.lower()

@pytest.mark.asyncio
async def test_unknown_tool():
    from tools.executor import execute_tool
    result = await execute_tool("totally_fake_tool", {})
    assert "Unknown tool" in result


# ─── Memory manager tests ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_memory_save_and_retrieve(tmp_path, monkeypatch):
    monkeypatch.setattr("config.settings.sessions_dir", str(tmp_path / "sessions"))
    monkeypatch.setattr("config.settings.chroma_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr("config.settings.data_dir", str(tmp_path))

    from memory.manager import MemoryManager
    mem = MemoryManager()
    await mem.initialize()

    await mem.save_session("sess-1", "Test task", "Test output", {"1": "step result"})
    session = mem.get_session("sess-1")

    assert session is not None
    assert session["task"] == "Test task"
    assert session["output"] == "Test output"
    assert "1" in session["context"]


# ─── Config tests ─────────────────────────────────────────────────────────────

def test_settings_defaults():
    from config import settings
    assert settings.port == 8000
    assert settings.default_provider == "anthropic"
    assert settings.default_max_tokens == 4096
