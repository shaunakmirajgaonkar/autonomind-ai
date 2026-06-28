# AutonoMind AI — Multi-Agent Platform

Production-ready multi-agent AI platform. Multiple specialist agents collaborate autonomously to solve complex tasks via WebSocket streaming.

## Architecture

```
autonomind/
├── backend/
│   ├── main.py                 # FastAPI app + WebSocket server
│   ├── config.py               # Settings (pydantic-settings)
│   ├── agents/
│   │   ├── base.py             # BaseAgent — streaming LLM calls
│   │   ├── specialized.py      # Planner, Researcher, Coder, Analyst, Writer
│   │   └── orchestrator.py     # AgentOrchestrator — lifecycle + routing
│   ├── tools/
│   │   └── executor.py         # web_search, execute_code, read/write_file, vector_search
│   ├── memory/
│   │   └── manager.py          # ChromaDB vector store + session persistence
│   ├── workflows/
│   │   └── engine.py           # DAG executor — topological parallel execution
│   ├── api/
│   │   ├── models.py           # Pydantic request/response schemas
│   │   └── routes.py           # REST endpoints
│   └── utils/
│       └── logger.py           # Structured logging (structlog)
├── frontend/
│   └── index.html              # Single-page UI (no build step)
├── tests/
│   └── test_agents.py          # pytest suite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Quick Start

### 1. Install

```bash
git clone <repo>
cd autonomind
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env — add ANTHROPIC_API_KEY or OPENAI_API_KEY
```

### 3. Run

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000)

### Docker

```bash
docker-compose up --build
```

## Agents

| Agent | Role | Tools |
|-------|------|-------|
| **Planner** | Decomposes tasks, synthesizes final answer | vector_search |
| **Researcher** | Web search + knowledge base retrieval | web_search, vector_search, read_file |
| **Coder** | Code generation, debugging, execution | execute_code, read_file, write_file |
| **Analyst** | Data analysis, statistics, charts | execute_code, read_file, analyze_data |
| **Writer** | Reports, documentation, content | read_file, write_file, vector_search |

## WebSocket Protocol

Connect: `ws://localhost:8000/ws/{session_id}`

**Send:**
```json
{"type": "run_task", "task": "...", "agents": ["researcher", "coder"]}
{"type": "stop_task"}
{"type": "ping"}
```

**Receive:**
```json
{"type": "workflow_start"}
{"type": "phase", "phase": "planning", "message": "..."}
{"type": "plan_ready", "steps": [...]}
{"type": "agent_start", "agent": "Researcher", "role": "..."}
{"type": "agent_token", "agent": "Researcher", "token": "..."}
{"type": "agent_done", "agent": "Researcher", "tokens": 450}
{"type": "step_done", "step_id": "1", "status": "done", "duration": 3.2}
{"type": "workflow_done", "output": "...", "steps_completed": 4}
```

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/agents` | List all agents |
| POST | `/api/agents/reset` | Reset agent memory |
| GET | `/api/sessions` | List sessions |
| GET | `/api/sessions/{id}` | Get session |
| POST | `/api/memory/search` | Semantic search |
| POST | `/api/memory/documents` | Add document |
| POST | `/api/memory/upload` | Upload file |
| POST | `/api/config` | Set provider/model |
| GET | `/api/health` | Health check |

Swagger: [http://localhost:8000/api/docs](http://localhost:8000/api/docs)

## Tests

```bash
pytest tests/ -v
```

## Providers

| Provider | Models | Setup |
|----------|--------|-------|
| Anthropic | claude-3-5-sonnet, claude-haiku | `ANTHROPIC_API_KEY` in `.env` |
| OpenAI | gpt-4o, gpt-4o-mini | `OPENAI_API_KEY` in `.env` |
| Ollama | llama3.1, mistral, codellama | Run `ollama serve` locally |

Switch providers via the UI Config panel or `POST /api/config`.
