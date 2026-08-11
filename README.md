# AutonoMind AI — Multi-Agent AI Platform

> **Production-oriented multi-agent AI platform where specialized agents collaborate through orchestrated workflows, tools, memory, and real-time streaming.**

AutonoMind AI coordinates specialist agents to solve complex tasks through planning, parallel workflow execution, tool use, semantic memory, and real-time WebSocket streaming.

The platform is designed to demonstrate the engineering patterns behind modern agentic AI systems — **orchestration, agent specialization, workflow state, tool execution, memory, provider abstraction, and observable execution**.

---

## ✨ Why AutonoMind AI?

Most AI applications expose a single model behind a chat interface. AutonoMind AI treats an AI system as an **orchestrated team of specialized agents**.

- 🧩 **Specialized agents** — Planner, Researcher, Coder, Analyst, and Writer
- 🔀 **DAG workflows** — topological execution with parallelizable steps
- 🛠️ **Tool-enabled agents** — web search, code execution, file operations, and vector search
- 🧠 **Persistent semantic memory** — ChromaDB-backed session memory
- ⚡ **Real-time execution** — WebSocket token and workflow-event streaming
- 🔌 **Provider abstraction** — Anthropic, OpenAI, and local Ollama models
- 👀 **Observable workflows** — explicit planning, agent lifecycle, step status, and completion events
- 🐳 **Containerized deployment** — Docker and Docker Compose support

---

## 🏗️ Architecture

```text
┌──────────────────────┐
│       User Task      │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│    Orchestrator      │
│ routing + lifecycle  │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│       Planner        │
│ task decomposition   │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│      Workflow DAG    │
└───────┬───────┬──────┘
        ↓       ↓
  Researcher   Coder
        ↓       ↓
     Analyst   Writer
        \       /
         \     /
          ↓   ↓
┌──────────────────────┐
│   Tools + Memory     │
│ search / code / RAG  │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│     Synthesis        │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│ Streaming Result     │
└──────────────────────┘
```

### Execution model

**Task → Planning → Workflow DAG → Specialist Agents → Tools/Memory → Synthesis → Streaming Result**

The architecture separates responsibilities between agent reasoning, workflow coordination, external tools, persistent memory, and API transport instead of placing all behavior inside one monolithic prompt.

---

## 🤖 Specialist Agents

| Agent | Responsibility | Tools |
|---|---|---|
| **Planner** | Decomposes tasks and synthesizes the final answer | vector search |
| **Researcher** | Web research and knowledge-base retrieval | web search, vector search, read file |
| **Coder** | Code generation, debugging, and execution | execute code, read file, write file |
| **Analyst** | Data analysis, statistics, and charts | execute code, read file, analyze data |
| **Writer** | Reports, documentation, and structured content | read file, write file, vector search |

Each specialist has a focused responsibility while the orchestrator manages the overall lifecycle and workflow routing.

---

## 🛠️ Core Capabilities

### 🧠 Multi-Agent Orchestration

- Specialist agent registry
- Centralized agent lifecycle management
- Task routing and workflow coordination
- Agent-level streaming events
- Explicit workflow state

### 🔀 Workflow Engine

- DAG-based task execution
- Topological ordering
- Parallel execution of independent steps
- Step-level status and duration reporting
- Workflow completion and failure visibility

### 🧰 Tool Execution

Agents can interact with capabilities including:

- Web search
- Code execution
- File reading and writing
- Semantic vector search
- Data analysis

### 🧠 Semantic Memory

ChromaDB provides persistent vector-backed memory for:

- Session context
- Document retrieval
- Semantic search
- Knowledge-base augmentation

### ⚡ Real-Time Streaming

WebSocket events expose the execution lifecycle as it happens:

```text
workflow_start
      ↓
planning
      ↓
plan_ready
      ↓
agent_start
      ↓
agent_token × N
      ↓
agent_done
      ↓
step_done
      ↓
workflow_done
```

This makes long-running agent workflows observable instead of presenting the user with only a final response.

---

## 🔌 Model Providers

| Provider | Example Models | Configuration |
|---|---|---|
| **Anthropic** | Claude 3.5 Sonnet, Claude Haiku | `ANTHROPIC_API_KEY` |
| **OpenAI** | GPT-4o, GPT-4o-mini | `OPENAI_API_KEY` |
| **Ollama** | Llama 3.1, Mistral, CodeLlama | Local Ollama runtime |

Switch providers through the UI configuration panel or `POST /api/config`.

---

## 📡 API Surface

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/agents` | List available agents |
| `POST` | `/api/agents/reset` | Reset agent memory |
| `GET` | `/api/sessions` | List sessions |
| `GET` | `/api/sessions/{id}` | Retrieve a session |
| `POST` | `/api/memory/search` | Semantic memory search |
| `POST` | `/api/memory/documents` | Add a document |
| `POST` | `/api/memory/upload` | Upload a file |
| `POST` | `/api/config` | Configure provider/model |
| `GET` | `/api/health` | Health check |

Swagger documentation is available at `/api/docs` when the application is running.

### WebSocket API

Connect to:

```text
ws://localhost:8000/ws/{session_id}
```

Send:

```json
{"type":"run_task","task":"...","agents":["researcher","coder"]}
{"type":"stop_task"}
{"type":"ping"}
```

Receive structured execution events such as:

```json
{"type":"workflow_start"}
{"type":"phase","phase":"planning","message":"..."}
{"type":"plan_ready","steps":[...]}
{"type":"agent_start","agent":"Researcher","role":"..."}
{"type":"agent_token","agent":"Researcher","token":"..."}
{"type":"agent_done","agent":"Researcher","tokens":450}
{"type":"step_done","step_id":"1","status":"done","duration":3.2}
{"type":"workflow_done","output":"...","steps_completed":4}
```

---

## 🏭 Engineering Architecture

```text
backend/
├── agents/          → specialist agents + orchestration
├── tools/           → executable agent capabilities
├── memory/          → ChromaDB semantic memory
├── workflows/       → DAG execution engine
├── api/             → REST schemas and routes
└── utils/            → structured logging
```

### Key design decisions

**Agent specialization**

Complex tasks are decomposed across focused agents instead of relying on a single general-purpose workflow.

**Workflow-first execution**

The DAG engine makes dependencies explicit and allows independent workflow steps to execute in parallel.

**Tool separation**

External capabilities are represented as tools, keeping agent reasoning separate from execution mechanisms.

**Persistent memory**

Semantic memory is stored independently from agent logic, allowing sessions and documents to be retrieved across workflows.

**Provider abstraction**

Model providers can be switched without redesigning the overall agent architecture.

**Observable execution**

Structured WebSocket events expose planning, agent lifecycle, tokens, steps, and workflow completion to the frontend.

---

## 📁 Project Structure

```text
autonomind/
├── backend/
│   ├── main.py                 # FastAPI app + WebSocket server
│   ├── config.py               # Settings (pydantic-settings)
│   ├── agents/
│   │   ├── base.py             # BaseAgent — streaming LLM calls
│   │   ├── specialized.py      # Planner, Researcher, Coder, Analyst, Writer
│   │   └── orchestrator.py     # Agent lifecycle + routing
│   ├── tools/
│   │   └── executor.py         # Agent tool execution
│   ├── memory/
│   │   └── manager.py          # ChromaDB vector memory
│   ├── workflows/
│   │   └── engine.py           # DAG executor
│   ├── api/
│   │   ├── models.py            # Request/response schemas
│   │   └── routes.py             # REST endpoints
│   └── utils/
│       └── logger.py             # Structured logging
├── frontend/
│   └── index.html               # Single-page UI
├── tests/
│   └── test_agents.py            # pytest suite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone

```bash
git clone https://github.com/shaunakmirajgaonkar/autonomind-ai.git
cd autonomind
```

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
```

Add one or more provider credentials as required:

```env
ANTHROPIC_API_KEY=your_key
OPENAI_API_KEY=your_key
```

For local inference, run Ollama and use a locally available model.

### 4. Run

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Open:

```text
http://localhost:8000
```

### Docker

```bash
docker-compose up --build
```

---

## 🧪 Testing

Run the test suite with:

```bash
pytest tests/ -v
```

The repository includes agent-focused automated tests under `tests/`.

---

## 🔐 Production-Oriented Design Considerations

AutonoMind AI is designed around engineering patterns relevant to production agentic systems:

- **Failure visibility** through workflow and agent lifecycle events
- **Structured logging** using `structlog`
- **Session persistence** through semantic memory
- **Provider flexibility** across hosted and local models
- **Containerized deployment** through Docker Compose
- **API contracts** using Pydantic schemas
- **Health monitoring** through a dedicated health endpoint
- **Observable execution** through WebSocket events

The project is **production-oriented**, not a claim of production deployment or certification.

---

## 🧠 Engineering Philosophy

> **Build systems, not just prompts.**

AutonoMind AI focuses on the engineering layer around LLMs: orchestration, state, tools, memory, workflow execution, APIs, observability, and deployment.

The objective is to demonstrate how individual model calls can be composed into a **modular, inspectable, and extensible agentic system**.

---

## 📌 Project Highlights

- Multi-agent AI orchestration
- Planner-driven task decomposition
- DAG-based workflow execution
- Parallelizable workflow steps
- Tool-enabled agents
- ChromaDB semantic memory
- WebSocket token streaming
- REST API + Swagger
- Anthropic / OpenAI / Ollama provider support
- FastAPI backend
- Docker deployment
- Automated tests
- Structured logging

---

## 📄 License

See the repository license and project files for applicable licensing information.
