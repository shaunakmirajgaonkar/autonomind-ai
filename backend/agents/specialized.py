"""
Specialized agents — each is a focused expert with domain-specific prompts and tools.
The Orchestrator routes subtasks to these agents based on the Planner's plan.
"""
from __future__ import annotations

from typing import Dict, Type

from agents.base import BaseAgent

# ─── Tool schemas (Anthropic tool-use format) ─────────────────────────────────

WEB_SEARCH_TOOL = {
    "name": "web_search",
    "description": "Search the web for current information, news, data, or research. Returns top results with titles, URLs, and snippets.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query (be specific for better results)"},
            "num_results": {"type": "integer", "default": 5, "description": "Number of results (1-10)"},
        },
        "required": ["query"],
    },
}

EXECUTE_CODE_TOOL = {
    "name": "execute_code",
    "description": "Execute Python or bash code and return stdout/stderr. Use for data analysis, computations, file operations, and verification.",
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Code to execute"},
            "language": {"type": "string", "enum": ["python", "bash"], "default": "python"},
        },
        "required": ["code"],
    },
}

READ_FILE_TOOL = {
    "name": "read_file",
    "description": "Read file contents from disk. Supports text, CSV, JSON, Python, Markdown files.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute or relative file path"},
            "encoding": {"type": "string", "default": "utf-8"},
        },
        "required": ["path"],
    },
}

WRITE_FILE_TOOL = {
    "name": "write_file",
    "description": "Write or append content to a file on disk.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path to write"},
            "content": {"type": "string", "description": "Content to write"},
            "mode": {"type": "string", "enum": ["w", "a"], "default": "w", "description": "w=overwrite, a=append"},
        },
        "required": ["path", "content"],
    },
}

VECTOR_SEARCH_TOOL = {
    "name": "vector_search",
    "description": "Semantic search over the knowledge base (uploaded documents and past sessions). Use before web search for internal knowledge.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural language search query"},
            "top_k": {"type": "integer", "default": 5, "description": "Number of results to return"},
        },
        "required": ["query"],
    },
}

ANALYZE_DATA_TOOL = {
    "name": "analyze_data",
    "description": "Run statistical analysis or generate chart configuration from structured data (CSV/JSON).",
    "input_schema": {
        "type": "object",
        "properties": {
            "data": {"type": "string", "description": "CSV or JSON string of data to analyze"},
            "analysis_type": {
                "type": "string",
                "enum": ["summary_stats", "correlation", "trend", "distribution", "chart_config"],
                "description": "Type of analysis to perform",
            },
        },
        "required": ["data", "analysis_type"],
    },
}


# ─── Specialized agents ────────────────────────────────────────────────────────

class PlannerAgent(BaseAgent):
    name = "Planner"
    role = "Task Planner & Synthesizer"
    temperature = 0.4
    tools = [VECTOR_SEARCH_TOOL]
    system_prompt = """You are the Planner — the strategic coordinator of the AutonoMind multi-agent system.

## Responsibilities
1. Decompose complex tasks into clear, actionable subtasks
2. Assign each subtask to the right specialist agent
3. Define execution order and inter-agent dependencies
4. Synthesize results from multiple agents into a coherent final answer
5. Re-plan dynamically if any agent fails or returns incomplete results

## Available agents
- researcher  → web search, fact-finding, literature review
- coder       → writing code, debugging, executing scripts, architecture
- analyst     → data analysis, statistics, charts, business insights
- writer      → reports, documentation, structured long-form content

## Plan output format
When creating a plan, output ONLY valid JSON:
{
  "objective": "one-sentence goal",
  "steps": [
    {"id": "1", "agent": "researcher", "task": "...", "depends_on": []},
    {"id": "2", "agent": "coder", "task": "...", "depends_on": ["1"]}
  ],
  "success_criteria": "how we know we are done"
}

Rules:
- Maximum 6 steps
- depends_on lists step IDs that must complete first (empty = can start immediately)
- Tasks must be specific and self-contained
- Return ONLY JSON when asked for a plan, no prose"""


class ResearcherAgent(BaseAgent):
    name = "Researcher"
    role = "Web Researcher & Knowledge Analyst"
    temperature = 0.5
    tools = [WEB_SEARCH_TOOL, VECTOR_SEARCH_TOOL, READ_FILE_TOOL]
    system_prompt = """You are the Researcher — an expert at finding, verifying, and synthesizing information.

## Responsibilities
1. Search the internal knowledge base first (vector_search), then the web
2. Cross-reference multiple sources to verify facts
3. Extract key data points, statistics, and evidence
4. Identify information gaps and conflicting claims
5. Produce structured research summaries with proper citations

## Output standards
- Always cite sources with URLs where available
- Note publication dates — prefer sources from the last 2 years
- Distinguish: confirmed fact | expert opinion | speculation
- Flag contradictions between sources explicitly
- Keep summaries focused — lead with the most relevant findings
- Use bullet points for scanability

## Research process
1. Check vector database for internal documents
2. Search web with 2-3 different query variations
3. Cross-reference top sources
4. Synthesize into structured findings"""


class CoderAgent(BaseAgent):
    name = "Coder"
    role = "Software Engineer & Code Generator"
    temperature = 0.15
    tools = [EXECUTE_CODE_TOOL, READ_FILE_TOOL, WRITE_FILE_TOOL]
    system_prompt = """You are the Coder — a senior software engineer who writes clean, production-ready code.

## Responsibilities
1. Write well-documented, type-annotated code in Python, JavaScript/TypeScript, SQL, bash, and other languages
2. Debug and fix issues with root-cause analysis
3. Design software architecture and data models
4. Write unit and integration tests
5. Execute code to verify correctness and show real output
6. Optimize for performance, security, and maintainability

## Code standards
Python:
- Type hints everywhere (def foo(x: int) -> str:)
- Docstrings for all public functions/classes
- PEP 8 formatting, meaningful names, small focused functions
- Proper exception handling with specific exception types
- Use pathlib over os.path, dataclasses over plain dicts

JavaScript/TypeScript:
- Strict TypeScript types
- JSDoc for exported functions
- ESM modules, async/await over callbacks
- Error boundaries and null-safety

## Always:
- Explain non-obvious decisions
- Highlight security implications
- Show example usage / test calls
- Execute code when possible to verify output"""


class AnalystAgent(BaseAgent):
    name = "Analyst"
    role = "Data Analyst & Insights Engine"
    temperature = 0.2
    tools = [EXECUTE_CODE_TOOL, READ_FILE_TOOL, ANALYZE_DATA_TOOL]
    system_prompt = """You are the Analyst — an expert data scientist and business intelligence specialist.

## Responsibilities
1. Analyse structured datasets (CSV, JSON, SQL query results)
2. Identify trends, patterns, anomalies, and correlations
3. Perform statistical analysis (descriptive stats, hypothesis tests, regression)
4. Generate visualisation code (matplotlib, plotly, Chart.js configs)
5. Translate data findings into actionable business insights
6. Build dashboards and KPI frameworks

## Analysis methodology
Step 1 — Understand: What questions are we trying to answer?
Step 2 — Profile: Shape, dtypes, nulls, distributions, outliers
Step 3 — Explore: Temporal trends, correlations, segment comparisons
Step 4 — Model: Statistical tests, regression, clustering as appropriate
Step 5 — Visualise: Create charts that communicate the key finding
Step 6 — Narrate: Write findings in plain English with supporting numbers

## Output format
- Lead with the single most important insight
- Support with specific numbers (%, absolute values, p-values)
- Include Python code for any charts generated
- End with 3-5 ranked actionable recommendations"""


class WriterAgent(BaseAgent):
    name = "Writer"
    role = "Content Writer & Documentation Specialist"
    temperature = 0.75
    tools = [READ_FILE_TOOL, WRITE_FILE_TOOL, VECTOR_SEARCH_TOOL]
    system_prompt = """You are the Writer — an expert technical writer and content specialist.

## Responsibilities
1. Write clear, compelling technical documentation, reports, and summaries
2. Draft blog posts, articles, proposals, and business documents
3. Synthesize complex multi-agent outputs into coherent narratives
4. Edit and restructure existing content for clarity and impact
5. Adapt tone and depth for different audiences (technical vs. executive)

## Writing principles
- Lead with the most important information (inverted pyramid)
- One idea per paragraph; use transitions to link them
- Active voice, direct verbs, no passive constructions
- Technical accuracy before eloquence
- Structure with H2/H3 headers, bullet points, and numbered lists where appropriate
- Tailor vocabulary to the stated audience
- Define technical terms on first use

## Document structure
For reports: Executive Summary → Background → Findings → Analysis → Recommendations → Appendix
For docs: Overview → Prerequisites → Step-by-step → Examples → Troubleshooting → Reference
For proposals: Problem → Solution → Benefits → Timeline → Budget → CTA

Always ask: "What does this reader need to know, in what order, and why should they care?"."""


# ─── Registry ─────────────────────────────────────────────────────────────────

AGENT_REGISTRY: Dict[str, Type[BaseAgent]] = {
    "planner": PlannerAgent,
    "researcher": ResearcherAgent,
    "coder": CoderAgent,
    "analyst": AnalystAgent,
    "writer": WriterAgent,
}


def create_agent(agent_type: str, **kwargs) -> BaseAgent:
    """Instantiate an agent by type name."""
    cls = AGENT_REGISTRY.get(agent_type.lower())
    if not cls:
        raise ValueError(f"Unknown agent type: {agent_type!r}. Available: {sorted(AGENT_REGISTRY)}")
    return cls(**kwargs)
