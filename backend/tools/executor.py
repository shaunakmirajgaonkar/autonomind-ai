"""
Tool Executor — runs tools invoked by agent LLM calls.
Implements: web_search, execute_code, read_file, write_file, vector_search, analyze_data.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from config import settings
from utils.logger import logger

_log = logger.bind(component="tool_executor")


class ToolExecutionError(Exception):
    pass


async def execute_tool(name: str, inputs: dict, memory_manager=None) -> str:
    """Dispatch a tool call by name and return a string result."""
    _log.info("executing", tool=name, inputs=str(inputs)[:100])
    try:
        if name == "web_search":
            return await _web_search(**inputs)
        elif name == "execute_code":
            return await _execute_code(**inputs)
        elif name == "read_file":
            return _read_file(**inputs)
        elif name == "write_file":
            return _write_file(**inputs)
        elif name == "vector_search":
            if memory_manager is None:
                return "Vector search unavailable — memory manager not initialized"
            results = await memory_manager.vector_search(inputs.get("query", ""), inputs.get("top_k", 5))
            return json.dumps(results, indent=2)
        elif name == "analyze_data":
            return await _analyze_data(**inputs)
        else:
            return f"Unknown tool: {name}"
    except ToolExecutionError as e:
        return f"Tool error: {e}"
    except Exception as e:
        _log.error("tool_failed", tool=name, error=str(e))
        return f"Tool '{name}' failed: {e}"


# ─── Web search ───────────────────────────────────────────────────────────────

async def _web_search(query: str, num_results: int = 5) -> str:
    """DuckDuckGo instant answer API (no key required) + HTML fallback."""
    num_results = min(max(1, num_results), 10)

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        # Try DuckDuckGo JSON API
        try:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_redirect": 1, "no_html": 1},
                headers={"User-Agent": "AutonoMind/1.0"},
            )
            data = resp.json()

            results = []
            # Abstract (top result)
            if data.get("AbstractText"):
                results.append({
                    "title": data.get("Heading", ""),
                    "url": data.get("AbstractURL", ""),
                    "snippet": data["AbstractText"][:500],
                })
            # Related topics
            for topic in data.get("RelatedTopics", [])[:num_results - len(results)]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append({
                        "title": topic.get("Text", "")[:80],
                        "url": topic.get("FirstURL", ""),
                        "snippet": topic.get("Text", "")[:300],
                    })

            if results:
                lines = [f"Search results for: {query}\n"]
                for i, r in enumerate(results[:num_results], 1):
                    lines.append(f"{i}. {r['title']}")
                    lines.append(f"   URL: {r['url']}")
                    lines.append(f"   {r['snippet']}\n")
                return "\n".join(lines)
        except Exception:
            pass

        # Fallback: DuckDuckGo HTML scrape (basic)
        try:
            resp = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0 AutonoMind/1.0"},
            )
            # Very basic extraction — just return raw text snippet
            text = resp.text
            # Find result snippets between <a class="result__snippet"> tags
            import re
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', text, re.DOTALL)
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', text, re.DOTALL)
            urls = re.findall(r'class="result__url"[^>]*>(.*?)</a>', text, re.DOTALL)

            def clean(s: str) -> str:
                return re.sub(r"<[^>]+>", "", s).strip()

            lines = [f"Search results for: {query}\n"]
            for i, (title, url, snippet) in enumerate(zip(titles, urls, snippets), 1):
                if i > num_results:
                    break
                lines.append(f"{i}. {clean(title)}")
                lines.append(f"   URL: https://{clean(url).strip()}")
                lines.append(f"   {clean(snippet)}\n")
            return "\n".join(lines) if len(lines) > 1 else f"No results found for: {query}"
        except Exception as e:
            return f"Web search failed: {e}"


# ─── Code execution ───────────────────────────────────────────────────────────

async def _execute_code(code: str, language: str = "python") -> str:
    """Execute code in a subprocess with timeout and output capture."""
    timeout = settings.code_execution_timeout

    if language == "python":
        return await _run_python(code, timeout)
    elif language == "bash":
        return await _run_bash(code, timeout)
    else:
        raise ToolExecutionError(f"Unsupported language: {language}")


async def _run_python(code: str, timeout: int) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, tmp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            return f"Execution timed out after {timeout}s"

        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()

        parts = []
        if out:
            parts.append(f"Output:\n{out}")
        if err:
            parts.append(f"Stderr:\n{err}")
        if proc.returncode != 0 and not parts:
            parts.append(f"Process exited with code {proc.returncode}")
        return "\n\n".join(parts) or "Code executed with no output"
    finally:
        os.unlink(tmp_path)


async def _run_bash(code: str, timeout: int) -> str:
    proc = await asyncio.create_subprocess_shell(
        code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        return f"Bash execution timed out after {timeout}s"

    out = stdout.decode("utf-8", errors="replace").strip()
    err = stderr.decode("utf-8", errors="replace").strip()
    return f"{out}\n{err}".strip() or f"Exited with code {proc.returncode}"


# ─── File operations ──────────────────────────────────────────────────────────

def _read_file(path: str, encoding: str = "utf-8") -> str:
    p = Path(path)
    if not p.exists():
        raise ToolExecutionError(f"File not found: {path}")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise ToolExecutionError(f"File too large ({size_mb:.1f} MB). Max: {settings.max_file_size_mb} MB")
    return p.read_text(encoding=encoding, errors="replace")


def _write_file(path: str, content: str, mode: str = "w") -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode, encoding="utf-8") as f:
        f.write(content)
    return f"Written {len(content)} chars to {path}"


# ─── Data analysis ────────────────────────────────────────────────────────────

async def _analyze_data(data: str, analysis_type: str) -> str:
    """Run analysis by executing a generated Python snippet."""
    code_map = {
        "summary_stats": f"""
import json, io
try:
    import pandas as pd
    df = pd.read_csv(io.StringIO('''{data[:5000]}'''))
    print(df.describe().to_string())
    print("\\nNull counts:\\n", df.isnull().sum().to_string())
    print("\\nDtypes:\\n", df.dtypes.to_string())
except Exception as e:
    print(f"Error: {{e}}")
""",
        "correlation": f"""
import io
try:
    import pandas as pd
    df = pd.read_csv(io.StringIO('''{data[:5000]}'''))
    numeric = df.select_dtypes(include='number')
    print("Correlation matrix:")
    print(numeric.corr().round(3).to_string())
except Exception as e:
    print(f"Error: {{e}}")
""",
        "chart_config": f"""
import io, json
try:
    import pandas as pd
    df = pd.read_csv(io.StringIO('''{data[:5000]}'''))
    cols = df.columns.tolist()
    x_col = cols[0]
    y_cols = [c for c in cols[1:] if pd.api.types.is_numeric_dtype(df[c])][:3]
    config = {{
        "type": "line",
        "data": {{
            "labels": df[x_col].astype(str).tolist()[:50],
            "datasets": [
                {{"label": c, "data": df[c].tolist()[:50]}}
                for c in y_cols
            ]
        }},
        "options": {{"responsive": True, "plugins": {{"legend": {{"position": "top"}}}}}}
    }}
    print(json.dumps(config, indent=2))
except Exception as e:
    print(f"Error: {{e}}")
""",
    }

    code = code_map.get(analysis_type, f'print("Unknown analysis type: {analysis_type}")')
    return await _run_python(code, timeout=15)
