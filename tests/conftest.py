"""Shared MCP stdio subprocess fixtures for VIS-MCP transport and live tests.

Existing unit/in-process suites (test_smoke, test_core, test_case, test_aar) run
directly against Python modules or ``server.call_tool``. These fixtures spawn the
real ``server.py`` subprocess over MCP stdio while isolating ``VIS_CASES_DIR`` and
``VIS_CONFIG`` so production ``~/.vis/cases`` and external API keys are untouched
during offline runs.
"""
from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

import pytest
import pytest_asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parent.parent

_TEST_CONFIG_YAML = """\
api_keys:
  openai_compat: ${VIS_STAFF_API_KEY}
  google: ${GEMINI_API_KEY}

models:
  - id: staff
    name: Custom Staff Model
    provider: openai_compat
    base_url: ${VIS_STAFF_BASE_URL}
    api_key: ${VIS_STAFF_API_KEY}
    model_id: ${VIS_STAFF_MODEL_ID}
    family: custom-staff
    temperature: 0.3
    timeout: 180
  - id: challenger
    name: Sovereign Red Team Challenger
    provider: openai_compat
    base_url: ${VIS_RED_BASE_URL}
    api_key: ${VIS_RED_API_KEY}
    model_id: ${VIS_RED_MODEL_ID}
    family: custom-red-challenger
    temperature: 0.4
    timeout: 180
  - id: skeptic
    name: Sovereign Red Team Skeptic
    provider: openai_compat
    base_url: ${VIS_RED2_BASE_URL}
    api_key: ${VIS_RED2_API_KEY}
    model_id: ${VIS_RED2_MODEL_ID}
    family: custom-red-skeptic
    temperature: 0.4
    timeout: 180
  - id: neon
    name: Gemini 4 Neon
    provider: google
    model_id: gemini-4-neon
    family: google-neon
    temperature: 0.3
    timeout: 180
  - id: hydrogen
    name: Gemini 4 Hydrogen
    provider: google
    model_id: gemini-4-hydrogen
    family: google-hydrogen
    temperature: 0.4
    timeout: 180

defaults:
  timeout: 180
  max_tokens: 4096
  draft_max_tokens: 16000
  staff_model: staff
  red_team: [neon, hydrogen]
"""


def extract_text(result: Any) -> str:
    """VIS-MCP returns plain text / Markdown in content[0].text (never structuredContent)."""
    parts = []
    for item in getattr(result, "content", []) or []:
        if getattr(item, "type", None) == "text":
            parts.append(item.text)
    return "\n".join(parts)


def is_refused(text: str) -> bool:
    """VIS-MCP returns validation/authority refusals as 'Refused — ...' text."""
    return text.lstrip().startswith("Refused")


@asynccontextmanager
async def open_mcp_session(
    cases_dir: Path,
    config_path: Path,
    strip_keys: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
):
    """Spawn ``python server.py`` over stdio with isolated storage and config."""
    env = dict(os.environ)
    env["VIS_CASES_DIR"] = str(cases_dir)
    env["VIS_CONFIG"] = str(config_path)
    if strip_keys:
        for key in (
            "GEMINI_API_KEY", "OPENROUTER_API_KEY", "XAI_API_KEY", "ANTHROPIC_API_KEY",
            "VIS_STAFF_BASE_URL", "VIS_STAFF_API_KEY", "VIS_STAFF_MODEL_ID",
            "VIS_RED_BASE_URL", "VIS_RED_API_KEY", "VIS_RED_MODEL_ID",
            "VIS_RED2_BASE_URL", "VIS_RED2_API_KEY", "VIS_RED2_MODEL_ID",
            "VIS_RED_TEAM_MODELS",
            "VIS_EVIDENCE_SINK_DIR", "VIS_EVIDENCE_SINK_URL", "VIS_EVIDENCE_SINK_TOKEN",
        ):
            env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    params = StdioServerParameters(
        command=sys.executable,
        args=["server.py"],
        cwd=str(REPO_ROOT),
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


def make_callers(
    session: ClientSession,
) -> Tuple[
    Callable[[str, Optional[Dict[str, Any]]], Awaitable[Tuple[str, bool]]],
    Callable[[str, Optional[Dict[str, Any]]], Awaitable[str]],
]:
    """Return ``(mcp_call, mcp_ok)`` callables bound to a live ClientSession."""

    async def _call(name: str, args: Optional[Dict[str, Any]] = None) -> Tuple[str, bool]:
        res = await session.call_tool(name, args or {})
        text = extract_text(res)
        return text, is_refused(text)

    async def _ok(name: str, args: Optional[Dict[str, Any]] = None) -> str:
        text, refused = await _call(name, args)
        if refused:
            raise AssertionError(f"{name} refused: {text[:600]}")
        return text

    return _call, _ok


@pytest.fixture(scope="session")
def vis_cases_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("vis_cases")


@pytest.fixture(scope="session")
def vis_config_path(tmp_path_factory) -> Path:
    cfg = tmp_path_factory.mktemp("vis_config") / "config.yaml"
    cfg.write_text(_TEST_CONFIG_YAML, encoding="utf-8")
    return cfg


@asynccontextmanager
async def session_task_context(cases_dir: Path, config_path: Path, strip_keys: bool = True):
    """Run ``open_mcp_session`` inside one dedicated asyncio.Task so anyio cancel scopes match."""
    ready: asyncio.Future[ClientSession] = asyncio.get_running_loop().create_future()
    stop = asyncio.Event()

    async def _runner() -> None:
        try:
            async with open_mcp_session(cases_dir, config_path, strip_keys=strip_keys) as session:
                ready.set_result(session)
                await stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)

    task = asyncio.create_task(_runner())
    session = await ready
    try:
        yield session
    finally:
        stop.set()
        await task


@pytest_asyncio.fixture
async def mcp_session(vis_cases_dir: Path, vis_config_path: Path):
    """Per-test offline MCP stdio ClientSession (isolated VIS_CASES_DIR, API keys stripped)."""
    async with session_task_context(vis_cases_dir, vis_config_path, strip_keys=True) as session:
        yield session


@pytest_asyncio.fixture
async def mcp_call(mcp_session: ClientSession):
    call, _ = make_callers(mcp_session)
    return call


@pytest_asyncio.fixture
async def mcp_ok(mcp_session: ClientSession):
    _, ok = make_callers(mcp_session)
    return ok
