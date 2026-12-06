"""Opt-in live model tests over real MCP stdio subprocess transport.

Skipped by default (``pyproject.toml`` adds ``-m 'not live'``).
Uses the real repo ``config.yaml`` (``neon`` / ``hydrogen``) while keeping
``VIS_CASES_DIR`` strictly isolated in a pytest temp dir.

Run explicitly once provider billing / bridge is live:
    uv run --no-project --with pytest --with pytest-asyncio --with mcp --with pydantic \
        --with httpx --with instructor --with pyyaml --with tenacity --with rich \
        python -m pytest tests/test_99_live.py -v -m live
"""
from __future__ import annotations

import os
import re
import time
import uuid

import pytest
import pytest_asyncio

from conftest import REPO_ROOT, make_callers, session_task_context
from test_mcp_stdio import OWNER, RECOMMENDER, _assumptions, _charter, _evidence, _prose


@pytest_asyncio.fixture
async def live_mcp_ok(vis_cases_dir):
    if not os.getenv("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY not set in environment")
    async with session_task_context(vis_cases_dir, REPO_ROOT / "config.yaml", strip_keys=False) as session:
        _, ok = make_callers(session)
        yield ok


def _assert_stored(step_text: str, model_id: str) -> None:
    if f"{model_id}: stored" not in step_text:
        if "402" in step_text or "Payment Required" in step_text:
            pytest.fail(f"Live provider billing blocked (HTTP 402): {step_text[:400]}")
        raise AssertionError(f"Live draft did not store for {model_id}: {step_text[:500]}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_ask_all_smoke(live_mcp_ok):
    t0 = time.perf_counter()
    text = await live_mcp_ok("ask-all", {
        "question": "Reply with one concise sentence naming the key risk of a single-channel pilot.",
        "only": ["neon"],
    })
    elapsed = time.perf_counter() - t0
    if "ERROR" in text and ("402" in text or "Payment Required" in text):
        pytest.fail(f"Live ask-all billing blocked (HTTP 402): {text[:400]}")
    assert "ERROR" not in text, text[:500]
    assert elapsed < 30, f"ask-all latency too high: {elapsed:.2f}s"


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_draft_with_repeatability_and_latency(live_mcp_ok):
    """Run two identical live Quick VIS drafts (neon staff + hydrogen red_team) and compare gates."""

    async def _run_once(tag: str) -> tuple[str, float]:
        case_id = f"live-rep-{tag}-{uuid.uuid4().hex[:6]}"
        t0 = time.perf_counter()

        await live_mcp_ok("vis-start", {
            "charter": _charter(case_id),
            "staff_model": "neon",
            "by": RECOMMENDER,
            "role": "human",
            "family": "human",
        })
        hyp_out = await live_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "hypotheses",
            "draft_with": ["neon"],
            "draft_role": "staff",
        })
        _assert_stored(hyp_out, "neon")

        await live_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "assumptions",
            "payload": _assumptions(),
            "by": "neon",
            "role": "staff",
            "family": "google-neon",
        })
        await live_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "evidence",
            "payload": _evidence(),
            "by": "neon",
            "role": "staff",
            "family": "google-neon",
        })
        est_out = await live_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "estimate",
            "draft_with": ["neon"],
            "draft_role": "staff",
        })
        _assert_stored(est_out, "neon")

        red_out = await live_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "red_team",
            "draft_with": ["hydrogen"],
            "draft_role": "red_team",
        })
        _assert_stored(red_out, "hydrogen")

        await live_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "prose",
            "payload": _prose(),
            "by": "neon",
            "role": "staff",
            "family": "google-neon",
        })
        gate_text = await live_mcp_ok("vis-gate", {"case_id": case_id})
        elapsed = time.perf_counter() - t0
        m = re.search(r"\*\*Gate:\*\*\s*(GO|LEARN|STOP)\b", gate_text)
        assert m, f"Unexpected gate output: {gate_text[:400]}"
        return m.group(1), elapsed

    rec1, t1 = await _run_once("a")
    rec2, t2 = await _run_once("b")
    assert rec1 == rec2, f"Live gate not repeatable: {rec1} ({t1:.2f}s) vs {rec2} ({t2:.2f}s)"
    assert max(t1, t2) < 90, f"Live Quick VIS run exceeded 90s budget: {t1:.2f}s / {t2:.2f}s"


@pytest_asyncio.fixture
async def live_staff_mcp_ok(vis_cases_dir):
    missing = [v for v in ("VIS_STAFF_BASE_URL", "VIS_STAFF_API_KEY", "VIS_STAFF_MODEL_ID")
               if not (os.getenv(v) or "").strip()]
    if missing:
        pytest.skip(f"Custom staff env var(s) not set: {', '.join(missing)}")
    async with session_task_context(vis_cases_dir, REPO_ROOT / "config.yaml", strip_keys=False) as session:
        _, ok = make_callers(session)
        yield ok


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_custom_staff_ask_all_smoke(live_staff_mcp_ok):
    t0 = time.perf_counter()
    text = await live_staff_mcp_ok("ask-all", {
        "question": "Reply with one concise sentence naming the key risk of a single-channel pilot.",
        "only": ["staff"],
    })
    elapsed = time.perf_counter() - t0
    assert "ERROR" not in text, text[:500]
    assert elapsed < 60, f"staff ask-all latency too high: {elapsed:.2f}s"


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_custom_staff_quick_vis(live_staff_mcp_ok):
    """Run Quick VIS over real MCP stdio with the configured custom staff voice."""
    case_id = f"live-staff-{uuid.uuid4().hex[:6]}"
    t0 = time.perf_counter()
    await live_staff_mcp_ok("vis-start", {
        "charter": _charter(case_id),
        "by": RECOMMENDER,
        "role": "human",
        "family": "human",
    })
    hyp_out = await live_staff_mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "hypotheses",
        "draft_with": ["staff"],
        "draft_role": "staff",
    })
    _assert_stored(hyp_out, "staff")

    await live_staff_mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "assumptions",
        "payload": _assumptions(),
        "by": "staff",
        "role": "staff",
        "family": "custom-staff",
    })
    await live_staff_mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "evidence",
        "payload": _evidence(),
        "by": "staff",
        "role": "staff",
        "family": "custom-staff",
    })
    est_out = await live_staff_mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "estimate",
        "draft_with": ["staff"],
        "draft_role": "staff",
    })
    _assert_stored(est_out, "staff")

    if (os.getenv("GEMINI_API_KEY") or "").strip():
        red_out = await live_staff_mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "red_team",
            "draft_with": ["hydrogen"],
            "draft_role": "red_team",
        })
        _assert_stored(red_out, "hydrogen")

    await live_staff_mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "prose",
        "payload": _prose(),
        "by": "staff",
        "role": "staff",
        "family": "custom-staff",
    })
    gate_text = await live_staff_mcp_ok("vis-gate", {"case_id": case_id})
    elapsed = time.perf_counter() - t0
    assert re.search(r"\*\*Gate:\*\*\s*(GO|LEARN|STOP)\b", gate_text), gate_text[:400]
    assert elapsed < 120, f"Live staff Quick VIS run exceeded 120s budget: {elapsed:.2f}s"
