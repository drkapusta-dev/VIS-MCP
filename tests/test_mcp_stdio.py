"""SOTA offline MCP stdio subprocess E2E suite for VIS-MCP.

Complements the 73 fast unit/in-process tests by exercising the real ``server.py``
process boundary over ``mcp.client.stdio``:
- tool discovery and fail-closed key handling over stdio
- complete Quick VIS lifecycle -> receipt -> after-action -> lessons pack -> reload on next case
- both ``{"items": [...]}`` and bare-list payloads across ``vis-step``
- cross-session persistence, upstream stage invalidation, role guards, and post-AAR stage freeze
- strict ``VIS_CASES_DIR`` isolation (zero writes to ``~/.vis/cases``)
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

import pytest

from conftest import make_callers, open_mcp_session

OWNER = "Alice Owner"
RECOMMENDER = "Bob Staff"


def _d(days: int = 0) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _charter(case_id: str, owner: str = OWNER, tags: List[str] | None = None) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "mode": "quick",
        "intent": {
            "why": "Verify VIS transport and gating end-to-end.",
            "what": "Exercise full decision lifecycle over MCP stdio.",
            "by_when": _d(30),
            "constraints": ["budget <= 20k", "reversible pilot only"],
            "statement": "Validate stdio transport cleanly. Keep production state isolated.",
        },
        "question": {
            "decision_maker": owner,
            "action": "run a bounded stdio transport pilot",
            "by_when": _d(30),
            "constraints": ["budget <= 20k"],
            "outcome": "validated E2E pipeline",
        },
        "roles": {"decision_owner": owner, "recommender": RECOMMENDER},
        "deadline": _d(30),
        "reversibility": "reversible",
        "reversibility_set_by": owner,
        "statements": [
            {"text": "73 offline core tests pass.", "label": "fact", "source_ref": "ci:pytest-core"},
        ],
        "tags": tags if tags is not None else ["stdio", "transport"],
    }


def _hypotheses() -> Dict[str, Any]:
    return {
        "items": [
            {
                "id": "H1",
                "title": "Bounded paid pilot first",
                "kind": "preferred",
                "assumptions": ["channel demand exists", "onboarding fits 2 weeks"],
                "probe_variable": "paid_signups",
                "kill_tests": [
                    {"text": "pre-sell 12 seats", "variable": "paid_signups", "reject_if": "< 12 seats"}
                ],
                "proposed_by": RECOMMENDER,
            },
            {
                "id": "H2",
                "title": "Partner co-sell first",
                "kind": "alternative",
                "assumptions": ["partner shares pipeline"],
                "probe_variable": "partner_leads",
                "kill_tests": [
                    {"text": "partner outreach", "variable": "partner_leads", "reject_if": "< 8 leads"}
                ],
                "proposed_by": RECOMMENDER,
            },
            {
                "id": "H3",
                "title": "Defer rollout to next quarter",
                "kind": "minimal_change",
                "assumptions": [],
                "probe_variable": "waitlist_size",
                "kill_tests": [
                    {"text": "open waitlist", "variable": "waitlist_size", "reject_if": "< 25 signups"}
                ],
                "proposed_by": RECOMMENDER,
            },
        ]
    }


def _extra_hypothesis_list() -> List[Dict[str, Any]]:
    return [
        {
            "id": "H4",
            "title": "Self-serve sandbox outside current frame",
            "kind": "wildcard",
            "assumptions": ["docs are self-explanatory"],
            "probe_variable": "sandbox_activations",
            "kill_tests": [
                {"text": "7-day sandbox", "variable": "sandbox_activations", "reject_if": "< 15 active"}
            ],
            "proposed_by": RECOMMENDER,
        }
    ]


def _assumptions() -> Dict[str, Any]:
    return {
        "items": [
            {
                "id": "A1",
                "text": "Pilot conversion reflects paid demand.",
                "importance": "H",
                "confidence": "M",
                "owner": RECOMMENDER,
                "critical": True,
                "kill_indicator": {
                    "observable": "weekly paid conversions",
                    "threshold": "< 12 by day 14",
                    "cadence": "weekly",
                    "action": "STOP",
                    "tripped": False,
                },
            }
        ]
    }


def _evidence() -> Dict[str, Any]:
    return {
        "items": [
            {
                "id": "E1",
                "statement": "38 qualified teams requested early access.",
                "source_ref": "crm:early-access-2026",
                "cutoff": _d(0),
                "reliability": "H",
                "channel": "crm_inbound",
                "independence_group": "direct_sales",
            }
        ]
    }


def _estimate(percent: int = 78) -> Dict[str, Any]:
    return {"percent": percent, "reason": "Bounded pilot is reversible above the 70% bar."}


def _red_team() -> Dict[str, Any]:
    return {
        "premortem": "Early signups came from friendly alumni rather than cold buyers.",
        "strongest_argument": "Pipeline concentration inflates conversion signal.",
        "failure_scenarios": [
            {"text": "Zero non-alumni purchases in week 1", "watch_signal": "cold_checkout_rate < 2%"},
            {"text": "Onboarding drops before activation", "watch_signal": "setup_completion < 40%"},
        ],
        "mitigations": ["Separate cold vs alumni cohorts in CRM"],
        "biases": [
            {"bias": "availability", "note": "Potential bias risk: inbound requests skew warm.", "cites": ["E1"]}
        ],
    }


def _occam() -> Dict[str, Any]:
    return {
        "hypothesis": "H1",
        "answer": "Sell twelve pilot seats first.",
        "holds_if": "Cold customers want the channel.",
        "not_enough_if": "Only friends buy.",
        "passed_over": {"H3": "waiting tells us nothing about demand", "H2": "it rests on the partner's pipeline"},
    }


def _prose() -> Dict[str, Any]:
    return {
        "least_disproved_reason": "",
        "main_risks": ["Friendly-cohort bias masking true willingness to pay"],
        "recommendation_reason": "Low-cost reversible probe settles demand before larger commitment.",
        "next_action": {
            "action": "Launch 14-day bounded pilot for cold cohort",
            "owner": RECOMMENDER,
            "deadline": _d(14),
            "success_metric": ">= 12 paid cold conversions",
            "kill_criterion": "< 12 paid conversions by day 14",
        },
        "ooda_trigger": "reassess when cold conversion rate falls below 2%",
    }


STAFF_STAGES = [
    ("hypotheses", _hypotheses),
    ("occam", _occam),
    ("assumptions", _assumptions),
    ("evidence", _evidence),
    ("estimate", lambda: _estimate(78)),
    ("prose", _prose),
]


async def _run_staff_stages(mcp_ok, case_id: str, extra_hyp: bool = False) -> None:
    for stage, make in STAFF_STAGES:
        await mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": stage,
            "payload": make(),
            "by": "mcp-staff-client",
            "role": "staff",
            "family": "test-staff",
        })
    if extra_hyp:
        # Bare list payload also works cleanly via vis_case._items()
        await mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "hypotheses_add",
            "payload": _extra_hypothesis_list(),
            "by": "mcp-staff-client",
            "role": "staff",
            "family": "test-staff",
        })
        # H4 needs fewer assumptions than H1, so the Occam answer has to say why it is passed over.
        occam = _occam()
        occam["passed_over"]["H4"] = "a sandbox shows use, not willingness to pay"
        await mcp_ok("vis-step", {
            "case_id": case_id,
            "stage": "occam",
            "payload": occam,
            "by": "mcp-staff-client",
            "role": "staff",
            "family": "test-staff",
        })
    # Independent red-team family voice (note family != "test-staff")
    await mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "red_team",
        "payload": _red_team(),
        "by": "red-challenger",
        "role": "red_team",
        "family": "independent-red",
    })


@pytest.mark.asyncio
async def test_stdio_discovery_models_and_fail_closed_ask(mcp_session, mcp_ok, mcp_call):
    tools_result = await mcp_session.list_tools()
    tool_names = {t.name for t in tools_result.tools}
    expected = {
        "ask-all", "list-models", "vis-start", "vis-step", "vis-gate",
        "vis-decide", "vis-brief", "vis-show", "vis-aar", "vis-lesson",
    }
    assert expected <= tool_names

    models_text = await mcp_ok("list-models", {})
    assert "`staff`" in models_text and "`neon`" in models_text and "`hydrogen`" in models_text
    assert "`challenger`" in models_text and "`skeptic`" in models_text
    assert "family custom-staff" in models_text
    assert "family custom-red-challenger" in models_text
    assert "family custom-red-skeptic" in models_text

    # API keys and custom endpoint vars are stripped in offline stdio fixture -> ask-all fails closed cleanly
    ask_text, refused = await mcp_call("ask-all", {"question": "ping", "only": ["neon"]})
    assert not refused
    assert "ERROR" in ask_text and "GEMINI_API_KEY" in ask_text

    staff_text, staff_refused = await mcp_call("ask-all", {"question": "ping", "only": ["staff"]})
    assert not staff_refused
    assert "ERROR" in staff_text and "VIS_STAFF_" in staff_text

    red_text, red_refused = await mcp_call("ask-all", {"question": "ping", "only": ["challenger", "skeptic"]})
    assert not red_refused
    assert "ERROR" in red_text and "VIS_RED_" in red_text and "VIS_RED2_" in red_text


@pytest.mark.asyncio
async def test_stdio_full_quick_lifecycle_receipt_and_lessons_pack(mcp_ok, mcp_call, vis_cases_dir: Path):
    case_id = f"stdio-e2e-{uuid.uuid4().hex[:8]}"
    start_text = await mcp_ok("vis-start", {
        "charter": _charter(case_id, tags=["stdio"]),
        "by": RECOMMENDER,
        "role": "human",
        "family": "human",
    })
    assert f"# {case_id} — quick VIS · reversible" in start_text

    await _run_staff_stages(mcp_ok, case_id, extra_hyp=True)

    gate_text = await mcp_ok("vis-gate", {"case_id": case_id})
    assert "**Gate:** GO · 78 % (+8 against 70 %) · allowed GO, LEARN, STOP" in gate_text
    assert "**Hypotheses:** 4" in gate_text

    decide_text = await mcp_ok("vis-decide", {
        "case_id": case_id,
        "choice": "GO",
        "by": OWNER,
        "reason": "Clear 8-point headroom above 70% bar.",
    })
    assert f"**Decision:** GO by {OWNER}" in decide_text

    brief_text = await mcp_ok("vis-brief", {"case_id": case_id, "aar_date": _d(30)})
    m = re.search(r"Receipt:\s*`([0-9a-f]{64})`", brief_text)
    assert m, f"vis-brief output missing 64-hex receipt hash:\n{brief_text[:500]}"
    receipt_hash = m.group(1)

    show_text = await mcp_ok("vis-show", {"case_id": case_id})
    assert f"**Receipt:** `{receipt_hash}`" in show_text

    aar_text = await mcp_ok("vis-aar", {
        "case_id": case_id,
        "by": OWNER,
        "planned": "12 cold conversions in 14 days",
        "happened": "15 cold conversions recorded",
        "learned": "Cold vs alumni split prevented false positive",
        "next_step": "Expand cold channel budget",
        "outcome": "held",
        "failed_stage": "none",
    })
    assert "After-action recorded as a new record" in aar_text
    assert f"**Receipt:** `{receipt_hash}`" in aar_text

    # Lessons loop over stdio: propose -> reject non-owner accept -> owner accept -> reload on next case
    prop_text = await mcp_ok("vis-lesson", {
        "action": "propose",
        "case_id": case_id,
        "by": RECOMMENDER,
        "stage": "evidence",
        "kind": "check",
        "text": "Always segment cold inbound from alumni referrals.",
    })
    assert "proposed (PROPOSED)" in prop_text

    denied_text, denied_refused = await mcp_call("vis-lesson", {
        "action": "accept",
        "lesson_id": "L1",
        "by": RECOMMENDER,
    })
    assert denied_refused and "decision owner" in denied_text.lower()

    acc_text = await mcp_ok("vis-lesson", {
        "action": "accept",
        "lesson_id": "L1",
        "by": OWNER,
    })
    assert f"accepted by {OWNER}; the pack is now version 1" in acc_text

    list_text = await mcp_ok("vis-lesson", {"action": "list"})
    assert "Always segment cold inbound from alumni referrals." in list_text

    next_case_id = f"stdio-nxt-{uuid.uuid4().hex[:8]}"
    next_start = await mcp_ok("vis-start", {
        "charter": _charter(next_case_id, tags=["stdio"]),
        "by": RECOMMENDER,
        "role": "human",
        "family": "human",
    })
    assert "**lessons loaded:** L1" in next_start
    assert "Always segment cold inbound from alumni referrals." in next_start

    # Verify files were persisted strictly inside VIS_CASES_DIR and not ~/.vis/cases
    assert (vis_cases_dir / f"{case_id}.json").is_file()
    assert (vis_cases_dir / f"{case_id}.brief.md").is_file()
    assert (vis_cases_dir / "lessons_pack.jsonl").is_file()
    prod_dir = Path.home() / ".vis" / "cases"
    assert not (prod_dir / f"{case_id}.json").exists()


@pytest.mark.asyncio
async def test_stdio_cross_process_persistence_invalidation_and_lockdown(
    vis_cases_dir: Path, vis_config_path: Path
):
    case_id = f"stdio-inv-{uuid.uuid4().hex[:8]}"

    # Process 1: create case, gate GO, brief, record AAR -> no exception, clean disk state
    async with open_mcp_session(vis_cases_dir, vis_config_path) as s1:
        call1, ok1 = make_callers(s1)
        await ok1("vis-start", {
            "charter": _charter(case_id),
            "by": RECOMMENDER, "role": "human", "family": "human",
        })
        await _run_staff_stages(ok1, case_id)
        await ok1("vis-gate", {"case_id": case_id})

        # Non-owner decision must return 'Refused — ...' text rather than crashing transport
        text, refused = await call1("vis-decide", {
            "case_id": case_id, "choice": "GO", "by": "Mallory", "reason": "unauthorized",
        })
        assert refused and "decision owner" in text.lower()

    # Process 2 (fresh subprocess!): lower estimate below 70 -> invalidates prior gate -> LEARN
    async with open_mcp_session(vis_cases_dir, vis_config_path) as s2:
        call2, ok2 = make_callers(s2)
        await ok2("vis-step", {
            "case_id": case_id,
            "stage": "estimate",
            "payload": _estimate(62),
            "by": "mcp-staff-client",
            "role": "staff",
            "family": "test-staff",
        })
        gate2 = await ok2("vis-gate", {"case_id": case_id})
        assert "**Gate:** LEARN · 62 % (-8 against 70 %) · allowed LEARN, STOP" in gate2

        # Proceed with LEARN -> brief -> AAR -> post-AAR stage freeze
        await ok2("vis-decide", {
            "case_id": case_id, "choice": "LEARN", "by": OWNER, "reason": "Gather more evidence first.",
        })
        await ok2("vis-brief", {"case_id": case_id, "aar_date": _d(14)})
        await ok2("vis-aar", {
            "case_id": case_id, "by": OWNER,
            "planned": "run discovery", "happened": "completed", "learned": "bar blocked premature GO",
            "next_step": "retest", "outcome": "not_observable", "failed_stage": "none",
        })
        frozen_text, frozen_refused = await call2("vis-step", {
            "case_id": case_id,
            "stage": "estimate",
            "payload": 90,
            "by": "mcp-staff-client",
            "role": "staff",
            "family": "test-staff",
        })
        assert frozen_refused and "after-action is recorded" in frozen_text.lower()

        saved = json.loads((vis_cases_dir / f"{case_id}.json").read_text(encoding="utf-8"))
        assert len(saved["after_actions"]) == 1
        assert saved["gate"]["recommendation"] == "LEARN"


@pytest.mark.asyncio
async def test_stdio_role_guards_and_strict_schema_refusals(mcp_ok, mcp_call):
    case_id = f"stdio-guard-{uuid.uuid4().hex[:8]}"
    await mcp_ok("vis-start", {
        "charter": _charter(case_id),
        "by": RECOMMENDER, "role": "human", "family": "human",
    })
    await _run_staff_stages(mcp_ok, case_id)

    # human_hand strictly rejects role='staff', then accepts role='human'
    bad_hh, bad_hh_refused = await mcp_call("vis-step", {
        "case_id": case_id,
        "stage": "human_hand",
        "payload": {"note": "spoofed"},
        "by": OWNER,
        "role": "staff",
        "family": "test-staff",
    })
    assert bad_hh_refused and "only a human" in bad_hh.lower()

    ok_hh = await mcp_ok("vis-step", {
        "case_id": case_id,
        "stage": "human_hand",
        "payload": {"note": "owner verified"},
        "by": OWNER,
        "role": "human",
        "family": "human",
    })
    assert f"human_hand: {OWNER} (human)" in ok_hh

    # BriefProse must refuse forbidden 'AI decided' wording over stdio
    bad_prose = _prose()
    bad_prose["recommendation_reason"] = "AI decided this option wins."
    bad_prose_txt, bad_prose_refused = await mcp_call("vis-step", {
        "case_id": case_id,
        "stage": "prose",
        "payload": bad_prose,
        "by": "mcp-staff-client",
        "role": "staff",
        "family": "test-staff",
    })
    assert bad_prose_refused and "does not validate" in bad_prose_txt.lower()


@pytest.mark.asyncio
async def test_stdio_lesson_reject_and_withdraw_lifecycle(tmp_path: Path, vis_config_path: Path):
    """Isolated stdio session verifying vis-lesson reject (PROPOSED) and withdraw (ACCEPTED)."""
    cases_dir = tmp_path / "lesson_rw_cases"
    case_id = f"stdio-lrw-{uuid.uuid4().hex[:8]}"

    async with open_mcp_session(cases_dir, vis_config_path) as session:
        call, ok = make_callers(session)
        await ok("vis-start", {
            "charter": _charter(case_id, tags=["stdio"]),
            "by": RECOMMENDER, "role": "human", "family": "human",
        })
        await _run_staff_stages(ok, case_id)
        await ok("vis-gate", {"case_id": case_id})
        await ok("vis-decide", {"case_id": case_id, "choice": "GO", "by": OWNER, "reason": "Clear headroom."})
        await ok("vis-brief", {"case_id": case_id, "aar_date": _d(30)})
        await ok("vis-aar", {
            "case_id": case_id, "by": OWNER,
            "planned": "12 cold conversions", "happened": "15 recorded",
            "learned": "Cold split worked", "next_step": "Scale",
            "outcome": "held", "failed_stage": "none",
        })

        # Propose L1 (to reject) and L2 (to accept, then withdraw)
        await ok("vis-lesson", {
            "action": "propose", "case_id": case_id, "by": RECOMMENDER,
            "stage": "evidence", "kind": "warning", "text": "Drop-off note specific to one vendor.",
        })
        await ok("vis-lesson", {
            "action": "propose", "case_id": case_id, "by": RECOMMENDER,
            "stage": "evidence", "kind": "check", "text": "Separate cold inbound from alumni referrals.",
        })

        # Non-owner cannot reject
        bad_rej, bad_rej_refused = await call("vis-lesson", {
            "action": "reject", "lesson_id": "L1", "by": RECOMMENDER, "reason": "not owner",
        })
        assert bad_rej_refused and "decision owner" in bad_rej.lower()

        # Owner rejects L1 without touching the pack
        rej_txt = await ok("vis-lesson", {
            "action": "reject", "lesson_id": "L1", "by": OWNER, "reason": "Too vendor-specific.",
        })
        assert f"Lesson L1 rejected by {OWNER}" in rej_txt
        assert "**Rejected:** 1" in rej_txt
        assert "**Proposed, waiting for the decision owner:** 1" in rej_txt
        assert not (cases_dir / "lessons_pack.jsonl").exists()

        # Owner accepts L2 -> pack v1 -> next case loads L2 (not L1)
        acc_txt = await ok("vis-lesson", {"action": "accept", "lesson_id": "L2", "by": OWNER})
        assert f"Lesson L2 accepted by {OWNER}; the pack is now version 1" in acc_txt

        case_2 = f"stdio-lrw2-{uuid.uuid4().hex[:8]}"
        start_2 = await ok("vis-start", {
            "charter": _charter(case_2, tags=["stdio"]),
            "by": RECOMMENDER, "role": "human", "family": "human",
        })
        assert "**lessons loaded:** L2" in start_2
        assert "L1" not in start_2

        # Non-owner cannot withdraw L2
        bad_wd, bad_wd_refused = await call("vis-lesson", {
            "action": "withdraw", "lesson_id": "L2", "by": RECOMMENDER, "reason": "not owner",
        })
        assert bad_wd_refused and "decision owner" in bad_wd.lower()

        # Owner withdraws L2 -> pack v2 (empty, versioned, hashed) -> next case loads none
        wd_txt = await ok("vis-lesson", {
            "action": "withdraw", "lesson_id": "L2", "by": OWNER, "reason": "Replaced by automated CRM tagging.",
        })
        assert f"Lesson L2 withdrawn by {OWNER}; the pack is now version 2" in wd_txt
        assert "**Withdrawn:** 1" in wd_txt

        case_3 = f"stdio-lrw3-{uuid.uuid4().hex[:8]}"
        start_3 = await ok("vis-start", {
            "charter": _charter(case_3, tags=["stdio"]),
            "by": RECOMMENDER, "role": "human", "family": "human",
        })
        assert "**lessons loaded:** none" in start_3

        # Verify append-only audit trail preserved all records on disk
        proposed_lines = (cases_dir / "lessons_proposed.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(proposed_lines) == 4  # L1 PROPOSED, L2 PROPOSED, L1 REJECTED, L2 WITHDRAWN
        pack_header = json.loads((cases_dir / "lessons_pack.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert pack_header["version"] == 2 and pack_header["lessons"] == 0
