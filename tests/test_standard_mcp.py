"""Standard + irreversible VIS-MCP tests: blinded ACH, personas, EVIDENCE_SEAM sink, and negative guards."""
from __future__ import annotations

import asyncio
import json
import re
import stat
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

import server
import vis_case
import vis_core as core
from conftest import make_callers, open_mcp_session
from vis_schemas import ModelConfig

OWNER = "Alice Owner"
RECOMMENDER = "Bob Staff"
T0 = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


def _d(days: int = 0) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _std_charter(case_id: str, reversibility: str = "irreversible") -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "mode": "standard",
        "intent": {
            "why": "Commit capital to a multi-year infrastructure migration.",
            "what": "Select the migration architecture with highest evidence readiness.",
            "by_when": _d(45),
            "constraints": ["capex <= 500k", "zero unplanned downtime"],
            "statement": "Choose the migration architecture with strongest disconfirmation evidence. Protect uptime.",
        },
        "question": {
            "decision_maker": OWNER,
            "action": "commit to the modular migration architecture",
            "by_when": _d(45),
            "constraints": ["capex <= 500k", "zero unplanned downtime"],
            "outcome": "resilient platform capacity",
        },
        "roles": {"decision_owner": OWNER, "recommender": RECOMMENDER},
        "deadline": _d(45),
        "reversibility": reversibility,
        "reversibility_set_by": OWNER,
        "statements": [
            {"text": "Current cluster hit 88% peak utilization.", "label": "fact", "source_ref": "ops:metrics-2026-q4"},
        ],
        "tags": ["infra", "standard"],
    }


def _std_hypotheses() -> Dict[str, Any]:
    return {
        "items": [
            {
                "id": "H1",
                "title": "Modular phased migration",
                "kind": "preferred",
                "assumptions": ["staged cutover keeps latency flat"],
                "probe_variable": "cutover_latency",
                "kill_tests": [{"text": "shadow traffic replay", "variable": "cutover_latency", "reject_if": "> 40ms p99"}],
                "proposed_by": RECOMMENDER,
            },
            {
                "id": "H2",
                "title": "Big-bang forklift cutover",
                "kind": "alternative",
                "assumptions": ["weekend window suffices", "all clients reconnect cleanly"],
                "probe_variable": "reconnect_errors",
                "kill_tests": [{"text": "dry-run failover", "variable": "reconnect_errors", "reject_if": "> 0.5%"}],
                "proposed_by": RECOMMENDER,
            },
            {
                "id": "H3",
                "title": "Defer migration 12 months",
                "kind": "minimal_change",
                "assumptions": [],
                "probe_variable": "peak_load",
                "kill_tests": [{"text": "stress test 1.3x load", "variable": "peak_load", "reject_if": "queue saturation"}],
                "proposed_by": RECOMMENDER,
            },
        ]
    }


def _std_evidence(disconfirm_h1: bool = True) -> Dict[str, Any]:
    return {
        "items": [
            {
                "id": "E1",
                "statement": "Shadow replay on modular path held p99 at 18ms while big-bang dry-run breached window.",
                "source_ref": "bench:replay-2026-11",
                "cutoff": _d(0),
                "reliability": "H",
                "channel": "load_benchmark",
                "independence_group": "engineering_bench",
            },
            {
                "id": "E2",
                "statement": "Finance capacity forecast shows 1.4x traffic growth in 6 months, saturating legacy nodes.",
                "source_ref": "fin:capacity-2026-q4",
                "cutoff": _d(0),
                "reliability": "H",
                "channel": "finance_model",
                "independence_group": "finance_forecast",
            },
            {
                "id": "E3",
                "statement": "Independent security & failover audit probed modular cutover for split-brain; none found.",
                "source_ref": "audit:failover-2026-12",
                "cutoff": _d(0),
                "reliability": "H",
                "channel": "external_audit",
                "independence_group": "external_ops_review",
                "designed_to_disconfirm": "H1" if disconfirm_h1 else None,
            },
        ]
    }


def _std_assumptions() -> Dict[str, Any]:
    return {
        "items": [
            {
                "id": "A1",
                "text": "Shadow traffic accurately represents production write patterns.",
                "importance": "H",
                "confidence": "H",
                "owner": RECOMMENDER,
                "critical": True,
                "kill_indicator": {
                    "observable": "write-path error rate during phase 1",
                    "threshold": "> 0.1% for 15 minutes",
                    "cadence": "continuous",
                    "action": "STOP",
                    "tripped": False,
                },
            },
            {
                "id": "A2",
                "text": "Vendor hardware lead time stays under 4 weeks.",
                "importance": "M",
                "confidence": "M",
                "owner": RECOMMENDER,
                "critical": False,
            },
            {
                "id": "A3",
                "text": "On-call team completes runbook drill before cutover.",
                "importance": "M",
                "confidence": "H",
                "owner": RECOMMENDER,
                "critical": False,
            },
        ]
    }


def _std_red_team(label: str) -> Dict[str, Any]:
    return {
        "premortem": f"({label}) Dual-write drift corrupted state during phased cutover.",
        "strongest_argument": "Phased migration doubles operational surface area during transition.",
        "failure_scenarios": [
            {"text": "Dual-write divergence under burst load", "watch_signal": "checksum_mismatch > 0"},
            {"text": "Rollback script fails mid-phase", "watch_signal": "staging_rollback_time > 10m"},
        ],
        "mitigations": ["Run continuous checksum verifier on shadow writes"],
        "biases": [
            {"bias": "anchoring", "note": "Potential bias risk: early benchmark anchored team on H1.", "cites": ["E1"]}
        ],
    }


def _std_occam() -> Dict[str, Any]:
    return {
        "hypothesis": "H1",
        "answer": "Move one module first, behind shadow traffic.",
        "holds_if": "A staged cutover keeps latency flat.",
        "not_enough_if": "The modules cannot be separated.",
        "passed_over": {"H3": "the load grows before the next window"},
    }


def _std_prose() -> Dict[str, Any]:
    return {
        "least_disproved_reason": "H1 is the only option uncontradicted across all three independent evidence channels.",
        "main_risks": ["Operational complexity during dual-write transition phase"],
        "recommendation_reason": "Evidence across engineering, finance, and external review favours modular cutover.",
        "next_action": {
            "action": "Execute phase 1 shadow cutover with checksum verification",
            "owner": RECOMMENDER,
            "deadline": _d(14),
            "success_metric": "0 checksum mismatches and p99 < 25ms",
            "kill_criterion": "write-path error rate > 0.1% for 15 minutes",
        },
        "ooda_trigger": "reassess when write-path error rate exceeds 0.05% or checksum lag grows",
    }


def _cells_favouring_h1(blinded_hyps: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """Build blinded cells where 'Modular phased migration' (H1) has 0 inconsistencies and others have I."""
    by_title = {h["title"]: h["label"] for h in blinded_hyps}
    x_h1 = by_title["Modular phased migration"]
    x_h2 = by_title["Big-bang forklift cutover"]
    x_h3 = by_title["Defer migration 12 months"]
    return {
        "E1": {x_h1: "C", x_h2: "I", x_h3: "N"},
        "E2": {x_h1: "C", x_h2: "N", x_h3: "I"},
        "E3": {x_h1: "C", x_h2: "I", x_h3: "I"},
    }


# ----------------------------------------------------------------------------- unit: personas, blinded prompt, invalidation, sink


def test_personas_loaded_and_blinded_prompt_hides_true_labels(tmp_path):
    store = vis_case.CaseStore(tmp_path / "cases")
    vis_case.start_case(store, _std_charter("std-p1"), "custom-staff", RECOMMENDER, "human", "human", now=T0)
    vis_case.submit_stage(store, "std-p1", "hypotheses", _std_hypotheses(), RECOMMENDER, "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-p1", "evidence", _std_evidence(), RECOMMENDER, "staff", "custom-staff", now=T0)
    record, view = vis_case.blind_case(store, "std-p1", seed=42, now=T0)

    # Personas are loaded into system prompts
    sys_staff, _ = vis_case.build_prompt(record, "hypotheses", "staff", [])
    sys_rt, _ = vis_case.build_prompt(record, "red_team", "red_team", [])
    sys_ach, user_ach = vis_case.build_prompt(record, "matrix", "red_team", [])
    assert "VIS Staff Analyst Persona" in sys_staff
    assert "VIS Red-Team Challenger Persona" in sys_rt
    assert "VIS Blinded ACH Scorer Persona" in sys_ach

    # Blinded ACH prompt strictly hides true H# ids, kind, proposer, and designed_to_disconfirm
    for label in ("X1", "X2", "X3"):
        assert label in user_ach
    for forbidden in ("H1", "H2", "H3", "preferred", "minimal_change", "designed_to_disconfirm", RECOMMENDER):
        assert forbidden not in user_ach
    assert len(view["blinded_hypotheses"]) == 3 and len(view["blinded_evidence"]) == 3


def test_draft_stage_blinded_matrix_and_upstream_invalidation(tmp_path):
    store = vis_case.CaseStore(tmp_path / "cases")
    vis_case.start_case(store, _std_charter("std-inv"), "custom-staff", RECOMMENDER, "human", "human", now=T0)
    vis_case.submit_stage(store, "std-inv", "hypotheses", _std_hypotheses(), RECOMMENDER, "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-inv", "evidence", _std_evidence(), RECOMMENDER, "staff", "custom-staff", now=T0)

    staff = ModelConfig(
        id="staff", name="Custom Staff", provider="openai_compat",
        base_url="${VIS_STAFF_BASE_URL}", model_id="${VIS_STAFF_MODEL_ID}", family="custom-staff",
    )
    neon = ModelConfig(id="neon", name="Neon", provider="google", model_id="gemini-4-neon", family="google-neon")
    hydrogen = ModelConfig(id="hydrogen", name="Hydrogen", provider="google", model_id="gemini-4-hydrogen", family="google-hydrogen")

    async def fake_matrix_ask(model: ModelConfig, system: str, user: str) -> str:
        assert "X1" in user and "H1" not in user
        rec = store.load("std-inv")
        b_hyps = core.blinded_hypotheses(rec.case.hypotheses, rec.case.blinding)
        return json.dumps({"cells": _cells_favouring_h1(b_hyps)})

    # Auto-blinds on first matrix draft and stores staff + 2 independent red_team matrices
    out_staff = asyncio.run(vis_case.draft_stage(store, "std-inv", "matrix", [staff], "staff", fake_matrix_ask, now=T0))
    assert out_staff == ["staff: stored"]
    out_rt = asyncio.run(vis_case.draft_stage(
        store, "std-inv", "matrix", [staff, neon, hydrogen], "red_team", fake_matrix_ask, now=T0,
    ))
    assert "staff: refused — the staff's family does not count as red team" in out_rt
    assert "neon: stored" in out_rt and "hydrogen: stored" in out_rt
    assert len(store.load("std-inv").case.matrices) == 3

    # Upstream evidence edit MUST clear blinding and matrices
    vis_case.submit_stage(store, "std-inv", "evidence", _std_evidence(), RECOMMENDER, "staff", "custom-staff", now=T0)
    reloaded = store.load("std-inv")
    assert reloaded.case.blinding is None and reloaded.case.matrices == []


def test_emit_to_sink_noop_file_and_http_mock_transport(tmp_path, monkeypatch):
    # Build a valid reference dict via vis_core.to_reference
    store = vis_case.CaseStore(tmp_path / "cases")
    vis_case.start_case(store, _std_charter("std-sink", reversibility="reversible"), "custom-staff",
                        RECOMMENDER, "human", "human", now=T0)
    vis_case.submit_stage(store, "std-sink", "hypotheses", _std_hypotheses(), RECOMMENDER, "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-sink", "evidence", _std_evidence(), RECOMMENDER, "staff", "custom-staff", now=T0)
    _, view = vis_case.blind_case(store, "std-sink", seed=7, now=T0)
    cells = _cells_favouring_h1(view["blinded_hypotheses"])
    vis_case.submit_stage(store, "std-sink", "matrix", cells, "staff", "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-sink", "matrix", cells, "neon", "red_team", "google-neon", now=T0)
    vis_case.submit_stage(store, "std-sink", "matrix", cells, "hydrogen", "red_team", "google-hydrogen", now=T0)
    vis_case.submit_stage(store, "std-sink", "assumptions", _std_assumptions(), RECOMMENDER, "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-sink", "estimate", 85, "staff", "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-sink", "estimate", 84, "neon", "red_team", "google-neon", now=T0)
    vis_case.submit_stage(store, "std-sink", "estimate", 86, "hydrogen", "red_team", "google-hydrogen", now=T0)
    vis_case.submit_stage(store, "std-sink", "red_team", _std_red_team("n"), "neon", "red_team", "google-neon", now=T0)
    vis_case.submit_stage(store, "std-sink", "red_team", _std_red_team("h"), "hydrogen", "red_team", "google-hydrogen", now=T0)
    vis_case.submit_stage(store, "std-sink", "occam", _std_occam(), RECOMMENDER, "staff", "custom-staff", now=T0)
    vis_case.submit_stage(store, "std-sink", "prose", _std_prose(), RECOMMENDER, "staff", "custom-staff", now=T0)
    vis_case.gate_case(store, "std-sink", now=T0)
    vis_case.decide_case(store, "std-sink", "GO", OWNER, "evidence strong", now=T0)
    record, _, _ = vis_case.brief_case(store, "std-sink", date(2027, 1, 15), now=T0)
    ref = core.to_reference(record.receipt, "vis.external_evidence_ref.v1", "1.0")

    # 1. Pure no-op when env unset
    for v in ("VIS_EVIDENCE_SINK_DIR", "VIS_EVIDENCE_SINK_URL", "VIS_EVIDENCE_SINK_TOKEN"):
        monkeypatch.delenv(v, raising=False)
    assert asyncio.run(server.emit_to_sink(ref)) is None

    # 2. File JSONL sink
    sink_dir = tmp_path / "sink"
    monkeypatch.setenv("VIS_EVIDENCE_SINK_DIR", str(sink_dir))
    note = asyncio.run(server.emit_to_sink(ref))
    assert note == "Evidence reference emitted to file sink (carried, not attested)."
    sink_file = sink_dir / "vis_evidence_refs.jsonl"
    assert stat.S_IMODE(sink_file.stat().st_mode) == 0o600
    saved = json.loads(sink_file.read_text(encoding="utf-8").splitlines()[0])
    assert saved["source_system"] == "vis" and saved["receipt_hash"] == record.receipt.receipt_hash

    # 3. HTTP POST sink via MockTransport
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(202, json={"accepted": True})

    monkeypatch.delenv("VIS_EVIDENCE_SINK_DIR")
    monkeypatch.setenv("VIS_EVIDENCE_SINK_URL", "https://evidence.example.test/v1/refs")
    monkeypatch.setenv("VIS_EVIDENCE_SINK_TOKEN", "sink-secret")

    async def run_http():
        old_http = server.client.http
        server.client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await server.emit_to_sink(ref)
        finally:
            await server.client.http.aclose()
            server.client.http = old_http

    http_note = asyncio.run(run_http())
    assert http_note == "Evidence reference emitted to http sink (carried, not attested)."
    assert seen["url"] == "https://evidence.example.test/v1/refs"
    assert seen["auth"] == "Bearer sink-secret"
    assert seen["body"]["receipt_hash"] == record.receipt.receipt_hash

    # 4. Contract refuses local path in *_ref
    bad_ref = {**ref, "metadata": {"source_ref": "/etc/passwd"}}
    with pytest.raises(ValueError, match="absolute local path"):
        asyncio.run(server.emit_to_sink(bad_ref))


# ----------------------------------------------------------------------------- MCP stdio E2E: Standard + irreversible


@pytest.mark.asyncio
async def test_stdio_standard_irreversible_full_lifecycle_with_evidence_sink(tmp_path: Path, vis_config_path: Path):
    cases_dir = tmp_path / "std_cases"
    sink_dir = tmp_path / "std_sink"
    case_id = f"stdio-std-{uuid.uuid4().hex[:8]}"

    async with open_mcp_session(
        cases_dir, vis_config_path, strip_keys=True,
        extra_env={"VIS_EVIDENCE_SINK_DIR": str(sink_dir)},
    ) as session:
        _, ok = make_callers(session)

        start_txt = await ok("vis-start", {
            "charter": _std_charter(case_id, reversibility="irreversible"),
            "by": RECOMMENDER, "role": "human", "family": "human",
        })
        assert f"# {case_id} — standard VIS · irreversible" in start_txt

        await ok("vis-step", {
            "case_id": case_id, "stage": "hypotheses", "payload": _std_hypotheses(),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "evidence", "payload": _std_evidence(disconfirm_h1=True),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })

        # Code creates blinding and returns blinded view only
        blind_txt = await ok("vis-step", {"case_id": case_id, "stage": "blinding", "payload": {"seed": 123}})
        m_json = re.search(r"```json\n(.*?)\n```", blind_txt, re.DOTALL)
        assert m_json, blind_txt
        view = json.loads(m_json.group(1))
        assert "H1" not in m_json.group(1) and "preferred" not in m_json.group(1)
        cells = _cells_favouring_h1(view["blinded_hypotheses"])

        # Blinded ACH matrices: staff + 2 independent red_team families
        await ok("vis-step", {
            "case_id": case_id, "stage": "matrix", "payload": {"cells": cells},
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "matrix", "payload": {"cells": cells},
            "by": "neon", "role": "red_team", "family": "google-neon",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "matrix", "payload": {"cells": cells},
            "by": "hydrogen", "role": "red_team", "family": "google-hydrogen",
        })

        await ok("vis-step", {
            "case_id": case_id, "stage": "assumptions", "payload": _std_assumptions(),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "estimate", "payload": 86,
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "estimate", "payload": 84,
            "by": "neon", "role": "red_team", "family": "google-neon",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "estimate", "payload": 85,
            "by": "hydrogen", "role": "red_team", "family": "google-hydrogen",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "red_team", "payload": _std_red_team("neon"),
            "by": "neon", "role": "red_team", "family": "google-neon",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "red_team", "payload": _std_red_team("hydrogen"),
            "by": "hydrogen", "role": "red_team", "family": "google-hydrogen",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "human_hand", "payload": {"note": "owner review"},
            "by": OWNER, "role": "human", "family": "human",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "occam", "payload": _std_occam(),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "prose", "payload": _std_prose(),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })

        gate_txt = await ok("vis-gate", {"case_id": case_id})
        assert "**ACH Diagnostics:** leader H1" in gate_txt
        assert "**Gate:** GO · 84 % (+4 against 80 %) · allowed GO, LEARN, STOP" in gate_txt

        await ok("vis-decide", {"case_id": case_id, "choice": "GO", "by": OWNER, "reason": "All 4 diagnostics clear."})
        brief_txt = await ok("vis-brief", {"case_id": case_id, "aar_date": _d(30)})
        m_hash = re.search(r"Receipt:\s*`([0-9a-f]{64})`", brief_txt)
        assert m_hash, brief_txt
        receipt_hash = m_hash.group(1)
        assert "Evidence reference emitted to file sink (carried, not attested)." in brief_txt

        # Verify emitted evidence reference matches receipt hash
        refs = [json.loads(line) for line in (sink_dir / "vis_evidence_refs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(refs) == 1 and refs[0]["receipt_hash"] == receipt_hash and refs[0]["source_system"] == "vis"

        # Complete AAR + Lesson accept
        await ok("vis-aar", {
            "case_id": case_id, "by": OWNER,
            "planned": "Zero-downtime phase 1", "happened": "Zero downtime achieved",
            "learned": "Disconfirmation audit caught edge case early", "next_step": "Start phase 2",
            "outcome": "held", "failed_stage": "none",
        })
        await ok("vis-lesson", {
            "action": "propose", "case_id": case_id, "by": RECOMMENDER,
            "stage": "ach", "kind": "check", "text": "Always run shadow replay before irreversible cutover.",
        })
        acc_txt = await ok("vis-lesson", {"action": "accept", "lesson_id": "L1", "by": OWNER})
        assert f"Lesson L1 accepted by {OWNER}; the pack is now version 1" in acc_txt


@pytest.mark.asyncio
async def test_stdio_standard_irreversible_negative_guards(tmp_path: Path, vis_config_path: Path):
    """Verify fail-closed guards: unblinded/incomplete matrix, same-family red_team,
    missing disconfirmation channel, missing human_hand, and confidence < 80%."""
    cases_dir = tmp_path / "std_neg_cases"
    case_id = f"stdio-neg-{uuid.uuid4().hex[:8]}"

    async with open_mcp_session(cases_dir, vis_config_path, strip_keys=True) as session:
        call, ok = make_callers(session)

        await ok("vis-start", {
            "charter": _std_charter(case_id, reversibility="irreversible"),
            "by": RECOMMENDER, "role": "human", "family": "human",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "hypotheses", "payload": _std_hypotheses(),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        # Evidence WITHOUT designed_to_disconfirm on leader H1
        await ok("vis-step", {
            "case_id": case_id, "stage": "evidence", "payload": _std_evidence(disconfirm_h1=False),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        blind_txt = await ok("vis-step", {"case_id": case_id, "stage": "blinding", "payload": {"seed": 99}})
        view = json.loads(re.search(r"```json\n(.*?)\n```", blind_txt, re.DOTALL).group(1))
        cells = _cells_favouring_h1(view["blinded_hypotheses"])

        # 1. Unblinded labels (H1..H3) refused immediately
        bad_unb, ref_unb = await call("vis-step", {
            "case_id": case_id, "stage": "matrix",
            "payload": {"cells": {"E1": {"H1": "C", "H2": "I", "H3": "N"},
                                  "E2": {"H1": "C", "H2": "N", "H3": "I"},
                                  "E3": {"H1": "C", "H2": "I", "H3": "I"}}},
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        assert ref_unb and "must score every hypothesis label" in bad_unb

        # 2. Incomplete matrix (missing E3) refused immediately
        bad_inc, ref_inc = await call("vis-step", {
            "case_id": case_id, "stage": "matrix",
            "payload": {"cells": {"E1": cells["E1"], "E2": cells["E2"]}},
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        assert ref_inc and "are not the register" in bad_inc

        # Submit staff + one same-family "red_team" + only one independent red_team -> gate must fail
        await ok("vis-step", {
            "case_id": case_id, "stage": "matrix", "payload": {"cells": cells},
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        same_fam_txt = await ok("vis-step", {
            "case_id": case_id, "stage": "matrix", "payload": {"cells": cells},
            "by": "staff-clone", "role": "red_team", "family": "custom-staff",
        })
        assert "does not count as red team" in same_fam_txt
        await ok("vis-step", {
            "case_id": case_id, "stage": "matrix", "payload": {"cells": cells},
            "by": "neon", "role": "red_team", "family": "google-neon",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "assumptions", "payload": _std_assumptions(),
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        # Estimates below 80% (76%) + missing second red_team family + missing human_hand + missing disconfirm
        await ok("vis-step", {
            "case_id": case_id, "stage": "estimate", "payload": 76,
            "by": "staff", "role": "staff", "family": "custom-staff",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "estimate", "payload": 76,
            "by": "neon", "role": "red_team", "family": "google-neon",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "estimate", "payload": 76,
            "by": "hydrogen", "role": "red_team", "family": "google-hydrogen",
        })
        await ok("vis-step", {
            "case_id": case_id, "stage": "red_team", "payload": _std_red_team("neon"),
            "by": "neon", "role": "red_team", "family": "google-neon",
        })

        gate_fail = await ok("vis-gate", {"case_id": case_id})
        assert "**Gate:** LEARN · 76 % (-4 against 80 %) · allowed LEARN, STOP" in gate_fail
        assert "red-team matrices from 1 independent model families" in gate_fail
        assert "no channel was designed to disconfirm the leader H1" in gate_fail
        assert "needs the decision owner's human hand" in gate_fail
        assert "red team: reports from 1 independent model families" in gate_fail


@pytest.mark.asyncio
async def test_sovereign_standard_blinded_ach_without_google(tmp_path: Path, monkeypatch):
    """Standard VIS with Blinded ACH runs fully sovereignly via staff + challenger + skeptic
    (zero Google models, GEMINI_API_KEY unset, VIS_RED_TEAM_MODELS override)."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("VIS_RED_TEAM_MODELS", "challenger,skeptic")

    store = vis_case.CaseStore(tmp_path / "cases")
    monkeypatch.setattr(server, "STORE", store)

    case_id = f"std-sov-{uuid.uuid4().hex[:8]}"
    await server.vis_call("vis-start", {
        "charter": _std_charter(case_id, reversibility="reversible"),
        "staff_model": "staff",
        "by": RECOMMENDER, "role": "human", "family": "human",
    })
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "hypotheses", "payload": _std_hypotheses(),
        "by": "staff", "role": "staff", "family": "custom-staff",
    })
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "assumptions", "payload": _std_assumptions(),
        "by": "staff", "role": "staff", "family": "custom-staff",
    })
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "evidence", "payload": _std_evidence(disconfirm_h1=True),
        "by": "staff", "role": "staff", "family": "custom-staff",
    })
    blind_txt = await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "blinding", "payload": {"seed": 77},
    })
    view = json.loads(re.search(r"```json\n(.*?)\n```", blind_txt, re.DOTALL).group(1))
    cells = _cells_favouring_h1(view["blinded_hypotheses"])

    drafted_models: List[str] = []

    async def fake_draft_ask(m: ModelConfig, system: str, user: str) -> str:
        assert m.provider == "openai_compat", f"unexpected non-sovereign model called: {m.id}"
        drafted_models.append(m.id)
        if "VIS Blinded ACH Scorer Persona" in system:
            assert "X1" in user and "H1" not in user
            return json.dumps({"cells": cells})
        if '"premortem"' in system or "premortem" in user.lower():
            return json.dumps(_std_red_team(m.id))
        if '"percent"' in system or "percent" in user.lower():
            return json.dumps({"percent": 82, "reason": f"{m.id} sovereign assessment"})
        raise AssertionError(f"unexpected prompt for {m.id}")

    monkeypatch.setattr(server, "_draft_ask", fake_draft_ask)

    # 1. Blinded ACH matrix: staff + sovereign red_team pair (challenger, skeptic)
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "matrix", "draft_with": ["staff"], "draft_role": "staff",
    })
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "matrix",
        "draft_with": ["challenger", "skeptic"], "draft_role": "red_team",
    })
    # 2. Estimates: staff + sovereign red_team pair
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "estimate", "draft_with": ["staff"], "draft_role": "staff",
    })
    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "estimate",
        "draft_with": ["challenger", "skeptic"], "draft_role": "red_team",
    })
    # 3. Red team WITHOUT draft_with -> uses VIS_RED_TEAM_MODELS="challenger,skeptic"
    rt_out = await server.vis_call("vis-step", {"case_id": case_id, "stage": "red_team"})
    assert "challenger: stored" in rt_out and "skeptic: stored" in rt_out

    await server.vis_call("vis-step", {
        "case_id": case_id, "stage": "prose", "payload": _std_prose(),
        "by": "staff", "role": "staff", "family": "custom-staff",
    })
    gate_txt = await server.vis_call("vis-gate", {"case_id": case_id})
    assert "**Gate:** GO · 82 % (+12 against 70 %) · allowed GO, LEARN, STOP" in gate_txt
    assert set(drafted_models) == {"staff", "challenger", "skeptic"}

    rec = store.load(case_id)
    assert {r.family for r in rec.case.red_team} == {"custom-red-challenger", "custom-red-skeptic"}
    assert {m.family for m in rec.case.matrices if m.role == "red_team"} == {
        "custom-red-challenger", "custom-red-skeptic",
    }
