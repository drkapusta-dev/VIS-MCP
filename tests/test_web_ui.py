"""Tests for the VIS o3 local Web Cockpit (web_ui.py). No network, temp VIS_CASES_DIR only."""
from __future__ import annotations

import server
import vis_case
import web_ui
from starlette.testclient import TestClient

from test_mcp_stdio import OWNER, RECOMMENDER, _assumptions, _charter, _estimate, _evidence, _hypotheses, _occam, _prose, _red_team


def test_web_ui_security_headers_and_full_case_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STORE", vis_case.CaseStore(tmp_path / "cases"))
    client = TestClient(web_ui.create_app())

    r = client.get("/")
    assert r.status_code == 200
    assert "VIS <span>o3</span>" in r.text
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "object-src 'none'" in r.headers["Content-Security-Policy"]

    ov = client.get("/api/overview").json()
    assert ov["ok"] is True
    assert {m["id"] for m in ov["models"]["models"]} >= {"staff", "challenger", "skeptic"}

    cid = "web-001"
    start = client.post("/api/cases", json={"charter": _charter(cid), "by": RECOMMENDER, "role": "human", "family": "human"})
    assert start.status_code == 200 and start.json()["case_id"] == cid

    for stage, payload in (
        ("hypotheses", _hypotheses()),
        ("occam", _occam()),
        ("assumptions", _assumptions()),
        ("evidence", _evidence()),
        ("estimate", _estimate(78)),
        ("prose", _prose()),
    ):
        res = client.post(f"/api/cases/{cid}/step", json={
            "stage": stage, "payload": payload, "by": "staff", "role": "staff", "family": "custom-staff",
        })
        assert res.status_code == 200

    res = client.post(f"/api/cases/{cid}/step", json={
        "stage": "red_team", "payload": _red_team(), "by": "challenger", "role": "red_team", "family": "custom-red-challenger",
    })
    assert res.status_code == 200

    assert "GO" in client.post(f"/api/cases/{cid}/gate").json()["text"]
    assert client.post(f"/api/cases/{cid}/decide", json={"choice": "GO", "by": OWNER, "reason": "Confirmed"}).status_code == 200
    brief = client.post(f"/api/cases/{cid}/brief", json={"aar_date": "2026-12-20"})
    assert brief.status_code == 200 and "Receipt:" in brief.json()["text"]

    detail = client.get(f"/api/cases/{cid}").json()
    assert detail["record"]["receipt"]["receipt_hash"]

    aar = client.post(f"/api/cases/{cid}/aar", json={
        "by": OWNER, "planned": "p", "happened": "h", "learned": "l", "next_step": "n", "outcome": "held", "failed_stage": "none",
    })
    assert aar.status_code == 200

    prop = client.post("/api/lessons", json={
        "action": "propose", "case_id": cid, "by": RECOMMENDER, "stage": "evidence", "kind": "check", "text": "Count cold leads separately.",
    })
    assert prop.status_code == 200
    acc = client.post("/api/lessons", json={"action": "accept", "lesson_id": "L1", "by": OWNER})
    assert acc.status_code == 200
    assert client.get("/api/overview").json()["lessons"]["pack_version"] == 1
