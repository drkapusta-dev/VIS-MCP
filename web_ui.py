"""Local Web Cockpit for VIS o3 (reads/writes the same VIS_CASES_DIR & config.yaml as server.py).

Strictly decision-support evidence only; Decision Owner decides. Never imports external backends.
Launch: ``.venv/bin/python web_ui.py`` (default http://127.0.0.1:8790).
"""
from __future__ import annotations

import html
import os
import secrets
from datetime import date
from typing import Any, Dict, List, Optional

import uvicorn
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

import server as vis_srv
import vis_case
import vis_core as core


def _err_payload(exc: Exception, status: int = 400) -> JSONResponse:
    if isinstance(exc, ValidationError):
        msgs = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:10]]
        return JSONResponse({"ok": False, "error": "; ".join(msgs)}, status_code=status)
    return JSONResponse({"ok": False, "error": str(exc)}, status_code=status)


def _models_view() -> Dict[str, Any]:
    return {
        "staff_default": vis_srv.DEFAULTS.get("staff_model"),
        "red_team_default": vis_srv._default_red_team_ids(),
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "provider": m.provider,
                "family": vis_case.model_family(m),
            }
            for m in vis_srv.MODELS
        ],
    }


def _lessons_view() -> Dict[str, Any]:
    store = vis_srv.STORE
    latest = store.latest_lesson_records()
    pack_ok = True
    pack_version = 0
    pack_hash = None
    accepted_ids: set[str] = set()
    try:
        pack = store.lessons_pack()
        pack_version = pack.version
        pack_hash = core.content_hash(pack) if pack.lessons else None
        accepted_ids = {item.id for item in pack.lessons}
    except ValueError:
        pack_ok = False

    items = []
    for lesson in latest.values():
        st = lesson.status
        if pack_ok and lesson.id in accepted_ids and st == "ACCEPTED":
            st = "ACCEPTED"
        items.append(lesson.model_dump(mode="json") | {"effective_status": st})
    return {
        "pack_ok": pack_ok,
        "pack_version": pack_version,
        "pack_hash": pack_hash,
        "accepted_count": len(accepted_ids),
        "items": items,
    }


def _cases_index() -> List[Dict[str, Any]]:
    store = vis_srv.STORE
    rows: List[Dict[str, Any]] = []
    for cid in store.list():
        try:
            rec = store.load(cid)
            ch = rec.case.charter
            rows.append({
                "case_id": ch.case_id,
                "mode": ch.mode,
                "reversibility": ch.reversibility,
                "decision_owner": ch.roles.decision_owner,
                "recommendation": rec.gate.recommendation if rec.gate else None,
                "confidence": rec.gate.confidence if rec.gate else None,
                "decision": rec.decision.choice if rec.decision else None,
                "receipt_hash": rec.receipt.receipt_hash if rec.receipt else None,
                "aar_status": vis_case.aar_status(rec),
                "hypotheses": len(rec.case.hypotheses),
                "evidence": len(rec.case.evidence),
                "matrices": len(rec.case.matrices),
            })
        except Exception as exc:
            rows.append({"case_id": cid, "error": str(exc)})
    return rows


async def _overview(_req: Request) -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "cases_dir": str(vis_srv.STORE.root),
        "models": _models_view(),
        "cases": _cases_index(),
        "lessons": _lessons_view(),
    })


async def _get_case(req: Request) -> JSONResponse:
    cid = req.path_params["case_id"]
    try:
        rec = vis_srv.STORE.load(cid)
        brief_md = None
        brief_path = vis_srv.STORE.root / f"{cid}.brief.md"
        if brief_path.is_file():
            brief_md = brief_path.read_text(encoding="utf-8")
        return JSONResponse({
            "ok": True,
            "summary": vis_case.show_case(vis_srv.STORE, cid),
            "next_steps": vis_case.next_steps(rec, lessons=vis_case.lessons_of(vis_srv.STORE, rec)),
            "record": rec.model_dump(mode="json"),
            "brief_md": brief_md,
            "blinded_view": {
                "hypotheses": core.blinded_hypotheses(rec.case.hypotheses, rec.case.blinding),
                "evidence": core.blinded_evidence(rec.case.evidence),
            } if rec.case.blinding else None,
        })
    except Exception as exc:
        return _err_payload(exc, status=404 if "no case" in str(exc).lower() else 400)


async def _start_case(req: Request) -> JSONResponse:
    try:
        body = await req.json()
        staff_id = body.get("staff_model") or vis_srv.DEFAULTS.get("staff_model")
        if not staff_id:
            raise ValueError("no staff model configured")
        rec = vis_case.start_case(
            vis_srv.STORE,
            body["charter"],
            vis_case.model_family(vis_srv._model(staff_id)),
            by=body.get("by", body["charter"]["roles"]["recommender"]),
            role=body.get("role", "human"),
            family=body.get("family", "human"),
        )
        return JSONResponse({"ok": True, "case_id": rec.case.charter.case_id, "summary": vis_case.summary(rec)})
    except Exception as exc:
        return _err_payload(exc)


async def _step_case(req: Request) -> JSONResponse:
    cid = req.path_params["case_id"]
    try:
        body = await req.json()
        text = await vis_srv.vis_call("vis-step", {"case_id": cid, **body})
        return JSONResponse({"ok": True, "text": text})
    except Exception as exc:
        return _err_payload(exc)


async def _gate_case(req: Request) -> JSONResponse:
    cid = req.path_params["case_id"]
    try:
        text = await vis_srv.vis_call("vis-gate", {"case_id": cid})
        return JSONResponse({"ok": True, "text": text})
    except Exception as exc:
        return _err_payload(exc)


async def _decide_case(req: Request) -> JSONResponse:
    cid = req.path_params["case_id"]
    try:
        body = await req.json()
        text = await vis_srv.vis_call("vis-decide", {"case_id": cid, **body})
        return JSONResponse({"ok": True, "text": text})
    except Exception as exc:
        return _err_payload(exc)


async def _brief_case(req: Request) -> JSONResponse:
    cid = req.path_params["case_id"]
    try:
        body = await req.json()
        aar_date = body.get("aar_date") or date.today().isoformat()
        text = await vis_srv.vis_call("vis-brief", {"case_id": cid, "aar_date": aar_date})
        return JSONResponse({"ok": True, "text": text})
    except Exception as exc:
        return _err_payload(exc)


async def _aar_case(req: Request) -> JSONResponse:
    cid = req.path_params["case_id"]
    try:
        body = await req.json()
        text = await vis_srv.vis_call("vis-aar", {"case_id": cid, **body})
        return JSONResponse({"ok": True, "text": text})
    except Exception as exc:
        return _err_payload(exc)


async def _lesson_action(req: Request) -> JSONResponse:
    try:
        body = await req.json()
        text = await vis_srv.vis_call("vis-lesson", body)
        return JSONResponse({"ok": True, "text": text})
    except Exception as exc:
        return _err_payload(exc)


_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="hr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VIS o3 · Decision Cockpit</title>
<style>
  :root {
    --bg: #0b1116; --panel: #121a22; --panel2: #18232e; --border: #283847;
    --text: #eef3f7; --muted: #9eb0bf; --accent: #4ecdc4; --accent-ink: #07201e;
    --go: #3fb950; --learn: #d29922; --stop: #f85149;
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: radial-gradient(900px 460px at 10% -10%, #132833 0%, transparent 60%), var(--bg);
    color: var(--text); line-height: 1.5; font-size: 16px;
  }
  header {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    padding: 14px 22px; border-bottom: 1px solid var(--border); background: rgba(18,26,34,.95);
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: .04em; }
  h1 span { color: var(--accent); }
  .sub { font-size: 13px; color: var(--muted); }
  .pill { display: inline-flex; gap: 6px; align-items: center; padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border); font-size: 13px; color: var(--muted); }
  .tabs { display: flex; gap: 4px; overflow-x: auto; padding: 10px 22px 0; border-bottom: 1px solid var(--border); background: var(--panel); }
  .tabs button {
    position: relative; flex: none; min-height: 44px; padding: 10px 16px; border: 0; background: transparent;
    color: var(--muted); font: inherit; font-weight: 600; cursor: pointer;
  }
  .tabs button[aria-selected="true"] { color: var(--accent); }
  .tabs button[aria-selected="true"]::after {
    content: ""; position: absolute; inset: auto 0 0; border-block-end: 3px solid var(--accent);
  }
  button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--accent); outline-offset: 2px;
  }
  main { max-width: 1420px; margin: 0 auto; padding: 18px 22px 48px; }
  .grid { display: grid; grid-template-columns: minmax(290px, 370px) minmax(0, 1fr); gap: 18px; align-items: start; }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 18px; margin-bottom: 16px; }
  .card h2, .card h3 { margin: 0 0 10px; font-size: 17px; }
  .field { display: flex; flex-direction: column; gap: 4px; margin-block-end: 14px; }
  label { font-size: 14px; font-weight: 600; color: var(--muted); }
  input, select, textarea {
    font: inherit; font-size: max(1rem, 1em); min-height: 44px; padding: 9px 12px;
    border-radius: 8px; border: 1px solid var(--border); background: #0c141b; color: var(--text);
  }
  input:user-invalid, textarea:user-invalid { border-color: var(--stop); }
  textarea { min-height: 76px; resize: vertical; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .btn {
    min-height: 44px; padding: 9px 15px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--text); font: inherit; font-weight: 600; cursor: pointer;
  }
  .btn.primary { background: var(--accent); border-color: var(--accent); color: var(--accent-ink); }
  .btn.go { border-color: var(--go); color: #8be09a; }
  .btn.learn { border-color: var(--learn); color: #f0c05a; }
  .btn.stop { border-color: var(--stop); color: #ff928b; }
  .btn:disabled { opacity: .45; cursor: default; }
  .case-btn {
    width: 100%; text-align: left; padding: 11px 12px; margin-bottom: 8px; border-radius: 9px;
    border: 1px solid var(--border); background: var(--panel2); color: var(--text); cursor: pointer;
  }
  .case-btn.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; border: 1px solid var(--border); }
  .b-GO { color: #8be09a; border-color: var(--go); }
  .b-LEARN { color: #f0c05a; border-color: var(--learn); }
  .b-STOP { color: #ff928b; border-color: var(--stop); }
  .status-box { padding: 10px 14px; border-radius: 9px; border: 1px solid var(--border); background: var(--panel2); margin-bottom: 14px; min-height: 42px; }
  .status-box.err { border-color: var(--stop); color: #ffb3ae; }
  .status-box.ok { border-color: var(--go); color: #b7efc0; }
  pre { white-space: pre-wrap; word-break: break-word; background: #0c141b; border: 1px solid var(--border); padding: 12px; border-radius: 8px; font-size: 13.5px; }
  .table-wrap { overflow: auto; max-inline-size: 100%; max-block-size: min(440px, 65vh); container-type: inline-size; }
  table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 14px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  thead th { position: sticky; inset-block-start: 0; background: var(--panel2); z-index: 1; }
  fieldset { border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; margin-block-end: 14px; }
  legend { padding: 0 6px; font-size: 13px; color: var(--muted); font-weight: 600; }
  @container (width < 560px) {
    table, thead, tbody, tr, th, td { display: block; }
    thead { display: none; }
    tr { margin-bottom: 12px; border: 1px solid var(--border); border-radius: 8px; padding: 6px; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>VIS <span>o3</span> · Decision Cockpit</h1>
    <div class="sub">Decision-support evidence only · Model drafts &amp; scores blinded; pure code gates; Decision Owner decides.</div>
  </div>
  <div class="row" id="modelPills"></div>
</header>

<div class="tabs" role="tablist" aria-label="VIS o3 navigation">
  <button type="button" role="tab" id="tab-workbench" aria-selected="true">Cases &amp; Workbench</button>
  <button type="button" role="tab" id="tab-new" aria-selected="false">New Case</button>
  <button type="button" role="tab" id="tab-lessons" aria-selected="false">Lessons Pack</button>
</div>

<main>
  <div id="statusBanner" class="status-box" role="status" aria-live="polite">Loading VIS o3 state…</div>

  <section role="tabpanel" id="panel-workbench" aria-labelledby="tab-workbench">
    <div class="grid">
      <div>
        <div class="card">
          <div class="row" style="justify-content:space-between;margin-bottom:10px">
            <h2 style="margin:0">Cases</h2>
            <button type="button" class="btn" id="btnRefresh">Refresh</button>
          </div>
          <div id="caseList"></div>
        </div>
        <div class="card">
          <h3>Quick Ask (ask-all)</h3>
          <p class="sub">Sends one question to configured models (readiness check only).</p>
          <div id="askModelsInfo" class="sub"></div>
        </div>
      </div>
      <div id="caseDetail" class="card">
        <p class="sub">Select a case on the left, or open the "New Case" tab.</p>
      </div>
    </div>
  </section>

  <section role="tabpanel" id="panel-new" aria-labelledby="tab-new" hidden>
    <div class="card" style="max-width:840px">
      <h2>Open New VIS Case</h2>
      <form id="newCaseForm" aria-labelledby="tab-new">
        <div class="field">
          <label for="nc-id">Case ID</label>
          <input id="nc-id" name="case_id" required autocapitalize="none" autocorrect="off" spellcheck="false" placeholder="vis-o3-decision-01">
        </div>
        <fieldset>
          <legend>Mode &amp; Reversibility (set by Decision Owner)</legend>
          <div class="row">
            <label><input type="radio" name="mode" value="quick" checked> Quick VIS (reversible, 70%+ bar)</label>
            <label><input type="radio" name="mode" value="standard"> Standard VIS (full ACH + evidence)</label>
          </div>
          <div class="row" style="margin-top:8px">
            <label><input type="radio" name="reversibility" value="reversible" checked> Reversible (70%)</label>
            <label><input type="radio" name="reversibility" value="irreversible"> Irreversible (80% + Human Hand)</label>
            <label><input type="radio" name="reversibility" value="severe"> Severe (80% + Human Hand)</label>
          </div>
        </fieldset>
        <div class="field">
          <label for="nc-owner">Decision Owner</label>
          <input id="nc-owner" name="owner" required value="Dražen Kapusta">
        </div>
        <div class="field">
          <label for="nc-rec">Recommender</label>
          <input id="nc-rec" name="recommender" required value="Staff">
        </div>
        <div class="field">
          <label for="nc-why">Why (problem / trigger)</label>
          <input id="nc-why" name="why" required>
        </div>
        <div class="field">
          <label for="nc-what">What (intent &amp; end state, &le; 2 sentences)</label>
          <textarea id="nc-what" name="what" required></textarea>
        </div>
        <div class="field">
          <label for="nc-action">Decision Question Action</label>
          <input id="nc-action" name="action" required placeholder="e.g. launch bounded 14-day pilot">
        </div>
        <div class="field">
          <label for="nc-outcome">Target Outcome</label>
          <input id="nc-outcome" name="outcome" required placeholder="e.g. verified demand from 10 paying buyers">
        </div>
        <div class="field">
          <label for="nc-constraints">Constraints (comma-separated, at least one)</label>
          <input id="nc-constraints" name="constraints" required value="budget cap, 14-day window">
        </div>
        <div class="field">
          <label for="nc-tags">Tags (comma-separated, used for Lessons Pack matching)</label>
          <input id="nc-tags" name="tags" value="strategy">
        </div>
        <div class="field">
          <label for="nc-deadline">Deadline (YYYY-MM-DD)</label>
          <input id="nc-deadline" name="deadline" type="date" required>
        </div>
        <button type="submit" class="btn primary">Start VIS Case</button>
      </form>
    </div>
  </section>

  <section role="tabpanel" id="panel-lessons" aria-labelledby="tab-lessons" hidden>
    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:10px">
        <h2 style="margin:0">Lessons Pack</h2>
        <div id="packMeta" class="pill"></div>
      </div>
      <div class="table-wrap" tabindex="0" role="region" aria-label="Lessons table">
        <table>
          <thead><tr><th>ID</th><th>Status</th><th>Stage</th><th>Kind</th><th>Tags</th><th>Lesson</th><th>Owner Actions</th></tr></thead>
          <tbody id="lessonsBody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script nonce="__NONCE__">
(function () {
  const $ = (id) => document.getElementById(id);
  let state = { overview: null, activeId: null, activeCase: null };

  const tabs = [
    ["tab-workbench", "panel-workbench"],
    ["tab-new", "panel-new"],
    ["tab-lessons", "panel-lessons"],
  ];

  function selectTab(tabId) {
    for (const [tId, pId] of tabs) {
      const active = tId === tabId;
      $(tId).setAttribute("aria-selected", String(active));
      $(pId).hidden = !active;
    }
  }
  for (const [tId] of tabs) {
    $(tId).addEventListener("click", () => selectTab(tId));
  }

  function setStatus(msg, kind = "") {
    const box = $("statusBanner");
    box.className = "status-box" + (kind ? " " + kind : "");
    box.textContent = msg;
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json().catch(() => ({ ok: false, error: "Invalid server response" }));
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || ("HTTP " + res.status));
    }
    return data;
  }

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "text") node.textContent = v;
      else if (k === "className") node.className = v;
      else node.setAttribute(k, v);
    }
    for (const ch of children) node.appendChild(typeof ch === "string" ? document.createTextNode(ch) : ch);
    return node;
  }

  async function loadOverview(selectId = null) {
    try {
      const ov = await api("/api/overview");
      state.overview = ov;
      const pills = $("modelPills");
      pills.replaceChildren(
        el("span", { className: "pill", text: "Folder: " + ov.cases_dir }),
        el("span", { className: "pill", text: "Staff: " + (ov.models.staff_default || "none") }),
        el("span", { className: "pill", text: "Red Team: " + (ov.models.red_team_default || []).join(", ") })
      );
      $("askModelsInfo").textContent = ov.models.models.map((m) => `${m.id} (${m.family})`).join(" · ");
      renderCaseList(ov.cases);
      renderLessons(ov.lessons);
      const target = selectId || state.activeId || (ov.cases[0] && ov.cases[0].case_id);
      if (target) await loadCase(target);
      setStatus("VIS o3 ready — " + ov.cases.length + " case(s) in " + ov.cases_dir, "ok");
    } catch (e) {
      setStatus("Failed to load overview: " + e.message, "err");
    }
  }

  function renderCaseList(cases) {
    const box = $("caseList");
    box.replaceChildren();
    if (!cases.length) {
      box.appendChild(el("p", { className: "sub", text: "No cases yet." }));
      return;
    }
    for (const c of cases) {
      const btn = el("button", {
        type: "button",
        className: "case-btn" + (c.case_id === state.activeId ? " active" : ""),
      });
      btn.appendChild(el("div", { style: "font-weight:700", text: c.case_id }));
      const meta = el("div", { className: "row", style: "margin-top:4px;font-size:12px;color:var(--muted)" });
      meta.appendChild(el("span", { text: `${c.mode || "?"} · ${c.reversibility || "?"}` }));
      if (c.recommendation) {
        meta.appendChild(el("span", { className: "badge b-" + c.recommendation, text: `${c.recommendation} ${c.confidence ?? ""}%` }));
      }
      if (c.aar_status) meta.appendChild(el("span", { text: c.aar_status }));
      btn.appendChild(meta);
      btn.addEventListener("click", () => loadCase(c.case_id));
      box.appendChild(btn);
    }
  }

  async function loadCase(cid) {
    state.activeId = cid;
    if (state.overview) renderCaseList(state.overview.cases);
    try {
      const data = await api("/api/cases/" + encodeURIComponent(cid));
      state.activeCase = data;
      renderCaseDetail(data);
    } catch (e) {
      setStatus("Case load error: " + e.message, "err");
    }
  }

  async function runAction(label, fn) {
    setStatus(label + "…");
    try {
      const res = await fn();
      setStatus(label + " completed.", "ok");
      await loadOverview(state.activeId);
      return res;
    } catch (e) {
      setStatus(label + " refused/failed: " + e.message, "err");
    }
  }

  function renderCaseDetail(data) {
    const box = $("caseDetail");
    const rec = data.record;
    const ch = rec.case.charter;
    const owner = ch.roles.decision_owner;
    const staffId = state.overview.models.staff_default || "staff";
    const rtIds = state.overview.models.red_team_default || [];
    const closed = (rec.after_actions || []).length > 0;

    box.replaceChildren();
    box.appendChild(el("h2", { text: `${ch.case_id} (${ch.mode.toUpperCase()} · ${ch.reversibility})` }));
    box.appendChild(el("p", { className: "sub", text: `Decision Owner: ${owner} · Recommender: ${ch.roles.recommender} · Staff family: ${rec.case.staff_family}` }));

    const actions = el("div", { className: "row", style: "margin:12px 0" });
    const addBtn = (lbl, cls, handler, disabled = false) => {
      const b = el("button", { type: "button", className: "btn " + cls, text: lbl });
      if (disabled) b.disabled = true;
      b.addEventListener("click", handler);
      actions.appendChild(b);
    };

    addBtn("Draft Hypotheses (Staff)", "", () => runAction("Draft hypotheses", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "hypotheses", draft_with: [staffId], draft_role: "staff" }) })), closed);
    addBtn("Draft Assumptions (Staff)", "", () => runAction("Draft assumptions", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "assumptions", draft_with: [staffId], draft_role: "staff" }) })), closed);
    if (ch.mode === "standard") {
      addBtn("Create Blinding", "", () => runAction("Create blinding", () =>
        api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "blinding" }) })), closed);
      addBtn("Draft Blinded ACH (Staff + Red Team)", "", () => runAction("Draft Blinded ACH", async () => {
        await api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "matrix", draft_with: [staffId], draft_role: "staff" }) });
        if (rtIds.length) {
          await api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "matrix", draft_with: rtIds, draft_role: "red_team" }) });
        }
      }), closed);
    }
    addBtn("Draft Estimate (Staff)", "", () => runAction("Draft estimate", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "estimate", draft_with: [staffId], draft_role: "staff" }) })), closed);
    addBtn("Draft Red Team", "", () => runAction("Draft red team", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "red_team", draft_with: rtIds, draft_role: "red_team" }) })), closed || !rtIds.length);
    addBtn("Human Hand (" + owner + ")", "", () => runAction("Human hand", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "human_hand", payload: { note: "owner confirmed" }, by: owner, role: "human", family: "human" }) })), closed);
    addBtn("Draft Occam (Staff)", "", () => runAction("Draft Occam", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "occam", draft_with: [staffId], draft_role: "staff" }) })), closed);
    addBtn("Draft Prose (Staff)", "", () => runAction("Draft prose", () =>
      api(`/api/cases/${ch.case_id}/step`, { method: "POST", body: JSON.stringify({ stage: "prose", draft_with: [staffId], draft_role: "staff" }) })), closed);
    addBtn("Run Gate", "primary", () => runAction("Run gate", () =>
      api(`/api/cases/${ch.case_id}/gate`, { method: "POST", body: "{}" })), closed);
    box.appendChild(actions);

    if (rec.gate && !closed) {
      const decRow = el("div", { className: "row", style: "margin:8px 0 14px" });
      decRow.appendChild(el("span", { className: "sub", text: `Owner Call (${owner}):` }));
      for (const chChoice of ["GO", "LEARN", "STOP"]) {
        const b = el("button", { type: "button", className: "btn " + chChoice.toLowerCase(), text: chChoice });
        b.addEventListener("click", () => {
          const reason = window.prompt(`Decision Owner (${owner}) reason for ${chChoice}:`, `Owner call: ${chChoice}`);
          if (reason) runAction("Record decision " + chChoice, () =>
            api(`/api/cases/${ch.case_id}/decide`, { method: "POST", body: JSON.stringify({ choice: chChoice, by: owner, reason }) }));
        });
        decRow.appendChild(b);
      }
      const bBrief = el("button", { type: "button", className: "btn primary", text: "Issue Brief + Receipt" });
      bBrief.addEventListener("click", () => {
        const d = window.prompt("After-Action Review date (YYYY-MM-DD):", new Date(Date.now() + 7 * 86400000).toISOString().slice(0, 10));
        if (d) runAction("Issue brief", () => api(`/api/cases/${ch.case_id}/brief`, { method: "POST", body: JSON.stringify({ aar_date: d }) }));
      });
      decRow.appendChild(bBrief);
      box.appendChild(decRow);
    }

    box.appendChild(el("h3", { text: "Live Summary & Diagnostics" }));
    box.appendChild(el("pre", { text: data.summary }));
    if (data.brief_md) {
      box.appendChild(el("h3", { text: "Decision Brief & Receipt" }));
      box.appendChild(el("pre", { text: data.brief_md }));
    }
  }

  function renderLessons(lessons) {
    $("packMeta").textContent = `Pack v${lessons.pack_version} · ${lessons.accepted_count} accepted` + (lessons.pack_hash ? ` · ${lessons.pack_hash.slice(0, 12)}` : "");
    const tbody = $("lessonsBody");
    tbody.replaceChildren();
    const owner = (state.activeCase && state.activeCase.record.case.charter.roles.decision_owner) || "Dražen Kapusta";
    for (const l of lessons.items) {
      const tr = el("tr");
      tr.appendChild(el("td", { text: l.id }));
      tr.appendChild(el("td", { text: l.effective_status }));
      tr.appendChild(el("td", { text: l.stage }));
      tr.appendChild(el("td", { text: l.kind }));
      tr.appendChild(el("td", { text: (l.applies_to || []).join(", ") }));
      tr.appendChild(el("td", { text: l.text }));
      const actTd = el("td");
      const actRow = el("div", { className: "row" });
      if (l.effective_status === "PROPOSED") {
        const bAcc = el("button", { type: "button", className: "btn go", text: "Accept" });
        bAcc.addEventListener("click", () => runAction("Accept " + l.id, () =>
          api("/api/lessons", { method: "POST", body: JSON.stringify({ action: "accept", lesson_id: l.id, by: owner }) })));
        const bRej = el("button", { type: "button", className: "btn stop", text: "Reject" });
        bRej.addEventListener("click", () => {
          const reason = window.prompt("Reject reason:", "Not generalized enough");
          if (reason) runAction("Reject " + l.id, () =>
            api("/api/lessons", { method: "POST", body: JSON.stringify({ action: "reject", lesson_id: l.id, by: owner, reason }) })));
        });
        actRow.appendChild(bAcc); actRow.appendChild(bRej);
      } else if (l.effective_status === "ACCEPTED") {
        const bWith = el("button", { type: "button", className: "btn learn", text: "Withdraw" });
        bWith.addEventListener("click", () => {
          const reason = window.prompt("Withdraw reason:", "Superseded");
          if (reason) runAction("Withdraw " + l.id, () =>
            api("/api/lessons", { method: "POST", body: JSON.stringify({ action: "withdraw", lesson_id: l.id, by: owner, reason }) })));
        });
        actRow.appendChild(bWith);
      } else {
        actRow.appendChild(el("span", { className: "sub", text: l.rejected_reason || l.withdrawn_reason || "-" }));
      }
      actTd.appendChild(actRow);
      tr.appendChild(actTd);
      tbody.appendChild(tr);
    }
  }

  $("nc-deadline").value = new Date(Date.now() + 14 * 86400000).toISOString().slice(0, 10);
  $("newCaseForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    const constraints = String(f.get("constraints") || "").split(",").map((s) => s.trim()).filter(Boolean);
    const tags = String(f.get("tags") || "").split(",").map((s) => s.trim()).filter(Boolean);
    const owner = String(f.get("owner")).trim();
    const rec = String(f.get("recommender")).trim();
    const charter = {
      case_id: String(f.get("case_id")).trim(),
      mode: String(f.get("mode")),
      intent: { why: String(f.get("why")).trim(), what: String(f.get("what")).trim(), by_when: String(f.get("deadline")), constraints, statement: String(f.get("what")).trim() },
      question: { decision_maker: owner, action: String(f.get("action")).trim(), by_when: String(f.get("deadline")), constraints, outcome: String(f.get("outcome")).trim() },
      roles: { decision_owner: owner, recommender: rec },
      deadline: String(f.get("deadline")),
      reversibility: String(f.get("reversibility")),
      reversibility_set_by: owner,
      statements: [],
      tags,
    };
    const res = await runAction("Create case " + charter.case_id, () =>
      api("/api/cases", { method: "POST", body: JSON.stringify({ charter, by: rec, role: "human", family: "human" }) }));
    if (res && res.case_id) {
      state.activeId = res.case_id;
      selectTab("tab-workbench");
      await loadOverview(res.case_id);
    }
  });
  $("btnRefresh").addEventListener("click", () => loadOverview(state.activeId));
  loadOverview();
})();
</script>
</body>
</html>
"""


async def _index(_req: Request) -> HTMLResponse:
    nonce = secrets.token_urlsafe(16)
    page = _PAGE_HTML.replace("__NONCE__", html.escape(nonce, quote=True))
    return HTMLResponse(page, headers={"Cache-Control": "no-store", "X-VIS-Nonce": nonce})


class _SecurityHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        nonce = response.headers.get("X-VIS-Nonce")
        if nonce:
            del response.headers["X-VIS-Nonce"]
            response.headers["Content-Security-Policy"] = (
                f"default-src 'self'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            )
        return response


def create_app() -> Starlette:
    app = Starlette(routes=[
        Route("/", _index, methods=["GET"]),
        Route("/api/overview", _overview, methods=["GET"]),
        Route("/api/cases", _start_case, methods=["POST"]),
        Route("/api/cases/{case_id}", _get_case, methods=["GET"]),
        Route("/api/cases/{case_id}/step", _step_case, methods=["POST"]),
        Route("/api/cases/{case_id}/gate", _gate_case, methods=["POST"]),
        Route("/api/cases/{case_id}/decide", _decide_case, methods=["POST"]),
        Route("/api/cases/{case_id}/brief", _brief_case, methods=["POST"]),
        Route("/api/cases/{case_id}/aar", _aar_case, methods=["POST"]),
        Route("/api/lessons", _lesson_action, methods=["POST"]),
    ])
    app.add_middleware(_SecurityHeaders)
    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("VIS_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("VIS_WEB_PORT", "8790"))
    uvicorn.run(app, host=host, port=port, log_level="info")
