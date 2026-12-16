"""VIS-MCP server (v0) — multi-model fan-out.

Core function: ask once, fan out to N models concurrently, return their answers
side by side (optionally a light merged summary). Goal: stop being the courier
between AI models.

Boundaries (see CLAUDE.md): VIS emits evidence/decision-support only; it never
calls a finality layer and never imports an evidence-backend's code. The sink
seam below is a dormant no-op in v0 (v2 wires it to the evidence backend over a
data boundary).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import yaml
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from datetime import date
from typing import get_args

from pydantic import ValidationError

import vis_case
import vis_core
from vis_schemas import (
    AdvisoryResponse, AskAllResult, FailedStage, ForecastOutcome, ModelConfig, Stage, _not_local_path,
)

# =============================================================================
# CONFIG (env-only keys; fail-closed on missing env)
# =============================================================================
CONFIG_PATH = Path(os.getenv("VIS_CONFIG", Path(__file__).parent / "config.yaml"))


def _interpolate(obj: Any) -> Any:
    if isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
        env = obj[2:-1]
        val = os.getenv(env)
        if val is None or not val.strip():
            raise RuntimeError(f"Missing or empty required env var: {env}")
        return val.strip()
    if isinstance(obj, dict):
        return {k: _interpolate(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_interpolate(v) for v in obj]
    return obj


def load_config() -> Dict[str, Any]:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    # Only interpolate api_keys lazily (so the server can list models without all keys set).
    raw["models"] = [ModelConfig.model_validate(m).model_dump() for m in raw.get("models", [])]
    return raw


CONFIG = load_config()
DEFAULTS = CONFIG.get("defaults", {})
MODELS: List[ModelConfig] = [ModelConfig.model_validate(m) for m in CONFIG["models"]]


def _key(provider: str) -> str:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")).get("api_keys", {})
    val = _interpolate(raw.get(provider, ""))  # raises if env missing or empty
    if not isinstance(val, str) or not val.strip():
        raise RuntimeError(f"Missing or empty api_key for provider: {provider}")
    return val.strip()


def _openai_compat_url(raw_url: Optional[str]) -> str:
    if raw_url is None:
        raise RuntimeError("Missing base_url for openai_compat provider")
    url = _interpolate(raw_url)
    if not isinstance(url, str) or not url.strip():
        raise RuntimeError("Missing or empty base_url for openai_compat provider")
    url = url.strip().rstrip("/")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise RuntimeError(f"Invalid base_url for openai_compat provider (expected http:// or https://): {url!r}")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    return url


def _model_slug(m: ModelConfig) -> str:
    slug = _interpolate(m.model_id)
    if not isinstance(slug, str) or not slug.strip():
        raise RuntimeError(f"Missing or empty model_id for model {m.id!r}")
    return slug.strip()


_OPENAI_COMPAT_URLS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "xai": "https://api.x.ai/v1/chat/completions",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
}


# =============================================================================
# MULTI-PROVIDER CLIENT (shared v0/v1 seam)
# =============================================================================
class AdvisoryClient:
    def __init__(self) -> None:
        self.http = httpx.AsyncClient(timeout=300.0)

    async def close(self) -> None:
        await self.http.aclose()

    async def ask(self, m: ModelConfig, system: str, user: str) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}
        ]
        model_slug = _model_slug(m)
        if m.provider in _OPENAI_COMPAT_URLS or m.provider == "openai_compat":
            if m.provider == "openai_compat":
                url = _openai_compat_url(m.base_url)
                api_key = _interpolate(m.api_key) if m.api_key is not None else _key("openai_compat")
                if not isinstance(api_key, str) or not api_key.strip():
                    raise RuntimeError(f"Missing or empty api_key for model {m.id!r}")
                api_key = api_key.strip()
            else:
                url = _OPENAI_COMPAT_URLS[m.provider]
                api_key = _key(m.provider)
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload: Dict[str, Any] = {"model": model_slug, "messages": messages, "max_tokens": m.max_tokens}
            if m.temperature is not None:
                payload["temperature"] = m.temperature
            if m.provider == "openai_compat":
                payload.update(m.extra_body)
            resp = await self.http.post(url, headers=headers, json=payload, timeout=float(m.timeout))
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"].get("content") or ""
        if m.provider == "anthropic":
            headers = {
                "x-api-key": _key("anthropic"),
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            payload = {"model": model_slug, "messages": [{"role": "user", "content": user}], "max_tokens": m.max_tokens}
            if system:
                payload["system"] = system
            if m.temperature is not None:
                payload["temperature"] = m.temperature
            resp = await self.http.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
                timeout=float(m.timeout),
            )
            resp.raise_for_status()
            return resp.json()["content"][0]["text"]
        raise ValueError(f"Unknown provider: {m.provider}")


client = AdvisoryClient()


async def _ask_one(m: ModelConfig, system: str, user: str) -> AdvisoryResponse:
    t0 = time.monotonic()
    try:
        content = await client.ask(m, system, user)
        return AdvisoryResponse(model_id=m.id, ok=True, content=content,
                                latency_ms=int((time.monotonic() - t0) * 1000))
    except Exception as e:  # one model failing must not sink the rest
        return AdvisoryResponse(model_id=m.id, ok=False, error=f"{type(e).__name__}: {e}",
                                latency_ms=int((time.monotonic() - t0) * 1000))


async def ask_all(question: str, system: str = "", only: Optional[List[str]] = None,
                  synthesize: bool = False) -> AskAllResult:
    models = [m for m in MODELS if (only is None or m.id in only)]
    responses = await asyncio.gather(*[_ask_one(m, system, question) for m in models])
    summary = None
    if synthesize:
        ok = [r for r in responses if r.ok]
        if ok:
            merged = "\n\n".join(f"## {r.model_id}\n{r.content}" for r in ok)
            synth_model = next((m for m in models if m.id in {r.model_id for r in ok}), None)
            if synth_model is not None:
                summary = await client.ask(
                    synth_model,
                    "You merge multiple model answers into one concise synthesis: agreements, "
                    "disagreements, and the strongest combined recommendation. No new claims.",
                    f"Question:\n{question}\n\nAnswers:\n{merged}",
                )
    return AskAllResult(question=question, responses=list(responses), summary=summary)


# =============================================================================
# SINK SEAM (opt-in over data boundary; pure no-op unless VIS_EVIDENCE_SINK_* is set)
# =============================================================================
def _check_reference_contract(payload: Dict[str, Any]) -> None:
    if payload.get("source_system") != "vis":
        raise ValueError("evidence reference source_system must be 'vis'")
    if not (payload.get("schema_id") and payload.get("schema_version")):
        raise ValueError("evidence reference requires schema_id and schema_version")
    if not (payload.get("receipt_id") or payload.get("receipt_hash")):
        raise ValueError("evidence reference requires receipt_id or receipt_hash")

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.endswith("_ref") and isinstance(v, str):
                    _not_local_path(v)
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(payload)


async def emit_to_sink(payload: Dict[str, Any]) -> Optional[str]:
    """Emit an external-evidence-artifact reference dict across a data boundary (file JSONL
    and/or HTTP POST) when VIS_EVIDENCE_SINK_DIR / VIS_EVIDENCE_SINK_URL are configured.
    Pure no-op when unset. Never imports backend code; never calls a finality layer.
    Reference != verification: carried, not attested."""
    sink_dir = (os.getenv("VIS_EVIDENCE_SINK_DIR") or "").strip()
    sink_url = (os.getenv("VIS_EVIDENCE_SINK_URL") or "").strip()
    if not sink_dir and not sink_url:
        return None
    _check_reference_contract(payload)
    targets: List[str] = []
    if sink_dir:
        root = Path(sink_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        out = root / "vis_evidence_refs.jsonl"
        line = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(line)
        finally:
            if out.exists():
                os.chmod(out, 0o600)
        targets.append("file")
    if sink_url:
        if not (sink_url.startswith("http://") or sink_url.startswith("https://")):
            raise ValueError(f"VIS_EVIDENCE_SINK_URL must start with http:// or https://: {sink_url!r}")
        headers = {"Content-Type": "application/json"}
        token = (os.getenv("VIS_EVIDENCE_SINK_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        resp = await client.http.post(sink_url, headers=headers, json=payload, timeout=30.0)
        resp.raise_for_status()
        targets.append("http")
    return f"Evidence reference emitted to {'+'.join(targets)} sink (carried, not attested)."


# =============================================================================
# MCP SERVER
# =============================================================================
app = Server("vis-mcp")


@app.list_tools()
async def list_tools() -> List[Tool]:
    return [
        Tool(
            name="ask-all",
            description="Ask one question to all configured AI models concurrently; return their "
                        "answers side by side (optionally a merged summary). Stops manual copy-paste.",
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "system": {"type": "string", "default": ""},
                    "only": {"type": "array", "items": {"type": "string"},
                             "description": "Optional model ids to limit to (e.g. ['neon','hydrogen'])."},
                    "synthesize": {"type": "boolean", "default": False,
                                   "description": "Also return one model-merged summary — a reading aid, "
                                                  "never the VIS synthesis stage (that is code)."},
                },
                "required": ["question"],
            },
        ),
        Tool(
            name="list-models",
            description="List the configured models (id, name, provider, slug).",
            inputSchema={"type": "object", "properties": {}},
        ),
        *VIS_TOOLS,
    ]


# =============================================================================
# VIS pipeline tools (v1 step 2: Quick VIS). Models draft; code validates, gates and hashes.
# =============================================================================
_WHO = {
    "by": {"type": "string", "description": "Who hands this in: a person's name, or the client's id when it drafts as staff."},
    "role": {"type": "string", "enum": ["human", "staff", "red_team"],
             "description": "'human' only for what a person typed; a model's draft is never 'human'."},
    "family": {"type": "string", "description": "Model family of the submitter ('human' for a person)."},
}

VIS_TOOLS = [
    Tool(
        name="vis-start",
        description="Open a VIS case (one decision). The charter: case_id, mode ('quick' or 'standard'), intent "
                    "{why, what, by_when, constraints, statement ≤ 2 sentences}, question {decision_maker, action, "
                    "by_when, constraints, outcome}, roles {decision_owner, recommender}, deadline (YYYY-MM-DD), "
                    "reversibility ('reversible' | 'irreversible' | 'severe', set by the decision owner), "
                    "reversibility_set_by (= decision_owner), statements [{text, label fact|assumption|interpretation, "
                    "source_ref}], tags. Loads the lessons pack.",
        inputSchema={"type": "object", "properties": {
            "charter": {"type": "object"},
            "staff_model": {"type": "string", "description": "Model id that is the staff's voice (default from config)."},
            **_WHO,
        }, "required": ["charter", "by", "role", "family"]},
    ),
    Tool(
        name="vis-step",
        description="Fill one stage of a case. Either hand in `payload` (with by/role/family), or set `draft_with` "
                    "to model ids and VIS asks those models, validates their JSON and stores it marked with who "
                    "answered. Stages: hypotheses, hypotheses_add, occam (what the brief opens with: hypothesis, answer ≤ 2 "
                    "sentences, holds_if, not_enough_if, passed_over {simpler id: why not enough}), assumptions, evidence, blinding (pure code; "
                    "generates deterministic X1..Xn blinding and returns the blinded view), matrix (blinded ACH "
                    "cells keyed by evidence id -> X1..Xn), estimate, red_team, human_hand (decision owner only, "
                    "role='human'), prose (the brief's text). Returns the stage's checks.",
        inputSchema={"type": "object", "properties": {
            "case_id": {"type": "string"},
            "stage": {"type": "string", "enum": list(vis_case.STAGES)},
            "payload": {"description": "The stage object (or list) when handed in."},
            "draft_with": {"type": "array", "items": {"type": "string"},
                           "description": "Model ids to draft with. For red_team, default = config red_team."},
            "draft_role": {"type": "string", "enum": ["staff", "red_team"], "default": "staff"},
            **_WHO,
        }, "required": ["case_id", "stage"]},
    ),
    Tool(
        name="vis-gate",
        description="Run the gate (pure code): checks every stage, the 70–100 confidence range and the reversibility "
                    "bar; returns the allowed GO / LEARN / STOP, the recommendation, failures and warnings.",
        inputSchema={"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]},
    ),
    Tool(
        name="vis-decide",
        description="Record the decision owner's call (GO / LEARN / STOP). Only the decision owner decides; a "
                    "choice other than the recommendation is recorded as an override.",
        inputSchema={"type": "object", "properties": {
            "case_id": {"type": "string"},
            "choice": {"type": "string", "enum": ["GO", "LEARN", "STOP"]},
            "by": {"type": "string"}, "reason": {"type": "string"},
        }, "required": ["case_id", "choice", "by", "reason"]},
    ),
    Tool(
        name="vis-brief",
        description="Assemble the Decision Brief (numbers from code, prose from the 'prose' stage) and issue the "
                    "DecisionReceipt. Needs the after-action review date.",
        inputSchema={"type": "object", "properties": {
            "case_id": {"type": "string"},
            "aar_date": {"type": "string", "description": "YYYY-MM-DD"},
        }, "required": ["case_id", "aar_date"]},
    ),
    Tool(
        name="vis-show",
        description="Show a case (state, gate, after-action status, who answered, what is next), or list the cases "
                    "with where each after-action stands.",
        inputSchema={"type": "object", "properties": {"case_id": {"type": "string"}}},
    ),
    Tool(
        name="vis-aar",
        description="After action (stage 9): the decision owner records what happened to a briefed decision, as a NEW "
                    "record that cites the receipt hash. It never edits the receipt, the brief or the decision, and "
                    "no model is called. Refused without a brief and receipt, or when `by` is not the decision "
                    "owner. Recording after the review date is allowed and shown as late. Code computes the "
                    "forecast accuracy (Brier) from the stored confidence and `outcome`; one case shows the "
                    "pieces, never a calibration. After a record exists, the case's stages are closed.",
        inputSchema={"type": "object", "properties": {
            "case_id": {"type": "string"},
            "by": {"type": "string", "description": "The decision owner's name."},
            "planned": {"type": "string", "description": "What was planned."},
            "happened": {"type": "string", "description": "What happened."},
            "learned": {"type": "string", "description": "What was learned."},
            "next_step": {"type": "string", "description": "The next step."},
            "outcome": {"type": "string", "enum": list(get_args(ForecastOutcome)),
                        "description": "Against the forecast: did the recommended option / least-disproved hypothesis "
                                       "hold? 'not_observable' when it cannot be seen (it is then not scored)."},
            "failed_stage": {"type": "string", "enum": list(get_args(FailedStage)),
                             "description": "Post-mortem: which stage failed, or 'none'."},
            "held_on": {"type": "string", "description": "YYYY-MM-DD, the day the review was held (default: today)."},
            "assumption_failures": {"type": "array", "items": {"type": "string"},
                                    "description": "Ids (A1, …) of the case's assumptions that failed."},
            "execution_friction": {"type": "string"},
            "decision_velocity_days": {"type": "integer", "minimum": 0},
            "kpi_deltas": {"type": "object", "additionalProperties": {"type": "number"}},
        }, "required": ["case_id", "by", "planned", "happened", "learned", "next_step", "outcome", "failed_stage"]},
    ),
    Tool(
        name="vis-lesson",
        description="Lessons (stage 10). action 'propose': add a PROPOSED lesson against a case that has an "
                    "after-action (code fills the receipt hash; `applies_to` defaults to the case's tags). "
                    "action 'accept': only the decision owner of the lesson's case; only then does it enter the "
                    "versioned, content-hashed lessons pack that the next vis-start loads. action 'reject': only "
                    "the decision owner; closes a PROPOSED lesson with a reason without adding it to the pack. "
                    "action 'withdraw': only the decision owner; removes an ACCEPTED lesson in a new versioned, "
                    "content-hashed pack while preserving the audit trail. action 'list': the pack, waiting "
                    "proposals, and rejected/withdrawn history. A lesson never moves a threshold: a "
                    "'threshold_proposal' is stored for the owner's amendment and is never applied by code.",
        inputSchema={"type": "object", "properties": {
            "action": {"type": "string", "enum": ["propose", "accept", "reject", "withdraw", "list"]},
            "case_id": {"type": "string", "description": "propose: the case the lesson comes from."},
            "lesson_id": {"type": "string", "description": "accept / reject / withdraw: the lesson id. propose: "
                                                           "optional own id (default L1, L2, …)."},
            "by": {"type": "string", "description": "propose: who proposes. accept / reject / withdraw: the decision owner."},
            "reason": {"type": "string", "description": "reject / withdraw: why the decision owner is rejecting or "
                                                        "withdrawing the lesson."},
            "stage": {"type": "string", "enum": list(get_args(Stage)),
                      "description": "propose: the pipeline stage the lesson speaks to."},
            "kind": {"type": "string", "enum": ["check", "warning", "threshold_proposal"],
                     "description": "propose: what to do differently — a check, a warning, or a threshold proposal."},
            "text": {"type": "string", "description": "propose: the lesson."},
            "applies_to": {"type": "array", "items": {"type": "string"},
                           "description": "propose: domain tags it applies to; '*' for every case."},
        }, "required": ["action"]},
    ),
]

STORE = vis_case.CaseStore()
# Drafts are long structured answers and some models reason first: give them room.
DRAFT_MAX_TOKENS = int(DEFAULTS.get("draft_max_tokens", 16000))


async def _draft_ask(m: ModelConfig, system: str, user: str) -> str:
    return await client.ask(m.model_copy(update={"max_tokens": max(m.max_tokens, DRAFT_MAX_TOKENS)}), system, user)


def _default_red_team_ids() -> List[str]:
    raw = (os.getenv("VIS_RED_TEAM_MODELS") or "").strip()
    if raw:
        return [x.strip() for x in raw.split(",") if x.strip()]
    return list(DEFAULTS.get("red_team") or [])


def _model(model_id: str) -> ModelConfig:
    for m in MODELS:
        if m.id == model_id:
            return m
    raise ValueError(f"unknown model {model_id!r}; see list-models")


def _errors(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "Refused — the object does not validate:\n" + "\n".join(
            f"- {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:12])
    if isinstance(exc, KeyError):
        return f"Refused — missing argument {exc}"
    return f"Refused — {exc}"


async def vis_call(name: str, args: Dict[str, Any]) -> str:
    if name == "vis-start":
        staff_id = args.get("staff_model") or DEFAULTS.get("staff_model")
        if not staff_id:
            raise ValueError("no staff model: pass staff_model or set defaults.staff_model in config.yaml")
        record = vis_case.start_case(STORE, args["charter"], vis_case.model_family(_model(staff_id)),
                                     by=args["by"], role=args["role"], family=args["family"])
        loaded = vis_case.loaded_lessons_text(STORE, record)
        return vis_case.summary(record) + ("\n\n" + loaded if loaded else "")
    if name == "vis-step":
        case_id, stage = args["case_id"], args["stage"]
        if stage == "blinding":
            seed = args.get("payload", {}).get("seed") if isinstance(args.get("payload"), dict) else None
            record, view = vis_case.blind_case(STORE, case_id, seed=seed)
            return (
                "Blinding recorded in code (true hypothesis mapping withheld from scorers).\n\n"
                + "```json\n" + json.dumps(view, indent=2, ensure_ascii=False) + "\n```\n\n"
                + vis_case.summary(record)
            )
        if args.get("draft_with") or (stage == "red_team" and "payload" not in args):
            role = args.get("draft_role") or ("red_team" if stage == "red_team" else "staff")
            ids = args.get("draft_with") or (_default_red_team_ids() if role == "red_team" else
                                             [DEFAULTS.get("staff_model")])
            models = [_model(i) for i in ids if i]
            lines = await vis_case.draft_stage(STORE, case_id, stage, models, role, _draft_ask)
            return "\n".join(lines) + "\n\n" + vis_case.summary(STORE.load(case_id))
        if "payload" not in args:
            raise ValueError("hand in a payload, or set draft_with")
        record, feedback = vis_case.submit_stage(STORE, case_id, stage, args["payload"], by=args["by"],
                                                 role=args["role"], family=args["family"])
        return ("Checks: " + "; ".join(feedback) + "\n\n" if feedback else "") + vis_case.summary(record)
    if name == "vis-gate":
        return vis_case.summary(vis_case.gate_case(STORE, args["case_id"]))
    if name == "vis-decide":
        record = vis_case.decide_case(STORE, args["case_id"], args["choice"], by=args["by"], reason=args["reason"])
        return vis_case.summary(record)
    if name == "vis-brief":
        record, page, path = vis_case.brief_case(STORE, args["case_id"], date.fromisoformat(args["aar_date"]))
        sink_note = None
        if (os.getenv("VIS_EVIDENCE_SINK_DIR") or "").strip() or (os.getenv("VIS_EVIDENCE_SINK_URL") or "").strip():
            schema_id = (os.getenv("VIS_EVIDENCE_SCHEMA_ID") or "vis.external_evidence_ref.v1").strip()
            schema_ver = (os.getenv("VIS_EVIDENCE_SCHEMA_VERSION") or "1.0").strip()
            ref = vis_core.to_reference(record.receipt, schema_id=schema_id, schema_version=schema_ver)
            sink_note = await emit_to_sink(ref)
        footer = f"\n_Saved in the private case folder as {path.name}._"
        if sink_note:
            footer += f"\n_{sink_note}_"
        return page + footer
    if name == "vis-show":
        if args.get("case_id"):
            return vis_case.show_case(STORE, args["case_id"])
        return vis_case.list_cases(STORE)
    if name == "vis-aar":
        fields = {k: v for k, v in args.items() if k not in ("case_id", "by")}
        if "outcome" in fields:
            fields["forecast_outcome"] = fields.pop("outcome")
        vis_case.after_action_case(STORE, args["case_id"], by=args["by"], fields=fields)
        return ("After-action recorded as a new record; the receipt, the brief and the decision are unchanged.\n\n"
                + vis_case.show_case(STORE, args["case_id"]))
    if name == "vis-lesson":
        action = args["action"]
        if action == "propose":
            lesson = vis_case.propose_lesson(
                STORE, args["case_id"], by=args["by"], stage=args["stage"], kind=args["kind"], text=args["text"],
                applies_to=args.get("applies_to"), lesson_id=args.get("lesson_id"))
            return (f"Lesson {lesson.id} proposed (PROPOSED). It enters the pack only when the decision owner "
                    "accepts it.\n\n" + vis_case.lessons_overview(STORE))
        if action == "accept":
            lesson, pack = vis_case.accept_proposed_lesson(STORE, args["lesson_id"], by=args["by"])
            return (f"Lesson {lesson.id} accepted by {lesson.accepted_by}; the pack is now version {pack.version}. "
                    "The next vis-start loads it.\n\n" + vis_case.lessons_overview(STORE))
        if action == "reject":
            lesson = vis_case.reject_proposed_lesson(STORE, args["lesson_id"], by=args["by"], reason=args["reason"])
            return (f"Lesson {lesson.id} rejected by {lesson.rejected_by} (not added to the pack; audit trail kept).\n\n"
                    + vis_case.lessons_overview(STORE))
        if action == "withdraw":
            lesson, pack = vis_case.withdraw_accepted_lesson(STORE, args["lesson_id"], by=args["by"], reason=args["reason"])
            return (f"Lesson {lesson.id} withdrawn by {lesson.withdrawn_by}; the pack is now version {pack.version}. "
                    "The next vis-start will not load it.\n\n" + vis_case.lessons_overview(STORE))
        if action == "list":
            return vis_case.lessons_overview(STORE)
        raise ValueError("action is one of propose, accept, reject, withdraw, list")
    raise ValueError(f"unknown tool {name}")


def _render(result: AskAllResult) -> str:
    lines = [f"# ask-all — {len(result.responses)} models\n", f"**Question:** {result.question}\n"]
    for r in result.responses:
        head = f"## {r.model_id}" + ("" if r.ok else " — ERROR")
        body = r.content if r.ok else (r.error or "unknown error")
        lat = f"  _({r.latency_ms} ms)_" if r.latency_ms is not None else ""
        lines.append(f"{head}{lat}\n\n{body}\n")
    if result.summary:
        lines.append(f"---\n\n## Synthesis\n\n{result.summary}\n")
    return "\n".join(lines)


@app.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> CallToolResult:
    if name == "ask-all":
        result = await ask_all(
            question=arguments["question"],
            system=arguments.get("system", ""),
            only=arguments.get("only"),
            synthesize=bool(arguments.get("synthesize", False)),
        )
        return CallToolResult(content=[TextContent(type="text", text=_render(result))])
    if name == "list-models":
        text = "\n".join(f"- `{m.id}` — {m.name} ({m.provider}: {m.model_id}, family {vis_case.model_family(m)})"
                         for m in MODELS)
        return CallToolResult(content=[TextContent(type="text", text=text or "(no models)")])
    if name.startswith("vis-"):
        try:
            text = await vis_call(name, arguments)
        except (ValueError, ValidationError, KeyError) as exc:
            text = _errors(exc)
        return CallToolResult(content=[TextContent(type="text", text=text)])
    return CallToolResult(content=[TextContent(type="text", text=f"Unknown tool: {name}")])


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
