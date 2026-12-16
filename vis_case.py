"""VIS-MCP case store and stage handlers (v1, step 2: Quick VIS over MCP; step 4a: after action and lessons).

A case is one decision. It lives as one JSON file in a private local folder
(``VIS_CASES_DIR``, default ``~/.vis/cases``) — never in this repository.

Two ways a stage gets filled:

- **submitted** — someone hands in the stage object (a person, or the MCP
  client acting as staff); ``by`` and ``role`` say who;
- **drafted** — VIS asks a configured model, parses its JSON, validates it, and
  stores it. Code stamps who answered (model id, family, role) on the object;
  a model can never claim to be a human or someone else.

Either way the object passes the same schema, and the gate is pure code
(``vis_core.run_gate``). Changing any stage clears the gate, decision, brief
and receipt that rested on it.

After a decision is briefed, the decision owner records its outcome (``after_action_case``): a new
record in the case file that cites the receipt by hash and never edits the receipt, the brief or the
decision. Once one exists the case's stages are closed, so the receipt it cites cannot change. Lessons
are proposed against that receipt (``propose_lesson``) and enter the lessons pack only when the
decision owner accepts them (``accept_proposed_lesson``). No model is called anywhere on that path.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import Field

import vis_core as core
from vis_schemas import (
    Assumption,
    BriefProse,
    CaseFile,
    CaseRecord,
    Cell,
    Charter,
    Evidence,
    FailureScenario,
    BiasFlag,
    HumanHand,
    Hypothesis,
    Lesson,
    LessonsPack,
    LogEntry,
    ModelConfig,
    OccamAnswer,
    ProbabilityEstimate,
    RedTeamReport,
    Recommendation,
    ScorerMatrix,
    Strict,
)

Ask = Callable[[ModelConfig, str, str], Awaitable[str]]

STAGES = ("hypotheses", "hypotheses_add", "occam", "assumptions", "evidence", "blinding", "matrix",
          "estimate", "red_team", "human_hand", "prose")
DRAFTABLE = ("hypotheses", "hypotheses_add", "occam", "assumptions", "matrix", "estimate", "red_team", "prose")
PERSONAS_DIR = Path(__file__).parent / "personas"
_SAFE_ID = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
_RESERVED = {"lessons_pack", "lessons_proposed"}
PACK_FILE = "lessons_pack.jsonl"            # accepted lessons only: versioned, content-hashed
PROPOSED_FILE = "lessons_proposed.jsonl"    # every proposal, append-only; a lesson's status comes from the pack
_FAMILY_ALIASES = {"x-ai": "xai", "moonshotai": "moonshot", "meta-llama": "meta", "mistralai": "mistral"}


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def default_cases_dir() -> Path:
    return Path(os.getenv("VIS_CASES_DIR", str(Path.home() / ".vis" / "cases"))).expanduser()


def model_family(m: ModelConfig) -> str:
    if m.family:
        return m.family
    raw = m.model_id.split("/")[0] if "/" in m.model_id else m.provider
    return _FAMILY_ALIASES.get(raw, raw)


# =============================================================================
# The store
# =============================================================================
class CaseStore:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else default_cases_dir()

    def _path(self, case_id: str, suffix: str = ".json") -> Path:
        if not case_id or case_id in _RESERVED or any(c not in _SAFE_ID for c in case_id):
            raise ValueError(f"case id {case_id!r}: use letters, digits, '-' and '_' only")
        return self.root / f"{case_id}{suffix}"

    def _write(self, path: Path, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".tmp-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def exists(self, case_id: str) -> bool:
        return self._path(case_id).exists()

    def load(self, case_id: str) -> CaseRecord:
        path = self._path(case_id)
        if not path.exists():
            raise ValueError(f"no case {case_id!r}")
        return CaseRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, record: CaseRecord) -> None:
        self._write(self._path(record.case.charter.case_id), record.model_dump_json(indent=2))

    def write_text(self, case_id: str, suffix: str, text: str) -> Path:
        path = self._path(case_id, suffix)
        self._write(path, text)
        return path

    def list(self) -> List[str]:
        if not self.root.exists():
            return []
        return sorted(p.stem for p in self.root.glob("*.json")
                      if p.stem not in _RESERVED and not p.name.startswith("."))

    def lessons_pack(self) -> LessonsPack:
        """The accepted lessons. A pack file that does not match its recorded hash raises: fail closed."""
        path = self.root / PACK_FILE
        if not path.exists():
            return LessonsPack()
        return core.pack_from_jsonl(path.read_text(encoding="utf-8"))

    def save_lessons_pack(self, pack: LessonsPack) -> Path:
        path = self.root / PACK_FILE
        self._write(path, core.pack_to_jsonl(pack))
        return path

    def proposed_lessons(self) -> List[Lesson]:
        path = self.root / PROPOSED_FILE
        if not path.exists():
            return []
        return [Lesson.model_validate_json(line)
                for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def save_proposed_lessons(self, lessons: Sequence[Lesson]) -> None:
        self._write(self.root / PROPOSED_FILE, "".join(l.model_dump_json() + "\n" for l in lessons))

    def latest_lesson_records(self) -> Dict[str, Lesson]:
        """Latest state per lesson id from the append-only lessons_proposed.jsonl log, preserving first-seen order."""
        latest: Dict[str, Lesson] = {}
        for lesson in self.proposed_lessons():
            latest[lesson.id] = lesson
        return latest

    def case_by_receipt(self, receipt_hash: str) -> Optional[CaseRecord]:
        """The case whose receipt carries this hash (an unreadable case file is skipped)."""
        for case_id in self.list():
            try:
                record = self.load(case_id)
            except ValueError:
                continue
            if record.receipt is not None and record.receipt.receipt_hash == receipt_hash:
                return record
        return None


# =============================================================================
# Stage payloads
# =============================================================================
class Hypotheses(Strict):
    items: List[Hypothesis] = Field(min_length=1)


class Assumptions(Strict):
    items: List[Assumption] = Field(min_length=1)


class EvidenceList(Strict):
    items: List[Evidence] = Field(min_length=1)


class EstimateDraft(Strict):
    percent: int = Field(ge=0, le=100)
    reason: str = Field(min_length=1)


class RedTeamDraft(Strict):
    premortem: str = Field(min_length=1)
    strongest_argument: str = Field(min_length=1)
    failure_scenarios: List[FailureScenario] = Field(min_length=2)
    mitigations: List[str] = Field(min_length=1)
    biases: List[BiasFlag] = Field(default_factory=list)


class MatrixDraft(Strict):
    cells: Dict[str, Dict[str, Cell]]


_DRAFT_TARGET = {
    "hypotheses": Hypotheses, "hypotheses_add": Hypotheses, "occam": OccamAnswer, "assumptions": Assumptions,
    "matrix": MatrixDraft, "estimate": EstimateDraft, "red_team": RedTeamDraft, "prose": BriefProse,
}


def _items(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, list):
        return {"items": payload}
    if isinstance(payload, dict) and "items" in payload:
        return payload
    return {"items": [payload]}


def _closed(record: CaseRecord) -> None:
    """An after-action cites the receipt by hash, so once one is recorded nothing it rests on may change."""
    if record.after_actions:
        raise ValueError("an after-action is recorded on this case, so its stages are closed: the receipt it "
                         "cites must not change. Open a new case for a new decision.")


def _invalidate(record: CaseRecord, stage: str) -> Dict[str, Any]:
    if stage in ("prose", "occam"):            # text of the brief; the gate does not rest on it
        return {"brief": None, "receipt": None}
    return {"diagnostics": None, "gate": None, "decision": None, "brief": None, "receipt": None}


# =============================================================================
# Start, submit
# =============================================================================
def start_case(store: CaseStore, charter: Dict[str, Any], staff_family: str, by: str, role: str,
               family: str, now: Optional[datetime] = None) -> CaseRecord:
    now = now or now_utc()
    ch = Charter.model_validate(charter)
    if store.exists(ch.case_id):
        raise ValueError(f"case {ch.case_id!r} already exists")
    case, _ = core.load_lessons(CaseFile(charter=ch, staff_family=staff_family), store.lessons_pack())
    record = CaseRecord(case=case, log=[
        LogEntry(at=now, stage="frame", by=by, role=role, family=family),
        LogEntry(at=now, stage="load", by="code", role="code", family="code",
                 note=f"lessons loaded: {', '.join(case.lessons_loaded) or 'none'}"),
    ])
    store.save(record)
    return record


def blind_case(store: CaseStore, case_id: str, seed: Optional[int] = None,
               now: Optional[datetime] = None) -> Tuple[CaseRecord, Dict[str, Any]]:
    """Create and record deterministic hypothesis blinding in code; return the blinded view
    (blinded_hypotheses + blinded_evidence) without exposing the true-id mapping."""
    now = now or now_utc()
    record = store.load(case_id)
    _closed(record)
    case = record.case
    if not case.hypotheses:
        raise ValueError("add hypotheses before creating blinding")
    if not case.evidence:
        raise ValueError("add evidence before creating blinding")
    hids = [h.id for h in case.hypotheses]
    if seed is None:
        seed = int(core.content_hash([case.charter.case_id, sorted(hids)])[:8], 16)
    blinding = core.make_blinding(hids, seed=seed)
    case = case.model_copy(update={"blinding": blinding, "matrices": []})
    update = _invalidate(record, "blinding")
    update["case"] = case
    update["log"] = list(record.log) + [
        LogEntry(at=now, stage="blinding", by="code", role="code", family="code",
                 note=f"seed {seed}; {len(hids)} hypotheses blinded")
    ]
    record = record.model_copy(update=update)
    store.save(record)
    view = {
        "seed": seed,
        "blinded_hypotheses": core.blinded_hypotheses(case.hypotheses, blinding),
        "blinded_evidence": core.blinded_evidence(case.evidence),
    }
    return record, view


def submit_stage(store: CaseStore, case_id: str, stage: str, payload: Any, by: str, role: str,
                 family: str, model: Optional[str] = None, note: str = "",
                 now: Optional[datetime] = None) -> Tuple[CaseRecord, List[str]]:
    """Validate and store one stage object. Returns the record and the stage's own check results."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; one of {', '.join(STAGES)}")
    if stage == "blinding":
        seed = payload.get("seed") if isinstance(payload, dict) else None
        record, _ = blind_case(store, case_id, seed=seed, now=now)
        return record, []
    now = now or now_utc()
    record = store.load(case_id)
    _closed(record)
    case = record.case
    feedback: List[str] = []
    update: Dict[str, Any] = {}

    if stage in ("hypotheses", "hypotheses_add"):
        data = _items(payload)
        data = {"items": [{**item, "proposed_by": by} for item in data["items"]]}   # who answered
        new = Hypotheses.model_validate(data).items
        hyps = new if stage == "hypotheses" else list(case.hypotheses) + new
        # Changing hypotheses invalidates any prior blinding and blinded matrices.
        case = case.model_copy(update={"hypotheses": hyps, "blinding": None, "matrices": []})
        feedback = core.check_hypotheses(hyps, case.charter.mode)
    elif stage == "occam":
        answer = OccamAnswer.model_validate(payload)
        case = case.model_copy(update={"occam": answer})
        feedback = core.check_occam(answer, case.hypotheses,
                                    record.diagnostics.leader if record.diagnostics else None)
    elif stage == "assumptions":
        items = Assumptions.model_validate(_items(payload)).items
        case = case.model_copy(update={"assumptions": items})
        feedback = core.check_assumptions(items, case.charter.mode)
    elif stage == "evidence":
        items = EvidenceList.model_validate(_items(payload)).items
        # Changing evidence invalidates any prior blinding and blinded matrices.
        case = case.model_copy(update={"evidence": items, "blinding": None, "matrices": []})
    elif stage == "matrix":
        if case.blinding is None:
            raise ValueError("create blinding first (stage 'blinding') before submitting a blinded matrix")
        if not case.evidence:
            raise ValueError("add evidence before submitting a blinded matrix")
        raw_cells = payload["cells"] if isinstance(payload, dict) and "cells" in payload else payload
        draft = MatrixDraft.model_validate({"cells": raw_cells})
        matrix = ScorerMatrix(scorer_id=by, family=family, role=role, blinded=True, cells=draft.cells)
        # Fail closed immediately if labels are unblinded, incomplete, or unknown.
        core.unblind(matrix, case.blinding, [e.id for e in case.evidence])
        matrices = [m for m in case.matrices if m.scorer_id != by] + [matrix]
        case = case.model_copy(update={"matrices": matrices})
        if role == "red_team" and family == case.staff_family:
            feedback.append(f"{by}: the staff's family ({family}) does not count as red team")
    elif stage == "estimate":
        percent = payload["percent"] if isinstance(payload, dict) else payload
        estimate = ProbabilityEstimate(by=by, family=family, role=role, percent=percent)
        if role == "red_team" and family == case.staff_family:
            feedback.append(f"{by}: the staff's family ({family}) does not count as red team")
        others = [e for e in case.estimates if e.by != by]
        case = case.model_copy(update={"estimates": others + [estimate]})
    elif stage == "red_team":
        report = RedTeamReport.model_validate({**dict(payload), "scorer_id": by, "family": family})
        reports = [r for r in case.red_team if r.scorer_id != by] + [report]
        case = case.model_copy(update={"red_team": reports})
        known = {e.id for e in case.evidence} | {a.id for a in case.assumptions}
        feedback = [f for f in core.check_red_team(reports, case.staff_family, known)
                    if not f.startswith("red team: reports from")]
        if family == case.staff_family:
            feedback.append(f"{by}: the staff's family ({family}) does not count as red team")
    elif stage == "human_hand":
        if role != "human":
            raise ValueError("only a human gives the human hand")
        case = case.model_copy(update={"human_hand": HumanHand(name=by, at=now)})
    elif stage == "prose":
        update["prose"] = BriefProse.model_validate(payload)

    update.update(_invalidate(record, stage))
    update["case"] = case
    update["log"] = list(record.log) + [LogEntry(at=now, stage=stage, by=by, role=role, family=family,
                                                 model=model, note=note)]
    record = record.model_copy(update=update)
    store.save(record)
    return record, feedback


# =============================================================================
# Drafting by a model
# =============================================================================
_STAGE_RULES = {
    "hypotheses": (
        "Generate 3–6 competing hypotheses (options), simplest first: fewest explicit assumptions. Include the "
        "current / preferred option (kind 'preferred'), at least one alternative, a minimal-change / do-nothing / "
        "delay option (kind 'minimal_change'), and an aggressive or asymmetric option when relevant. For each: its "
        "explicit assumptions, ONE probe variable (a single variable, no 'and'), and at least one kill test — the "
        "fastest inexpensive test that could falsify it — with a reject_if threshold. Ids H1, H2, …"
    ),
    "hypotheses_add": (
        "Add 1–2 hypotheses from OUTSIDE the current frame that the team has not considered (kind 'wildcard' or "
        "'alternative'), each with assumptions, one probe variable and a kill test. Continue the ids after the "
        "existing ones."
    ),
    "occam": (
        "Most readers want a simple solution, so the brief opens with one. Take the simplest hypothesis (fewest "
        "assumptions) that really answers the question and write: hypothesis (its id), answer (what to do, in plain "
        "words, at most two sentences), holds_if (the one assumption it rests on), not_enough_if (when the reader "
        "needs the rest of the brief), passed_over (for EVERY hypothesis with fewer assumptions: its id and why it "
        "is not enough). Doing nothing usually has the fewest assumptions; choose it only when it truly serves the "
        "intent. If a least-disproved hypothesis is named, stand on that one."
    ),
    "assumptions": (
        "List the key hidden assumptions behind the preferred option — at least 3 for Standard VIS; for Quick VIS "
        "at least the biggest one; more is welcome. Mark as critical the 1–2 that would damage the recommendation "
        "most if wrong. Each critical one needs a kill indicator: an observable signal, a threshold, a monitoring "
        "cadence and the pre-set action (GO, LEARN or STOP). Ids A1, A2, …"
    ),
    "matrix": (
        "Score EVERY evidence item (E1, E2, …) against EVERY blinded hypothesis label (X1, X2, …) strictly as "
        "'C' (Consistent), 'I' (Inconsistent — disproves/contradicts), 'N' (Not diagnostic), or '?' (Unknown). "
        "Return JSON with key 'cells' mapping each evidence id to a dict of every blinded label -> cell."
    ),
    "estimate": (
        "State the probability, 0–100, that the preferred option (or, if named, the least-disproved hypothesis) "
        "holds, and the reason in one sentence. Decisions are taken in the 70–100 range; never inflate a number "
        "to reach it."
    ),
    "red_team": (
        "Assume the preferred option failed badly. Give the premortem (what most likely caused it), the strongest "
        "argument against the option, two or more failure scenarios each with the signal that would show it "
        "developing, and mitigations. Flag a bias (confirmation, availability, overconfidence, anchoring, "
        "mirror_imaging, sunk_cost, status_quo) only where you can cite an evidence or assumption id from the case; "
        "otherwise flag none. Optimise for discovering what the team missed, not for agreement."
    ),
    "prose": (
        "Write the brief's prose fields only. Never state a number, the leader or the recommendation — code fills "
        "those. Fields: main_risks, recommendation_reason (why the recommendation the gate allows makes sense), "
        "next_action (action, owner, deadline YYYY-MM-DD, success_metric, kill_criterion), ooda_trigger "
        "('reassess when …'), least_disproved_reason (Standard VIS only; else an empty string)."
    ),
}


def _context(record: CaseRecord, lessons: Sequence[Lesson]) -> str:
    case = record.case
    ch = case.charter
    lines = [
        f"Mode: {ch.mode} VIS · reversibility: {ch.reversibility} · deadline {ch.deadline.isoformat()}",
        f"Commander's intent: {ch.intent.statement}",
        f"Decision question: {ch.question.text()}",
        f"Constraints: {', '.join(ch.intent.constraints)}",
    ]
    for s in ch.statements:
        lines.append(f"- {s.label}: {s.text}" + (f" [{s.source_ref}]" if s.source_ref else ""))
    for h in core.occam_order(case.hypotheses):
        lines.append(f"{h.id} ({h.kind}) {h.title} — assumptions: {'; '.join(h.assumptions) or 'none'}")
    for a in case.assumptions:
        lines.append(f"{a.id} {a.text} (importance {a.importance}, confidence {a.confidence}"
                     + (", critical" if a.critical else "") + ")")
    for e in case.evidence:
        lines.append(f"{e.id} {e.statement} (reliability {e.reliability}, channel {e.channel})")
    if record.diagnostics is not None:
        lines.append(f"Least-disproved hypothesis (code): {record.diagnostics.leader}")
    if record.gate is not None:
        g = record.gate
        lines.append(f"Gate (code): {g.recommendation}, confidence {g.confidence} % against the {g.bar} % bar; "
                     f"allowed {', '.join(g.allowed)}; warnings: {'; '.join(g.warnings) or 'none'}")
    if lessons:
        lines.append("Lessons from earlier decisions that apply:")
        lines += [f"- [{l.stage}] " + ("(a proposal to the decision owner; the bar is unchanged) "
                                       if l.kind == "threshold_proposal" else "") + l.text for l in lessons]
    return "\n".join(lines)


def _load_persona(stage: str, role: str) -> str:
    """Load the stage/role persona text from personas/ (public-repo safe)."""
    filename = "ach_scorer.md" if stage == "matrix" else ("red_team.md" if role == "red_team" else "staff.md")
    path = PERSONAS_DIR / filename
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def _blinded_context(record: CaseRecord, lessons: Sequence[Lesson]) -> str:
    """Strictly blinded context for ACH matrix scoring: true H# ids, kind, proposer, and
    designed_to_disconfirm are withheld."""
    case = record.case
    if case.blinding is None:
        raise ValueError("blinding is required to build a blinded ACH prompt")
    ch = case.charter
    lines = [
        f"Mode: {ch.mode} VIS · deadline {ch.deadline.isoformat()}",
        f"Decision question: {ch.question.text()}",
        f"Constraints: {', '.join(ch.intent.constraints)}",
        "",
        "Blinded hypotheses (labels X1..Xn only):",
    ]
    for h in core.blinded_hypotheses(case.hypotheses, case.blinding):
        lines.append(f"- {h['label']}: {h['title']} — assumptions: {'; '.join(h['assumptions']) or 'none'}")
    lines.append("")
    lines.append("Evidence register (target hypothesis withheld):")
    for e in core.blinded_evidence(case.evidence):
        lines.append(f"- {e['id']} ({e['reliability']}, channel {e['channel']}, cutoff {e['cutoff']}): {e['statement']}")
    ach_lessons = [l for l in lessons if l.stage in ("ach", "evidence")]
    if ach_lessons:
        lines.append("")
        lines.append("Lessons from earlier decisions that apply:")
        lines += [f"- [{l.stage}] {l.text}" for l in ach_lessons]
    return "\n".join(lines)


def build_prompt(record: CaseRecord, stage: str, role: str, lessons: Sequence[Lesson]) -> Tuple[str, str]:
    who = "the staff" if role == "staff" else "a red-team analyst"
    persona = _load_persona(stage, role)
    schema = _DRAFT_TARGET[stage].model_json_schema()
    prefix = f"{persona}\n\n" if persona else ""
    system = (
        f"{prefix}You are {who} of VIS (Vanguard Intelligence System), a decision-support method. AI structures and "
        "challenges; humans decide — never write that AI decided. Separate facts from assumptions; never present "
        f"an assumption as a fact.\n\n{_STAGE_RULES[stage]}\n\n"
        "Answer with JSON only — no prose before or after — that validates against this JSON Schema:\n"
        + json.dumps(schema, ensure_ascii=False)
    )
    user = _blinded_context(record, lessons) if stage == "matrix" else _context(record, lessons)
    return system, user


def extract_json(text: str) -> Any:
    """The JSON object or array in a model's answer (tolerates a thinking block or code fences)."""
    t = text.strip()
    if "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rstrip()
        if t.endswith("```"):
            t = t[:-3]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    end = max(t.rfind("}"), t.rfind("]"))
    if not starts or end <= min(starts):
        raise ValueError("no JSON in the answer")
    return json.loads(t[min(starts):end + 1])


def _short(exc: Exception, limit: int = 400) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[:limit] + " …"


RETRY_PAUSE_S = 3.0
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def _http_status(exc: Exception) -> Optional[int]:
    return getattr(getattr(exc, "response", None), "status_code", None)


def _parse_draft(stage: str, model: ModelConfig, answer: Optional[str]):
    if not answer or not answer.strip():
        raise ValueError("empty answer — the model may have spent its whole token budget on reasoning")
    data = extract_json(answer)
    if stage in ("hypotheses", "hypotheses_add"):
        data = _items(data)
        data = {"items": [{**item, "proposed_by": model.id} for item in data["items"]]}
    return _DRAFT_TARGET[stage].model_validate(data)


async def _draft_one(model: ModelConfig, stage: str, system: str, user: str, ask: Ask) -> Tuple[Optional[dict], str, str]:
    """Two attempts at most. A rate limit or server error is retried once after a pause; an answer
    that does not parse or validate is retried once with the error shown to the model."""
    prompt, error = user, ""
    for attempt in (1, 2):
        try:
            answer = await ask(model, system, prompt)
        except Exception as exc:                   # one model failing must not sink the rest
            error = _short(exc)
            if attempt == 1 and _http_status(exc) in _RETRY_STATUS:
                await asyncio.sleep(RETRY_PAUSE_S)
                continue
            return None, "", error
        try:
            draft = _parse_draft(stage, model, answer)
            note = draft.reason if isinstance(draft, EstimateDraft) else ""
            return draft.model_dump(mode="json"), note, ""
        except Exception as exc:
            error = _short(exc)
            prompt = (f"{user}\n\nYour previous answer did not validate:\n{error}\n\n"
                      "Answer again with the corrected JSON only.")
    return None, "", error


async def draft_stage(store: CaseStore, case_id: str, stage: str, models: Sequence[ModelConfig],
                      role: str, ask: Ask, now: Optional[datetime] = None) -> List[str]:
    """Ask each model to draft the stage; store every answer that validates, marked with who answered."""
    if stage not in DRAFTABLE:
        raise ValueError(f"stage {stage!r} is not drafted by a model; one of {', '.join(DRAFTABLE)}")
    if role not in ("staff", "red_team"):
        raise ValueError("a model drafts as staff or red_team, never as a human")
    if not models:
        raise ValueError("no model to draft with")
    record = store.load(case_id)
    _closed(record)
    if stage == "matrix" and record.case.blinding is None:
        record, _ = blind_case(store, case_id, now=now)
    if role == "red_team":
        refused = [m.id for m in models if model_family(m) == record.case.staff_family]
        models = [m for m in models if model_family(m) != record.case.staff_family]
        if not models:
            raise ValueError(f"every model asked is of the staff's family ({record.case.staff_family})")
    else:
        refused = []
    lessons = [l for l in core.lessons_for(store.lessons_pack(), record.case.charter.tags)
               if l.id in record.case.lessons_loaded]
    system, user = build_prompt(record, stage, role, lessons)
    results = await asyncio.gather(*[_draft_one(m, stage, system, user, ask) for m in models])
    lines = [f"{m}: refused — the staff's family does not count as red team" for m in refused]
    for model, (payload, note, error) in zip(models, results):
        if payload is None:
            lines.append(f"{model.id}: not stored — {error}")
            continue
        body = payload.get("items") if stage in ("hypotheses", "hypotheses_add", "assumptions") else payload
        _, feedback = submit_stage(store, case_id, stage, body, by=model.id, role=role,
                                   family=model_family(model), model=model.model_id, note=note, now=now)
        lines.append(f"{model.id}: stored" + (f" — {'; '.join(feedback)}" if feedback else ""))
    return lines


# =============================================================================
# Gate, decision, brief
# =============================================================================
def gate_case(store: CaseStore, case_id: str, now: Optional[datetime] = None) -> CaseRecord:
    now = now or now_utc()
    record = store.load(case_id)
    _closed(record)
    diagnostics, gate = core.run_gate(record.case)
    record = record.model_copy(update={
        "diagnostics": diagnostics, "gate": gate, "decision": None, "brief": None, "receipt": None,
        "log": list(record.log) + [LogEntry(at=now, stage="gate", by="code", role="code", family="code",
                                            note=f"{gate.recommendation} at {gate.confidence} %")],
    })
    store.save(record)
    return record


def decide_case(store: CaseStore, case_id: str, choice: Recommendation, by: str, reason: str,
                now: Optional[datetime] = None) -> CaseRecord:
    now = now or now_utc()
    record = store.load(case_id)
    _closed(record)
    if record.gate is None:
        raise ValueError("run the gate first")
    decision = core.decide(record.gate, record.case.charter, choice, by=by, at=now, reason=reason)
    record = record.model_copy(update={
        "decision": decision, "brief": None, "receipt": None,
        "log": list(record.log) + [LogEntry(at=now, stage="decision", by=by, role="human", family="human",
                                            note=f"{choice}" + (" (override)" if decision.override else ""))],
    })
    store.save(record)
    return record


def brief_case(store: CaseStore, case_id: str, aar_date: date,
               now: Optional[datetime] = None) -> Tuple[CaseRecord, str, Path]:
    now = now or now_utc()
    record = store.load(case_id)
    _closed(record)
    if record.gate is None:
        raise ValueError("run the gate first")
    if record.prose is None:
        raise ValueError("the brief's prose is missing (stage 'prose')")
    brief = core.assemble_brief(record.case, record.diagnostics, record.gate, record.prose, aar_date)
    receipt = core.issue_receipt(record.case, record.diagnostics, record.gate, brief, created_at=now,
                                 decision=record.decision)
    page = core.render_brief(brief) + f"\nReceipt: `{receipt.receipt_hash}`\n"
    path = store.write_text(case_id, ".brief.md", page)
    record = record.model_copy(update={
        "brief": brief, "receipt": receipt,
        "log": list(record.log) + [LogEntry(at=now, stage="brief", by="code", role="code", family="code",
                                            note=f"receipt {receipt.receipt_hash[:12]}")],
    })
    store.save(record)
    return record, page, path


# =============================================================================
# After action (stage 9) and lessons (stage 10) — no model is called on this path
# =============================================================================
def after_action_case(store: CaseStore, case_id: str, by: str, fields: Dict[str, Any],
                      now: Optional[datetime] = None) -> CaseRecord:
    """Record the decision owner's outcome as a NEW record that cites the receipt. Allowed after the review
    date (it is shown as late); refused without a brief and receipt, or when ``by`` is not the decision owner.
    The receipt, the brief and the decision are not touched. Records only add: the latest stands."""
    now = now or now_utc()
    record = store.load(case_id)
    if record.brief is None or record.receipt is None:
        raise ValueError("no brief and receipt on this case yet; an after-action reviews a decision that has them")
    aar = core.record_after_action(record.case.charter, record.receipt, record.brief, record.case.assumptions,
                                   by=by, at=now, fields=fields)
    late = core.days_late(record.brief.aar_date, now)
    note = f"outcome {aar.forecast_outcome}; failed stage {aar.failed_stage}" + (f"; late by {late} day(s)" if late else "")
    record = record.model_copy(update={
        "after_actions": list(record.after_actions) + [aar],
        "log": list(record.log) + [LogEntry(at=now, stage="after_action", by=by, role="human", family="human",
                                            note=note)],
    })
    store.save(record)
    return record


def propose_lesson(store: CaseStore, case_id: str, by: str, stage: str, kind: str, text: str,
                   applies_to: Optional[Sequence[str]] = None, lesson_id: Optional[str] = None,
                   now: Optional[datetime] = None) -> Lesson:
    """Propose a lesson (PROPOSED) against a case that has an after-action. Code fills the receipt hash from
    the case; ``applies_to`` defaults to the case's tags. A proposal never enters the pack by itself."""
    now = now or now_utc()
    record = store.load(case_id)
    if not record.after_actions or record.receipt is None:
        raise ValueError("record the after-action first (vis-aar); a lesson comes from a reviewed decision")
    tags = list(applies_to) if applies_to else list(record.case.charter.tags)
    if not tags:
        raise ValueError("this case has no tags: say when the lesson applies (applies_to), or '*' for every case")
    proposals = store.proposed_lessons()
    taken = {l.id for l in proposals} | {l.id for l in store.lessons_pack().lessons}
    if lesson_id:
        if lesson_id in taken:
            raise ValueError(f"lesson id {lesson_id!r} is already used")
        new_id = lesson_id
    else:
        n = len(taken) + 1
        while f"L{n}" in taken:
            n += 1
        new_id = f"L{n}"
    lesson = Lesson(id=new_id, source_receipt_hash=record.receipt.receipt_hash, stage=stage, applies_to=tags,
                    kind=kind, text=text, proposed_by=by, proposed_at=now)
    failures = core.check_lesson(lesson, record.receipt)
    if failures:
        raise ValueError("; ".join(failures))
    store.save_proposed_lessons(proposals + [lesson])
    return lesson


def accept_proposed_lesson(store: CaseStore, lesson_id: str, by: str,
                           now: Optional[datetime] = None) -> Tuple[Lesson, LessonsPack]:
    """The decision owner of the lesson's battle accepts it; only then does it enter the pack (a new version)."""
    now = now or now_utc()
    latest = store.latest_lesson_records()
    if lesson_id not in latest:
        raise ValueError(f"no proposed lesson {lesson_id!r}; see vis-lesson list")
    pack = store.lessons_pack()
    if any(l.id == lesson_id for l in pack.lessons):
        raise ValueError(f"lesson {lesson_id!r} is already accepted")
    lesson = latest[lesson_id]
    source = store.case_by_receipt(lesson.source_receipt_hash)
    if source is None:
        raise ValueError(f"the case that lesson {lesson_id!r} cites is not in this case folder")
    accepted = core.accept_lesson(lesson, by, now, decision_owner=source.case.charter.roles.decision_owner)
    new_pack = core.add_to_pack(pack, [accepted])
    store.save_lessons_pack(new_pack)
    return accepted, new_pack


def reject_proposed_lesson(store: CaseStore, lesson_id: str, by: str, reason: str,
                           now: Optional[datetime] = None) -> Lesson:
    """The decision owner of the lesson's battle rejects a PROPOSED lesson.
    The rejection is appended to the audit trail; the lessons pack is not changed."""
    now = now or now_utc()
    latest = store.latest_lesson_records()
    if lesson_id not in latest:
        raise ValueError(f"no proposed lesson {lesson_id!r}; see vis-lesson list")
    pack = store.lessons_pack()
    if any(l.id == lesson_id for l in pack.lessons):
        raise ValueError(f"lesson {lesson_id!r} is already accepted; use withdraw to remove it from the pack")
    lesson = latest[lesson_id]
    source = store.case_by_receipt(lesson.source_receipt_hash)
    if source is None:
        raise ValueError(f"the case that lesson {lesson_id!r} cites is not in this case folder")
    rejected = core.reject_lesson(
        lesson, by, now, decision_owner=source.case.charter.roles.decision_owner, reason=reason,
    )
    store.save_proposed_lessons(list(store.proposed_lessons()) + [rejected])
    return rejected


def withdraw_accepted_lesson(store: CaseStore, lesson_id: str, by: str, reason: str,
                             now: Optional[datetime] = None) -> Tuple[Lesson, LessonsPack]:
    """The decision owner of the lesson's battle withdraws an ACCEPTED lesson.
    Writes a new versioned, content-hashed pack without the lesson and appends the WITHDRAWN record
    to the audit trail without deleting earlier history."""
    now = now or now_utc()
    pack = store.lessons_pack()
    accepted = next((l for l in pack.lessons if l.id == lesson_id), None)
    if accepted is None:
        latest = store.latest_lesson_records()
        if lesson_id in latest:
            raise ValueError(f"lesson {lesson_id!r} is {latest[lesson_id].status}, not ACCEPTED in the pack")
        raise ValueError(f"no accepted lesson {lesson_id!r} in the pack; see vis-lesson list")
    source = store.case_by_receipt(accepted.source_receipt_hash)
    if source is None:
        raise ValueError(f"the case that lesson {lesson_id!r} cites is not in this case folder")
    withdrawn = core.withdraw_lesson(
        accepted, by, now, decision_owner=source.case.charter.roles.decision_owner, reason=reason,
    )
    new_pack = core.remove_from_pack(pack, lesson_id)
    store.save_lessons_pack(new_pack)
    store.save_proposed_lessons(list(store.proposed_lessons()) + [withdrawn])
    return withdrawn, new_pack


# =============================================================================
# Reading a case
# =============================================================================
def _today(today: Optional[date]) -> date:
    return today or now_utc().date()


def _days(n: int) -> str:
    return f"{n} day" + ("" if n == 1 else "s")


def aar_status(record: CaseRecord, today: Optional[date] = None) -> Optional[str]:
    """Where the after-action stands: None until there is a brief; then due / overdue, or recorded (late or not)."""
    if record.brief is None or record.receipt is None:
        return None
    due = record.brief.aar_date
    if record.after_actions:
        last = record.after_actions[-1]
        late = core.days_late(due, last.recorded_at)
        return (f"recorded {last.recorded_at.date().isoformat()}"
                + (f", late by {_days(late)} (review date {due.isoformat()})" if late
                   else f" (review date {due.isoformat()})"))
    delta = (due - _today(today)).days
    when = f"overdue by {_days(-delta)}" if delta < 0 else ("due today" if delta == 0 else f"due in {_days(delta)}")
    return f"review date {due.isoformat()} — {when}"


def lessons_of(store: CaseStore, record: CaseRecord) -> List[Tuple[Lesson, str]]:
    """The lessons proposed against this case's receipt, each with its current status
    (ACCEPTED means it is currently in the verified pack; otherwise its latest recorded status)."""
    if record.receipt is None:
        return []
    latest = [l for l in store.latest_lesson_records().values()
              if l.source_receipt_hash == record.receipt.receipt_hash]
    try:
        accepted = {l.id: l for l in store.lessons_pack().lessons}
    except ValueError:
        return [(l, "status unknown (the pack file does not verify)") for l in latest]
    return [(accepted[l.id], "ACCEPTED") if l.id in accepted else (l, l.status) for l in latest]


def _lesson_line(lesson: Lesson, status: str) -> str:
    line = f"- {lesson.id} [{status} · {lesson.kind} · {lesson.stage} · applies to {', '.join(lesson.applies_to)}] {lesson.text}"
    if status == "REJECTED" and lesson.rejected_reason:
        line += f" — rejected by {lesson.rejected_by}: {lesson.rejected_reason}"
    elif status == "WITHDRAWN" and lesson.withdrawn_reason:
        line += f" — withdrawn by {lesson.withdrawn_by}: {lesson.withdrawn_reason}"
    if lesson.kind == "threshold_proposal":
        line += " — a proposal for the owner's amendment; code never applies it"
    return line


def next_steps(record: CaseRecord, today: Optional[date] = None,
               lessons: Sequence[Tuple[Lesson, str]] = ()) -> List[str]:
    case = record.case
    todo: List[str] = []
    if len(case.hypotheses) < core.HYPOTHESES_MIN:
        todo.append("hypotheses (3–6, with a minimal-change option)")
    if case.occam is None and record.brief is None:
        todo.append("occam (the simplest answer that may be enough; the brief opens with it)")
    if not any(a.critical for a in case.assumptions):
        todo.append("assumptions (at least the biggest one, marked critical, with its kill indicator)")
    if not any(e.role in ("staff", "human") for e in case.estimates):
        todo.append("estimate (the staff's or the decision owner's percent)")
    if case.charter.mode == "standard":
        if not case.evidence:
            todo.append("evidence (register with source_ref or tacit attribution)")
        if case.blinding is None:
            todo.append("blinding (vis-step stage='blinding')")
        red_mat_families = {m.family for m in case.matrices if m.role == "red_team" and m.family != case.staff_family}
        if not any(m.role == "staff" for m in case.matrices) or len(red_mat_families) < core.RED_TEAM_MIN_FAMILIES:
            todo.append(f"matrix (blinded ACH: staff + ≥ {core.RED_TEAM_MIN_FAMILIES} independent red-team families)")
        red_rep_families = {r.family for r in case.red_team if r.family != case.staff_family}
        if len(red_rep_families) < core.RED_TEAM_MIN_FAMILIES:
            todo.append(f"red_team (≥ {core.RED_TEAM_MIN_FAMILIES} independent red-team families)")
        red_est_families = {e.family for e in case.estimates if e.role == "red_team" and e.family != case.staff_family}
        if len(red_est_families) < core.RED_TEAM_MIN_FAMILIES:
            todo.append(f"estimate (≥ {core.RED_TEAM_MIN_FAMILIES} independent red-team families)")
    if case.charter.reversibility in core.HUMAN_HAND_REQUIRED and case.human_hand is None:
        todo.append("human_hand (decision owner, role='human')")
    if record.gate is None:
        todo.append("gate")
    if record.prose is None:
        todo.append("prose (for the brief)")
    if record.brief is None:
        todo.append("brief (with its after-action date)")
    elif not record.after_actions:
        todo.append(f"after-action (vis-aar, by the decision owner) — {aar_status(record, today)}")
    else:
        waiting = [l.id for l, status in lessons if status == "PROPOSED"]
        if waiting:
            todo.append(f"lessons waiting for the decision owner's acceptance (vis-lesson accept): {', '.join(waiting)}")
    return todo


def _aar_lines(record: CaseRecord, lessons: Sequence[Tuple[Lesson, str]]) -> List[str]:
    last = record.after_actions[-1]
    n = len(record.after_actions)
    forecast = core.forecast_accuracy([(record.case.charter.case_id, record.brief.confidence, last.forecast_outcome)])
    lines = [
        f"**After action:** {aar_status(record)} · record {n} of {n}"
        + (" — earlier records are kept" if n > 1 else "")
        + f" · review held {last.held_on.isoformat()} · by {last.recorded_by}",
        f"**Outcome against the forecast:** {last.forecast_outcome.replace('_', ' ')} · failed stage: "
        f"{last.failed_stage.replace('_', ' ')}"
        + (f" · assumption failures: {', '.join(last.assumption_failures)}" if last.assumption_failures else ""),
        f"**Forecast accuracy** (from the stored confidence of {record.brief.confidence} %): {forecast.statement}",
        f"- planned: {last.planned}", f"- happened: {last.happened}",
        f"- learned: {last.learned}", f"- next step: {last.next_step}",
    ]
    if last.execution_friction:
        lines.append(f"- execution friction: {last.execution_friction}")
    if last.decision_velocity_days is not None:
        lines.append(f"- decision velocity: {_days(last.decision_velocity_days)}")
    if last.kpi_deltas:
        lines.append("- KPI deltas: " + ", ".join(f"{k} {v:+g}" for k, v in last.kpi_deltas.items()))
    if lessons:
        lines.append("**Lessons from this case:**")
        lines += [_lesson_line(l, status) for l, status in lessons]
    return lines


def summary(record: CaseRecord, today: Optional[date] = None,
            lessons: Sequence[Tuple[Lesson, str]] = ()) -> str:
    case = record.case
    ch = case.charter
    lines = [
        f"# {ch.case_id} — {ch.mode} VIS · {ch.reversibility} · decision owner {ch.roles.decision_owner}",
        f"**Question:** {ch.question.text()}",
        f"**Hypotheses:** {len(case.hypotheses)} · **assumptions:** {len(case.assumptions)} · "
        f"**evidence:** {len(case.evidence)} · **matrices:** {len(case.matrices)} · "
        f"**estimates:** {len(case.estimates)} · **red team:** {len(case.red_team)} · "
        f"**lessons loaded:** {', '.join(case.lessons_loaded) or 'none'}",
    ]
    if record.diagnostics is not None:
        d = record.diagnostics
        lines.append(
            f"**ACH Diagnostics:** leader {d.leader} (margin {d.margin}) · most contradicted {d.most_contradicted} · "
            f"most diagnostic {', '.join(d.most_diagnostic) or 'none'} · flip item {d.flip_item or 'none'}"
        )
    if record.gate is not None:
        g = record.gate
        lines.append(f"**Gate:** {g.recommendation} · {g.confidence} % ({g.headroom:+d} against {g.bar} %) · "
                     f"allowed {', '.join(g.allowed)}")
        lines += [f"- failure: {f}" for f in g.failures] + [f"- warning: {w}" for w in g.warnings]
    if record.decision is not None:
        d = record.decision
        lines.append(f"**Decision:** {d.choice} by {d.by}" + (" — override" if d.override else ""))
    if record.receipt is not None:
        lines.append(f"**Receipt:** `{record.receipt.receipt_hash}`")
    if record.after_actions:
        lines += _aar_lines(record, lessons)
    todo = next_steps(record, today, lessons)
    if todo:
        lines.append("**Next:** " + "; ".join(todo))
    lines.append("**Who answered:**")
    lines += [f"- {e.at.isoformat()} {e.stage}: {e.by} ({e.role}{', ' + e.model if e.model else ''})"
              + (f" — {e.note}" if e.note else "") for e in record.log[-12:]]
    return "\n".join(lines)


def show_case(store: CaseStore, case_id: str, today: Optional[date] = None) -> str:
    record = store.load(case_id)
    return summary(record, today, lessons_of(store, record))


def list_cases(store: CaseStore, today: Optional[date] = None) -> str:
    """Every case with where its after-action stands, and the forecast record over the cases that have one."""
    ids = store.list()
    if not ids:
        return "(no cases yet)"
    lines: List[str] = []
    scored: List[Tuple[str, int, Any]] = []
    for case_id in ids:
        try:
            record = store.load(case_id)
        except ValueError as exc:
            lines.append(f"- {case_id} — unreadable: {_short(exc, 160)}")
            continue
        status = aar_status(record, today)
        lines.append(f"- {case_id}" + (f" — after action: {status}" if status else ""))
        if record.after_actions and record.brief is not None:
            scored.append((case_id, record.brief.confidence, record.after_actions[-1].forecast_outcome))
    if scored:
        lines += ["", "Forecast accuracy: " + core.forecast_accuracy(scored).statement]
    return "\n".join(lines)


def lessons_overview(store: CaseStore) -> str:
    """The pack (version, hash, accepted lessons), proposals still waiting, and closed (rejected/withdrawn) lessons."""
    pack = store.lessons_pack()
    accepted_ids = {l.id for l in pack.lessons}
    latest = list(store.latest_lesson_records().values())
    waiting = [l for l in latest if l.id not in accepted_ids and l.status == "PROPOSED"]
    rejected = [l for l in latest if l.id not in accepted_ids and l.status == "REJECTED"]
    withdrawn = [l for l in latest if l.id not in accepted_ids and l.status == "WITHDRAWN"]
    lines = [f"**Lessons pack:** version {pack.version} · {len(pack.lessons)} accepted lesson(s)"
             + (f" · hash `{core.content_hash(pack)}`" if (pack.lessons or pack.version > 0) else "")]
    lines += [_lesson_line(l, "ACCEPTED") for l in pack.lessons]
    lines.append(f"**Proposed, waiting for the decision owner:** {len(waiting)}")
    lines += [_lesson_line(l, "PROPOSED") for l in waiting]
    if rejected:
        lines.append(f"**Rejected:** {len(rejected)}")
        lines += [_lesson_line(l, "REJECTED") for l in rejected]
    if withdrawn:
        lines.append(f"**Withdrawn:** {len(withdrawn)}")
        lines += [_lesson_line(l, "WITHDRAWN") for l in withdrawn]
    return "\n".join(lines)


def loaded_lessons_text(store: CaseStore, record: CaseRecord) -> str:
    """What vis-start shows of the pack: the lessons that were loaded for this case, in stage order."""
    if not record.case.lessons_loaded:
        return ""
    loaded = [l for l in core.lessons_for(store.lessons_pack(), record.case.charter.tags)
              if l.id in record.case.lessons_loaded]
    return "\n".join(["**Lessons loaded from the pack:**"] + [_lesson_line(l, "ACCEPTED") for l in loaded])
