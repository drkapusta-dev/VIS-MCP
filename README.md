# VIS-MCP

**Experimental MCP server for structured, bias-resistant decision deliberation.**

Status: **experimental · synthetic · not production.** This repo is intentionally isolated from any
production codebase.

## What it is
The VIS decision method (Vanguard Intelligence System) as an enforced pipeline. Models draft and score;
**pure code** decides every form and every number:

`Load lessons → Frame → Occam → Evidence → ACH (blinded) → Assumptions & kill indicators → Red Team →
Gate (GO / LEARN / STOP) → Decision Brief + DecisionReceipt → After action → Lessons pack`

- **Occam generates, ACH eliminates.** Hypotheses are ordered simplest-first (fewest explicit assumptions)
  in code; they die by inconsistent evidence. The least-disproved hypothesis leads, never the most
  supported one; a tie goes to the simpler hypothesis.
- **The brief opens with Occam.** Most readers want a simple solution, so the first thing they read is the simplest
  answer that may be enough, the one assumption it rests on and when it is not enough; whoever needs no more stops
  there. Code checks "simplest": every hypothesis with fewer assumptions must be passed over with a reason, and in
  Standard VIS the answer stands on the least-disproved hypothesis. Without it there is no brief.
- **Blinding** is a deterministic, seeded, recorded permutation of hypothesis labels; scorers never see
  which option is preferred. Re-attachment to true labels is pure code.
- **Decisions are taken in the 70–100 % confidence range: 70 is the minimum, more is better.** The
  confidence number is the estimate itself; code never bends it. The brief shows how far above the bar
  a decision stands.
- **The reversibility gate:** reversible decisions → GO allowed at ≥ 70 %; irreversible or severe →
  ≥ 80 % **and** the decision owner's recorded hand. A failed gate or a tripped kill indicator takes GO
  out of the allowed set. Weak spots (fewer than 3 independent channels, a critical assumption held at
  low confidence, an unresolved item that could flip the leader) block GO on an irreversible decision and
  are shown as warnings on a reversible one.
- **Evidence weights:** one high-reliability item weighs as much as three low ones (H 3 · M 2 · L 1).
- **After action:** every brief carries its review date. The decision owner records what happened as a new
  record that cites the receipt hash (the receipt, brief and decision are never edited); code computes the
  forecast accuracy and the lateness; the owner names which stage failed from a closed list. Accepted lessons
  form a versioned, content-hashed pack that the next decision loads. Lessons add checks and warnings; they
  never move a threshold — a threshold proposal is stored for the owner's amendment and code never applies it.

## What exists today
| Part | State |
|---|---|
| `ask-all`, `list-models` (MCP tools) | live — one question to N models concurrently |
| `vis_schemas.py` — typed objects of every stage | built, tested |
| `vis_core.py` — Occam order, blinding, ACH scoring and its four diagnostics, gates, reversibility bar, brief, receipt hash, lessons pack | built, tested, no model calls |
| `vis_case.py` + MCP tools `vis-start`, `vis-step`, `vis-gate`, `vis-decide`, `vis-brief`, `vis-show` — **Quick & Standard VIS** over a private case file (including deterministic `blinding`, blinded ACH `matrix`, `evidence`, `human_hand`) | built, tested |
| MCP tool `vis-aar` — the decision owner records the outcome of a briefed decision (planned · happened · learned · next step · outcome against the forecast · failed stage); forecast accuracy (Brier) in `vis_core.py` | built, tested, no model call |
| MCP tool `vis-lesson` — propose, owner-only accept / reject / withdraw, list; the accepted lessons pack (JSONL, versioned, content-hashed) that `vis-start` loads | built, tested, no model call |
| `personas/` (`staff.md`, `red_team.md`, `ach_scorer.md`) wired into `build_prompt()` | built, tested |
| Amending a threshold | **by design outside code** — a `threshold_proposal` is stored for the owner's amendment and never applied by code |
| A dedicated staff-voice provider | built, tested (`openai_compat` provider with env-only `base_url`, `api_key`, `model_id` and concrete `family`) |
| Emitting the receipt to an evidence backend (`EVIDENCE_SEAM`) | built, tested — opt-in via `VIS_EVIDENCE_SINK_DIR` (JSONL) and/or `VIS_EVIDENCE_SINK_URL` (HTTP POST); pure no-op when unset |

`ask-all synthesize=true` lets one model merge the answers. That is a convenience for reading red-team
answers side by side — never the synthesis stage, which is code.

## Architecture boundary (binding)
VIS produces **decision-support evidence** only. It:
- emits a `DecisionReceipt` as an **external evidence-artifact reference** to a pluggable evidence backend
  **over a data boundary** (HTTP / port / file) — it does **not** import the backend's code;
- **never** calls a settlement / finality layer;
- treats a reference as **not** a verification (a reference is carried, not attested).

VIS assesses; the decision owner decides. Nothing VIS writes says "AI decided".

## Claim discipline
VIS output is **decision-support ("readiness") evidence, not legal / audit / qualified certification.**
No certification, compliance, or finality claims in code, docs, tests, or commit messages.

## Layout
```
VIS-MCP/
├── server.py             # MCP server (ask-all, list-models, vis-* tools; evidence-seam emit, dormant)
├── vis_schemas.py        # Pydantic single source of truth (every stage + DecisionReceipt + canonical_json)
├── vis_core.py           # the pure-code pipeline core: ordering, blinding, scoring, gates, receipt, forecast accuracy, lessons
├── vis_case.py           # the case store and handlers (submit or draft, gate, decide, brief, after action, lessons)
├── config.yaml           # env-only keys; model list; fail-closed
├── personas/             # role & stage personas (staff.md, red_team.md, ach_scorer.md)
├── docs/EVIDENCE_SEAM.md # the reference-dict contract VIS emits (data boundary, not a code import)
├── tests/                # no network
└── pyproject.toml
```

## Quick VIS over MCP
1. `vis-start` — the charter (intent, question, roles, deadline, reversibility set by the decision owner). Loads the
   lessons pack. Quick VIS is for reversible decisions only.
2. `vis-step` — `hypotheses`, `occam`, `assumptions`, `estimate`, optionally `red_team`, then `prose`. Hand a stage in
   (`payload` + `by` / `role` / `family`) or let models draft it (`draft_with`); a draft is stored only if it
   validates, and code stamps who answered. A model's draft is never `human`.
3. `vis-gate` — pure code: the allowed GO / LEARN / STOP, the confidence against its bar, failures and warnings.
4. `vis-decide` — the decision owner's call; anything other than the recommendation is recorded as an override.
5. `vis-brief` — the one-page brief and the `DecisionReceipt`, with the after-action review date.
6. `vis-aar` — after the review date (or before it), the decision owner records the outcome. See below.
7. `vis-lesson` — propose lessons from the review; the decision owner accepts them into the pack.

`vis-show` shows a case with where its after-action stands (due, overdue, recorded, late) and what is next; without
a case id it lists every case the same way.

Cases live in a private local folder: `VIS_CASES_DIR` (default `~/.vis/cases`, created 0700, files 0600), never in
this repo. The lessons pack (`lessons_pack.jsonl`) and the lessons proposed so far (`lessons_proposed.jsonl`) are in
the same folder.

## After action and lessons
`vis-aar` works on a case that has a brief and a receipt and a recorded decision, and only for the decision owner
(`by` must be the owner, as for `vis-decide`).
- **A new record, never an edit.** It cites the receipt hash and is stored in the case file beside the receipt, brief
  and decision, which it never changes. Records only add; the latest stands and earlier ones are kept. Once one
  exists the case's stages are closed (the receipt it cites cannot change); a new decision is a new case.
- **Late is shown, not refused.** Recording after the brief's review date is allowed; code computes the days late
  from its own clock.
- **Forecast accuracy** is computed in code from the confidence stored in the brief and the outcome the owner records
  (`held`, `did_not_hold`, or `not_observable`, which is not scored): the Brier score with every step shown. One case
  shows its pieces and nothing more; from two cases a mean score is shown, still never as a calibration.
- **Post-mortem:** the owner picks the failed stage from a closed list: `frame`, `hypotheses`, `evidence`,
  `estimate`, `red_team`, `gate`, `none`.
- **Lessons:** `vis-lesson propose` adds a PROPOSED lesson against a reviewed case (id, source receipt hash filled by
  code, pipeline stage, the tags it applies to, and a check, a warning or a threshold proposal). `accept`, `reject`
  and `withdraw` are the decision owner's only: `accept` enters the lesson into the pack as a new version; `reject`
  closes a `PROPOSED` lesson with a reason without touching the pack; `withdraw` removes an `ACCEPTED` lesson in a
  new versioned, content-hashed pack (`lessons_pack.jsonl`) while preserving the full append-only audit trail in
  `lessons_proposed.jsonl`. The next `vis-start` loads the lessons whose tags match, records the pack hash and the
  lesson ids in the case and its receipt, and shows them. A pack file that does not match its recorded hash is
  refused, never half-loaded.
- **A lesson never moves a threshold.** A `threshold_proposal` is carried and shown as a proposal for the owner's
  amendment; no code reads a lesson when it gates.

## Standalone `.venv` and Tests
Build a self-contained virtual environment and run the offline unit + MCP `stdio` subprocess tests (no network, leaves `~/.vis/cases` untouched via isolated `VIS_CASES_DIR`):
```
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest tests/ -v -p no:cacheprovider
```
Or without touching any `.venv`:
```
uv run --no-project --with pytest --with pytest-asyncio --with "mcp>=1.27,<2" --with pydantic --with httpx --with instructor --with pyyaml --with tenacity --with rich python -m pytest tests/ -v -p no:cacheprovider
```
- **MCP `stdio` fixtures (`tests/conftest.py`):** `session_task_context` runs `open_mcp_session` inside one dedicated
  `asyncio.Task` so `anyio` cancel scopes enter and exit in the same task during `pytest-asyncio` fixture teardown.
- **Live provider tests (`tests/test_99_live.py`):** deselected by default (`addopts = "-m 'not live'"`); opt in
  explicitly with `-m live` when provider API keys are set.

## Secrets and custom endpoints
Endpoints, model slugs and API keys come from environment variables only. Never commit keys or internal addresses;
`config.yaml` uses `${ENV_VAR}` interpolation and fails closed if a variable is missing or empty.
- **Custom OpenAI-compatible staff voice (`provider: openai_compat`):** set `VIS_STAFF_BASE_URL` (e.g.
  `http://127.0.0.1:8000/v1`, normalized to `/chat/completions`), `VIS_STAFF_API_KEY`, and `VIS_STAFF_MODEL_ID`.
  A local endpoint without authentication should still pass a non-empty placeholder (e.g. `VIS_STAFF_API_KEY=local`)
  rather than bypassing fail-closed checks.
- **Sovereign OpenAI-compatible red-team slots (`challenger`, `skeptic`):** Standard VIS with Blinded ACH requires
  `>= 2` independent non-staff families (`RED_TEAM_MIN_FAMILIES = 2`). Configure `challenger` via `VIS_RED_BASE_URL`,
  `VIS_RED_API_KEY`, `VIS_RED_MODEL_ID` (`family: custom-red-challenger`) and `skeptic` via `VIS_RED2_BASE_URL`,
  `VIS_RED2_API_KEY`, `VIS_RED2_MODEL_ID` (`family: custom-red-skeptic`). Optionally set
  `VIS_RED_TEAM_MODELS=challenger,skeptic` to override `defaults.red_team` without editing `config.yaml`.
- **Opt-in `EVIDENCE_SEAM` sink (`emit_to_sink`):** set `VIS_EVIDENCE_SINK_DIR` (append-only `vis_evidence_refs.jsonl`)
  and/or `VIS_EVIDENCE_SINK_URL` (HTTP POST, optional `VIS_EVIDENCE_SINK_TOKEN`). Unset = pure no-op. Reference ≠
  verification (carried, not attested).
