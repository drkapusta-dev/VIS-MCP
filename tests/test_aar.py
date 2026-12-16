"""v1 step 4a — the after-action tool and the lessons loop. No network, no model: temp dirs only."""
import asyncio
import json
import stat
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

import vis_case
import vis_core as core
from test_case import HYPOTHESES, OCCAM, OWNER, PROSE, STAFF, charter, fake_ask, T0
from vis_schemas import _FORBIDDEN_WORDING, AfterAction, Lesson, LessonsPack, content_hash

RECORDED = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)      # 17 days after the review date below
REVIEW_DATE = date(2026, 11, 20)
ASSUMPTIONS = [{"id": "A1", "text": "the pilot predicts demand", "importance": "H", "confidence": "M",
                "owner": "Recommender", "critical": True,
                "kill_indicator": {"observable": "sign-ups", "threshold": "< 12 by 15 Jan",
                                   "cadence": "weekly", "action": "STOP"}}]
AAR = {"planned": "12 strangers pay by 15 Jan", "happened": "9 strangers paid", "learned": "alumni inflated demand",
       "next_step": "widen the channel", "forecast_outcome": "held", "failed_stage": "none"}


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    return vis_case.CaseStore(tmp_path / "cases")


def briefed(store, case_id="aar-001", tags=("courses",), aar_date=REVIEW_DATE, decided=True, percent=76):
    """A Quick VIS case taken to its brief and receipt with typed-in stages: no model is asked."""
    ch = charter(case_id)
    ch["tags"] = list(tags)
    vis_case.start_case(store, ch, staff_family="qwen", by="Recommender", role="human", family="human", now=T0)
    for stage, payload in (("hypotheses", HYPOTHESES), ("occam", OCCAM), ("assumptions", ASSUMPTIONS), ("estimate", percent),
                           ("prose", PROSE)):
        vis_case.submit_stage(store, case_id, stage, payload, by="Recommender", role="human", family="human",
                              now=T0)
    vis_case.gate_case(store, case_id, now=T0)
    if decided:
        vis_case.decide_case(store, case_id, "GO", by=OWNER, reason="agree", now=T0)
    record, _, _ = vis_case.brief_case(store, case_id, aar_date, now=T0)
    return record


def reviewed(store, case_id="aar-001", **kwargs):
    briefed(store, case_id, **kwargs)
    return vis_case.after_action_case(store, case_id, by=OWNER, fields=dict(AAR), now=RECORDED)


# ----------------------------------------------------------------------------- recording the outcome


def test_refused_without_a_brief_and_receipt(store):
    ch = charter("early-001")
    vis_case.start_case(store, ch, staff_family="qwen", by="R", role="human", family="human", now=T0)
    with pytest.raises(ValueError, match="no brief and receipt"):
        vis_case.after_action_case(store, "early-001", by=OWNER, fields=dict(AAR), now=RECORDED)
    for stage, payload in (("hypotheses", HYPOTHESES), ("occam", OCCAM), ("assumptions", ASSUMPTIONS), ("estimate", 76)):
        vis_case.submit_stage(store, "early-001", stage, payload, by="R", role="human", family="human", now=T0)
    vis_case.gate_case(store, "early-001", now=T0)                    # a gate, still no brief
    with pytest.raises(ValueError, match="no brief and receipt"):
        vis_case.after_action_case(store, "early-001", by=OWNER, fields=dict(AAR), now=RECORDED)
    assert store.load("early-001").after_actions == []


def test_refused_when_by_is_not_the_decision_owner(store):
    briefed(store)
    for who in ("Recommender", "qwen", "someone else"):
        with pytest.raises(ValueError, match="only the decision owner records the outcome"):
            vis_case.after_action_case(store, "aar-001", by=who, fields=dict(AAR), now=RECORDED)
    assert store.load("aar-001").after_actions == []


def test_refused_when_the_receipt_records_no_decision(store):
    briefed(store, decided=False)
    with pytest.raises(ValueError, match="no decision to review"):
        vis_case.after_action_case(store, "aar-001", by=OWNER, fields=dict(AAR), now=RECORDED)


def test_the_record_cites_the_receipt_and_adds_without_overwriting(store):
    before = briefed(store)
    brief_page = (store.root / "aar-001.brief.md").read_bytes()
    after = vis_case.after_action_case(store, "aar-001", by=OWNER, fields=dict(AAR), now=RECORDED)

    aar = after.after_actions[0]
    assert aar.receipt_hash == before.receipt.receipt_hash and aar.recorded_by == OWNER
    assert aar.recorded_at == RECORDED and aar.held_on == RECORDED.date()      # review day defaults to the recording day
    reloaded = store.load("aar-001")
    assert reloaded.receipt == before.receipt and reloaded.brief == before.brief       # the overlay adds only
    assert reloaded.decision == before.decision and reloaded.gate == before.gate
    assert core.verify_receipt(reloaded.receipt) and content_hash(reloaded.brief) == reloaded.receipt.brief_hash
    assert (store.root / "aar-001.brief.md").read_bytes() == brief_page
    assert reloaded.log[-1].stage == "after_action" and reloaded.log[-1].by == OWNER
    assert "outcome held" in reloaded.log[-1].note and "late by 17 day(s)" in reloaded.log[-1].note


def test_a_case_file_from_before_the_after_action_tool_still_loads(store):
    briefed(store)
    path = store.root / "aar-001.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("after_actions")
    path.write_text(json.dumps(data), encoding="utf-8")
    assert store.load("aar-001").after_actions == []


def test_code_fills_the_receipt_hash_and_who_recorded_it(store):
    briefed(store)
    for name in ("receipt_hash", "recorded_by", "recorded_at"):
        with pytest.raises(ValueError, match="code fills"):
            vis_case.after_action_case(store, "aar-001", by=OWNER, fields={**AAR, name: "x"}, now=RECORDED)
    with pytest.raises(ValidationError):                                  # strict: an unknown field is refused
        vis_case.after_action_case(store, "aar-001", by=OWNER, fields={**AAR, "verdict": "good"}, now=RECORDED)
    with pytest.raises(ValueError, match="unknown assumption ids"):
        vis_case.after_action_case(store, "aar-001", by=OWNER, fields={**AAR, "assumption_failures": ["A9"]},
                                   now=RECORDED)
    assert store.load("aar-001").after_actions == []


def test_optional_review_fields_are_kept(store):
    briefed(store)
    record = vis_case.after_action_case(
        store, "aar-001", by=OWNER, now=RECORDED,
        fields={**AAR, "held_on": "2026-11-21", "assumption_failures": ["A1"], "execution_friction": "slow sign-off",
                "decision_velocity_days": 3, "kpi_deltas": {"sign-ups": -3, "revenue": 1.5}})
    aar = record.after_actions[0]
    assert aar.held_on == date(2026, 11, 21) and aar.assumption_failures == ["A1"]
    assert aar.decision_velocity_days == 3 and aar.kpi_deltas == {"sign-ups": -3.0, "revenue": 1.5}
    shown = vis_case.summary(record)
    assert "assumption failures: A1" in shown and "slow sign-off" in shown and "sign-ups -3" in shown


# ----------------------------------------------------------------------------- late, not refused


def test_recording_after_the_review_date_is_allowed_and_shown_late(store):
    record = reviewed(store)
    assert core.days_late(REVIEW_DATE, RECORDED) == 17
    assert "late by 17 days" in vis_case.aar_status(record)
    shown = vis_case.summary(record, today=date(2026, 12, 8))
    assert "recorded 2026-12-07, late by 17 days (review date 2026-11-20)" in shown


def test_on_time_and_early_are_not_late(store):
    briefed(store, "ontime-001")
    on_time = vis_case.after_action_case(store, "ontime-001", by=OWNER, fields=dict(AAR),
                                         now=datetime(2026, 11, 20, 23, 0, tzinfo=timezone.utc))
    assert "late" not in vis_case.aar_status(on_time) and core.days_late(REVIEW_DATE, on_time.after_actions[0].recorded_at) == 0
    briefed(store, "early-002")
    early = vis_case.after_action_case(store, "early-002", by=OWNER, fields=dict(AAR),
                                       now=datetime(2026, 11, 12, 8, 0, tzinfo=timezone.utc))
    assert "late" not in vis_case.aar_status(early)


def test_status_before_the_outcome_is_recorded_counts_the_days(store):
    record = briefed(store)
    assert vis_case.aar_status(record, date(2026, 12, 6)) == "review date 2026-11-20 — overdue by 16 days"
    assert vis_case.aar_status(record, date(2026, 11, 19)) == "review date 2026-11-20 — due in 1 day"
    assert vis_case.aar_status(record, date(2026, 11, 20)) == "review date 2026-11-20 — due today"
    shown = vis_case.summary(record, today=date(2026, 12, 6))
    assert "**Next:** after-action (vis-aar, by the decision owner) — review date 2026-11-20 — overdue by 16 days" in shown
    start = vis_case.start_case(store, charter("fresh-001"), "qwen", "R", "human", "human", now=T0)
    assert vis_case.aar_status(start) is None                           # no brief yet: nothing to review


# ----------------------------------------------------------------------------- forecast accuracy (pure code)


def test_one_case_shows_the_pieces_and_claims_no_calibration():
    held = core.forecast_accuracy([("c1", 76, "held")])
    piece = held.pieces[0]
    assert (piece.probability, piece.observed, piece.error, piece.brier) == (0.76, 1, -0.24, 0.0576)
    assert held.n_scored == 1 and held.mean_brier is None
    assert "One case shows the pieces; it says nothing about calibration." in held.statement
    missed = core.forecast_accuracy([("c1", 76, "did_not_hold")]).pieces[0]
    assert (missed.observed, missed.error, missed.brier) == (0, 0.76, 0.5776)
    assert core.forecast_score(76, True) == 0.0576


def test_an_outcome_that_cannot_be_observed_is_not_scored():
    one = core.forecast_accuracy([("c1", 76, "not_observable")])
    assert one.n_scored == 0 and one.pieces[0].brier is None and one.pieces[0].observed is None
    assert "No scored case yet" in one.statement
    assert "No after-action" in core.forecast_accuracy([]).statement
    mixed = core.forecast_accuracy([("c1", 76, "held"), ("c2", 90, "not_observable")])
    assert mixed.n_scored == 1 and mixed.mean_brier is None


def test_from_two_cases_a_mean_score_is_shown_and_still_not_a_calibration():
    two = core.forecast_accuracy([("c1", 76, "held"), ("c2", 80, "did_not_hold")])
    assert two.n_scored == 2 and two.mean_brier == 0.3488
    assert "Mean Brier score over 2 scored cases: 0.3488" in two.statement
    assert "not a calibration" in two.statement and "VIS does not claim one" in two.statement


def test_the_forecast_is_shown_from_the_stored_confidence(store):
    record = reviewed(store)
    shown = vis_case.summary(record)
    assert "(from the stored confidence of 76 %)" in shown
    assert "a forecast of 76 % against an outcome that held gives an error of -0.24 and a Brier score of 0.0576" in shown
    assert "says nothing about calibration" in shown
    assert record.brief.confidence == 76                                  # the number came from the brief, not the owner


# ----------------------------------------------------------------------------- the post-mortem's closed list


def test_the_owner_picks_the_failed_stage_from_a_closed_list(store):
    briefed(store)
    for stage in ("frame", "hypotheses", "evidence", "estimate", "red_team", "gate", "none"):
        vis_case.after_action_case(store, "aar-001", by=OWNER, fields={**AAR, "failed_stage": stage}, now=RECORDED)
    assert [a.failed_stage for a in store.load("aar-001").after_actions] == [
        "frame", "hypotheses", "evidence", "estimate", "red_team", "gate", "none"]
    for bad in ("matrix", "ach", "", None):
        with pytest.raises(ValidationError):
            vis_case.after_action_case(store, "aar-001", by=OWNER, fields={**AAR, "failed_stage": bad}, now=RECORDED)
    missing = {k: v for k, v in AAR.items() if k != "failed_stage"}
    with pytest.raises(ValidationError):
        vis_case.after_action_case(store, "aar-001", by=OWNER, fields=missing, now=RECORDED)
    with pytest.raises(ValidationError):
        vis_case.after_action_case(store, "aar-001", by=OWNER, fields={**AAR, "forecast_outcome": "maybe"}, now=RECORDED)
    assert len(store.load("aar-001").after_actions) == 7


def test_records_only_add_and_the_latest_stands(store):
    reviewed(store)
    first = store.load("aar-001").after_actions[0]
    record = vis_case.after_action_case(
        store, "aar-001", by=OWNER, now=datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc),
        fields={**AAR, "happened": "10 strangers paid", "forecast_outcome": "did_not_hold", "failed_stage": "estimate"})
    assert record.after_actions[0] == first and len(record.after_actions) == 2
    shown = vis_case.summary(record)
    assert "record 2 of 2 — earlier records are kept" in shown and "10 strangers paid" in shown
    assert "a Brier score of 0.5776" in shown                            # the latest outcome is the one scored


def test_once_recorded_the_cases_stages_are_closed(store):
    record = reviewed(store)
    asked = []

    async def never(model, system, user):
        asked.append(model)
        raise AssertionError("no model on a closed case")

    with pytest.raises(ValueError, match="stages are closed"):
        vis_case.submit_stage(store, "aar-001", "estimate", 72, by=OWNER, role="human", family="human")
    with pytest.raises(ValueError, match="stages are closed"):
        vis_case.gate_case(store, "aar-001")
    with pytest.raises(ValueError, match="stages are closed"):
        vis_case.decide_case(store, "aar-001", "STOP", by=OWNER, reason="r")
    with pytest.raises(ValueError, match="stages are closed"):
        vis_case.brief_case(store, "aar-001", date(2027, 1, 1))
    with pytest.raises(ValueError, match="stages are closed"):
        run(vis_case.draft_stage(store, "aar-001", "estimate", [STAFF], "staff", never))
    assert asked == [] and store.load("aar-001") == record               # nothing moved, nothing asked


# ----------------------------------------------------------------------------- lessons


def propose(store, **kw):
    args = dict(case_id="aar-001", by="Reviewer", stage="evidence", kind="check",
                text="Count strangers, not alumni, as demand.", now=T0)
    args.update(kw)
    return vis_case.propose_lesson(store, args.pop("case_id"), **args)


def test_a_lesson_comes_from_a_reviewed_decision_and_cites_its_receipt(store):
    briefed(store)
    with pytest.raises(ValueError, match="record the after-action first"):
        propose(store)
    record = vis_case.after_action_case(store, "aar-001", by=OWNER, fields=dict(AAR), now=RECORDED)
    lesson = propose(store)
    assert lesson.id == "L1" and lesson.status == "PROPOSED" and lesson.proposed_by == "Reviewer"
    assert lesson.source_receipt_hash == record.receipt.receipt_hash       # filled by code from the case
    assert lesson.applies_to == ["courses"]                                # defaults to the case's tags
    assert propose(store, text="Ask for a deposit.").id == "L2"
    assert [l.id for l in store.proposed_lessons()] == ["L1", "L2"]
    with pytest.raises(ValueError, match="already used"):
        propose(store, lesson_id="L1")
    assert propose(store, lesson_id="pilot-1", applies_to=["*"]).applies_to == ["*"]
    with pytest.raises(ValidationError):
        propose(store, stage="matrix")
    with pytest.raises(ValidationError):
        propose(store, kind="verdict")
    with pytest.raises(ValidationError):
        propose(store, text=f"Then {_FORBIDDEN_WORDING[0]} to launch.")   # the method's wording rule


def test_a_case_without_tags_needs_the_tags_named(store):
    briefed(store, "untagged-001", tags=())
    vis_case.after_action_case(store, "untagged-001", by=OWNER, fields=dict(AAR), now=RECORDED)
    with pytest.raises(ValueError, match="no tags"):
        propose(store, case_id="untagged-001")
    assert propose(store, case_id="untagged-001", applies_to=["pricing"]).applies_to == ["pricing"]


def test_a_proposed_lesson_stays_out_of_the_pack_until_the_owner_accepts(store):
    reviewed(store)
    propose(store)
    assert store.lessons_pack().lessons == [] and not (store.root / "lessons_pack.jsonl").exists()
    assert vis_case.start_case(store, charter("next-000"), "qwen", "R", "human", "human",
                               now=T0).case.lessons_loaded == []         # a proposal is not loaded
    for who in ("Reviewer", "Recommender", "qwen"):
        with pytest.raises(ValueError, match="only the decision owner accepts a lesson"):
            vis_case.accept_proposed_lesson(store, "L1", by=who, now=T0)
    with pytest.raises(ValueError, match="no proposed lesson"):
        vis_case.accept_proposed_lesson(store, "L9", by=OWNER, now=T0)
    assert not (store.root / "lessons_pack.jsonl").exists()

    accepted, pack = vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    assert accepted.status == "ACCEPTED" and accepted.accepted_by == OWNER and pack.version == 1
    assert store.lessons_pack() == pack
    path = store.root / "lessons_pack.jsonl"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    header, line = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(header) == {"format": "vis.lessons_pack.v1", "version": 1, "lessons": 1,
                                  "hash": content_hash(pack)}
    assert Lesson.model_validate_json(line) == accepted
    with pytest.raises(ValueError, match="already accepted"):
        vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    shown = vis_case.show_case(store, "aar-001")
    assert "L1 [ACCEPTED · check · evidence · applies to courses]" in shown


def test_each_acceptance_is_a_new_pack_version_and_only_accepted_lessons_are_in_it(store):
    reviewed(store)
    for text in ("one", "two", "three"):
        propose(store, text=text)
    vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    vis_case.accept_proposed_lesson(store, "L3", by=OWNER, now=T0)
    pack = store.lessons_pack()
    assert pack.version == 2 and [l.id for l in pack.lessons] == ["L1", "L3"]
    overview = vis_case.lessons_overview(store)
    assert "version 2 · 2 accepted" in overview and "Proposed, waiting for the decision owner:** 1" in overview
    assert "L2 [PROPOSED" in overview


def test_the_next_case_loads_the_pack_end_to_end(store):
    reviewed(store)
    propose(store)
    propose(store, text="Warn when only friends sign up.", kind="warning", stage="red_team", applies_to=["pricing"])
    vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    vis_case.accept_proposed_lesson(store, "L2", by=OWNER, now=T0)
    pack = store.lessons_pack()

    nxt = briefed(store, "aar-002", tags=("courses",))
    assert nxt.case.lessons_loaded == ["L1"]                              # tag-matched; L2 speaks to pricing
    assert nxt.case.lessons_pack_hash == content_hash(pack)
    assert nxt.receipt.lessons_loaded == ["L1"] and nxt.receipt.lessons_pack_hash == content_hash(pack)
    other = vis_case.start_case(store, charter("aar-003") | {"tags": ["hiring"]}, "qwen", "R", "human", "human", now=T0)
    assert other.case.lessons_loaded == [] and other.case.lessons_pack_hash == content_hash(pack)
    text = vis_case.loaded_lessons_text(store, nxt)
    assert "**Lessons loaded from the pack:**" in text and "Count strangers, not alumni, as demand." in text

    seen = {}

    async def spy(model, system, user):
        seen["user"] = user
        return await fake_ask(model, system, user)

    run(vis_case.draft_stage(store, "aar-003", "hypotheses", [STAFF], "staff", spy, now=T0))
    assert "Count strangers" not in seen["user"]                          # not for the hiring case
    vis_case.start_case(store, charter("aar-005") | {"tags": ["courses"]}, "qwen", "R", "human", "human", now=T0)
    run(vis_case.draft_stage(store, "aar-005", "hypotheses", [STAFF], "staff", spy, now=T0))
    assert "Count strangers, not alumni, as demand." in seen["user"]


def test_a_threshold_proposal_is_stored_for_the_owner_and_never_applied(store):
    reviewed(store)
    propose(store, text="Raise the bar for courses to 75 %.", kind="threshold_proposal", stage="gate")
    vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    bars = dict(core.BAR)
    nxt = briefed(store, "aar-002")
    assert nxt.case.lessons_loaded == ["L1"]
    assert core.BAR == bars and nxt.gate.bar == 70 and nxt.gate.recommendation == "GO"   # the bar did not move
    _, gate_without = core.run_gate(nxt.case.model_copy(update={"lessons_pack_hash": None, "lessons_loaded": []}))
    assert gate_without == nxt.gate                                       # the gate reads no lesson
    assert "code never applies it" in vis_case.lessons_overview(store)
    assert "a proposal for the owner's amendment" in vis_case.loaded_lessons_text(store, nxt)
    seen = {}

    async def spy(model, system, user):
        seen["user"] = user
        return await fake_ask(model, system, user)

    vis_case.start_case(store, charter("aar-006"), "qwen", "R", "human", "human", now=T0)
    run(vis_case.draft_stage(store, "aar-006", "hypotheses", [STAFF], "staff", spy, now=T0))
    assert "(a proposal to the decision owner; the bar is unchanged) Raise the bar" in seen["user"]


def test_a_pack_that_does_not_match_its_hash_is_refused_not_half_loaded(store):
    reviewed(store)
    propose(store)
    vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    path = store.root / "lessons_pack.jsonl"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("Count strangers", "Count anyone"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its recorded hash"):
        store.lessons_pack()
    with pytest.raises(ValueError, match="does not match its recorded hash"):
        vis_case.start_case(store, charter("next-001"), "qwen", "R", "human", "human", now=T0)
    assert "status unknown" in vis_case.show_case(store, "aar-001")       # reading a case still works
    path.write_text(original, encoding="utf-8")
    assert store.lessons_pack().version == 1


def test_the_pack_file_format_round_trips_and_refuses_the_malformed():
    lesson = core.accept_lesson(
        Lesson(id="L1", source_receipt_hash="a" * 64, stage="gate", applies_to=["*"], kind="warning", text="t",
               proposed_by="R", proposed_at=T0), OWNER, T0, OWNER)
    pack = core.add_to_pack(LessonsPack(), [lesson])
    text = core.pack_to_jsonl(pack)
    assert core.pack_from_jsonl(text) == pack and core.pack_from_jsonl(core.pack_to_jsonl(LessonsPack())) == LessonsPack()
    lines = text.splitlines()
    for bad in ("", "\n", lines[1] + "\n", lines[0] + "\n",                # empty; no header; header without its lesson
                lines[0].replace("vis.lessons_pack.v1", "other") + "\n" + lines[1] + "\n",
                json.dumps({**json.loads(lines[0]), "version": 2}) + "\n" + lines[1] + "\n"):
        with pytest.raises(ValueError):
            core.pack_from_jsonl(bad)
    proposed = lesson.model_copy(update={"status": "PROPOSED"})
    with pytest.raises(ValidationError):
        core.pack_from_jsonl(lines[0] + "\n" + proposed.model_dump_json() + "\n")   # only accepted lessons


def test_accepting_needs_the_case_the_lesson_cites(store):
    reviewed(store)
    propose(store)
    (store.root / "aar-001.json").unlink()
    with pytest.raises(ValueError, match="is not in this case folder"):
        vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    with pytest.raises(ValueError, match="is not in this case folder"):
        vis_case.reject_proposed_lesson(store, "L1", by=OWNER, reason="not relevant", now=T0)


def test_rejecting_a_proposed_lesson_closes_it_without_touching_the_pack(store):
    reviewed(store)
    propose(store, text="Check channel split.")
    propose(store, text="Keep a deposit before launch.")
    for who in ("Reviewer", "Recommender", "qwen"):
        with pytest.raises(ValueError, match="only the decision owner rejects a lesson"):
            vis_case.reject_proposed_lesson(store, "L1", by=who, reason="duplicate", now=T0)
    with pytest.raises(ValueError, match="non-empty reason"):
        vis_case.reject_proposed_lesson(store, "L1", by=OWNER, reason="   ", now=T0)
    with pytest.raises(ValidationError):
        vis_case.reject_proposed_lesson(store, "L1", by=OWNER, reason=f"{_FORBIDDEN_WORDING[0]} no", now=T0)

    rejected = vis_case.reject_proposed_lesson(store, "L1", by=OWNER, reason="Too narrow for general use.", now=T0)
    assert rejected.status == "REJECTED" and rejected.rejected_by == OWNER
    assert rejected.rejected_reason == "Too narrow for general use."
    assert not (store.root / "lessons_pack.jsonl").exists()               # pack never created or changed
    # Audit trail preserved: original PROPOSED line + appended REJECTED line both remain on disk
    history = [l for l in store.proposed_lessons() if l.id == "L1"]
    assert [l.status for l in history] == ["PROPOSED", "REJECTED"]

    with pytest.raises(ValueError, match="already REJECTED"):
        vis_case.reject_proposed_lesson(store, "L1", by=OWNER, reason="again", now=T0)
    with pytest.raises(ValueError, match="already REJECTED"):
        vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    with pytest.raises(ValueError, match="REJECTED, not ACCEPTED"):
        vis_case.withdraw_accepted_lesson(store, "L1", by=OWNER, reason="not accepted", now=T0)
    with pytest.raises(ValueError, match="already used"):
        propose(store, lesson_id="L1", text="Reuse attempt.")

    record = store.load("aar-001")
    todo = vis_case.next_steps(record, lessons=vis_case.lessons_of(store, record))
    assert todo == ["lessons waiting for the decision owner's acceptance (vis-lesson accept): L2"]
    overview = vis_case.lessons_overview(store)
    assert "Proposed, waiting for the decision owner:** 1" in overview
    assert "**Rejected:** 1" in overview
    assert "L1 [REJECTED · check · evidence · applies to courses] Check channel split. — rejected by" in overview
    shown = vis_case.show_case(store, "aar-001")
    assert "L1 [REJECTED" in shown and "Too narrow for general use." in shown


def test_withdrawing_an_accepted_lesson_bumps_pack_version_and_preserves_audit_trail(store):
    bars = dict(core.BAR)
    floor = core.FLOOR
    reviewed(store)
    propose(store, text="Count strangers, not alumni, as demand.")
    propose(store, text="Consider raising the bar to 75 %.", kind="threshold_proposal", stage="gate")
    vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    _, pack_v2 = vis_case.accept_proposed_lesson(store, "L2", by=OWNER, now=T0)
    assert pack_v2.version == 2

    prior = briefed(store, "aar-002", tags=("courses",))
    assert prior.receipt.lessons_loaded == ["L1", "L2"]
    assert prior.receipt.lessons_pack_hash == content_hash(pack_v2)

    for who in ("Reviewer", "Recommender", "qwen"):
        with pytest.raises(ValueError, match="only the decision owner withdraws a lesson"):
            vis_case.withdraw_accepted_lesson(store, "L1", by=who, reason="stale", now=T0)
    with pytest.raises(ValueError, match="non-empty reason"):
        vis_case.withdraw_accepted_lesson(store, "L1", by=OWNER, reason="", now=T0)
    with pytest.raises(ValidationError):
        vis_case.withdraw_accepted_lesson(store, "L1", by=OWNER, reason=f"{_FORBIDDEN_WORDING[1]} stop", now=T0)
    with pytest.raises(ValueError, match="use withdraw"):
        vis_case.reject_proposed_lesson(store, "L1", by=OWNER, reason="wrong action", now=T0)

    withdrawn, pack_v3 = vis_case.withdraw_accepted_lesson(
        store, "L1", by=OWNER, reason="Superseded by new channel taxonomy.", now=T0,
    )
    assert withdrawn.status == "WITHDRAWN"
    assert withdrawn.accepted_by == OWNER and withdrawn.withdrawn_by == OWNER
    assert pack_v3.version == 3 and [l.id for l in pack_v3.lessons] == ["L2"]
    assert store.lessons_pack() == pack_v3
    header = json.loads((store.root / "lessons_pack.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert header == {"format": "vis.lessons_pack.v1", "version": 3, "lessons": 1, "hash": content_hash(pack_v3)}
    # Append-only audit trail preserved
    assert [l.status for l in store.proposed_lessons() if l.id == "L1"] == ["PROPOSED", "WITHDRAWN"]
    # Prior receipt is untouched
    reloaded_prior = store.load("aar-002")
    assert reloaded_prior.receipt.lessons_loaded == ["L1", "L2"]
    assert reloaded_prior.receipt.lessons_pack_hash == content_hash(pack_v2)

    nxt = vis_case.start_case(store, charter("aar-003"), "qwen", "R", "human", "human", now=T0)
    assert nxt.case.lessons_loaded == ["L2"]
    assert nxt.case.lessons_pack_hash == content_hash(pack_v3)

    # Withdrawing the last lesson leaves an empty, still versioned and content-hashed pack
    _, pack_v4 = vis_case.withdraw_accepted_lesson(
        store, "L2", by=OWNER, reason="No longer relevant.", now=T0,
    )
    assert pack_v4.version == 4 and pack_v4.lessons == []
    assert store.lessons_pack() == pack_v4
    nxt_empty = vis_case.start_case(store, charter("aar-004"), "qwen", "R", "human", "human", now=T0)
    assert nxt_empty.case.lessons_loaded == [] and nxt_empty.case.lessons_pack_hash == content_hash(pack_v4)

    with pytest.raises(ValueError, match="WITHDRAWN, not ACCEPTED"):
        vis_case.withdraw_accepted_lesson(store, "L1", by=OWNER, reason="again", now=T0)
    with pytest.raises(ValueError, match="already WITHDRAWN"):
        vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)

    overview = vis_case.lessons_overview(store)
    assert "version 4 · 0 accepted lesson(s)" in overview
    assert f"`{content_hash(pack_v4)}`" in overview
    assert "**Withdrawn:** 2" in overview
    assert core.BAR == bars and core.FLOOR == floor                       # thresholds never moved


# ----------------------------------------------------------------------------- reading cases


def test_the_case_list_shows_where_each_after_action_stands(store):
    vis_case.start_case(store, charter("a-fresh"), "qwen", "R", "human", "human", now=T0)
    briefed(store, "b-overdue")
    reviewed(store, "c-done")
    listing = vis_case.list_cases(store, today=date(2026, 12, 8))
    assert "- a-fresh\n" in listing + "\n"
    assert "- b-overdue — after action: review date 2026-11-20 — overdue by 18 days" in listing
    assert "- c-done — after action: recorded 2026-12-07, late by 17 days (review date 2026-11-20)" in listing
    assert "Forecast accuracy: One scored case (c-done)" in listing
    (store.root / "d-broken.json").write_text("{}", encoding="utf-8")
    assert "- d-broken — unreadable:" in vis_case.list_cases(store, today=date(2026, 12, 8))
    assert vis_case.list_cases(vis_case.CaseStore(store.root / "empty")) == "(no cases yet)"


def test_next_steps_point_at_lessons_waiting_for_the_owner(store):
    reviewed(store)
    assert vis_case.next_steps(store.load("aar-001")) == []
    propose(store)
    record = store.load("aar-001")
    todo = vis_case.next_steps(record, lessons=vis_case.lessons_of(store, record))
    assert todo == ["lessons waiting for the decision owner's acceptance (vis-lesson accept): L1"]
    vis_case.accept_proposed_lesson(store, "L1", by=OWNER, now=T0)
    assert vis_case.next_steps(record, lessons=vis_case.lessons_of(store, record)) == []


# ----------------------------------------------------------------------------- through the MCP server, no model, no network


def test_the_tools_work_end_to_end_with_no_model_call(tmp_path, monkeypatch):
    import server

    store = vis_case.CaseStore(tmp_path / "cases")
    monkeypatch.setattr(server, "STORE", store)

    async def no_model(*args, **kwargs):
        raise AssertionError("a model was called")

    monkeypatch.setattr(server.client, "ask", no_model)
    tools = {t.name: t for t in run(server.list_tools())}
    assert tools["vis-aar"].inputSchema["properties"]["failed_stage"]["enum"] == [
        "frame", "hypotheses", "evidence", "estimate", "red_team", "gate", "none"]
    assert tools["vis-aar"].inputSchema["properties"]["outcome"]["enum"] == ["held", "did_not_hold", "not_observable"]
    assert tools["vis-lesson"].inputSchema["properties"]["action"]["enum"] == [
        "propose", "accept", "reject", "withdraw", "list"]

    def call(name, **args):
        result = run(server.call_tool(name, args))
        return result.content[0].text

    who = {"by": "Recommender", "role": "human", "family": "human"}
    ch = charter("srv-001") | {"tags": ["courses"]}
    assert call("vis-start", charter=ch, **who).startswith("# srv-001")
    call("vis-step", case_id="srv-001", stage="hypotheses", payload=HYPOTHESES, **who)
    call("vis-step", case_id="srv-001", stage="occam", payload=OCCAM, **who)
    call("vis-step", case_id="srv-001", stage="assumptions", payload=ASSUMPTIONS, **who)
    call("vis-step", case_id="srv-001", stage="estimate", payload=76, **who)
    call("vis-step", case_id="srv-001", stage="prose", payload=PROSE, **who)
    call("vis-gate", case_id="srv-001")
    aar_args = dict(case_id="srv-001", planned="p", happened="h", learned="l", next_step="n", outcome="held",
                    failed_stage="none")

    assert call("vis-aar", by=OWNER, **aar_args).startswith("Refused — no brief and receipt")
    call("vis-decide", case_id="srv-001", choice="GO", by=OWNER, reason="agree")
    call("vis-brief", case_id="srv-001", aar_date="2020-01-01")
    shown = call("vis-show", case_id="srv-001")
    assert "after-action (vis-aar, by the decision owner) — review date 2020-01-01 — overdue by" in shown

    assert call("vis-aar", by="Recommender", **aar_args).startswith("Refused — only the decision owner records")
    assert call("vis-aar", by=OWNER, **{**aar_args, "failed_stage": "matrix"}).startswith("Refused — the object does not validate")
    assert call("vis-aar", by=OWNER, **{**aar_args, "surprise": 1}).startswith("Refused — the object does not validate")
    done = call("vis-aar", by=OWNER, held_on="2026-01-05", **aar_args)
    assert done.startswith("After-action recorded as a new record; the receipt, the brief and the decision are unchanged.")
    assert "late by" in done and "Outcome against the forecast:** held" in done and "a Brier score of 0.0576" in done
    assert "review held 2026-01-05" in done
    assert call("vis-gate", case_id="srv-001").startswith("Refused — an after-action is recorded")
    assert "srv-001 — after action: recorded" in call("vis-show")

    assert call("vis-lesson", action="propose", case_id="srv-001", by="Reviewer", stage="evidence", kind="check",
                text="Count strangers.").startswith("Lesson L1 proposed (PROPOSED).")
    assert call("vis-lesson", action="accept", lesson_id="L1", by="Reviewer").startswith(
        "Refused — only the decision owner accepts a lesson")
    assert "Proposed, waiting for the decision owner:** 1" in call("vis-lesson", action="list")
    accepted = call("vis-lesson", action="accept", lesson_id="L1", by=OWNER)
    assert accepted.startswith(f"Lesson L1 accepted by {OWNER}; the pack is now version 1.")
    assert call("vis-lesson", action="nonsense").startswith("Refused")

    nxt = call("vis-start", charter=charter("srv-002") | {"tags": ["courses"]}, **who)
    assert "lessons loaded:** L1" in nxt and "**Lessons loaded from the pack:**" in nxt and "Count strangers." in nxt


def test_the_texts_the_tool_writes_make_no_forbidden_claim(store):
    record = reviewed(store)
    propose(store)
    shown = vis_case.show_case(store, "aar-001") + vis_case.lessons_overview(store) + vis_case.list_cases(store)
    low = shown.lower()
    for phrase in (*_FORBIDDEN_WORDING, "certif", "complian"):
        assert phrase not in low
    assert record.after_actions[0].recorded_by == OWNER                    # a person is named; never a model


def test_the_after_action_object_is_strict():
    base = dict(receipt_hash="a" * 64, held_on=date(2026, 12, 7), recorded_by=OWNER, recorded_at=RECORDED,
                planned="p", happened="h", learned="l", next_step="n", forecast_outcome="held", failed_stage="none")
    assert AfterAction.model_validate(base).failed_stage == "none"
    for patch in ({"extra": 1}, {"receipt_hash": "short"}, {"planned": ""}, {"decision_velocity_days": -1}):
        with pytest.raises(ValidationError):
            AfterAction.model_validate({**base, **patch})
    with pytest.raises(ValidationError):
        AfterAction.model_validate({k: v for k, v in base.items() if k != "forecast_outcome"})
