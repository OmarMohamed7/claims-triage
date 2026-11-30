import json
from datetime import datetime, timezone
from pathlib import Path

from src.agents.intake import extract_claim
from src.graph import REQUIRED_QUESTIONS
from src.schemas import ClaimSubmission

CASES_PATH = Path("data/eval/extraction_cases.json")
OUT_PATH = Path("data/eval/clarification_last_run.json")
FIELDS = list(REQUIRED_QUESTIONS)


def _norm(field: str, value):
    if value is None:
        return None
    if field == "claimed_amount":
        return round(float(value), 2)
    if field == "claimant_name":
        return " ".join(str(value).lower().split())
    return str(value)


def _extract(case_id: str, text: str):
    return extract_claim(
        ClaimSubmission(
            submission_id=case_id,
            raw_text=text,
            submitted_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
        )
    )


def _score(claim, expected: dict) -> dict:
    return {
        "fields": {
            f: _norm(f, getattr(claim, f)) == _norm(f, expected[f]) for f in FIELDS
        },
        "extracted": {f: _norm(f, getattr(claim, f)) for f in FIELDS},
        "still_missing": sorted(set(claim.missing_fields) & set(FIELDS)),
    }


def evaluate(cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        if "clarification_answer" not in case:
            continue
        expected = case["expected_after"]
        row = {"id": case["id"], "answer": case["clarification_answer"], "expected": expected}
        try:
            before = _extract(case["id"], case["raw_text"])
            after = _extract(
                case["id"],
                case["raw_text"]
                + f"\n\nAdditional information from claimant: {case['clarification_answer']}",
            )
        except Exception as e:
            rows.append({**row, "error": str(e)[:300]})
            continue
        before_score = _score(before, expected)
        after_score = _score(after, expected)
        asked = sorted(set(before.missing_fields) & set(FIELDS))
        row |= {
            "error": None,
            "questions_asked": [REQUIRED_QUESTIONS[f] for f in asked],
            "loop_triggered": bool(asked),
            "before": before_score,
            "after": after_score,
            "correct_before": all(before_score["fields"].values()),
            "correct_after": all(after_score["fields"].values())
            and not after_score["still_missing"],
        }
        rows.append(row)
    ok = [r for r in rows if r["error"] is None]
    n = len(rows)
    return {
        "n": n,
        "loop_triggered_rate": sum(r["loop_triggered"] for r in ok) / n,
        "correct_before_rate": sum(r["correct_before"] for r in ok) / n,
        "correct_after_rate": sum(r["correct_after"] for r in ok) / n,
        "rows": rows,
    }


def main() -> None:
    summary = evaluate(json.loads(CASES_PATH.read_text()))
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"cases: {summary['n']}")
    print(f"loop_triggered_rate  {summary['loop_triggered_rate']:.3f}")
    print(f"correct_before_rate  {summary['correct_before_rate']:.3f}")
    print(f"correct_after_rate   {summary['correct_after_rate']:.3f}")
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
