import json
from datetime import datetime, timezone
from pathlib import Path

from src.agents.intake import extract_claim
from src.schemas import ClaimSubmission

CASES_PATH = Path("data/eval/extraction_cases.json")
OUT_PATH = Path("data/eval/extraction_last_run.json")
REQUIRED = ["claimant_name", "incident_date", "claimed_amount"]
FIELDS = ["claim_type", "incident_date", "claimed_amount", "claimant_name", "other_parties_involved"]


def _norm(field: str, value):
    if value is None:
        return None
    if field == "claim_type":
        return getattr(value, "value", value)
    if field == "incident_date":
        return str(value)
    if field == "claimed_amount":
        return round(float(value), 2)
    if field == "claimant_name":
        return " ".join(str(value).lower().split())
    return value


def evaluate(cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        submission = ClaimSubmission(
            submission_id=case["id"],
            raw_text=case["raw_text"],
            submitted_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
        )
        expected = case["expected"]
        try:
            claim = extract_claim(submission)
        except Exception as e:
            rows.append({"id": case["id"], "error": str(e)[:300], "fields": {}, "extracted": None, "expected": expected})
            continue
        fields = {
            f: _norm(f, getattr(claim, f)) == _norm(f, expected[f]) for f in FIELDS
        }
        got_missing = sorted(set(claim.missing_fields) & set(REQUIRED))
        want_missing = sorted(set(expected["missing_fields"]) & set(REQUIRED))
        rows.append(
            {
                "id": case["id"],
                "error": None,
                "extracted": {
                    **{f: _norm(f, getattr(claim, f)) for f in FIELDS},
                    "missing_fields": sorted(claim.missing_fields),
                },
                "expected": {f: _norm(f, expected[f]) for f in FIELDS}
                | {"missing_fields": sorted(expected["missing_fields"])},
                "fields": fields,
                "missing_fields_correct": got_missing == want_missing,
                "expected_missing": want_missing,
                "got_missing": got_missing,
                "extraction_confidence": claim.extraction_confidence,
            }
        )
    n = len(rows)
    ok = [r for r in rows if r["error"] is None]
    summary = {
        "n": n,
        "parse_success_rate": len(ok) / n,
        "field_accuracy": {
            f: sum(r["fields"][f] for r in ok) / n for f in FIELDS
        },
        "missing_fields_accuracy": sum(r["missing_fields_correct"] for r in ok) / n,
        "exact_match_rate": sum(
            all(r["fields"].values()) and r["missing_fields_correct"] for r in ok
        )
        / n,
        "rows": rows,
    }
    return summary


def main() -> None:
    summary = evaluate(json.loads(CASES_PATH.read_text()))
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"cases: {summary['n']}")
    print(f"parse_success_rate      {summary['parse_success_rate']:.3f}")
    for f, v in summary["field_accuracy"].items():
        print(f"{f:24s}{v:.3f}")
    print(f"missing_fields_accuracy {summary['missing_fields_accuracy']:.3f}")
    print(f"exact_match_rate        {summary['exact_match_rate']:.3f}")
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
