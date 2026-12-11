"""Evaluate LLM triage accuracy against the 20-ticket hand-labeled test set."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import pandas as pd

from llm_service import LLMConfigError, TicketInput, TriageError, triage_ticket_async

DEFAULT_TEST_SET = Path(__file__).resolve().parent / "data" / "labeled_test_set.csv"


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "~"


async def run_evaluation(csv_path: Path, concurrency: int = 5) -> int:
    """Run all test tickets through llm_service and print accuracy metrics."""
    if not csv_path.exists():
        print(f"Error: Test dataset not found at {csv_path}. Run 'python generate_data.py' first.")
        return 1

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required = {
        "id",
        "subject",
        "body",
        "expected_category",
        "expected_priority",
        "expected_team",
    }
    missing = required - set(df.columns)
    if missing:
        print(f"Error: Missing columns in {csv_path}: {', '.join(sorted(missing))}")
        return 1

    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def evaluate_row(row: dict[str, str]) -> dict:
        ticket = TicketInput(
            ticket_id=row["id"].strip() or None,
            subject=row["subject"].strip() or None,
            body=row["body"],
        )
        async with semaphore:
            prediction = await triage_ticket_async(ticket)
        return {
            "id": row["id"].strip(),
            "exp_cat": row["expected_category"].strip(),
            "pred_cat": prediction.category,
            "exp_prio": row["expected_priority"].strip(),
            "pred_prio": prediction.priority,
            "exp_team": row["expected_team"].strip(),
            "pred_team": prediction.team,
        }

    records = df.to_dict(orient="records")
    print(f"Evaluating {len(records)} test tickets from {csv_path} (concurrency={concurrency})...\n")

    try:
        results = await asyncio.gather(*(evaluate_row(record) for record in records))
    except LLMConfigError as exc:
        print(f"Configuration Error: {exc}")
        return 1
    except TriageError as exc:
        print(f"Triage Error: {exc}")
        return 1

    header = (
        f"{'ID':<8} | {'Category (Exp -> Pred)':<31} | "
        f"{'Prio (E->P)':<11} | {'Team (Exp -> Pred)':<33} | {'Exact'}"
    )
    divider = "-" * len(header)
    print(header)
    print(divider)

    cat_hits = 0
    prio_hits = 0
    team_hits = 0
    exact_hits = 0

    for item in results:
        cat_ok = item["exp_cat"] == item["pred_cat"]
        prio_ok = item["exp_prio"] == item["pred_prio"]
        team_ok = item["exp_team"] == item["pred_team"]
        all_ok = cat_ok and prio_ok and team_ok

        cat_hits += int(cat_ok)
        prio_hits += int(prio_ok)
        team_hits += int(team_ok)
        exact_hits += int(all_ok)

        cat_col = f"{_truncate(item['exp_cat'], 13)} -> {_truncate(item['pred_cat'], 13)}"
        prio_col = f"{item['exp_prio']} -> {item['pred_prio']}"
        team_col = f"{_truncate(item['exp_team'], 14)} -> {_truncate(item['pred_team'], 14)}"
        status = "PASS" if all_ok else "MISS"

        print(f"{item['id']:<8} | {cat_col:<31} | {prio_col:<11} | {team_col:<33} | {status}")

    total = len(results)
    cat_acc = (cat_hits / total) * 100
    prio_acc = (prio_hits / total) * 100
    team_acc = (team_hits / total) * 100
    overall_acc = (cat_acc + prio_acc + team_acc) / 3
    exact_acc = (exact_hits / total) * 100

    print(divider)
    print("\n=== Benchmark Summary ===")
    print(f"Category Accuracy : {cat_acc:5.1f}% ({cat_hits}/{total})")
    print(f"Priority Accuracy : {prio_acc:5.1f}% ({prio_hits}/{total})")
    print(f"Routing Accuracy  : {team_acc:5.1f}% ({team_hits}/{total})")
    print(f"Overall Accuracy  : {overall_acc:5.1f}% (avg across Category, Priority, Routing)")
    print(f"Exact All-3 Match : {exact_acc:5.1f}% ({exact_hits}/{total})")

    print("\nREADME Markdown Table:")
    print("| Metric | Score |")
    print("| --- | --- |")
    print(f"| Category Accuracy | {cat_acc:.1f}% |")
    print(f"| Priority Accuracy | {prio_acc:.1f}% |")
    print(f"| Routing Accuracy | {team_acc:.1f}% |")
    print(f"| Overall Accuracy | {overall_acc:.1f}% |")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ticket triage accuracy on labeled test set.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_TEST_SET, help="Path to labeled_test_set.csv")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent LLM calls")
    args = parser.parse_args()
    sys.exit(asyncio.run(run_evaluation(args.csv, concurrency=args.concurrency)))


if __name__ == "__main__":
    main()
