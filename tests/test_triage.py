"""Comprehensive test suite for Ticket Triage backend, LLM retry logic, DB, and datasets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import database
import evaluate
import llm_service
import main
from llm_service import (
    CATEGORIES,
    PRIORITIES,
    TEAMS,
    LLMConfigError,
    TicketInput,
    TriageError,
    TriageResult,
    triage_ticket,
)


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def test_ticket_input_validation() -> None:
    valid = TicketInput(subject="  Help ", body="Order #10482 was charged twice.")
    assert valid.subject == "Help"
    assert valid.body == "Order #10482 was charged twice."

    with pytest.raises(ValueError):
        TicketInput(body="   ")

    with pytest.raises(ValueError):
        TicketInput(body="a" * 2001)

    exact_max = TicketInput(body="a" * 2000)
    assert len(exact_max.body) == 2000


def test_llm_retry_loop_recovers_from_malformed_json_and_validation_error() -> None:
    bad_json = "{not valid json"
    bad_schema = json.dumps(
        {
            "category": "InvalidCategory",
            "priority": "P2",
            "sentiment": "Frustrated",
            "team": "Payments team",
            "drafted_reply": "We will check this.",
        }
    )
    good_json = json.dumps(
        {
            "category": "Billing",
            "priority": "P2",
            "sentiment": "Frustrated",
            "team": "Payments team",
            "drafted_reply": "Sorry for the duplicate charge on Order #10482. We have escalated a refund to our Payments team.",
        }
    )

    fake_client = _FakeClient([bad_json, bad_schema, good_json])
    result = triage_ticket(
        TicketInput(body="Charged twice for Order #10482"),
        client=fake_client,
        model="fake-model",
    )

    assert isinstance(result, TriageResult)
    assert result.category == "Billing"
    assert result.priority == "P2"
    assert result.team == "Payments team"
    assert len(fake_client.chat.completions.calls) == 3

    # Verify the validation errors were fed back into retry prompts
    third_call_messages = fake_client.chat.completions.calls[2]["messages"]
    assert any("InvalidCategory" in m["content"] for m in third_call_messages)
    assert any("failed JSON or schema validation" in m["content"] for m in third_call_messages)


def test_llm_retry_raises_after_three_failures() -> None:
    fake_client = _FakeClient(["bad1", "bad2", "bad3"])
    with pytest.raises(TriageError):
        triage_ticket(
            TicketInput(body="Test ticket"),
            client=fake_client,
            model="fake-model",
            max_attempts=3,
        )
    assert len(fake_client.chat.completions.calls) == 3


def test_llm_strips_markdown_fences() -> None:
    fenced = """```json
    {
      "category": "Order/Delivery",
      "priority": "P3",
      "sentiment": "Neutral",
      "team": "Operations",
      "drafted_reply": "We are checking your shipping status right now."
    }
    ```"""
    fake_client = _FakeClient([fenced])
    result = triage_ticket(
        TicketInput(body="Where is my order?"),
        client=fake_client,
        model="fake-model",
    )
    assert result.category == "Order/Delivery"
    assert result.team == "Operations"


def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "your_key_here")
    with pytest.raises(LLMConfigError):
        llm_service.get_llm_settings()


def test_database_crud_filters_and_stats(tmp_path: Path) -> None:
    db_file = tmp_path / "test_tickets.db"
    database.init_db(db_file)

    t1 = TicketInput(body="Charged twice for Order #10482 urgent!")
    r1 = TriageResult(
        category="Billing",
        priority="P2",
        sentiment="Frustrated",
        team="Payments team",
        drafted_reply="Refund initiated for #10482.",
    )
    saved1 = database.insert_ticket(t1, r1, db_path=db_file)
    assert saved1["ticket_ref"] == "10482"

    t2 = TicketInput(body="My burger order was cold when it arrived.")
    r2 = TriageResult(
        category="Order/Delivery",
        priority="P3",
        sentiment="Frustrated",
        team="Operations",
        drafted_reply="Sorry your food arrived cold.",
    )
    saved2 = database.insert_ticket(t2, r2, db_path=db_file)
    assert saved2["ticket_ref"].startswith("TKT-")

    all_rows = database.get_tickets(db_path=db_file)
    assert len(all_rows) == 2
    assert all_rows[0]["id"] == saved2["id"]  # newest first

    billing_only = database.get_tickets(category="Billing", priority="", team="", db_path=db_file)
    assert len(billing_only) == 1
    assert billing_only[0]["ticket_ref"] == "10482"

    updated = database.update_ticket_reply(saved1["id"], "Updated reply text.", db_path=db_file)
    assert updated is not None
    assert updated["drafted_reply"] == "Updated reply text."

    stats = database.get_stats(db_path=db_file)
    assert stats["total"] == 2
    assert stats["by_category"]["Billing"] == 1
    assert stats["by_category"]["Order/Delivery"] == 1
    assert stats["by_priority"]["P2"] == 1
    assert stats["by_priority"]["P3"] == 1
    assert stats["by_status"]["Open"] == 2
    assert stats["by_team"]["Payments team"] == 1

    resolved = database.update_ticket(
        saved1["id"], status="Resolved", internal_note="Refunded via Stripe.", db_path=db_file
    )
    assert resolved is not None
    assert resolved["status"] == "Resolved"
    assert resolved["internal_note"] == "Refunded via Stripe."

    search_hits = database.get_tickets(search="10482", status="Resolved", db_path=db_file)
    assert len(search_hits) == 1
    assert search_hits[0]["id"] == saved1["id"]


def test_generated_datasets_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    sample_df = pd.read_csv(root / "data" / "sample_tickets.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv(root / "data" / "labeled_test_set.csv", dtype=str, keep_default_na=False)

    assert len(sample_df) == 35
    assert list(sample_df.columns) == ["id", "subject", "body"]
    assert all(0 < len(body.strip()) <= 2000 for body in sample_df["body"])

    assert len(test_df) == 20
    assert list(test_df.columns) == [
        "id",
        "subject",
        "body",
        "expected_category",
        "expected_priority",
        "expected_team",
    ]
    assert set(test_df["expected_category"]).issubset(set(CATEGORIES))
    assert set(test_df["expected_priority"]).issubset(set(PRIORITIES))
    assert set(test_df["expected_team"]).issubset(set(TEAMS))


def test_fastapi_endpoints_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "api_test.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_file))

    async def _mock_triage_async(ticket: TicketInput, **_kwargs) -> TriageResult:
        text = f"{ticket.subject or ''} {ticket.body}".lower()
        if "charged twice" in text or "double" in text or "billing" in text or "refund" in text:
            return TriageResult(
                category="Billing",
                priority="P2",
                sentiment="Frustrated",
                team="Payments team",
                drafted_reply="We are reviewing the duplicate charge and processing your refund.",
            )
        if "crash" in text or "500" in text or "bug" in text:
            return TriageResult(
                category="Bug report",
                priority="P1",
                sentiment="Angry",
                team="Engineering",
                drafted_reply="Our engineering team is investigating this outage immediately.",
            )
        if "unauthorized" in text or "login" in text or "locked" in text:
            return TriageResult(
                category="Account",
                priority="P1",
                sentiment="Angry",
                team="Account Support",
                drafted_reply="We have flagged your account for immediate security review.",
            )
        if "missing" in text or "cold" in text or "delivery" in text:
            return TriageResult(
                category="Order/Delivery",
                priority="P2",
                sentiment="Frustrated",
                team="Operations",
                drafted_reply="We apologize for the order issue and are following up with Operations.",
            )
        return TriageResult(
            category="Other",
            priority="P4",
            sentiment="Positive",
            team="General Support",
            drafted_reply="Thank you for reaching out! Here is the information you requested.",
        )

    monkeypatch.setattr(main, "triage_ticket_async", _mock_triage_async)

    with TestClient(main.app) as client:
        # 1. Multi-page Frontend & Health
        for route in ("/", "/queues", "/analytics", "/batch"):
            page_res = client.get(route)
            assert page_res.status_code == 200
            assert "Ticket Triage Assistant" in page_res.text

        assert client.get("/health").json() == {"status": "ok"}

        # 2. Single triage + validation
        bad_single = client.post("/api/triage/single", json={"body": "x" * 2001})
        assert bad_single.status_code == 422

        single_res = client.post(
            "/api/triage/single",
            json={
                "body": "Hi, I was charged twice for my March subscription. Order #10482"
            },
        )
        assert single_res.status_code == 200
        single_data = single_res.json()
        assert single_data["ticket_ref"] == "10482"
        assert single_data["category"] == "Billing"
        assert single_data["team"] == "Payments team"

        # 3. Edit reply, status workflow, and internal note
        patch_res = client.patch(
            f"/api/tickets/{single_data['id']}",
            json={
                "drafted_reply": "Custom agent-edited reply for Order #10482.",
                "status": "In Progress",
                "internal_note": "Escalated to shift lead.",
            },
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["drafted_reply"] == "Custom agent-edited reply for Order #10482."
        assert patch_res.json()["status"] == "In Progress"
        assert patch_res.json()["internal_note"] == "Escalated to shift lead."

        bad_status = client.patch(
            f"/api/tickets/{single_data['id']}",
            json={"status": "InvalidStatus"},
        )
        assert bad_status.status_code == 422

        # 4. CSV upload validation + batch success
        bad_csv = client.post(
            "/api/triage/csv",
            files={"file": ("bad.csv", b"wrong_col,body\n1,hello\n", "text/csv")},
        )
        assert bad_csv.status_code == 422

        csv_bytes = (
            "id,subject,body\n"
            "CSV-1,Checkout 500 error,Checkout crashes with 500 error\n"
            "CSV-2,Gift wrap question,Do you offer gift wrapping?\n"
        ).encode("utf-8")
        csv_res = client.post(
            "/api/triage/csv",
            files={"file": ("tickets.csv", csv_bytes, "text/csv")},
        )
        assert csv_res.status_code == 200
        assert csv_res.json()["count"] == 2

        # 5. Load samples
        samples_res = client.post("/api/load-samples")
        assert samples_res.status_code == 200
        assert samples_res.json()["count"] == 5

        # 6. Filters & Stats
        all_tickets = client.get("/api/tickets?category=&priority=&team=").json()
        assert len(all_tickets) == 8

        filtered = client.get("/api/tickets?category=Bug+report&priority=P1&team=Engineering").json()
        assert len(filtered) >= 2
        assert all(t["category"] == "Bug report" for t in filtered)

        stats = client.get("/api/stats").json()
        assert stats["total"] == 8
        assert stats["by_category"]["Billing"] >= 2
        assert stats["by_priority"]["P1"] >= 2
        assert stats["by_status"]["In Progress"] == 1
        assert stats["by_team"]["Engineering"] >= 2

        # 7. Search, CSV Export & Sample CSV Download
        search_res = client.get("/api/tickets?q=10482&status=In+Progress").json()
        assert len(search_res) == 1
        assert search_res[0]["ticket_ref"] == "10482"

        export_res = client.get("/api/tickets/export")
        assert export_res.status_code == 200
        assert "ticket_ref" in export_res.text
        assert "10482" in export_res.text

        sample_dl_res = client.get("/api/sample-csv")
        assert sample_dl_res.status_code == 200
        assert "id,subject,body" in sample_dl_res.text


def test_evaluate_script_with_mock_llm(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    root = Path(__file__).resolve().parent.parent
    test_csv = root / "data" / "labeled_test_set.csv"
    df = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    lookup = {
        row["id"]: TriageResult(
            category=row["expected_category"],
            priority=row["expected_priority"],
            sentiment="Neutral",
            team=row["expected_team"],
            drafted_reply="Mock reply.",
        )
        for _, row in df.iterrows()
    }

    async def _perfect_mock(ticket: TicketInput, **_kwargs) -> TriageResult:
        return lookup[ticket.ticket_id]

    monkeypatch.setattr(evaluate, "triage_ticket_async", _perfect_mock)
    exit_code = asyncio.run(evaluate.run_evaluation(test_csv, concurrency=5))
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "Category Accuracy : 100.0% (20/20)" in captured
    assert "Priority Accuracy : 100.0% (20/20)" in captured
    assert "Routing Accuracy  : 100.0% (20/20)" in captured
    assert "Overall Accuracy  : 100.0%" in captured
