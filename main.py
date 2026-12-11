"""FastAPI application for the Customer Support Ticket Triage Assistant."""

from __future__ import annotations

import asyncio
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator

from database import (
    get_existing_ticket_refs,
    get_stats,
    get_tickets,
    init_db,
    insert_ticket,
    insert_tickets_batch,
    update_ticket,
)
from llm_service import (
    LLMConfigError,
    StatusType,
    TicketInput,
    TriagedTicket,
    TriageError,
    TriageResult,
    triage_ticket_async,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB safety limit
BATCH_CONCURRENCY = 5


class BatchTriageResponse(BaseModel):
    """Response payload for batch CSV and sample ticket triage."""

    count: int
    tickets: list[TriagedTicket]


class StatsResponse(BaseModel):
    """Aggregate dashboard statistics for Chart.js."""

    total: int
    by_category: dict[str, int]
    by_priority: dict[str, int]
    by_sentiment: dict[str, int]
    by_team: dict[str, int]
    by_status: dict[str, int]


class TicketUpdate(BaseModel):
    """Payload for updating drafted reply, workflow status, or internal agent note."""

    drafted_reply: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    status: Optional[StatusType] = None
    internal_note: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("drafted_reply", mode="before")
    @classmethod
    def _validate_reply(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("Drafted reply cannot be empty.")
        if len(cleaned) > 2000:
            raise ValueError("Drafted reply must be 2,000 characters or fewer.")
        return cleaned

    @field_validator("internal_note", mode="before")
    @classmethod
    def _validate_note(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        if len(cleaned) > 1000:
            raise ValueError("Internal note must be 1,000 characters or fewer.")
        return cleaned


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage on server startup."""
    init_db()
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Customer Support Ticket Triage API",
    description="AI-powered ticket classification, prioritization, sentiment detection, routing, and reply drafting.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _read_csv_dataframe(raw_bytes: bytes) -> pd.DataFrame:
    """Decode uploaded or local CSV bytes into a string DataFrame."""
    if not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    last_exc: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
            )
            df.columns = [str(col).strip().lower() for col in df.columns]
            return df
        except Exception as exc:
            last_exc = exc

    raise HTTPException(status_code=400, detail=f"Unable to parse CSV file: {last_exc}")


def _parse_tickets_from_dataframe(df: pd.DataFrame) -> list[TicketInput]:
    """Validate required CSV columns and convert rows into TicketInput models."""
    required_cols = ("id", "subject", "body")
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required CSV columns: {', '.join(missing_cols)}. Expected columns: id, subject, body.",
        )

    tickets: list[TicketInput] = []
    errors: list[str] = []

    for row_idx, row in df.iterrows():
        raw_id = str(row["id"]).strip()
        raw_subject = str(row["subject"]).strip()
        raw_body = str(row["body"])

        if not raw_id and not raw_subject and not raw_body.strip():
            continue

        csv_line = int(row_idx) + 2  # +1 for 0-index, +1 for header row
        try:
            ticket = TicketInput(
                ticket_id=raw_id or None,
                subject=raw_subject or None,
                body=raw_body,
            )
            tickets.append(ticket)
        except ValidationError as exc:
            first_msg = exc.errors()[0].get("msg", str(exc))
            errors.append(f"Row {csv_line}: {first_msg}")

    if errors:
        preview = "; ".join(errors[:5])
        suffix = f" (and {len(errors) - 5} more)" if len(errors) > 5 else ""
        raise HTTPException(status_code=422, detail=f"CSV validation failed: {preview}{suffix}")

    if not tickets:
        raise HTTPException(status_code=400, detail="CSV file contains no ticket rows.")

    return tickets


async def _triage_and_save_batch(tickets: list[TicketInput]) -> list[dict]:
    """Triage a batch of tickets concurrently with a semaphore limit and persist results."""
    semaphore = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def _worker(ticket: TicketInput) -> tuple[TicketInput, TriageResult]:
        async with semaphore:
            result = await triage_ticket_async(ticket)
            return ticket, result

    try:
        pairs = await asyncio.gather(*(_worker(ticket) for ticket in tickets))
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TriageError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return insert_tickets_batch(pairs)


@app.get("/", include_in_schema=False)
@app.get("/queues", include_in_schema=False)
@app.get("/analytics", include_in_schema=False)
@app.get("/batch", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the multi-view Ticket Triage Assistant frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend file static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Lightweight health check endpoint for deployment platforms."""
    return {"status": "ok"}


@app.post("/api/triage/single", response_model=TriagedTicket)
async def triage_single_ticket(ticket: TicketInput) -> dict:
    """Triage a single customer support ticket, persist it to SQLite, and return the record."""
    try:
        result = await triage_ticket_async(ticket)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TriageError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return insert_ticket(ticket, result)


@app.post("/api/triage/csv", response_model=BatchTriageResponse)
async def triage_csv_batch(file: UploadFile = File(...)) -> dict:
    """Upload a CSV (columns: id, subject, body), triage concurrently, and store all tickets."""
    filename = (file.filename or "").lower()
    if filename and not filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV file exceeds the 5 MB upload limit.")

    df = _read_csv_dataframe(raw_bytes)
    tickets = _parse_tickets_from_dataframe(df)
    saved = await _triage_and_save_batch(tickets)
    return {"count": len(saved), "tickets": saved}


@app.get("/api/tickets", response_model=list[TriagedTicket])
async def list_tickets(
    category: Optional[str] = Query(default=None),
    priority: Optional[str] = Query(default=None),
    team: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
) -> list[dict]:
    """Return stored tickets filtered optionally by category, priority, team, status, or search text."""
    return get_tickets(category=category, priority=priority, team=team, status=status, search=q)


@app.get("/api/tickets/export", include_in_schema=True)
async def export_tickets_csv(
    category: Optional[str] = Query(default=None),
    priority: Optional[str] = Query(default=None),
    team: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
) -> StreamingResponse:
    """Export stored tickets (with optional filters) as a downloadable CSV report."""
    rows = get_tickets(category=category, priority=priority, team=team, status=status, search=q)
    columns = [
        "id",
        "ticket_ref",
        "subject",
        "body",
        "category",
        "priority",
        "sentiment",
        "team",
        "status",
        "internal_note",
        "drafted_reply",
        "created_at",
    ]
    df = pd.DataFrame(rows, columns=columns)
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)
    return StreamingResponse(
        iter([csv_buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="triaged_tickets.csv"'},
    )


@app.get("/api/sample-csv", include_in_schema=True)
async def download_sample_csv() -> StreamingResponse:
    """Download a 10-ticket demo CSV matching columns id, subject, body for batch testing."""
    sample_path = DATA_DIR / "sample_tickets.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV not found. Run 'python generate_data.py'.")
    df = pd.read_csv(sample_path, dtype=str, keep_default_na=False).head(10)
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)
    return StreamingResponse(
        iter([csv_buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="tickets_demo.csv"'},
    )


@app.patch("/api/tickets/{ticket_id}", response_model=TriagedTicket)
async def edit_ticket(ticket_id: int, payload: TicketUpdate) -> dict:
    """Update a ticket's drafted reply, workflow status, or internal note."""
    try:
        updated = update_ticket(
            ticket_id,
            drafted_reply=payload.drafted_reply,
            status=payload.status,
            internal_note=payload.internal_note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found.")
    return updated


@app.get("/api/stats", response_model=StatsResponse)
async def ticket_stats() -> dict:
    """Return aggregate ticket counts grouped by category and priority."""
    return get_stats()


@app.post("/api/load-samples", response_model=BatchTriageResponse)
async def load_sample_tickets() -> dict:
    """Load 5 sample tickets from data/sample_tickets.csv and triage them for instant demo."""
    sample_path = DATA_DIR / "sample_tickets.csv"
    if not sample_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Sample dataset data/sample_tickets.csv not found. Run 'python generate_data.py' first.",
        )

    df = _read_csv_dataframe(sample_path.read_bytes())
    all_samples = _parse_tickets_from_dataframe(df)

    existing_refs = get_existing_ticket_refs()
    unloaded = [
        ticket
        for ticket in all_samples
        if not ticket.ticket_id or ticket.ticket_id.lstrip("#").strip() not in existing_refs
    ]
    if len(unloaded) >= 5:
        selected = unloaded[:5]
    else:
        unloaded_ids = {id(t) for t in unloaded}
        remainder = [t for t in all_samples if id(t) not in unloaded_ids]
        selected = (unloaded + remainder)[:5]

    saved = await _triage_and_save_batch(selected)
    return {"count": len(saved), "tickets": saved}
