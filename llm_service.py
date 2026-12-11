"""LLM triage service with strict Pydantic validation and automatic retry."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from functools import lru_cache
from typing import Literal, Optional

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError, field_validator

load_dotenv()

CATEGORIES = ("Billing", "Bug report", "Account", "Order/Delivery", "Other")
PRIORITIES = ("P1", "P2", "P3", "P4")
SENTIMENTS = ("Angry", "Frustrated", "Neutral", "Positive")
TEAMS = (
    "Payments team",
    "Engineering",
    "Account Support",
    "Operations",
    "General Support",
)
STATUSES = ("Open", "In Progress", "Resolved")

CategoryType = Literal["Billing", "Bug report", "Account", "Order/Delivery", "Other"]
PriorityType = Literal["P1", "P2", "P3", "P4"]
SentimentType = Literal["Angry", "Frustrated", "Neutral", "Positive"]
TeamType = Literal[
    "Payments team",
    "Engineering",
    "Account Support",
    "Operations",
    "General Support",
]
StatusType = Literal["Open", "In Progress", "Resolved"]

SYSTEM_PROMPT = """You are a Customer Support Ticket Triage Assistant for fast food, e-commerce, and fintech.
Return ONLY a single valid JSON object (no markdown, no extra keys):
{"category":"Billing"|"Bug report"|"Account"|"Order/Delivery"|"Other","priority":"P1"|"P2"|"P3"|"P4","sentiment":"Angry"|"Frustrated"|"Neutral"|"Positive","team":"Payments team"|"Engineering"|"Account Support"|"Operations"|"General Support","drafted_reply":"<2-4 concise empathetic actionable sentences>"}

Rules:
- Category & Team:
  "Billing"->"Payments team" (double charges, refunds, fees, invoices, card declines, payouts)
  "Bug report"->"Engineering" (crashes, freezes, 404/500 errors, broken UI/API/webhooks)
  "Account"->"Account Support" (login, locked/hacked account, 2FA/OTP, password reset, KYC, profile/email change)
  "Order/Delivery"->"Operations" (missing/wrong/cold/damaged food or items, late delivery, courier/tracking issues)
  "Other"->"General Support" (general questions, menu/hours, compliments, feature requests)
- Priority:
  "P1": system-wide outage/500 checkout down, security breach/account takeover/fraud, severe safety hazard
  "P2": urgent double-charge, stuck transfer, urgent lockout, missing time-sensitive delivery/catering
  "P3": standard single bug, routine wrong/missing item or shipping delay, invoice/fee check, 2FA/email update
  "P4": general inquiry, minor cosmetic UI glitch, compliment, feature suggestion
- Sentiment: "Angry" (caps/threats/hostile), "Frustrated" (annoyed/impatient), "Neutral" (calm/factual), "Positive" (grateful/praising).
- drafted_reply: Reference ticket/order details if given, empathetic, clear next step, no invented tracking/refund IDs."""


class LLMConfigError(RuntimeError):
    """Raised when LLM API credentials or configuration are missing."""


class TriageError(RuntimeError):
    """Raised when triage fails after exhausting retries."""


class TicketInput(BaseModel):
    """Incoming customer support ticket payload."""

    ticket_id: Optional[str] = Field(default=None, max_length=64)
    subject: Optional[str] = Field(default=None, max_length=300)
    body: str = Field(..., min_length=1, max_length=2000)

    @field_validator("ticket_id", "subject", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None

    @field_validator("body", mode="before")
    @classmethod
    def _validate_body(cls, value: str) -> str:
        if value is None:
            raise ValueError("Ticket body is required.")
        raw = str(value)
        if len(raw) > 2000:
            raise ValueError("Ticket body must be 2,000 characters or fewer.")
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError("Ticket body cannot be empty.")
        return cleaned


class TriageResult(BaseModel):
    """Validated structured triage output from the LLM."""

    category: CategoryType
    priority: PriorityType
    sentiment: SentimentType
    team: TeamType
    drafted_reply: str = Field(..., min_length=1, max_length=2000)

    @field_validator("drafted_reply", mode="before")
    @classmethod
    def _validate_reply(cls, value: str) -> str:
        if value is None:
            raise ValueError("drafted_reply is required.")
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("drafted_reply cannot be empty.")
        return cleaned


class TriagedTicket(TriageResult):
    """Persisted ticket record returned by the API."""

    id: int
    ticket_ref: str
    subject: Optional[str] = None
    body: str
    status: StatusType = "Open"
    internal_note: Optional[str] = None
    created_at: str


def get_llm_settings() -> tuple[str, str, str]:
    """Read LLM credentials and model settings from environment variables."""
    load_dotenv(override=False)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip()
    model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip()

    if not api_key or api_key == "your_key_here":
        raise LLMConfigError(
            "LLM_API_KEY is not configured. Copy .env.example to .env and set a valid LLM_API_KEY."
        )
    if not base_url:
        base_url = "https://api.groq.com/openai/v1"
    if not model:
        model = "llama-3.3-70b-versatile"
    return api_key, base_url, model


@lru_cache(maxsize=4)
def _get_cached_openai_client(api_key: str, base_url: str) -> OpenAI:
    """Reuse OpenAI HTTP client pools across requests for low-latency keep-alive."""
    return OpenAI(api_key=api_key, base_url=base_url, timeout=45.0)


def build_openai_client() -> tuple[OpenAI, str]:
    """Return a cached OpenAI-compatible client from environment configuration."""
    api_key, base_url, model = get_llm_settings()
    return _get_cached_openai_client(api_key, base_url), model


def _strip_code_fences(text: str) -> str:
    """Remove optional thinking tags and Markdown code fences around JSON output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _format_ticket_prompt(ticket: TicketInput) -> str:
    """Format a TicketInput instance into a structured user message."""
    parts = []
    if ticket.ticket_id:
        parts.append(f"Ticket ID: {ticket.ticket_id}")
    if ticket.subject:
        parts.append(f"Subject: {ticket.subject}")
    parts.append(f"Message:\n{ticket.body}")
    return "\n".join(parts)


def _compute_retry_delay(exc: Exception, retry_idx: int) -> float:
    """Determine wait duration before retrying transient/rate-limit errors."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        retry_after = headers.get("retry-after")
        if retry_after is not None:
            try:
                return min(max(float(retry_after) + 0.5, 1.0), 35.0)
            except (TypeError, ValueError):
                pass

    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", str(exc), flags=re.IGNORECASE)
    if match:
        value = float(match.group(1))
        seconds = value / 1000.0 if match.group(2).lower() == "ms" else value
        return min(max(seconds + 0.5, 1.0), 35.0)

    return min(2.0 * (retry_idx + 1), 20.0)


def _call_completion_with_transient_retry(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    use_json_mode: bool = True,
) -> tuple[str, bool]:
    """Call chat completions with adaptive retry for rate-limit and network errors."""
    transient_attempts = 5
    json_mode = use_json_mode

    use_reasoning_effort = "gpt-oss" in model.lower()
    for retry_idx in range(transient_attempts):
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 380,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if use_reasoning_effort:
            kwargs["reasoning_effort"] = "low"

        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            return content, json_mode
        except BadRequestError as exc:
            err_lower = str(exc).lower()
            if json_mode and "response_format" in err_lower:
                json_mode = False
                continue
            if use_reasoning_effort and "reasoning_effort" in err_lower:
                use_reasoning_effort = False
                continue
            raise TriageError(f"LLM rejected request: {exc}") from exc
        except NotFoundError as exc:
            raise TriageError(
                f"LLM model '{model}' was not found or is not enabled for your API key. "
                f"Update LLM_MODEL / LLM_BASE_URL in .env. Details: {exc}"
            ) from exc
        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            if retry_idx == transient_attempts - 1:
                raise TriageError(f"LLM API request failed after retries: {exc}") from exc
            time.sleep(_compute_retry_delay(exc, retry_idx))
        except APIStatusError as exc:
            raise TriageError(f"LLM API error ({exc.status_code}): {exc}") from exc

    raise TriageError("Unexpected failure calling LLM API.")


def triage_ticket(
    ticket: TicketInput,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
    max_attempts: int = 3,
) -> TriageResult:
    """Classify, prioritize, detect sentiment, route, and draft a reply for a ticket.

    Retries up to ``max_attempts`` times when the model returns malformed JSON or fails
    Pydantic schema validation, feeding the exact validation error back into the prompt.
    """
    if client is None or model is None:
        default_client, default_model = build_openai_client()
        client = client or default_client
        model = model or default_model

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_ticket_prompt(ticket)},
    ]

    use_json_mode = True
    last_error: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        raw_output, use_json_mode = _call_completion_with_transient_retry(
            client=client,
            model=model,
            messages=messages,
            use_json_mode=use_json_mode,
        )

        cleaned = _strip_code_fences(raw_output)
        try:
            parsed = json.loads(cleaned)
            return TriageResult.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            last_error = exc
            if attempt == max_attempts:
                break
            messages.append({"role": "assistant", "content": raw_output})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response failed JSON or schema validation with error:\n{exc}\n\n"
                        "Fix the output and return ONLY a single valid JSON object with exact keys: "
                        "category, priority, sentiment, team, drafted_reply."
                    ),
                }
            )

    raise TriageError(
        f"LLM output failed validation after {max_attempts} attempts. Last error: {last_error}"
    )


async def triage_ticket_async(
    ticket: TicketInput,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
    max_attempts: int = 3,
) -> TriageResult:
    """Async wrapper running synchronous OpenAI SDK triage in a worker thread."""
    return await asyncio.to_thread(
        triage_ticket,
        ticket,
        client,
        model,
        max_attempts,
    )
