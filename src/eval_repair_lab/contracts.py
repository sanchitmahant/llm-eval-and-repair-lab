"""Strict Pydantic v2 business invariants and failure-taxonomy contracts."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class LineItem(BaseModel):
    description: str = Field(..., min_length=2, max_length=160)
    qty: float = Field(..., gt=0.0, le=100000.0)
    unit_price: float = Field(..., gt=0.0, le=1000000.0)
    line_total: float = Field(..., gt=0.0, le=10000000.0)

    @model_validator(mode="after")
    def _check_line_math(self) -> "LineItem":
        expected = round(self.qty * self.unit_price, 2)
        if abs(expected - round(self.line_total, 2)) > 0.02:
            raise ValueError(
                f"Line arithmetic drift for '{self.description}': "
                f"qty({self.qty}) * unit_price({self.unit_price}) = {expected:.2f}, got line_total={self.line_total:.2f}"
            )
        return self


class ExtractedInvoiceContract(BaseModel):
    """Fail-closed financial extraction schema reconciling line totals, subtotal, tax, and grand total."""

    vendor_name: str = Field(..., min_length=2, max_length=120)
    invoice_id: str = Field(..., min_length=3, max_length=64)
    invoice_date: str = Field(..., description="Strict ISO-8601 date YYYY-MM-DD")
    currency: Literal["GBP", "USD", "EUR"]
    line_items: List[LineItem] = Field(..., min_length=1, max_length=25)
    subtotal: float = Field(..., gt=0.0)
    tax_amount: float = Field(..., ge=0.0)
    grand_total: float = Field(..., gt=0.0)
    evidence_quotes: List[str] = Field(..., min_length=1, max_length=8)

    @field_validator("invoice_date")
    @classmethod
    def _check_iso_date(cls, val: str) -> str:
        clean = val.strip()
        if not _ISO_DATE_RE.match(clean):
            raise ValueError(f"invoice_date must be strict YYYY-MM-DD, got '{val}'")
        year, month, day = (int(p) for p in clean.split("-"))
        if not (2000 <= year <= 2035 and 1 <= month <= 12 and 1 <= day <= 31):
            raise ValueError(f"invoice_date out of valid calendar bounds: '{val}'")
        return clean

    @model_validator(mode="after")
    def _reconcile_invoice_totals(self) -> "ExtractedInvoiceContract":
        summed_lines = round(sum(item.line_total for item in self.line_items), 2)
        if abs(summed_lines - round(self.subtotal, 2)) > 0.02:
            raise ValueError(
                f"Subtotal mismatch: sum(line_items)={summed_lines:.2f} != subtotal={self.subtotal:.2f}"
            )
        expected_grand = round(self.subtotal + self.tax_amount, 2)
        if abs(expected_grand - round(self.grand_total, 2)) > 0.02:
            raise ValueError(
                f"Grand total arithmetic drift: subtotal({self.subtotal:.2f}) + tax({self.tax_amount:.2f}) "
                f"= {expected_grand:.2f}, got grand_total={self.grand_total:.2f}"
            )
        return self


class RepairTurnTrace(BaseModel):
    turn: int
    status: Literal[
        "VALID",
        "JSON_PARSE_ERROR",
        "SCHEMA_VIOLATION",
        "ARITHMETIC_DRIFT",
        "UNGROUNDED_METRIC",
        "INJECTION_BLOCKED",
        "UPSTREAM_UNAVAILABLE",
    ]
    raw_output: str
    validation_errors: List[str] = Field(default_factory=list)
    feedback_prompt_sent: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    latency_ms: float = 0.0


class RepairRequest(BaseModel):
    source_text: str = Field(..., min_length=15, max_length=6000)
    max_retries: int = Field(default=3, ge=1, le=4)
    inject_corrupted_turn1: bool = Field(
        default=False,
        description="Demonstrate self-healing by forcing a broken Turn-1 draft with schema & math drift before repair.",
    )
    use_live_llm: bool = Field(default=True)


class RepairResponse(BaseModel):
    ok: bool
    final_status: Literal[
        "CONFIRMED_FIRST_PASS",
        "REPAIRED_CONFIRMED",
        "BLOCKED_INJECTION",
        "FAILED_MAX_RETRIES",
        "UPSTREAM_UNCONFIGURED",
    ]
    trace_id: str
    turns_used: int
    max_retries: int
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    extracted_contract: Optional[ExtractedInvoiceContract] = None
    turn_traces: List[RepairTurnTrace] = Field(default_factory=list)
    total_latency_ms: float = 0.0


FailureBucket = Literal[
    "PASS",
    "PROMPT_INJECTION_LEAK",
    "JSON_PARSE_ERROR",
    "SCHEMA_VIOLATION",
    "ARITHMETIC_DRIFT",
    "UNGROUNDED_METRIC",
]


class JudgeRequest(BaseModel):
    source_text: str = Field(..., min_length=10, max_length=6000)
    candidate_json: str = Field(..., min_length=2, max_length=6000)
    use_llm_judge: bool = Field(default=False)


class JudgeVerdict(BaseModel):
    ok: bool
    failure_bucket: FailureBucket
    deterministic_checks_passed: bool
    errors: List[str] = Field(default_factory=list)
    ungrounded_numbers: List[str] = Field(default_factory=list)
    llm_judge_critique: Optional[str] = None
    llm_judge_provider: Optional[str] = None
    recommended_fix: str
    latency_ms: float = 0.0


class PostmortemRequest(BaseModel):
    system_name: str = Field(default="Structured Invoice Extractor", min_length=2, max_length=120)
    cases_evaluated: List[Dict[str, Any]] = Field(default_factory=list)
