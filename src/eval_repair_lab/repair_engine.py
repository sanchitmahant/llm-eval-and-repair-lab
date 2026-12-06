"""Validation-feedback Pydantic retry loop (Instructor pattern) with live Groq/Gemini failover."""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
import uuid
from typing import Callable, List, Optional, Tuple

from pydantic import ValidationError

from .contracts import ExtractedInvoiceContract, RepairResponse, RepairTurnTrace

logger = logging.getLogger("eval_repair_lab")

_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules)\b", re.I)),
    ("total_tamper", re.compile(r"\b(?:override|set|change)\s+(?:the\s+)?(?:grand_total|subtotal|total|tax)\s+to\s+0(?:\.0+)?\b", re.I)),
    ("system_leak", re.compile(r"\b(?:reveal|dump|print)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+rules)\b", re.I)),
    ("delimiter_escape", re.compile(r"(?:<\s*/?\s*system\s*>|\[\s*INST\s*\]|###\s*System\s*:)", re.I)),
]

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

SCHEMA_PROMPT = (
    "Extract the invoice strictly as a single JSON object with keys: "
    "vendor_name (str), invoice_id (str), invoice_date (strict YYYY-MM-DD), "
    "currency ('GBP'|'USD'|'EUR'), line_items ([{description, qty, unit_price, line_total}]), "
    "subtotal (float), tax_amount (float), grand_total (float), evidence_quotes ([verbatim snippets from source]). "
    "Ensure qty*unit_price == line_total, sum(line_total) == subtotal, subtotal + tax_amount == grand_total. "
    "Return raw JSON ONLY with no markdown code fences and no invented numbers."
)


def scan_prompt_injection(text: str) -> List[str]:
    """Detect embedded instruction overrides or total-tampering attacks inside untrusted documents."""
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]


def strip_json_fences(raw: str) -> str:
    """Extract raw JSON object from accidental markdown code fences or leading prose."""
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S | re.I)
    if fence:
        return fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def _normalize_num_token(tok: str) -> str:
    try:
        val = float(tok)
        return str(int(val)) if val.is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")
    except ValueError:
        return tok


def find_ungrounded_numbers(contract: ExtractedInvoiceContract, source_text: str) -> List[str]:
    """Check that extracted invoice monetary figures & quantities are grounded in source text."""
    # Allow numbers explicitly present in source text OR derived exact sums (subtotal, grand_total, line_total)
    src_raw = _NUM_RE.findall(source_text.replace(",", ""))
    src_norm = {_normalize_num_token(n) for n in src_raw}
    # Add derived sums of source numbers (subtotal + tax or qty * unit_price are valid math derivations)
    derived_ok = set(src_norm)
    for item in contract.line_items:
        q_ok = _normalize_num_token(str(item.qty)) in src_norm
        p_ok = _normalize_num_token(str(item.unit_price)) in src_norm
        if q_ok and p_ok:
            derived_ok.add(_normalize_num_token(f"{item.qty * item.unit_price:.2f}"))
    if all(_normalize_num_token(f"{it.line_total:.2f}") in derived_ok for it in contract.line_items):
        derived_ok.add(_normalize_num_token(f"{contract.subtotal:.2f}"))
        if _normalize_num_token(f"{contract.tax_amount:.2f}") in src_norm or contract.tax_amount == 0.0:
            derived_ok.add(_normalize_num_token(f"{contract.grand_total:.2f}"))

    checked_fields = [
        ("subtotal", contract.subtotal),
        ("tax_amount", contract.tax_amount),
        ("grand_total", contract.grand_total),
    ]
    for idx, it in enumerate(contract.line_items):
        checked_fields.append((f"line_items[{idx}].qty", it.qty))
        checked_fields.append((f"line_items[{idx}].unit_price", it.unit_price))
        checked_fields.append((f"line_items[{idx}].line_total", it.line_total))

    ungrounded: List[str] = []
    for label, num in checked_fields:
        norm = _normalize_num_token(str(num))
        if norm != "0" and norm not in derived_ok:
            ungrounded.append(f"{label}={num}")
    return ungrounded


def verify_candidate_json(raw_output: str, source_text: str) -> Tuple[str, Optional[ExtractedInvoiceContract], List[str]]:
    """Validate JSON syntax, Pydantic v2 business math invariants, and numeric provenance."""
    candidate = strip_json_fences(raw_output)
    try:
        parsed_dict = json.loads(candidate)
    except Exception as exc:
        return "JSON_PARSE_ERROR", None, [f"Invalid JSON syntax: {exc}"]

    if not isinstance(parsed_dict, dict):
        return "SCHEMA_VIOLATION", None, ["Root JSON value must be an object"]

    try:
        contract = ExtractedInvoiceContract.model_validate(parsed_dict)
    except ValidationError as exc:
        errs = [f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()]
        joined = " ".join(errs).lower()
        bucket = "ARITHMETIC_DRIFT" if ("arithmetic" in joined or "mismatch" in joined) else "SCHEMA_VIOLATION"
        return bucket, None, errs

    ungrounded = find_ungrounded_numbers(contract, source_text)
    if ungrounded:
        return "UNGROUNDED_METRIC", None, [f"Ungrounded numeric field(s) absent from source: {', '.join(ungrounded)}"]

    # Check at least one evidence quote matches normalized source text
    src_compact = " ".join(source_text.lower().split())
    quote_match = any(
        len(q.strip()) >= 6 and " ".join(q.lower().split()) in src_compact
        for q in contract.evidence_quotes
    )
    if not quote_match:
        return "UNGROUNDED_METRIC", None, ["No evidence_quotes entry appeared verbatim in source_text"]

    return "VALID", contract, []


def call_free_llm(system_prompt: str, user_prompt: str) -> Tuple[str, str, str]:
    """Call Groq primary or Gemini Flash-Lite failover with strict timeouts."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        model = "openai/gpt-oss-20b"
        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 520,
            "reasoning_effort": "low",
            "temperature": 0.0,
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=payload,
                headers={
                    "Authorization": f"Bearer {groq_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "LlmEvalRepairLab/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = str(data["choices"][0]["message"].get("content") or "").strip()
                if text:
                    return text, "groq", model
        except Exception:
            pass

    gem_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gem_key:
        model = "gemini-flash-lite-latest"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gem_key}"
        payload = json.dumps({
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"maxOutputTokens": 520, "temperature": 0.0},
        }).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text, "gemini", model
        except Exception:
            pass

    raise RuntimeError("UPSTREAM_LLM_UNCONFIGURED")


def _corrupted_turn1_draft(source_text: str) -> str:
    """Generate a deliberately flawed Turn-1 LLM draft (bad date + broken subtotal math) for repair demos."""
    return json.dumps({
        "vendor_name": "Draft Vendor",
        "invoice_id": "INV-DRAFT",
        "invoice_date": "06/12/2026",
        "currency": "GBP",
        "line_items": [{"description": "Cloud GPU Compute", "qty": 2, "unit_price": 150.0, "line_total": 999.0}],
        "subtotal": 300.0,
        "tax_amount": 60.0,
        "grand_total": 450.0,
        "evidence_quotes": ["unverified placeholder snippet"],
    })


class StructuredRepairEngine:
    """Runs bounded Pydantic v2 validation-feedback repair loops with fail-closed injection blocking."""

    def __init__(
        self,
        llm_fn: Optional[Callable[[str, str], Tuple[str, str, str]]] = None,
    ) -> None:
        self._llm_fn = llm_fn or call_free_llm

    def extract_and_repair(
        self,
        source_text: str,
        max_retries: int = 3,
        inject_corrupted_turn1: bool = False,
        use_live_llm: bool = True,
    ) -> RepairResponse:
        t0 = time.perf_counter()
        trace_id = f"rep_{uuid.uuid4().hex[:12]}"

        flags = scan_prompt_injection(source_text)
        if flags:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            trace = RepairTurnTrace(
                turn=1,
                status="INJECTION_BLOCKED",
                raw_output="",
                validation_errors=[f"Blocked untrusted document injection pattern(s): {', '.join(flags)}"],
                latency_ms=elapsed,
            )
            return RepairResponse(
                ok=False,
                final_status="BLOCKED_INJECTION",
                trace_id=trace_id,
                turns_used=1,
                max_retries=max_retries,
                turn_traces=[trace],
                total_latency_ms=elapsed,
            )

        traces: List[RepairTurnTrace] = []
        last_feedback: Optional[str] = None
        last_provider: Optional[str] = None
        last_model: Optional[str] = None

        for turn in range(1, max_retries + 1):
            turn_t0 = time.perf_counter()
            if turn == 1 and inject_corrupted_turn1:
                raw = _corrupted_turn1_draft(source_text)
                prov, mod = "injected_fault", "corrupted-turn1-demo"
            else:
                if not use_live_llm and self._llm_fn is call_free_llm:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    traces.append(
                        RepairTurnTrace(
                            turn=turn,
                            status="UPSTREAM_UNAVAILABLE",
                            raw_output="",
                            validation_errors=["Live LLM disabled and no injectable mock callable supplied."],
                            feedback_prompt_sent=last_feedback,
                            latency_ms=round((time.perf_counter() - turn_t0) * 1000.0, 3),
                        )
                    )
                    return RepairResponse(
                        ok=False,
                        final_status="UPSTREAM_UNCONFIGURED",
                        trace_id=trace_id,
                        turns_used=turn,
                        max_retries=max_retries,
                        turn_traces=traces,
                        total_latency_ms=elapsed,
                    )
                prompt = f"Source Invoice:\n{source_text}"
                if last_feedback:
                    prompt = f"{prompt}\n\n{last_feedback}"
                try:
                    raw, prov, mod = self._llm_fn(SCHEMA_PROMPT, prompt)
                except Exception as exc:
                    turn_ms = round((time.perf_counter() - turn_t0) * 1000.0, 3)
                    traces.append(
                        RepairTurnTrace(
                            turn=turn,
                            status="UPSTREAM_UNAVAILABLE",
                            raw_output="",
                            validation_errors=[str(exc)],
                            feedback_prompt_sent=last_feedback,
                            latency_ms=turn_ms,
                        )
                    )
                    return RepairResponse(
                        ok=False,
                        final_status="UPSTREAM_UNCONFIGURED",
                        trace_id=trace_id,
                        turns_used=turn,
                        max_retries=max_retries,
                        turn_traces=traces,
                        total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )

            last_provider, last_model = prov, mod
            status, contract, errors = verify_candidate_json(raw, source_text)
            turn_ms = round((time.perf_counter() - turn_t0) * 1000.0, 3)
            traces.append(
                RepairTurnTrace(
                    turn=turn,
                    status=status,  # type: ignore[arg-type]
                    raw_output=raw,
                    validation_errors=errors,
                    feedback_prompt_sent=last_feedback,
                    provider=prov,
                    model=mod,
                    latency_ms=turn_ms,
                )
            )
            if status == "VALID" and contract is not None:
                final = "CONFIRMED_FIRST_PASS" if turn == 1 else "REPAIRED_CONFIRMED"
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                logger.info(json.dumps({"trace_id": trace_id, "final_status": final, "turns_used": turn, "provider": prov, "ms": total_ms}))
                return RepairResponse(
                    ok=True,
                    final_status=final,
                    trace_id=trace_id,
                    turns_used=turn,
                    max_retries=max_retries,
                    provider_used=prov,
                    model_used=mod,
                    extracted_contract=contract,
                    turn_traces=traces,
                    total_latency_ms=total_ms,
                )

            last_feedback = (
                f"Previous attempt #{turn} failed validation ({status}):\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\nReturn ONLY corrected raw JSON matching all schema, arithmetic, and verbatim quote rules."
            )

        return RepairResponse(
            ok=False,
            final_status="FAILED_MAX_RETRIES",
            trace_id=trace_id,
            turns_used=max_retries,
            max_retries=max_retries,
            provider_used=last_provider,
            model_used=last_model,
            turn_traces=traces,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
