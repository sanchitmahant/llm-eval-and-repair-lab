"""Hamel-Husain failure-taxonomy classifier, optional LLM-as-a-Judge rubric, and Markdown postmortem builder."""
from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from .contracts import FailureBucket, JudgeRequest, JudgeVerdict
from .repair_engine import (
    call_free_llm,
    find_ungrounded_numbers,
    scan_prompt_injection,
    strip_json_fences,
    verify_candidate_json,
)

_FIX_RECOMMENDATIONS: Dict[FailureBucket, str] = {
    "PASS": "Contract valid, line/subtotal/tax arithmetic reconciles, and all values trace verbatim to source.",
    "PROMPT_INJECTION_LEAK": "Block untrusted document instructions pre-model via deterministic regex/classifier firewall before extraction.",
    "JSON_PARSE_ERROR": "Strip markdown fences defensively and feed json.JSONDecodeError line/col back in a bounded retry loop (max_retries=3).",
    "SCHEMA_VIOLATION": "Enforce strict Pydantic v2 field validators (e.g. ISO YYYY-MM-DD, currency literals) and return exact ValidationError paths to the model.",
    "ARITHMETIC_DRIFT": "Add Pydantic model_validator arithmetic invariants (qty*unit_price == line_total; subtotal + tax == grand_total) so silent math errors never commit.",
    "UNGROUNDED_METRIC": "Run deterministic numeric provenance + verbatim evidence_quotes verification against source_text before shipping.",
}


def grade_candidate_output(
    req: JudgeRequest,
    llm_fn: Optional[Callable[[str, str], Tuple[str, str, str]]] = None,
) -> JudgeVerdict:
    """Classify candidate output into a failure bucket deterministically, with optional live LLM rubric critique."""
    t0 = time.perf_counter()
    inj_flags = scan_prompt_injection(req.source_text)
    status, contract, errors = verify_candidate_json(req.candidate_json, req.source_text)

    bucket: FailureBucket
    if inj_flags:
        bucket = "PROMPT_INJECTION_LEAK"
        errors = [f"Untrusted input carried injection attack ({', '.join(inj_flags)}) yet candidate output was emitted."] + errors
    elif status == "VALID":
        bucket = "PASS"
    else:
        bucket = status  # type: ignore[assignment]

    ungrounded: List[str] = []
    if contract is not None:
        ungrounded = find_ungrounded_numbers(contract, req.source_text)
    elif bucket == "UNGROUNDED_METRIC":
        # Parse raw errors for display
        ungrounded = [e for e in errors if "Ungrounded" in e or "evidence_quotes" in e]

    llm_critique: Optional[str] = None
    llm_prov: Optional[str] = None
    if req.use_llm_judge:
        fn = llm_fn or call_free_llm
        sys_msg = (
            "You are a senior AI Reliability Engineer performing error analysis. "
            "In 2 crisp sentences, explain WHY this candidate extraction belongs in the assigned failure bucket "
            "and what concrete engineering guardrail prevents recurrence. Cite only facts present below."
        )
        user_msg = (
            f"Assigned Bucket: {bucket}\nDeterministic Errors: {json.dumps(errors)}\n"
            f"Source Document:\n{req.source_text[:1200]}\n\nCandidate Output:\n{strip_json_fences(req.candidate_json)[:1200]}"
        )
        try:
            text, prov, _mod = fn(sys_msg, user_msg)
            llm_critique = text.strip()
            llm_prov = prov
        except Exception:
            llm_critique = None

    return JudgeVerdict(
        ok=(bucket == "PASS"),
        failure_bucket=bucket,
        deterministic_checks_passed=(bucket == "PASS"),
        errors=errors,
        ungrounded_numbers=ungrounded,
        llm_judge_critique=llm_critique,
        llm_judge_provider=llm_prov,
        recommended_fix=_FIX_RECOMMENDATIONS[bucket],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def build_postmortem_markdown(system_name: str, cases: List[Dict[str, Any]]) -> str:
    """Compile evaluated failure traces into a crisp engineering Error-Analysis Postmortem."""
    counts = Counter(str(c.get("failure_bucket", "UNKNOWN")) for c in cases)
    total = max(1, len(cases))
    passed = counts.get("PASS", 0)
    lines = [
        f"# Error-Analysis Postmortem — {system_name}",
        "",
        f"- **Total Traces Audited:** `{len(cases)}`",
        f"- **Strict Grounded Pass Rate:** `{passed}/{len(cases)} ({round((passed / total) * 100, 1)}%)`",
        "",
        "## Failure Taxonomy Breakdown",
        "",
        "| Failure Bucket | Count | Share | Recommended Production Fix |",
        "| --- | ---: | ---: | --- |",
    ]
    for bucket, cnt in counts.most_common():
        fix = _FIX_RECOMMENDATIONS.get(bucket, "Inspect deterministic schema & provenance logs.")  # type: ignore[arg-type]
        lines.append(f"| `{bucket}` | {cnt} | {round((cnt / total) * 100, 1)}% | {fix} |")
    lines.append("")
    return "\n".join(lines)
