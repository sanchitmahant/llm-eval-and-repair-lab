"""FastMCP tool server exposing structured output repair, failure-taxonomy judging, and ablation benchmarks."""
from __future__ import annotations

import json

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from .ablation import run_ablation_benchmark
from .contracts import JudgeRequest
from .judge import grade_candidate_output
from .repair_engine import StructuredRepairEngine

mcp = FastMCP("llm-eval-and-repair-lab")
_engine = StructuredRepairEngine()


@mcp.tool()
def extract_and_repair_json(source_text: str, max_retries: int = 3, inject_corrupted_turn1: bool = False) -> str:
    """Extract a Pydantic-verified invoice contract with bounded validation-feedback repair."""
    res = _engine.extract_and_repair(
        source_text=source_text,
        max_retries=max(1, min(4, max_retries)),
        inject_corrupted_turn1=inject_corrupted_turn1,
    )
    return json.dumps(res.model_dump(), indent=2)


@mcp.tool()
def grade_llm_failure_taxonomy(source_text: str, candidate_json: str, use_llm_judge: bool = False) -> str:
    """Classify an LLM JSON extraction output into Hamel-Husain failure taxonomy buckets."""
    verdict = grade_candidate_output(
        JudgeRequest(source_text=source_text, candidate_json=candidate_json, use_llm_judge=use_llm_judge)
    )
    return json.dumps(verdict.model_dump(), indent=2)


@mcp.tool()
def get_ablation_scorecard() -> str:
    """Run the 24-case 4-variant guardrail & retry-repair ablation study and return JSON metrics."""
    return json.dumps(run_ablation_benchmark(), indent=2)


if __name__ == "__main__":
    mcp.run()
