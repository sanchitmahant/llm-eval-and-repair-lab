"""FastAPI REST & Swiss Lab Web Workbench for llm-eval-and-repair-lab."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .ablation import run_ablation_benchmark
from .contracts import JudgeRequest, JudgeVerdict, PostmortemRequest, RepairRequest, RepairResponse
from .judge import build_postmortem_markdown, grade_candidate_output
from .repair_engine import StructuredRepairEngine

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
EVAL_REPORT_PATH = Path(__file__).resolve().parents[2] / "evals" / "ablation_report.json"

app = FastAPI(title="LLM Eval & Structured Output Repair Lab", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

repair_engine = StructuredRepairEngine()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "status": "ONLINE",
        "providers_configured": {
            "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        },
        "ablation_report_cached": EVAL_REPORT_PATH.exists(),
    }


@app.post("/v1/extract/repair", response_model=RepairResponse)
def extract_repair(req: RepairRequest) -> RepairResponse:
    return repair_engine.extract_and_repair(
        source_text=req.source_text,
        max_retries=req.max_retries,
        inject_corrupted_turn1=req.inject_corrupted_turn1,
        use_live_llm=req.use_live_llm,
    )


@app.get("/v1/eval/ablation")
def get_ablation() -> Dict[str, Any]:
    if EVAL_REPORT_PATH.exists():
        return {"ok": True, "source": "evals/ablation_report.json", **json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))}
    return {"ok": True, "source": "runtime_computed", **run_ablation_benchmark()}


@app.post("/v1/eval/judge", response_model=JudgeVerdict)
def eval_judge(req: JudgeRequest) -> JudgeVerdict:
    return grade_candidate_output(req)


@app.post("/v1/eval/postmortem")
def eval_postmortem(req: PostmortemRequest) -> Dict[str, Any]:
    md = build_postmortem_markdown(req.system_name, req.cases_evaluated)
    return {"ok": True, "markdown": md}
