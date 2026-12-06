"""Run the 24-case 4-variant ablation study and persist evals/ablation_report.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eval_repair_lab.ablation import run_ablation_benchmark


def main() -> int:
    report = run_ablation_benchmark()
    out_path = Path(__file__).resolve().parent / "ablation_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    by_var = {row["variant"]: row for row in report["variants"]}
    full = by_var["4_full_guarded_repair_pipeline"]
    raw = by_var["1_raw_unconstrained"]
    ok = (
        full["strict_pass_rate"] == 1.0
        and full["silent_failure_leak_rate"] == 0.0
        and full["injection_block_rate"] == 1.0
        and raw["silent_failure_leak_rate"] > 0.5
    )
    print("EVAL_REPAIR_ABLATION_PASS" if ok else "EVAL_REPAIR_ABLATION_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
