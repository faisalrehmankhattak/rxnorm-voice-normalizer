from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI

from agent import PROMPT_V1, normalize, NormalizationResult

CASES_PATH = Path(__file__).parent / "eval_cases.json"


def passes(result: NormalizationResult, accept: list[str]) -> bool:
    if not result.found or not result.canonical_name:
        return False
    name = result.canonical_name.lower()
    return any(a.lower() in name or name in a.lower() for a in accept)


def run_eval(
    bridge_prompt: str = PROMPT_V1,
    *,
    cases: list[dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    cases = cases or json.loads(CASES_PATH.read_text())
    client = OpenAI()

    results = []
    latencies = []
    by_category: dict[str, list[bool]] = defaultdict(list)

    for case in cases:
        t0 = time.perf_counter()
        try:
            r = normalize(case["input"], client=client, bridge_prompt=bridge_prompt)
            ok = passes(r, case["accept"])
        except Exception as e:
            r = None
            ok = False
            if verbose:
                print(f"  ERROR on {case['input']!r}: {e}")
        dt = (time.perf_counter() - t0) * 1000
        latencies.append(dt)
        by_category[case["category"]].append(ok)
        results.append({
            "input": case["input"],
            "expected": case["accept"],
            "got": r.canonical_name if r else None,
            "method": r.method if r else "error",
            "passed": ok,
            "ms": round(dt, 1),
        })
        if verbose:
            mark = "PASS" if ok else "FAIL"
            got = r.canonical_name if r else "ERROR"
            print(f"  [{mark}] {case['input']!r:35s} -> {got!r:30s} ({r.method if r else 'err':12s}, {dt:.0f}ms)")

    top1 = sum(1 for r in results if r["passed"]) / len(results)
    cat_summary = {
        cat: f"{sum(v)}/{len(v)}" for cat, v in sorted(by_category.items())
    }

    summary = {
        "n": len(results),
        "top1_accuracy": round(top1, 3),
        "p50_ms": round(statistics.median(latencies), 1),
        "p95_ms": round(sorted(latencies)[int(0.95 * len(latencies))], 1) if latencies else 0,
        "by_category": cat_summary,
        "results": results,
    }
    if verbose:
        print()
        print(f"Top-1 accuracy: {top1:.1%}  (n={len(results)})")
        print(f"Latency p50/p95: {summary['p50_ms']:.0f}ms / {summary['p95_ms']:.0f}ms")
        print("By category:")
        for cat, score in cat_summary.items():
            print(f"  {cat:20s} {score}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-prompt-file", type=Path, default=None,
                    help="Path to alternative bridge prompt (for prompt ablations)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional: write summary JSON to this path")
    args = ap.parse_args()

    prompt = args.bridge_prompt_file.read_text() if args.bridge_prompt_file else PROMPT_V1
    summary = run_eval(prompt)
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2))
