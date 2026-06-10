from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from openai import OpenAI

from agent import DEFAULT_MODEL, PROMPT_V1
from eval import run_eval

DB_PATH = Path(__file__).parent / "runs.sqlite"


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            iteration INTEGER NOT NULL,
            label TEXT NOT NULL,
            prompt TEXT NOT NULL,
            top1 REAL NOT NULL,
            n INTEGER NOT NULL,
            p50_ms REAL,
            p95_ms REAL,
            results_json TEXT NOT NULL
        );
        """
    )
    return conn


def log_run(conn, iteration: int, label: str, prompt: str, summary: dict) -> int:
    cur = conn.execute(
        "INSERT INTO runs (ts, iteration, label, prompt, top1, n, p50_ms, p95_ms, results_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            time.time(), iteration, label, prompt,
            summary["top1_accuracy"], summary["n"],
            summary["p50_ms"], summary["p95_ms"],
            json.dumps(summary["results"]),
        ),
    )
    conn.commit()
    return cur.lastrowid


MUTATE_SYSTEM = """You are improving a system prompt for a drug-name \
disambiguation agent. The agent receives noisy/mishead drug names from a \
voice-AI system and must propose canonical drug-name candidates.

You will see:
  - The current prompt.
  - The cases the agent FAILED on (with what it returned vs. what was expected).

Propose {n_mutations} alternative system prompts likely to improve performance \
on the failures while keeping current passes. Each mutation should be a \
COMPLETE replacement prompt -- not a diff. Keep prompts under 250 words.

Output JSON only:
{{"mutations": ["<prompt 1>", "<prompt 2>", ...], "rationale": "one sentence"}}
"""


def propose_mutations(
    client: OpenAI, current_prompt: str, failures: list[dict], n_mutations: int = 3,
    model: str = DEFAULT_MODEL,
) -> list[str]:
    failures_blob = "\n".join(
        f"- input={f['input']!r} expected={f['expected']!r} got={f['got']!r}"
        for f in failures[:8]  # cap context size
    ) or "(no failures)"
    user = (
        f"Current prompt:\n---\n{current_prompt}\n---\n\n"
        f"Failed cases:\n{failures_blob}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": MUTATE_SYSTEM.format(n_mutations=n_mutations)},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    payload = json.loads(resp.choices[0].message.content or "{}")
    mutations = [m for m in payload.get("mutations", []) if isinstance(m, str) and m.strip()]
    return mutations[:n_mutations]


def main(iters: int = 3, n_mutations: int = 3) -> None:
    conn = init_db()
    client = OpenAI()

    print("\n=== Iteration 0: baseline ===")
    summary = run_eval(PROMPT_V1, verbose=False)
    log_run(conn, 0, "baseline", PROMPT_V1, summary)
    print(f"baseline top1={summary['top1_accuracy']:.1%}  p95={summary['p95_ms']:.0f}ms")

    best_prompt, best_score = PROMPT_V1, summary["top1_accuracy"]

    for it in range(1, iters + 1):
        print(f"\n=== Iteration {it}: proposing {n_mutations} mutations ===")
        failures = [r for r in summary["results"] if not r["passed"]]
        if not failures:
            print("No failures -- 100% accuracy reached. Halting.")
            break

        mutations = propose_mutations(client, best_prompt, failures, n_mutations)
        if not mutations:
            print("LLM returned no mutations -- halting.")
            break

        best_this_round, best_summary_this_round, best_label = None, None, None
        for i, mut in enumerate(mutations):
            s = run_eval(mut, verbose=False)
            label = f"iter{it}_mut{i}"
            log_run(conn, it, label, mut, s)
            print(f"  {label}: top1={s['top1_accuracy']:.1%}")
            if best_this_round is None or s["top1_accuracy"] > best_summary_this_round["top1_accuracy"]:
                best_this_round, best_summary_this_round, best_label = mut, s, label

        if best_summary_this_round["top1_accuracy"] > best_score:
            print(f"  Promoting {best_label} ({best_summary_this_round['top1_accuracy']:.1%} > {best_score:.1%})")
            best_prompt, best_score = best_this_round, best_summary_this_round["top1_accuracy"]
            summary = best_summary_this_round
        else:
            print(f"  No improvement (best {best_summary_this_round['top1_accuracy']:.1%} <= incumbent {best_score:.1%}). Halting.")
            break

    print(f"\n=== Done. Final top-1 accuracy: {best_score:.1%} ===")
    print(f"All runs persisted to {DB_PATH.name}. Inspect with:")
    print(f"  sqlite3 {DB_PATH.name} 'SELECT iteration, label, top1 FROM runs ORDER BY id;'")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--mutations", type=int, default=3)
    args = ap.parse_args()
    main(iters=args.iters, n_mutations=args.mutations)
