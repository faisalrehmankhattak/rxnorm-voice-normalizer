# rxnorm-voice-normalizer

A small agent that turns noisy, mishead drug names ("leap a tour", "lipator", "meta morphine") into the canonical RxNorm entry — `{rxcui, canonical_name, confidence, alternatives}`.

```text
"leap a tour"          ->  Lipitor       (rxcui 153165)   via llm_bridge
"meta morphine"        ->  Metformin     (rxcui 6809)     via llm_bridge
"Atorvastatin 20 mg"   ->  atorvastatin  (rxcui 83367)    via direct
"the blood thinner"    ->  Warfarin      (rxcui 11289)    via llm_bridge
```

---

## The problem

Voice-AI systems that handle medication queries hit a hard wall: speech recognition mishears drug names constantly. "Lipitor" becomes "leap a tour", "metoprolol" becomes "meto pearl", "metformin" becomes "meta morphine". Even typed input from non-experts is full of phonetic misspellings ("lipator", "metroprolol").

The naive fix — pipe ASR output straight into RxNorm's fuzzy match — falls over fast. RxNorm's `approximateTerm` API is strict; it returns nothing for `"lipator"` and returns a SNOMED hand-sanitizer match for `"leap a tour"`. Voice systems need a **bridge** between noisy phonetic input and what RxNorm can actually find.

This repo is that bridge: a small autonomous agent with a real eval set and a self-improving prompt loop on top.

---

## How it works

Two-stage normalizer (`agent.py`):

1. **Direct hit** — try `rxnorm/approximateTerm` first. If the top score clears a confidence threshold, we're done. Free, fast, no LLM call.
2. **LLM bridge** — when the direct hit is weak (most ASR-corrupted inputs), an LLM proposes 3–5 candidate canonical drug names using its phonetic + brand/generic knowledge. Each candidate is then **validated** by querying RxNorm again, and the LLM picks the best validated match.

The LLM never invents an `rxcui`. It only proposes names that must round-trip through RxNorm before being returned. This keeps hallucination contained.

```text
input: "leap a tour"
  |
  v
[1] rxnorm.approximateTerm("leap a tour")
      -> top hit: SNOMED "Leap Frog Hand Sanitizer" (low score)  [REJECTED]
  |
  v
[2] LLM proposes candidates:  ["Lipitor", "Atorvastatin", "Lopressor"]
      validate each via rxnorm.approximateTerm:
        Lipitor       -> rxcui 153165  (score 14.1)  [OK]
        Atorvastatin  -> rxcui 83367   (score 14.1)  [OK]
        Lopressor     -> rxcui 12345   (score 13.2)  [OK]
      LLM picks best given original input: Lipitor (confidence 0.92)
  |
  v
output: { rxcui: 153165, canonical_name: "Lipitor", method: "llm_bridge", ... }
```

---

## What's in the repo

| File | What it does |
|---|---|
| `agent.py` | The normalizer. Pure functions over RxNorm REST + OpenAI. Pydantic schemas for I/O. |
| `eval_cases.json` | 15 curated cases across 6 failure categories: ASR homophones, phonetic misspells, brand→generic, mispronunciations, vague descriptors, with-dosage, plus a clean control. |
| `eval.py` | Runs the eval set, reports top-1 accuracy, p50/p95 latency, and per-category breakdown. |
| `auto_research.py` | Self-improving prompt loop. Mutates the bridge prompt against failed cases, keeps the winner, persists every run to SQLite. |

---

## Quickstart

```bash
git clone https://github.com/faisalrehmankhattak/rxnorm-voice-normalizer.git
cd rxnorm-voice-normalizer

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env: set OPENAI_API_KEY=sk-...

# normalize a single noisy input
python agent.py "leap a tour"

# run the full eval set
python eval.py

# run the auto-research loop (3 iterations, 3 mutations each)
python auto_research.py
```

A full eval run is ~15 LLM calls (one per case for cases that fall to the bridge) and costs about $0.01 on `gpt-4o-mini`. The auto-research loop costs about $0.10 per 3-iteration run.

---

## The auto-research loop

`auto_research.py` is a tiny self-improving prompt optimizer. Each iteration:

1. Run the eval set against the current best prompt → get a score.
2. Pull the cases that **failed**.
3. Ask an LLM: "given these failures, propose 3 mutated prompts likely to do better."
4. Run the eval against each mutation.
5. Promote the highest-scoring mutation if it beats the incumbent.
6. Stop on plateau or after `--iters` rounds.

```text
iter 0  baseline                                top1 = X.X%
iter 1  propose 3 mutations targeting failures  best  = X.X%   (promoted)
iter 2  propose 3 mutations targeting failures  best  = X.X%   (promoted)
iter 3  propose 3 mutations targeting failures  best  = X.X%   (no improvement -> halt)
```

Every prompt and every per-case result is persisted to `runs.sqlite`, so the loop is auditable and you can build a leaderboard from past runs:

```bash
sqlite3 runs.sqlite 'SELECT iteration, label, top1 FROM runs ORDER BY id;'
```

The mutator only sees **which cases failed** and **what the agent returned** — it never sees the full eval set, so it can't overfit by memorizing answers.

---

## Configuration

All configuration via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *required* | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model used for both bridge and pick steps |
| `RXNORM_BASE` | `https://rxnav.nlm.nih.gov/REST` | RxNorm REST API base URL (override for testing/mocking) |

---

## Trade-offs made deliberately

- **No framework (LangChain, etc.).** Two HTTP calls and one LLM call don't justify a framework's overhead. Stays debuggable and dependency-light.
- **No async.** The eval set is small and `httpx` sync is plenty. I'd switch if this hit production traffic.
- **Top-1 only, no top-3 ranking.** Voice-AI dialogue managers typically need a single confident answer plus a "did you mean" prompt — top-3 ranking would change the agent's contract.
- **Brand and generic both accepted as canonical.** Pharmacists use both interchangeably; forcing one direction would create false negatives.
- **No `rxcui` hallucination guard, by design.** The LLM only proposes names; every name round-trips through RxNorm before being returned. The validation step is the guard.

---

## Stack

Python 3.11 · `httpx` · `openai` · `pydantic` · `sqlite3` · NIH RxNorm REST API.

No frameworks. ~350 LOC across the four files.

---

*— Faisal Rehman • [LinkedIn](https://linkedin.com/in/faisalrehmanktk) • [GitHub](https://github.com/faisalrehmankhattak)*
