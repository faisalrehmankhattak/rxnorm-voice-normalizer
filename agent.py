from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

RXNORM_BASE = os.getenv("RXNORM_BASE", "https://rxnav.nlm.nih.gov/REST")
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Below this score from RxNorm approximateTerm we don't trust the direct hit
# and fall back to the LLM bridge. RxNorm scores are roughly 0-15+; >12 is a
# strong match, 8-12 is plausible, <8 is usually noise.
DIRECT_MATCH_THRESHOLD = 12.0


# -------- Tools (real RxNorm REST API calls) --------

def rxnorm_approximate(term: str, max_entries: int = 5) -> list[dict[str, Any]]:
    """RxNorm approximateTerm -- handles exact + minor variations."""
    r = httpx.get(
        f"{RXNORM_BASE}/approximateTerm.json",
        params={"term": term, "maxEntries": max_entries},
        timeout=10.0,
    )
    r.raise_for_status()
    candidates = r.json().get("approximateGroup", {}).get("candidate") or []
    return [c for c in candidates if c.get("source") == "RXNORM"]


def rxnorm_properties(rxcui: str) -> dict[str, Any] | None:
    """Resolve RXCUI -> canonical name + term type."""
    r = httpx.get(
        f"{RXNORM_BASE}/rxcui/{rxcui}/properties.json", timeout=10.0,
    )
    r.raise_for_status()
    props = r.json().get("properties")
    return props if props else None


def rxnorm_lookup_by_name(name: str) -> dict[str, Any] | None:
    """Try to resolve a clean canonical name to its RXCUI properties."""
    candidates = rxnorm_approximate(name, max_entries=3)
    if not candidates:
        return None
    top = candidates[0]
    if float(top.get("score", 0)) < DIRECT_MATCH_THRESHOLD:
        return None
    props = rxnorm_properties(top["rxcui"])
    if props:
        props["_score"] = float(top["score"])
    return props


# -------- LLM bridge --------

PROMPT_V1 = """You are a drug-name disambiguation assistant for a medical voice-AI \
system. The input is a noisy or mishead drug name -- it may contain ASR errors \
(homophones), misspellings, brand names, generic names, or partial names.

Given the noisy input, propose 3-5 candidate canonical drug names (brand or \
generic). Order them by likelihood. Keep candidates short (just the drug name, \
no dosage). Output JSON only, with this exact schema:

{"candidates": ["name1", "name2", ...], "reasoning": "one short sentence"}
"""

PICK_PROMPT_V1 = """You are picking the best canonical drug match for a noisy \
input. You will see the original noisy input and a list of validated \
candidates returned from RxNorm. Pick the one most likely intended by the \
speaker. Output JSON only:

{"pick_index": <int>, "confidence": <float 0-1>, "reasoning": "one short sentence"}
"""


class Candidates(BaseModel):
    candidates: list[str] = Field(default_factory=list)
    reasoning: str = ""


class Pick(BaseModel):
    pick_index: int
    confidence: float
    reasoning: str = ""


def llm_propose_candidates(
    client: OpenAI, noisy: str, system_prompt: str = PROMPT_V1, model: str = DEFAULT_MODEL
) -> Candidates:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Noisy input: {noisy!r}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return Candidates.model_validate_json(resp.choices[0].message.content or "{}")


def llm_pick_best(
    client: OpenAI, noisy: str, validated: list[dict[str, Any]], model: str = DEFAULT_MODEL
) -> Pick:
    options = "\n".join(
        f"{i}. {v['name']} (rxcui={v['rxcui']}, tty={v.get('tty', '?')})"
        for i, v in enumerate(validated)
    )
    user = f"Noisy input: {noisy!r}\nValidated candidates:\n{options}"
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PICK_PROMPT_V1},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    return Pick.model_validate_json(resp.choices[0].message.content or "{}")


# -------- Output schema --------

class NormalizationResult(BaseModel):
    input: str
    found: bool
    rxcui: str | None = None
    canonical_name: str | None = None
    confidence: float = 0.0
    method: str = "none"  # "direct" | "llm_bridge" | "none"
    alternatives: list[str] = Field(default_factory=list)
    reasoning: str = ""


# -------- Public API --------

def normalize(
    noisy: str,
    *,
    client: OpenAI | None = None,
    bridge_prompt: str = PROMPT_V1,
    model: str = DEFAULT_MODEL,
) -> NormalizationResult:
    """Turn a noisy drug name into a canonical RxNorm entry."""
    direct = rxnorm_approximate(noisy, max_entries=5)
    if direct and float(direct[0].get("score", 0)) >= DIRECT_MATCH_THRESHOLD:
        top = direct[0]
        props = rxnorm_properties(top["rxcui"]) or {}
        return NormalizationResult(
            input=noisy,
            found=True,
            rxcui=top["rxcui"],
            canonical_name=props.get("name") or top.get("name"),
            confidence=min(1.0, float(top["score"]) / 15.0),
            method="direct",
            alternatives=[c.get("name", "") for c in direct[1:4] if c.get("name")],
            reasoning=f"Direct RxNorm match (score={top['score']}).",
        )

    client = client or OpenAI()
    proposed = llm_propose_candidates(client, noisy, system_prompt=bridge_prompt, model=model)
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in proposed.candidates:
        props = rxnorm_lookup_by_name(cand)
        if props and props["rxcui"] not in seen:
            validated.append(props)
            seen.add(props["rxcui"])

    if not validated:
        return NormalizationResult(
            input=noisy, found=False, method="llm_bridge",
            reasoning=f"LLM proposed {proposed.candidates}; none validated in RxNorm.",
        )

    pick = llm_pick_best(client, noisy, validated, model=model)
    idx = max(0, min(pick.pick_index, len(validated) - 1))
    chosen = validated[idx]
    others = [v["name"] for i, v in enumerate(validated) if i != idx]
    return NormalizationResult(
        input=noisy, found=True,
        rxcui=chosen["rxcui"],
        canonical_name=chosen["name"],
        confidence=pick.confidence,
        method="llm_bridge",
        alternatives=others,
        reasoning=f"LLM bridge: proposed {proposed.candidates}; picked {chosen['name']}. {pick.reasoning}",
    )


if __name__ == "__main__":
    import sys
    noisy = " ".join(sys.argv[1:]) or "leap a tour"
    print(json.dumps(normalize(noisy).model_dump(), indent=2))
