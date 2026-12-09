"""LLM access (Brine, an OpenAI-compatible LiteLLM proxy) and the claim-detection prompt.

Credentials come from the environment or ./.env:

    BRINE_URL       base URL, default https://brine.sharcnet.ca (``/v1`` is appended if
                    missing; BRINE_URI is accepted too)
    BRINE_API_KEY   API key
    BRINE_MODEL     optional model override (default DEFAULT_MODEL)

Follows ../ecoweaver/pipeline/camo_pipeline/llm.py: answers are requested with a
JSON Schema (``response_format: json_schema``), which Brine's vLLM backend
enforces while decoding, so replies always parse; Qwen's thinking is switched
off with ``chat_template_kwargs``. Brine serves Qwen3.8-27B and
DeepSeek-V4-Flash-0731 (plus the qwen3-embed embedding model).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_URL = "https://brine.sharcnet.ca"
DEFAULT_MODEL = "Qwen3.8-27B"


class LLMError(RuntimeError):
    """The endpoint refused us (bad key, unknown model): stop the run."""


class LLMUnavailable(LLMError):
    """Timeout, connection or server error that outlasted the SDK's retries.

    Only the affected request fails; callers mark its sentences failed and go on.
    """


class ChatClient(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str: ...


@dataclass
class BrineClient:
    """Thin wrapper over the OpenAI SDK pointed at Brine."""

    base_url: str
    api_key: str
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    max_tokens: int = 2048
    thinking: bool = False
    timeout: float = 300.0  # Brine is shared; a 12-sentence batch can wait minutes under load

    def __post_init__(self) -> None:
        from openai import OpenAI

        base = self.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self._client = OpenAI(base_url=base, api_key=self.api_key, timeout=self.timeout, max_retries=3)

    @classmethod
    def from_env(cls, model: str | None = None, **kwargs: Any) -> BrineClient:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))  # nearest .env from the cwd up; env vars win
        base = os.environ.get("BRINE_URL") or os.environ.get("BRINE_URI") or DEFAULT_URL
        key = os.environ.get("BRINE_API_KEY")
        if not key:
            raise LLMError("BRINE_API_KEY must be set (environment or .env)")
        return cls(base_url=base, api_key=key, model=model or os.environ.get("BRINE_MODEL") or DEFAULT_MODEL,
                   **kwargs)

    def complete(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        import openai

        kwargs: dict[str, Any] = {}
        if schema is not None:  # constrained decoding: the reply always matches the schema
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        if "qwen" in self.model.lower():  # Qwen3 chat template: skip <think> unless asked for
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **kwargs,
            )
        except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as exc:
            raise LLMError(f"Brine rejected the request ({type(exc).__name__}): {exc}") from exc
        except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError,
                openai.InternalServerError) as exc:
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        return resp.choices[0].message.content or ""


# --- JSON from model output ----------------------------------------------------

def parse_json(text: str) -> Any:
    """First JSON object/array in a model reply, ignoring <think> blocks and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


# --- stage 1: does the sentence contain a causal claim? ------------------------

VERDICTS = ("yes", "maybe", "no")

CAUSAL_SYSTEM = """\
You annotate sentences from ecology and environmental-science papers for a causal knowledge graph.

For each numbered sentence decide whether it contains a CAUSAL CLAIM: a statement that one \
thing (an intervention, process, variable, organism or condition) affects, causes, changes, \
drives, prevents, enables, or is associated with another.

Answer "yes" when the sentence clearly makes such a claim. This includes:
- direct causal statements ("rewetting raised the water table")
- hedged or conditional ones ("may increase", "is likely driven by", "if ... then ...")
- associations/correlations between variables ("CH4 flux was related to water table")
- explicit null results ("grazing had no effect on cover")
- claims reported from cited work; citation markers look like (doc:1a2b3c4d5e)

Answer "no" when the sentence clearly makes no such claim: pure description of sites, methods \
or procedures, definitions, single measurements, aims and questions.
Also answer "no" when the cause or effect is the study itself rather than the ecosystem: \
experimental design, sampling, statistical power or analysis choices ("the blocked design \
reduced error variance", "pooling years would reduce statistical power").

Answer "maybe" when careful human annotators could reasonably disagree. \
Use "maybe" only for genuine ambiguity, not as a hedge for sentences you find hard to read.

Reply with JSON only, no prose:
{"results": [{"n": <sentence number>, "verdict": "yes"|"maybe"|"no", "cues": ["<words \
expressing a relation>", ...]}, ...]}
"cues" is a JSON list of strings ([] when the verdict is "no"). Include every sentence number \
exactly once."""


CAUSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                       "cues": {"type": "array", "items": {"type": "string"}}},
        "required": ["n", "verdict", "cues"],
        "additionalProperties": False,
    }}},
    "required": ["results"],
    "additionalProperties": False,
}


def causal_prompt(sentences: list[str]) -> str:
    lines = [f"{i}. {s}" for i, s in enumerate(sentences, 1)]
    return "Sentences:\n" + "\n".join(lines)


def verdict_of(result: dict[str, Any] | None) -> str | None:
    """'yes' / 'maybe' / 'no', or None if the stage failed or hasn't run.

    Also reads files written before the three-way verdict (``causal: true|false``).
    """
    if not result:
        return None
    v = result.get("verdict")
    if v in VERDICTS:
        return v
    causal = result.get("causal")
    return {True: "yes", False: "no"}.get(causal) if isinstance(causal, bool) else None


def _parse_verdict(item: dict[str, Any]) -> str | None:
    v = item.get("verdict")
    if isinstance(v, str) and v.strip().lower() in VERDICTS:
        return v.strip().lower()
    causal = item.get("causal")  # tolerate the older boolean shape
    if isinstance(causal, str):
        causal = causal.strip().lower() in ("true", "yes", "1")
    return {True: "yes", False: "no"}.get(causal) if isinstance(causal, bool) else None


def parse_causal_reply(reply: str, n: int) -> list[dict[str, Any]]:
    """Validate a reply to `causal_prompt`; returns one {verdict, cues} per sentence."""
    obj = parse_json(reply)
    items = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("reply has no results list")
    by_n: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            k = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        verdict = _parse_verdict(item)
        if verdict and 1 <= k <= n:
            cues = item.get("cues", item.get("cue"))
            if isinstance(cues, str):
                cues = [cues]
            cues = [c for c in cues if isinstance(c, str) and c.strip()] if isinstance(cues, list) else []
            by_n[k] = {"verdict": verdict, "cues": cues if verdict != "no" else []}
    missing = [k for k in range(1, n + 1) if k not in by_n]
    if missing:
        raise ValueError(f"reply is missing sentences {missing}")
    return [by_n[k] for k in range(1, n + 1)]


# --- stage 2: filter the candidates (specific enough for the graph?) ----------

DECISIONS = ("keep", "vague_cause", "vague_effect", "about_the_study")
SOURCES = ("this_study", "cited_work", "background")

FILTER_SYSTEM = """\
You check candidate causal claims from ecology and environmental-science papers before they enter \
a causal knowledge graph used by restoration practitioners. An earlier step already decided that \
every sentence below contains a causal claim; do not re-judge that. Your job is to check that the claim's two ends are concrete enough to become graph nodes.

A node is an identifiable thing, ideally with a measurable property:
- thing: a taxon or species group ("native forbs"), an environmental variable ("soil moisture", \
"water table"), an ecological process ("decomposition", "seed dispersal") or a management \
intervention ("prescribed burning", "grazing intensity")
- property: density, cover, survival, biomass, height, germination, flux, concentration, \
presence, timing, ...
Use the section and the sentence before to resolve "it", "this", "these densities". If a sentence \
holds several claims, judge the most specific one.

decision:
- "keep": both ends name an identifiable thing
- "vague_cause" / "vague_effect": that end names no identifiable thing, only an umbrella notion \
such as "ecosystem health"
- "about_the_study": the cause or effect is the study's design, sampling or analysis, not the ecosystem

source:
- "this_study": a result or interpretation from this paper's own data
- "cited_work": attributed to other studies; citation markers look like (doc:1a2b3c4d5e). The \
authors' own interpretation of their data, supported by citations, is still "this_study".
- "background": general knowledge stated without this study's data or a citation

cause, effect: a few words each, "<thing> <property>", e.g. "prescribed burning frequency" and \
"native forb cover". Give your best reading even when rejecting.

Reply with JSON only, no prose:
{"results": [{"n": <sentence number>, "decision": "...", "source": "...", "cause": "...", \
"effect": "..."}, ...]}
Include every sentence number exactly once."""


FILTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"},
                       "decision": {"type": "string", "enum": list(DECISIONS)},
                       "source": {"type": "string", "enum": list(SOURCES)},
                       "cause": {"type": "string"}, "effect": {"type": "string"}},
        "required": ["n", "decision", "source", "cause", "effect"],
        "additionalProperties": False,
    }}},
    "required": ["results"],
    "additionalProperties": False,
}


def filter_prompt(items: list[tuple[str, str | None, str]]) -> str:
    """items: (section title, previous sentence or None, sentence)."""
    blocks = []
    for i, (section, before, text) in enumerate(items, 1):
        blocks.append(f"[{i}] Section: {section or 'unknown'}\n"
                      f"Before: {before or '(start of section)'}\n"
                      f"Sentence: {text}")
    return "Judge only the line marked Sentence; Before is context.\n\n" + "\n\n".join(blocks)


def parse_filter_reply(reply: str, n: int) -> list[dict[str, Any]]:
    """Validate a reply to `filter_prompt`; one {keep, reason, source, cause, effect} per sentence."""
    obj = parse_json(reply)
    items = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("reply has no results list")
    by_n: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            k = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        decision = str(item.get("decision", "")).strip().lower()
        source = str(item.get("source", "")).strip().lower()
        if decision not in DECISIONS or not 1 <= k <= n:
            continue
        by_n[k] = {
            "keep": decision == "keep",
            "reason": None if decision == "keep" else decision,
            "source": source if source in SOURCES else None,
            "cause": str(item.get("cause") or "").strip(),
            "effect": str(item.get("effect") or "").strip(),
        }
    missing = [k for k in range(1, n + 1) if k not in by_n]
    if missing:
        raise ValueError(f"reply is missing sentences {missing}")
    return [by_n[k] for k in range(1, n + 1)]
