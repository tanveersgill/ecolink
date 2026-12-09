"""Paper -> CAMO graph pipeline.

A pipeline is an ordered list of stages. Each stage reads the shared
`Context` (the paper, the document table, the sentences and the graph built
so far) and adds to it. The graph starts as an empty CAMO CausalGraph seeded
with the paper's bibliographic metadata.

`extraction_pipeline()` is what `ecolink run` uses:

    register     give the paper a document ID in the shared document table
    clean        markdown -> numbered sections of prose; split off the references
    cite         parse the reference list, rewrite in-text citations as doc IDs
    segment      split into sentences with IDs <doc-id>-<section>-<sentence>
    causal       LLM pass 1: does each sentence contain a causal claim? (yes / maybe / no)
    filter       LLM pass 2, on the yes/maybe sentences only: keep the claim if both
                 ends name an identifiable thing (else vague_cause / vague_effect /
                 about_the_study); label the source (this_study / cited_work /
                 background); name the cause and effect

LLM stages can reuse results stored in an earlier claims file (`Context.prior`)
for the stages named in `Context.reuse`, so a prompt change in one stage only
re-runs that stage.

Still to come: claim extraction (nodes, edges and their annotation layers),
ontology normalisation, projection of the intermediate claims into CAMO,
schema validation. `default_pipeline()` (used by `ecolink graph`) has no
stages, so it yields an empty graph.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from ecolink import camo, llm, textclean
from ecolink.citations import Citations, parse_references
from ecolink.corpus import Paper
from ecolink.doctable import DocTable
from ecolink.segment import Sentence, segment


@dataclass
class Context:
    paper: Paper
    graph: camo.Graph
    log: list[str] = field(default_factory=list)
    doc_id: str | None = None
    table: DocTable | None = None
    cleaned: textclean.CleanDoc | None = None
    citations: Citations | None = None
    sentences: list[Sentence] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)  # stage settings/stats for the intermediate file
    prior: dict[str, dict[str, Any]] = field(default_factory=dict)  # sentence id -> earlier claims-file entry
    reuse: frozenset[str] = frozenset()  # LLM stages whose results may be taken from `prior`


class Stage(Protocol):
    name: str

    def run(self, ctx: Context) -> None: ...


@dataclass
class Pipeline:
    stages: list[Stage] = field(default_factory=list)
    table: DocTable | None = None
    prior: dict[str, dict[str, Any]] = field(default_factory=dict)
    reuse: frozenset[str] = frozenset()

    def run(self, paper: Paper) -> Context:
        ctx = Context(paper=paper, graph=camo.empty_graph(paper), table=self.table,
                      prior=self.prior, reuse=self.reuse)
        for stage in self.stages:
            stage.run(ctx)
            ctx.log.append(stage.name)
        return ctx


def default_pipeline() -> Pipeline:
    return Pipeline(stages=[])


# --- stages -------------------------------------------------------------------

class Register:
    name = "register"

    def run(self, ctx: Context) -> None:
        if ctx.table is None:
            ctx.table = DocTable()
        ctx.doc_id = ctx.table.register_paper(ctx.paper.slug, ctx.paper.metadata)
        ctx.graph["source_document"]["document_id"] = ctx.doc_id
        ctx.graph["source_documents"][0]["document_id"] = ctx.doc_id


class Clean:
    name = "clean"

    def run(self, ctx: Context) -> None:
        ctx.cleaned = textclean.clean(ctx.paper.text)


class Cite:
    name = "cite"

    def run(self, ctx: Context) -> None:
        assert ctx.cleaned is not None and ctx.table is not None and ctx.doc_id
        refs = parse_references(ctx.cleaned.references_raw)
        ctx.citations = Citations(ctx.table, ctx.doc_id, refs)
        for sec in ctx.cleaned.sections:
            sec.paragraphs = [ctx.citations.replace(p)[0] for p in sec.paragraphs]
        ctx.info["references"] = len(refs)
        ctx.info["unresolved_citations"] = sorted(set(ctx.citations.unresolved))


class Segment:
    name = "segment"

    def run(self, ctx: Context) -> None:
        assert ctx.cleaned is not None and ctx.doc_id
        ctx.sentences = segment(ctx.doc_id, ctx.cleaned.sections)


Progress = Callable[[str, int, int], None]  # (stage name, batches done, batches total)


def batches(items: list, size: int) -> list[list]:
    return [items[i: i + size] for i in range(0, len(items), size)]


@dataclass
class LLMStage:
    """Shared machinery for per-sentence LLM stages.

    Sentences are sent `batch_size` at a time; `workers` batches run
    concurrently. A batch whose reply can't be parsed, or whose request times out
    or hits a server error, is retried once, then its sentences get
    `failed_result(error)` rather than a guess. Auth errors stop the run.
    Subclasses set `name`, `system`, `schema` and implement `select`, `prompt`,
    `parse`, `failed_result` and `succeeded`.
    """

    client: llm.ChatClient
    batch_size: int = 12
    workers: int = 4
    progress: Progress | None = None
    name: str = ""
    system: str = ""
    schema: dict[str, Any] | None = None

    def select(self, ctx: Context) -> list[Sentence]:
        return ctx.sentences

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        raise NotImplementedError

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def failed_result(self, error: str | None) -> dict[str, Any]:
        raise NotImplementedError

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        raise NotImplementedError

    def _call(self, prompt: str, n: int) -> list[dict[str, Any]]:
        error = None
        for _ in range(2):
            try:
                reply = self.client.complete(self.system, prompt, schema=self.schema)
                return self.parse(reply, n)
            except (ValueError, llm.LLMUnavailable) as exc:
                error = str(exc)
        return [self.failed_result(error) for _ in range(n)]

    def _reused(self, ctx: Context, sentence: Sentence) -> dict[str, Any] | None:
        if self.name not in ctx.reuse:
            return None
        old = ctx.prior.get(sentence.id)
        if old and old.get("text") == sentence.text and self.succeeded(old.get(self.name)):
            return old[self.name]
        return None

    def run(self, ctx: Context) -> None:
        todo, reused = [], 0
        for sentence in self.select(ctx):
            old = self._reused(ctx, sentence)
            if old is not None:
                sentence.annotations[self.name] = old
                reused += 1
            else:
                todo.append(sentence)
        groups = batches(todo, self.batch_size)
        prompts = [self.prompt(ctx, g) for g in groups]
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            for batch, results in zip(groups, pool.map(self._call, prompts, [len(g) for g in groups])):
                for sentence, result in zip(batch, results):
                    sentence.annotations[self.name] = result
                done += 1
                if self.progress:
                    self.progress(self.name, done, len(groups))
        ctx.info[self.name] = {"model": self.client.model, "sentence_batch_size": self.batch_size,
                               "batches": len(groups), "sentences": len(todo) + reused,
                               "reused": reused}


@dataclass
class DetectCausal(LLMStage):
    """LLM pass 1: does each sentence contain a causal claim? Verdict yes / maybe / no.

    "maybe" marks sentences where human annotators could reasonably disagree.
    Failed batches get ``verdict: null`` with the error.
    """

    name: str = "causal"
    system: str = llm.CAUSAL_SYSTEM
    schema: dict[str, Any] | None = field(default_factory=lambda: llm.CAUSAL_SCHEMA)

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        return llm.causal_prompt([s.text for s in batch])

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        return llm.parse_causal_reply(reply, n)

    def failed_result(self, error: str | None) -> dict[str, Any]:
        return {"verdict": None, "cues": [], "error": error}

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        return llm.verdict_of(result) is not None


@dataclass
class FilterClaims(LLMStage):
    """LLM pass 2 on the yes/maybe sentences: is the claim specific enough for the graph?

    Each judged sentence gets ``filter: {keep, reason, source, cause, effect}``;
    ``reason`` is null when kept, else vague_cause / vague_effect /
    about_the_study (files from earlier prompt versions may also hold no_claim).
    It never re-judges whether there is a claim: that is stage 1's call. The section title and the previous sentence go in
    as context. Failed batches get ``keep: null`` with the error.
    """

    name: str = "filter"
    system: str = llm.FILTER_SYSTEM
    schema: dict[str, Any] | None = field(default_factory=lambda: llm.FILTER_SCHEMA)
    source_stage: str = "causal"

    def select(self, ctx: Context) -> list[Sentence]:
        return [s for s in ctx.sentences
                if llm.verdict_of(s.annotations.get(self.source_stage)) in ("yes", "maybe")]

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        titles = {sec.number: sec.title for sec in (ctx.cleaned.sections if ctx.cleaned else [])}
        position = {s.id: i for i, s in enumerate(ctx.sentences)}
        items = []
        for s in batch:
            i = position[s.id]
            prev = ctx.sentences[i - 1] if i > 0 else None
            before = prev.text if prev is not None and prev.section == s.section else None
            items.append((titles.get(s.section, ""), before, s.text))
        return llm.filter_prompt(items)

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        return llm.parse_filter_reply(reply, n)

    def failed_result(self, error: str | None) -> dict[str, Any]:
        return {"keep": None, "reason": None, "source": None, "cause": "", "effect": "", "error": error}

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        return bool(result) and isinstance(result.get("keep"), bool)


def stderr_progress(label: str) -> Progress:
    def report(stage: str, done: int, total: int) -> None:
        print(f"\r  {label} {stage}: batch {done}/{total}", end="\n" if done == total else "",
              file=sys.stderr, flush=True)
    return report


def extraction_pipeline(
    table: DocTable, client: llm.ChatClient | None = None, *, sentence_batch_size: int = 12,
    workers: int = 4, progress: Progress | None = None,
    prior: dict[str, dict[str, Any]] | None = None, reuse: frozenset[str] = frozenset(),
) -> Pipeline:
    """Preprocessing + LLM stages. Without a client the LLM stages are skipped."""
    stages: list[Stage] = [Register(), Clean(), Cite(), Segment()]
    if client is not None:
        kw = dict(batch_size=sentence_batch_size, workers=workers, progress=progress)
        stages += [DetectCausal(client, **kw), FilterClaims(client, **kw)]
    return Pipeline(stages=stages, table=table, prior=prior or {}, reuse=reuse)
