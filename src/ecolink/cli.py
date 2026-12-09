"""Command-line interface: `ecolink run <paper>`, `ecolink graph <paper>`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

from ecolink import __version__, annotations, corpus, intermediate, llm, render
from ecolink.doctable import DocTable
from ecolink.pipeline import default_pipeline, extraction_pipeline, stderr_progress

FORMATS = ("yaml", "svg", "png", "html")
LLM_STAGES = ("causal", "filter")


def paper_dir(out: str | Path, slug: str) -> Path:
    """Per-paper output folder: <out>/<slug>/ (the shared doc table stays in <out>/)."""
    return Path(out) / slug


def cmd_graph(args: argparse.Namespace) -> int:
    try:
        paper = corpus.load(args.paper, Path(args.corpus))
    except corpus.PaperNotFound as exc:
        print(f"ecolink: {exc}", file=sys.stderr)
        return 2

    ctx = default_pipeline().run(paper)
    graph = ctx.graph

    out_dir = paper_dir(args.out, paper.slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / paper.slug
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        print(f"ecolink: unknown format(s) {', '.join(bad)}; choose from {', '.join(FORMATS)}", file=sys.stderr)
        return 2

    written: list[Path] = []
    if "yaml" in formats:
        p = base.with_suffix(".camo.yaml")
        p.write_text(yaml.safe_dump(graph, sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append(p)
    svg_path = base.with_suffix(".svg")
    if "svg" in formats or "png" in formats:
        svg_path.write_text(render.render_svg(graph, paper.title), encoding="utf-8")
        if "svg" in formats:
            written.append(svg_path)
    if "png" in formats:
        if render.png_available():
            p = base.with_suffix(".png")
            render.svg_to_png(svg_path, p)
            written.append(p)
        else:
            print("ecolink: skipping png (install librsvg or ImageMagick)", file=sys.stderr)
        if "svg" not in formats:
            svg_path.unlink()
    if "html" in formats:
        p = base.with_suffix(".html")
        comparison = annotations.compare(paper.slug, out_dir / f"{paper.slug}.claims.json", Path(args.annotations))
        p.write_text(render.render_html(graph, paper.title, comparison, slug=paper.slug), encoding="utf-8")
        written.append(p)

    n_nodes, n_edges = len(graph["nodes"]), len(graph["edges"])
    stages = ", ".join(ctx.log) or "none"
    print(f"{paper.slug}: {paper.title}")
    print(f"  pipeline stages: {stages}  ->  {n_nodes} nodes, {n_edges} edges")
    for p in written:
        print(f"  wrote {p}")

    if args.open and written:
        target = next((p for p in written if p.suffix == ".html"), written[-1])
        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        paper = corpus.load(args.paper, Path(args.corpus))
    except corpus.PaperNotFound as exc:
        print(f"ecolink: {exc}", file=sys.stderr)
        return 2

    client = None
    if not args.no_llm:
        try:
            client = llm.BrineClient.from_env(model=args.model, thinking=args.thinking)
        except llm.LLMError as exc:
            print(f"ecolink: {exc}", file=sys.stderr)
            return 2

    reuse = frozenset(x.strip() for x in (args.reuse or "").split(",") if x.strip())
    bad = sorted(reuse - set(LLM_STAGES))
    if bad:
        print(f"ecolink: unknown stage(s) for --reuse: {', '.join(bad)}; choose from {', '.join(LLM_STAGES)}",
              file=sys.stderr)
        return 2
    out_dir = paper_dir(args.out, paper.slug)
    claims_path = out_dir / f"{paper.slug}.claims.json"
    prior = {}
    if reuse and claims_path.is_file():
        prior = {x["id"]: x for x in json.loads(claims_path.read_text(encoding="utf-8")).get("sentences", [])}

    table_path = Path(args.doc_table) if args.doc_table else Path(args.out) / "docids.json"
    table = DocTable.load(table_path)
    table.register_corpus(corpus.load_index(Path(args.corpus)))
    pipe = extraction_pipeline(table, client, sentence_batch_size=args.sentence_batch_size,
                               workers=args.workers, progress=stderr_progress(paper.slug),
                               prior=prior, reuse=reuse)
    try:
        ctx = pipe.run(paper)
    except llm.LLMError as exc:
        print(f"\necolink: {exc}", file=sys.stderr)
        return 1
    table.save()

    out_dir.mkdir(parents=True, exist_ok=True)
    claims_path.write_text(json.dumps(intermediate.build(ctx), indent=1, ensure_ascii=False), encoding="utf-8")
    camo_path = out_dir / f"{paper.slug}.camo.yaml"
    camo_path.write_text(yaml.safe_dump(ctx.graph, sort_keys=False, allow_unicode=True), encoding="utf-8")

    sents = ctx.sentences
    print(f"{paper.slug} [{ctx.doc_id}]: {paper.title}")
    print(f"  pipeline stages: {', '.join(ctx.log)}")
    print(f"  {len(sents)} sentences, {sum(bool(s.citations) for s in sents)} with citations "
          f"({ctx.info.get('references', 0)} references, "
          f"{len(ctx.info.get('unresolved_citations', []))} unresolved citations)")
    if client is not None:
        verdicts = [llm.verdict_of(s.annotations.get("causal")) for s in sents]
        print(f"  causal: {verdicts.count('yes')} yes, {verdicts.count('maybe')} maybe, "
              f"{verdicts.count('no')} no, {verdicts.count(None)} failed{_reused(ctx, 'causal')}")
        judged = [s.annotations["filter"] for s in sents if "filter" in s.annotations]
        kept = [f for f in judged if f.get("keep") is True]
        rejected = Counter(f["reason"] for f in judged if f.get("keep") is False)
        sources = Counter(f.get("source") for f in kept)
        print(f"  filter: {len(kept)} kept, {sum(rejected.values())} rejected"
              + (f" ({', '.join(f'{k} {v}' for k, v in rejected.most_common())})" if rejected else "")
              + f", {sum(1 for f in judged if f.get('keep') is None)} failed{_reused(ctx, 'filter')}")
        print("  kept by source: " + ", ".join(f"{k} {sources.get(k, 0)}" for k in llm.SOURCES))
    print(f"  graph: {len(ctx.graph['nodes'])} nodes, {len(ctx.graph['edges'])} edges")
    for p in (claims_path, camo_path, table_path):
        print(f"  wrote {p}")
    return 0


def _reused(ctx, stage: str) -> str:
    n = ctx.info.get(stage, {}).get("reused", 0)
    return f" ({n} reused)" if n else ""


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ecolink", description=__doc__)
    parser.add_argument("--version", action="version", version=f"ecolink {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("graph", help="build a CAMO causal graph for a paper and render it")
    g.add_argument("paper", help="paper path, filename or slug, e.g. 2F76GVEE or corpus/2F76GVEE.md")
    g.add_argument("--corpus", default=str(corpus.DEFAULT_CORPUS), help="corpus directory (default: ./corpus)")
    g.add_argument("-o", "--out", default="out", help="output root; files go to <out>/<slug>/ (default: ./out)")
    g.add_argument(
        "-f", "--format", default="yaml,svg,png,html",
        help=f"comma-separated outputs from {{{','.join(FORMATS)}}} (default: all)",
    )
    g.add_argument("--open", action="store_true", help="open the result (HTML if produced) with xdg-open")
    g.add_argument("--annotations", default=str(annotations.DEFAULT_DIR),
                   help="reference annotations dir with gold/ and silver/ (default: ./annotations)")
    g.set_defaults(func=cmd_graph)

    r = sub.add_parser("run", help="run the extraction pipeline on a paper (no rendering)")
    r.add_argument("paper", help="paper path, filename or slug")
    r.add_argument("--corpus", default=str(corpus.DEFAULT_CORPUS), help="corpus directory (default: ./corpus)")
    r.add_argument("-o", "--out", default="out",
                   help="output root; files go to <out>/<slug>/, the doc table to <out>/docids.json "
                        "(default: ./out)")
    r.add_argument("--sentence-batch-size", type=positive_int, default=12,
                   help="sentences per LLM request (default: 12)")
    r.add_argument("--workers", type=positive_int, default=4, help="concurrent LLM requests (default: 4)")
    r.add_argument("--model", default=None,
                   help=f"model name on Brine (default: $BRINE_MODEL or {llm.DEFAULT_MODEL})")
    r.add_argument("--thinking", action="store_true", help="let Qwen3 think before answering (slower)")
    r.add_argument("--doc-table", default=None, help="document-ID table (default: <out>/docids.json)")
    r.add_argument("--no-llm", action="store_true", help="preprocessing only: skip the LLM stages")
    r.add_argument("--reuse", default="", metavar="STAGES",
                   help=f"comma-separated LLM stages ({','.join(LLM_STAGES)}) whose results are taken from "
                        "the existing claims file instead of re-run, e.g. --reuse causal to re-run only the "
                        "filter. Sentences whose text changed, or that failed before, are re-run.")
    r.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
