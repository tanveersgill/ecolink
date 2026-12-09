ecolink
=======

Turns restoration-ecology papers in ./corpus into causal knowledge graphs in
the CAMO format (Causal Mosaic schema, ../causalmosaic/causalmosaic.yaml).

Setup:   uv sync
Usage:   uv run ecolink run <paper>      extraction pipeline -> claims + CAMO graph
         uv run ecolink graph <paper>    render a graph (yaml/svg/png/html)

<paper> can be a slug (2F76GVEE), a filename (2F76GVEE.md) or a path
(corpus/2F76GVEE.md). Both `run` and `graph` write into a folder named after
the paper, ./out/<slug>/ (change the root with -o); `graph` writes:

  <slug>.camo.yaml   the CAMO CausalGraph
  <slug>.svg         causal diagram (browser or image viewer)
  <slug>.png         raster of the same (needs rsvg-convert or ImageMagick)
  <slug>.html        diagram + node/edge tables + raw YAML

Pick outputs with -f, e.g. `-f svg,html`. Add --open to open the result.

The HTML has a sidebar with a GOLD (human) or SILVER (machine) badge and
counts from the last `ecolink run`:
  claims found              reference findings whose sentence got "yes" and was
                            kept by the filter (out of the total)
  potential claims found    the same for "maybe" (annotators could go either way)
  possible false positives  kept "yes" sentences from this study that match no
                            reference finding
  claims from other work    kept, but from cited work or background (not scored)
  filtered out              yes/maybe sentences the filter dropped, with reasons;
                            flags any that match a reference finding
  missed                    reference findings not found, and at which stage
Without a reference it shows the plain counts. References live in annotations/gold/<slug>.yaml and
annotations/silver/<slug>.yaml (gold wins; see annotations/README.md). Run
`ecolink run <paper>` into the same -o directory first, so the sidebar can
read <slug>.claims.json.

ecolink run
  Needs BRINE_API_KEY (environment or .env); BRINE_URL defaults to
  https://brine.sharcnet.ca (BRINE_URI also accepted). Any OpenAI-compatible
  endpoint works the same way. Brine serves Qwen3.8-27B (default) and
  DeepSeek-V4-Flash-0731. Replies are schema-constrained JSON, as in
  ../ecoweaver/pipeline/camo_pipeline/llm.py. Options:
    --sentence-batch-size N   sentences per LLM request (default 12)
    --workers N               concurrent LLM requests (default 4)
    --model NAME              Brine model (default $BRINE_MODEL or Qwen3.8-27B)
    --doc-table PATH          document-ID table (default <out>/docids.json)
    --no-llm                  preprocessing only
    --reuse STAGES            take these LLM stages (causal,filter) from the
                              existing claims file instead of re-running them,
                              e.g. --reuse causal to re-run only the filter
  Writes out/<slug>/<slug>.claims.json (intermediate: every sentence with its
  ID, citations and LLM verdicts), out/<slug>/<slug>.camo.yaml, and updates the
  shared document-ID table.

  Stages: register (doc ID) -> clean (markdown -> prose sections, split off
  references) -> cite (in-text citations -> doc:<id>) -> segment (sentence
  IDs <doc-id>-<section>-<sentence>; section = heading number in file order,
  0 = before the first heading) -> causal (LLM pass 1, every sentence: does it
  contain a causal claim? yes / maybe / no, where maybe = annotators could go
  either way) -> filter (LLM pass 2, yes/maybe sentences only, with the section
  title and previous sentence as context: keep the claim if both ends name an
  identifiable thing (taxon, variable, process, intervention), else reject as
  vague_cause / vague_effect / about_the_study; it never re-judges whether
  there is a claim; label the source this_study /
  cited_work / background; name the cause and effect). Claim extraction and the
  CAMO projection are TODO.

  Document IDs: 10 hex chars of sha1 of the first match key. The table maps
  every key (doi:..., t:<surname>|<year>|<title words>, raw:..., slug:...) to
  an ID, so one work cited in differently formatted reference lists gets one
  ID. Corpus papers are registered from corpus/index.csv on every run.

Layout
  src/ecolink/corpus.py      find papers, read corpus/index.csv metadata
  src/ecolink/pipeline.py    paper -> CAMO graph; ordered list of stages
  src/ecolink/doctable.py    document-ID hash table
  src/ecolink/textclean.py   markdown -> prose sections
  src/ecolink/citations.py   reference-list parsing, in-text citation rewriting
  src/ecolink/segment.py     sentence splitting and IDs
  src/ecolink/llm.py         Brine client, prompts, reply parsing
  src/ecolink/intermediate.py  <slug>.claims.json format
  src/ecolink/camo.py        CAMO graph construction + vocab tables
  src/ecolink/render/        visualisation layer (layout, SVG, HTML, PNG)
  src/ecolink/cli.py         `ecolink` command

Status: no stage emits nodes or edges yet, so every graph is empty
(bibliographic metadata only). Add a stage by implementing `name` and
`run(ctx)` and appending it in `extraction_pipeline()`.

Tests: uv run pytest
