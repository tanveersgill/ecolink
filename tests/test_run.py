"""Tests for `ecolink run`: document table, cleaning, citations, sentence IDs, LLM stage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ecolink import annotations, cli, corpus, llm
from ecolink.citations import Citations, parse_reference, parse_references
from ecolink.doctable import DocTable, keys_for
from ecolink.pipeline import DetectCausal, extraction_pipeline
from ecolink.render import render_html
from ecolink.segment import Sentence, split_sentences
from ecolink.textclean import clean, inline_normalise

PAPER = """\
![](_page_0_Picture_1.jpeg)

# Peat Journal

Department of Geography, University of Somewhere, Canada

# **1. Introduction**

Ditch blocking raises the water table ([Smith](#page-8-0) et [al.,](#page-8-0) [2010;](#page-8-0) Jones and Lee, 2008a, b). Brown et al. (2012) found that a higher water table increased CH<sub>4</sub> flux. Rewetting is common (June 2011).
Sphagnum cover recovered within a decade of restoration (Ghost, 1999).

**Fig. 1.** Map of the study site. Gray squares show collars.

| a | b |
|---|---|

# 2. Methods

Fluxes were measured with closed chambers at 12 plots across the site and the

![](_page_2_Figure_2.jpeg)

**Fig. 2.** A figure caption that interrupts the sentence.

restored area, following e.g. standard methods described in Fig. 3 for spp. of moss.

$$GEP = a \\times b$$

## Acknowledgements

We thank everyone who helped with the field work this summer.

## References

- Smith, A.B., Doe, C., 2010. Water table response to ditch blocking in a cutover bog. J. Hydrol. 12, 1–10. [http://dx.doi.org/](dx.doi.org/10.1000/xyz1) [10.1000/xyz1.](dx.doi.org/10.1000/xyz1)
- Jones, D., Lee, E., 2008a. Peatland restoration outcomes in western Canada. Wetlands 3, 4–5.
- Jones, D., Lee, E., 2008b. Methane emissions from restored peatlands in Alberta. Wetlands 3, 6–7.
- Brown, F., Green, G., White, H., 2012. Water table controls methane flux from rewetted peat. Biogeosciences 9, 1–2.
"""


@pytest.fixture
def run_corpus(tmp_path: Path) -> Path:
    c = tmp_path / "corpus"
    c.mkdir()
    (c / "PEAT01.md").write_text(PAPER)
    (c / "index.csv").write_text(
        "slug,doi,title,authors,year,journal,word_count\r\n"
        'PEAT01,10.1/peat01,Blocking ditches in peat,"Doe, J.; Roe, K.",2020,Peat Journal,100\r\n'
        'BROWN12,10.2/brown,Water table controls methane flux from rewetted peat,"Brown, F.",2012,Biogeosciences,10\r\n'
    )
    return c


class FakeClient:
    """Says every sentence mentioning 'water table' or 'increased' is causal."""

    model = "fake"

    def __init__(self, bad_replies: int = 0) -> None:
        self.calls: list[int] = []
        self.filter_calls: list[int] = []
        self.filter_prompts: list[str] = []
        self.bad_replies = bad_replies

    def complete(self, system: str, user: str, schema=None) -> str:
        if system == llm.FILTER_SYSTEM:
            return self._filter(user)
        self.schema = schema
        lines = [ln for ln in user.splitlines()[1:] if ln.strip()]
        self.calls.append(len(lines))
        if self.bad_replies:
            self.bad_replies -= 1
            return "<think>hmm</think> not json"
        results = []
        for ln in lines:
            n, text = ln.split(". ", 1)
            verdict = ("yes" if "water table" in text or "increased" in text
                       else "maybe" if "Sphagnum" in text else "no")
            results.append({"n": int(n), "verdict": verdict, "cues": ["raises"] if verdict != "no" else []})
        return "<think>ok</think>```json\n" + json.dumps({"results": results}) + "\n```"

    def _filter(self, user: str) -> str:
        """Keeps water-table sentences (cited_work when 'found that'), rejects the rest as vague."""
        texts = [ln.split(": ", 1)[1] for ln in user.splitlines() if ln.startswith("Sentence: ")]
        self.filter_calls.append(len(texts))
        self.filter_prompts.append(user)
        results = []
        for n, text in enumerate(texts, 1):
            keep = "water table" in text
            results.append({"n": n, "decision": "keep" if keep else "vague_effect",
                            "source": "cited_work" if "found that" in text else "this_study",
                            "cause": "ditch blocking" if keep else "restoration", "effect": "water table depth"})
        return json.dumps({"results": results})


# --- document table ----------------------------------------------------------

def test_doctable_aliases_and_persistence(tmp_path):
    t = DocTable()
    a = t.resolve(keys_for(doi="10.1/ABC.", surname="Smith", year="2010", title="Water table response to x"),
                  {"title": "Water table response to x"})
    # same work cited elsewhere without a DOI, different formatting -> same ID
    b = t.resolve(keys_for(surname="Smith", year="2010a", title="Water-table response to X!"), {})
    c = t.resolve(keys_for(doi="10.1/abc"), {})
    assert a == b == c and len(a) == 10
    assert t.resolve(keys_for(surname="Smith", year="2011", title="Water table response to x"), {}) != a
    t.save(tmp_path / "d.json")
    t2 = DocTable.load(tmp_path / "d.json")
    assert t2.lookup(keys_for(doi="10.1/abc")) == a and t2.docs == t.docs


def test_corpus_paper_ids_are_stable(run_corpus):
    index = corpus.load_index(run_corpus)
    first, second = DocTable(), DocTable()
    first.register_corpus(index)
    second.register_corpus(index)
    assert first.keys == second.keys
    assert first.lookup(["slug:PEAT01"]) == first.lookup(["doi:10.1/peat01"])


# --- cleaning ----------------------------------------------------------------

def test_inline_normalise():
    assert inline_normalise("[\\(Waddington](#page-8-0) et [al.,](#page-8-0) [2002\\).](#page-8-0)") \
        == "(Waddington et al., 2002)."
    assert inline_normalise("CO<sub>2</sub> in m<sup>2</sup> and *Sphagnum*") == "CO2 in m^2 and Sphagnum"
    assert inline_normalise("$394.68 \\, \\mathrm{mg} \\, \\mathrm{m^{-2}}$ and $60\\,\\mathrm{cm}\\times60$") \
        == "394.68 mg m^-2 and 60 cm×60"


def test_clean_keeps_prose_only():
    doc = clean(PAPER)
    titles = [s.title for s in doc.sections]
    assert titles == ["", "Peat Journal", "1. Introduction", "2. Methods", "Acknowledgements"]
    assert [s.number for s in doc.sections] == [0, 1, 2, 3, 4]
    text = " ".join(p for s in doc.sections for p in s.paragraphs)
    for junk in ("jpeg", "Map of the study site", "|", "GEP", "Department of", "We thank"):
        assert junk not in text
    methods = doc.sections[3].paragraphs
    assert len(methods) == 1 and "across the site and the restored area" in methods[0]  # rejoined
    assert "Smith, A.B." in doc.references_raw


def test_sentence_split_across_table_footnote_is_rejoined():
    md = ("# Discussion\n\nTransplanting at 9 ramets would generally be cost and labor\n\n"
          "Table 3. Mean density of seedlings by treatment.\n\n"
          "Within each row, data followed by the same letter are not significantly different.\n\n"
          "effective on a local scale of a few hundred meters at most. Ramets may be rescued locally.\n\n"
          "A separate full paragraph that ends properly and is long enough to count as prose.\n")
    paras = clean(md).sections[1].paragraphs
    assert paras[0].startswith("Transplanting at 9 ramets would generally be cost and labor effective on")
    assert not any("same letter" in p for p in paras) and len(paras) == 2


def test_early_reference_heading_is_not_the_bibliography():
    md = "## REFERENCES\n\nLinked references are available on JSTOR.\n\n# Intro\n\n" + \
         "Grazing reduced the cover of native grasses at every site. " * 30 + \
         "\n\n# Literature Cited\n\n- Smith, A., 2001. A title of the paper. J. 1, 2.\n"
    doc = clean(md)
    assert doc.sections[-1].title == "Intro" and doc.sections[-1].paragraphs
    assert doc.references_raw.strip().startswith("- Smith")


# --- references and citations ---------------------------------------------------

@pytest.mark.parametrize("entry,surname,year,title,number", [
    ("- Bauer, I.E., Gignac, L.D., Vitt, D.H., 2003. [Development](http://refhub.elsevier.com/S0925-8574(13)00513-2/sbref0010) "
     "[of](http://x) [a](http://x) [peatland](http://x) [complex.](http://x) [Can.](http://x) J. Bot. 81, 833–847.",
     "Bauer", "2003", "Development of a peatland complex", None),
    ("- Andrade, C. F., Jamieson, H. E., & Fortin, D. (2010). Biogeochemical redox cycling of arsenic. "
     "Applied Geochemistry.", "Andrade", "2010", "Biogeochemical redox cycling of arsenic", None),
    ("- **2.** Mcleod E, Chmura GL, Bouillon S, et al. A blueprint for blue carbon: toward an improved "
     "understanding of the role of vegetated habitats in sequestering CO2. Front Ecol Environ. 2011; 9: 552–560.",
     "Mcleod", "2011", "A blueprint for blue carbon: toward an improved understanding of the role of "
     "vegetated habitats in sequestering CO2", 2),
    ("- <span id=\"page-18-1\"></span>2. Moffat, K.; Lacey, J.; Zhang, A. The social licence to operate: A critical "
     "review. *Forestry* **2016**, *89*, 477–488. [\\[CrossRef\\]](http://dx.doi.org/10.1093/forestry/cpv044)",
     "Moffat", "2016", "The social licence to operate: A critical review", 2),
    ("- (1) Sumpter, J. P.; Jobling, S. The occurrence, causes and consequences of estrogens in the aquatic "
     "environment. *Environ. Toxicol. Chem.* **2013**, 32 (2), 249–251.",
     "Sumpter", "2013", "The occurrence, causes and consequences of estrogens in the aquatic environment", 1),
    ("- [587–606.](http://refhub) Waddington, J.M., Day, S.M., 2007. Methane emissions from a peatland "
     "following restoration. J. Geophys. Res. 112.", "Waddington", "2007",
     "Methane emissions from a peatland following restoration", None),
])
def test_parse_reference_styles(entry, surname, year, title, number):
    ref = parse_reference(entry)
    assert (ref.surname, ref.year, ref.title, ref.number) == (surname, year, title, number)


def test_parse_reference_doi_and_rejects_prose():
    ref = parse_reference("- Moffat, K. The licence. Forestry 2016, 89. [CrossRef](http://dx.doi.org/10.1093/forestry/cpv044)")
    assert ref.doi == "10.1093/forestry/cpv044"
    assert parse_reference("rigor. Relying on any one treatment is likely to produce results (2004).") is None
    assert parse_reference("We would like to thank the Trust for funding in 2009.") is None


def _citations(table=None, citing="self0000"):
    refs = parse_references(clean(PAPER).references_raw)
    return Citations(table or DocTable(), citing, refs)


def test_author_year_citations_replaced():
    c = _citations()
    smith, jones_a, jones_b, brown = c.ids
    text, ids = c.replace("Ditch blocking raises the water table (Smith et al., 2010; Jones and Lee, 2008a, b).")
    assert text == f"Ditch blocking raises the water table (doc:{smith}; doc:{jones_a}; doc:{jones_b})."
    assert ids == [smith, jones_a, jones_b]
    text, _ = c.replace("Brown et al. (2012) found that it rose.")
    assert text == f"Brown et al. (doc:{brown}) found that it rose."
    text, _ = c.replace("In Brown et al. (2012) it rose (e.g. Smith et al. 2010).")
    assert text == f"In Brown et al. (doc:{brown}) it rose (e.g. doc:{smith})."


def test_non_citations_untouched_and_unknown_citations_provisional():
    t = DocTable()
    c = _citations(t)
    assert c.replace("Sampled in summer (June 2011; n = 2010).")[0] == "Sampled in summer (June 2011; n = 2010)."
    text, ids = c.replace("Cover recovered (Ghost, 1999).")
    assert len(ids) == 1 and t.docs[ids[0]]["provisional"] and c.unresolved == ["Ghost 1999"]
    assert text == f"Cover recovered (doc:{ids[0]})."


def test_numeric_citations():
    raw = "\n".join(f"- **{i}.** Author{i} AB. A title number {i} here. Journal. 20{10 + i}; 1: 2." for i in range(1, 8))
    c = Citations(DocTable(), "self", parse_references(raw))
    text, ids = c.replace("Blue carbon is stored [2, 4–6] but see [99].")
    assert ids == [c.ids[1], c.ids[3], c.ids[4], c.ids[5]] and text.endswith("but see [99].")


def test_same_work_cited_by_two_papers_gets_one_id(run_corpus):
    t = DocTable()
    t.register_corpus(corpus.load_index(run_corpus))
    brown_corpus = t.lookup(["slug:BROWN12"])
    a = _citations(t, "paper_a")
    other = Citations(t, "paper_b", parse_references(
        "- Brown F, Green G, White H. Water table controls methane flux from rewetted peat. Biogeosciences. 2012;9:1."))
    assert a.ids[3] == other.ids[0] == brown_corpus
    assert t.docs[brown_corpus]["cited_by"] == ["paper_a", "paper_b"]


# --- sentences -------------------------------------------------------------------

def test_split_sentences_respects_abbreviations():
    para = ("Smith et al. (doc:abc) found that e.g. Sphagnum spp. grew at ca. 5.5 cm in Fig. 2. "
            "S. fuscum was dominant in the U.S.A. sites. Rewetting raised the water table! Was it 12 cm?")
    assert split_sentences(para) == [
        "Smith et al. (doc:abc) found that e.g. Sphagnum spp. grew at ca. 5.5 cm in Fig. 2.",
        "S. fuscum was dominant in the U.S.A. sites.",
        "Rewetting raised the water table!",
        "Was it 12 cm?",
    ]
    assert split_sentences("Data in lat. 49° N; long. 55° W. Then it rained on the plots.") == \
        ["Data in lat. 49° N; long. 55° W.", "Then it rained on the plots."]


def test_ends_with_citation():
    s = Sentence("d-1-1", "d", 1, 1, "", None, "Fluxes rose (doc:0123456789).")
    assert s.ends_with_citation
    assert not Sentence("d-1-2", "d", 1, 2, "", None, "X (doc:0123456789) rose.").ends_with_citation


def test_preprocessing_assigns_sentence_ids(run_corpus):
    t = DocTable()
    t.register_corpus(corpus.load_index(run_corpus))
    ctx = extraction_pipeline(t).run(corpus.load("PEAT01", run_corpus))
    assert ctx.log == ["register", "clean", "cite", "segment"]
    ids = [s.id for s in ctx.sentences]
    d = ctx.doc_id
    assert ids == [f"{d}-2-1", f"{d}-2-2", f"{d}-2-3", f"{d}-2-4", f"{d}-3-1"]
    assert ctx.graph["source_document"]["document_id"] == d
    brown = ctx.sentences[1]
    assert brown.citations == [t.lookup(["slug:BROWN12"])]  # cites a corpus paper
    assert "CH4" in brown.text


# --- LLM stage ---------------------------------------------------------------------

def test_parse_causal_reply():
    reply = ('<think>x</think>{"results": [{"n": 3, "verdict": "No", "cues": ["x"]}, '
             '{"n": 2, "verdict": "maybe", "cues": ["coincided"]}, {"n": 1, "verdict": "yes", "cues": ["drives"]}]}')
    assert llm.parse_causal_reply(reply, 3) == [
        {"verdict": "yes", "cues": ["drives"]}, {"verdict": "maybe", "cues": ["coincided"]},
        {"verdict": "no", "cues": []},
    ]
    old_style = '[{"n": 1, "causal": true, "cue": "drives"}, {"n": 2, "causal": "false"}]'  # boolean shape
    assert llm.parse_causal_reply(old_style, 2) == [{"verdict": "yes", "cues": ["drives"]},
                                                    {"verdict": "no", "cues": []}]
    with pytest.raises(ValueError, match="missing sentences \\[1\\]"):
        llm.parse_causal_reply('[{"n": 1, "verdict": "perhaps"}]', 1)  # unknown verdict = missing
    with pytest.raises(ValueError, match="missing sentences \\[2\\]"):
        llm.parse_causal_reply('[{"n": 1, "causal": true}]', 2)


def _sentences(n):
    return [Sentence(f"d-1-{i}", "d", 1, i, "", None, f"Sentence {i} about the water table.") for i in range(1, n + 1)]


@pytest.mark.parametrize("batch_size,expected", [(12, [12, 12, 6]), (5, [5] * 6), (40, [30])])
def test_detect_causal_batches(batch_size, expected, run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.sentences = _sentences(30)
    DetectCausal(client, batch_size=batch_size, workers=3).run(ctx)
    assert sorted(client.calls, reverse=True) == expected
    assert all(s.annotations["causal"] == {"verdict": "yes", "cues": ["raises"]} for s in ctx.sentences)
    assert ctx.info["causal"]["sentence_batch_size"] == batch_size


class _Recorder:
    def __init__(self):
        self.kwargs = None
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        from types import SimpleNamespace as NS
        self.kwargs = kwargs
        return NS(choices=[NS(message=NS(content='{"results": []}'))])


@pytest.mark.parametrize("model,thinking_kw", [("Qwen3.8-27B", True), ("DeepSeek-V4-Flash-0731", False)])
def test_brine_request_shape(model, thinking_kw):
    client = llm.BrineClient("https://brine.example", "k", model=model)
    rec = client._client = _Recorder()
    client.complete("sys", "user", schema=llm.CAUSAL_SCHEMA)
    rf = rec.kwargs["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] is llm.CAUSAL_SCHEMA
    assert ("extra_body" in rec.kwargs) is thinking_kw


def test_from_env_defaults_to_brine(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for v in ("BRINE_URL", "BRINE_URI", "BRINE_MODEL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("BRINE_API_KEY", "k")
    c = llm.BrineClient.from_env()
    assert c.base_url == llm.DEFAULT_URL and c.model == "Qwen3.8-27B"
    monkeypatch.setenv("BRINE_URI", "https://api.regolo.ai/v1")
    assert llm.BrineClient.from_env().base_url == "https://api.regolo.ai/v1"


def test_detect_causal_sends_schema(run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    DetectCausal(client).run(ctx)
    assert client.schema is llm.CAUSAL_SCHEMA


class FlakyClient(FakeClient):
    """Times out on the first `fail` calls."""

    def __init__(self, fail: int) -> None:
        super().__init__()
        self.fail = fail

    def complete(self, system, user, schema=None):
        if self.fail:
            self.fail -= 1
            raise llm.LLMUnavailable("APITimeoutError: Request timed out.")
        return super().complete(system, user, schema)


def test_detect_causal_survives_timeouts(run_corpus):
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.sentences = _sentences(3)
    DetectCausal(FlakyClient(fail=1), batch_size=12).run(ctx)  # one timeout: retried
    assert ctx.sentences[0].annotations["causal"]["verdict"] == "yes"
    DetectCausal(FlakyClient(fail=2), batch_size=12).run(ctx)  # two: batch failed, run continues
    assert ctx.sentences[0].annotations["causal"]["verdict"] is None
    assert "timed out" in ctx.sentences[0].annotations["causal"]["error"]


def test_auth_errors_still_stop_the_run(run_corpus):
    class Denied(FakeClient):
        def complete(self, system, user, schema=None):
            raise llm.LLMError("Brine rejected the request")

    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    with pytest.raises(llm.LLMError):
        DetectCausal(Denied()).run(ctx)


def test_parse_filter_reply():
    reply = ('{"results": [{"n": 2, "decision": "vague_effect", "source": "background", "cause": "fire", '
             '"effect": "ecological problems"}, {"n": 1, "decision": "KEEP", "source": "this_study", '
             '"cause": " burning frequency ", "effect": "forb cover"}]}')
    assert llm.parse_filter_reply(reply, 2) == [
        {"keep": True, "reason": None, "source": "this_study", "cause": "burning frequency", "effect": "forb cover"},
        {"keep": False, "reason": "vague_effect", "source": "background", "cause": "fire",
         "effect": "ecological problems"},
    ]
    with pytest.raises(ValueError, match="missing sentences \\[1\\]"):
        llm.parse_filter_reply('{"results": [{"n": 1, "decision": "dunno", "source": "x"}]}', 1)


def test_filter_prompt_gives_section_and_previous_sentence(run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable(), client).run(corpus.load("PEAT01", run_corpus))
    prompt = client.filter_prompts[0]
    assert "Section: 1. Introduction" in prompt
    assert "Before: (start of section)\nSentence: Ditch blocking raises" in prompt
    assert "Before: Rewetting is common" in prompt  # context is the previous sentence, even a "no" one
    assert ctx.log[-1] == "filter"


def test_filter_failure_keeps_the_sentence(run_corpus):
    class BrokenFilter(FakeClient):
        def _filter(self, user):
            return "not json"

    ctx = extraction_pipeline(DocTable(), BrokenFilter()).run(corpus.load("PEAT01", run_corpus))
    f = ctx.sentences[0].annotations["filter"]
    assert f["keep"] is None and "JSON" in f["error"]
    assert annotations.kept({"filter": f})  # a failed filter doesn't drop the claim


def test_detect_causal_retries_then_gives_up(run_corpus):
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.sentences = _sentences(3)
    DetectCausal(FakeClient(bad_replies=1), batch_size=12).run(ctx)  # one bad reply: retried
    assert ctx.sentences[0].annotations["causal"]["verdict"] == "yes"
    DetectCausal(FakeClient(bad_replies=2), batch_size=12).run(ctx)  # two: marked failed
    assert ctx.sentences[0].annotations["causal"]["verdict"] is None
    assert "no JSON" in ctx.sentences[0].annotations["causal"]["error"]


# --- CLI -----------------------------------------------------------------------------

def test_cli_run(run_corpus, tmp_path, monkeypatch, capsys):
    client = FakeClient()
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: client))
    out = tmp_path / "out"
    rc = cli.main(["run", str(run_corpus / "PEAT01.md"), "--corpus", str(run_corpus), "-o", str(out),
                   "--sentence-batch-size", "2"])
    assert rc == 0
    assert {p.name for p in out.iterdir()} == {"PEAT01", "docids.json"}  # doc table is shared
    assert {p.name for p in (out / "PEAT01").iterdir()} == {"PEAT01.claims.json", "PEAT01.camo.yaml"}
    assert client.calls == [2, 2, 1]
    assert client.filter_calls == [2, 1]  # only the 3 yes/maybe sentences go to the filter
    claims = json.loads((out / "PEAT01" / "PEAT01.claims.json").read_text())
    assert claims["format"] == "ecolink-claims" and claims["claims"] == []
    assert claims["pipeline"]["causal"] == {"model": "fake", "sentence_batch_size": 2, "batches": 3,
                                            "sentences": 5, "reused": 0}
    assert claims["pipeline"]["filter"]["sentences"] == 3
    s1 = claims["sentences"][0]
    assert s1["causal"]["verdict"] == "yes" and s1["ends_with_citation"] and len(s1["citations"]) == 3
    assert s1["filter"] == {"keep": True, "reason": None, "source": "this_study",
                            "cause": "ditch blocking", "effect": "water table depth"}
    assert "filter" not in claims["sentences"][2]  # stage 1 said no: never filtered
    graph = yaml.safe_load((out / "PEAT01" / "PEAT01.camo.yaml").read_text())
    assert graph["source_document"]["document_id"] == claims["document"]["doc_id"]
    assert graph["nodes"] == [] and graph["edges"] == []
    printed = capsys.readouterr().out
    assert "causal: 2 yes, 1 maybe, 2 no, 0 failed" in printed
    assert "filter: 2 kept, 1 rejected (vague_effect 1), 0 failed" in printed
    assert "kept by source: this_study 1, cited_work 1, background 0" in printed

    # --reuse causal: stage 1 comes from the file, only the filter calls the model again
    client.calls.clear(), client.filter_calls.clear()
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "causal"]) == 0
    assert client.calls == [] and client.filter_calls == [3]
    assert "causal: 2 yes, 1 maybe, 2 no, 0 failed (5 reused)" in capsys.readouterr().out
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "causal,filter"]) == 0
    assert client.calls == [] and client.filter_calls == [3]  # nothing new
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "nope"]) == 2

    # a second run reuses the saved table: same IDs
    cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--no-llm"])
    again = json.loads((out / "PEAT01" / "PEAT01.claims.json").read_text())
    assert [s["id"] for s in again["sentences"]] == [s["id"] for s in claims["sentences"]]
    assert "causal" not in again["sentences"][0]


def test_cli_run_needs_credentials(run_corpus, tmp_path, monkeypatch):
    monkeypatch.delenv("BRINE_URI", raising=False)
    monkeypatch.delenv("BRINE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(tmp_path / "o")]) == 2


def test_cli_rejects_bad_batch_size(run_corpus):
    with pytest.raises(SystemExit):
        cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "--sentence-batch-size", "0"])


# --- reference annotations / HTML sidebar ----------------------------------------------

GOLD = """\
format: interstitial-camo-graphs/1
graphs:
- finding_id: f1
  sentence: Blocking ditches raised the water table in the peat.
  graph: {}
- finding_id: f2
  sentence: Brown et al. found that higher water table increased methane flux.
  graph: {}
- finding_id: f3
  sentence: Seed rain of orchids from distant meadows was unrelated to anything here.
  graph: {}
"""


def _claims(tmp_path, verdicts=True):
    sents = [
        # d-2-1 uses the pre-verdict boolean shape: still read as "yes"
        {"id": "d-2-1", "text": "Ditch blocking raises the water table (doc:1).", "causal": {"causal": True}},
        {"id": "d-2-2", "text": "Brown et al. (doc:2) found that a higher water table increased CH4 flux.",
         "causal": {"verdict": "maybe", "cues": []}},
        {"id": "d-3-1", "text": "Fluxes were measured with closed chambers.", "causal": {"verdict": "no", "cues": []}},
    ]
    if not verdicts:
        for x in sents:
            del x["causal"]
    p = tmp_path / "X.claims.json"
    p.write_text(json.dumps({"sentences": sents}))
    return p


def test_false_positives_are_unmatched_yes_sentences(tmp_path):
    root = tmp_path / "annotations"
    (root / "gold").mkdir(parents=True)
    (root / "gold" / "X.yaml").write_text(yaml.safe_dump({"graphs": [
        {"finding_id": "f1", "sentence": "Ditch blocking raised the water table."}]}))
    claims = tmp_path / "X.claims.json"
    claims.write_text(json.dumps({
        "sections": [{"number": 2, "title": "Results"}, {"number": 3, "title": "Introduction"}],
        "sentences": [
            {"id": "d-2-1", "section": 2, "text": "Ditch blocking raises the water table.",
             "causal": {"verdict": "yes", "cues": []}},
            {"id": "d-3-1", "section": 3, "text": "Grazing reduces shrub cover (doc:1).",
             "causal": {"verdict": "yes", "cues": []}},
            {"id": "d-3-2", "section": 3, "text": "Peat was sampled in June.", "causal": {"verdict": "no", "cues": []}},
        ]}))
    comp = annotations.compare("X", claims, root)
    assert [x["id"] for x in comp.unmatched_yes] == ["d-3-1"]
    html = render_html({"nodes": [], "edges": []}, comparison=comp, slug="X")
    assert "Possible false positives" in html and '1 <span class="of">/ 2' in html
    assert "By section: Introduction 1" in html
    fp_group = html.split("Possible false positives (")[1].split("</details>")[0]
    assert 'title="d-3-1"' in fp_group and 'title="d-2-1"' not in fp_group


def test_page_with_filter_stage(tmp_path):
    root = tmp_path / "annotations"
    (root / "gold").mkdir(parents=True)
    (root / "gold" / "X.yaml").write_text(yaml.safe_dump({"graphs": [
        {"finding_id": "f1", "sentence": "Ditch blocking raised the water table."},
        {"finding_id": "f2", "sentence": "Rewetting improved peatland condition overall."}]}))

    def sent(i, text, verdict, keep=True, source="this_study", reason=None):
        return {"id": f"d-2-{i}", "section": 2, "text": text, "causal": {"verdict": verdict, "cues": []},
                "filter": {"keep": keep, "reason": reason, "source": source, "cause": "c", "effect": "e"}}

    claims = tmp_path / "X.claims.json"
    claims.write_text(json.dumps({"sections": [{"number": 2, "title": "Results"}], "sentences": [
        sent(1, "Ditch blocking raises the water table.", "yes"),
        sent(2, "Rewetting improved peatland condition overall.", "yes", keep=False, reason="vague_effect"),
        sent(3, "Grazing reduces shrub cover (doc:1).", "yes", source="cited_work"),
        sent(4, "Mowing increased forb seedling density.", "yes"),
        sent(5, "Sphagnum cover may track hummock height.", "maybe"),
        {"id": "d-2-6", "section": 2, "text": "Plots were 1 m2.", "causal": {"verdict": "no", "cues": []}},
    ]}))
    comp = annotations.compare("X", claims, root)
    assert comp.filter_available and (comp.found, comp.total) == (1, 2)
    m = {x.finding.id: x for x in comp.matches}
    assert m["f2"].rejected and not m["f2"].found  # lost at the filter, not at stage 1
    assert [x["id"] for x in comp.unmatched_yes] == ["d-2-4"]  # cited work is not a false positive
    assert [x["id"] for x in comp.other_work] == ["d-2-3"]
    assert [x["id"] for x in comp.rejected] == ["d-2-2"]
    assert annotations.own_yes_count(comp) == 2  # 4 yes - 1 cited - 1 rejected
    assert comp.filter_counts == {"kept": 4, "failed": 0, "vague_effect": 1}

    html = render_html({"nodes": [], "edges": []}, comparison=comp, slug="X")
    assert '<div class="split">' in html and 'class="pane graph-pane"' in html and 'class="pane stages-pane"' in html
    assert "Possible false positives" in html and '1 <span class="of">/ 2' in html
    stage2 = html.split("Stage 2 · filter")[1]
    assert "4 kept, 1 rejected" in stage2 and "Kept · cited work (1)" in stage2
    assert "Rejected · vague effect (1)" in stage2 and "1 rejected sentence(s) match a reference finding" in stage2
    assert "c &rarr; e" in stage2
    assert "lost at the filter (vague effect)" in html  # the missed list says where f2 was lost


def test_compare_with_gold(tmp_path):
    (tmp_path / "ann" / "gold").mkdir(parents=True)
    (tmp_path / "ann" / "gold" / "X.yaml").write_text(GOLD)
    comp = annotations.compare("X", _claims(tmp_path), tmp_path / "ann")
    assert (comp.kind, comp.found, comp.potential, comp.total) == ("gold", 1, 1, 3)
    m = {x.finding.id: x for x in comp.matches}
    assert m["f1"].sentence_id == "d-2-1" and m["f1"].found
    assert m["f2"].sentence_id == "d-2-2" and m["f2"].potential and not m["f2"].found
    assert m["f3"].sentence_id is None and not m["f3"].potential  # nothing similar enough
    assert comp.verdict_counts == {"sentences": 3, "yes": 1, "maybe": 1, "no": 1, "failed": 0}

    html = render_html({"nodes": [], "edges": [], "source_document": {"title": "t"}}, comparison=comp, slug="X")
    assert 'class="badge gold">GOLD' in html and "Missed (1)" in html
    found_at, potential_at = html.index("<h3>Claims found"), html.index("Potential claims found")
    assert found_at < potential_at  # potential sits underneath
    assert html.count('1 <span class="of">/ 3') == 2  # 1/3 found, 1/3 potential
    stage1 = html.split("Stage 1 · causal")[1]
    assert "1 yes, 1 maybe, 1 no" in stage1
    maybe_group = stage1.split("Maybe (1)")[1].split("</details>")[0]
    assert '<span class="chip ref">f2</span>' in maybe_group  # finding tag follows the sentence
    assert comp.unmatched_yes == []  # the one yes sentence matches f1
    assert "Possible false positives" in html and '0 <span class="of">/ 1' in html


def test_gold_beats_silver_and_missing_states(tmp_path):
    root = tmp_path / "ann"
    for kind in ("gold", "silver"):
        (root / kind).mkdir(parents=True)
    (root / "silver" / "X.yaml").write_text(
        "edges:\n- id: e1\n  original_sentence: Blocking ditches raised the water table in the peat.\n")
    comp = annotations.compare("X", _claims(tmp_path), root)
    assert (comp.kind, comp.found, comp.total) == ("silver", 1, 1)
    (root / "gold" / "X.yaml").write_text(GOLD)
    assert annotations.compare("X", _claims(tmp_path), root).kind == "gold"

    no_run = annotations.compare("X", _claims(tmp_path, verdicts=False), root)
    assert not no_run.claims_available and no_run.total == 3
    html = render_html({"nodes": [], "edges": []}, comparison=no_run, slug="X")
    assert "ecolink run X" in html and "&ndash; <span" in html

    none = annotations.compare("Y", None, root)
    assert none.kind is None and "NO REFERENCE" in render_html({"nodes": [], "edges": []}, comparison=none)
    assert "Potential claims found" not in render_html({"nodes": [], "edges": []}, comparison=none)

    # no reference, but a run exists: plain counts, no "/ total"
    unref = annotations.compare("Y", _claims(tmp_path), root)
    html = render_html({"nodes": [], "edges": []}, comparison=unref, slug="Y")
    assert "NO REFERENCE" in html and 'class="of"' not in html and "chip ref" not in html
    assert "Stage 1 · causal" in html and "Maybe (1)" in html


def test_cli_graph_sidebar_uses_run_output(run_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: FakeClient()))
    ann = tmp_path / "ann"
    (ann / "gold").mkdir(parents=True)
    (ann / "gold" / "PEAT01.yaml").write_text(GOLD)
    out = tmp_path / "out"
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out)]) == 0
    assert cli.main(["graph", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "-f", "html",
                     "--annotations", str(ann)]) == 0
    html = (out / "PEAT01" / "PEAT01.html").read_text()
    assert 'class="badge gold"' in html and '2 <span class="of">/ 3' in html
