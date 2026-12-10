"""CAMO (Causal Mosaic schema) helpers.

Graphs are plain dicts keyed by CAMO slot names, so they serialise straight to
YAML that validates against ../causalmosaic/causalmosaic.yaml with
``linkml-validate -s causalmosaic.yaml <graph>.camo.yaml``.

The lookup tables below mirror enum annotations in the schema (version
``SCHEMA_VERSION``). tests/test_camo.py checks them against the schema file
when ../causalmosaic is present, so drift is caught rather than silent.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from ecolink import __version__
from ecolink.corpus import Paper

SCHEMA_VERSION = "0.10.0"

# CausalPredicateEnum -> `sign` annotation
PREDICATE_SIGN: dict[str, str] = {
    "causes": "positive",
    "contributes_to": "positive",
    "associated_with": "unspecified",
    "prevents": "negative",
    "enables": "positive",
    "disrupts": "negative",
    "regulates": "variable",
    "mediates": "pathway",
    "moderates": "modifier",
    "precedes": "temporal",
    "correlated_with": "unspecified",
}

# StateOrChangeQualifierEnum -> `rosetta_prefix` annotation
ROSETTA_PREFIX: dict[str, str] = {
    "increased": "increased",
    "decreased": "decreased",
    "present": "presence of",
    "absent": "absence of",
    "introduced": "introduction of",
    "removed": "removal of",
    "unchanged": "no change in",
    "occurred": "",
    "initiated": "initiation of",
    "terminated": "cessation of",
    "ongoing": "continuation of",
    "interrupted": "interrupted",
    "aborted": "aborted",
}

ENTITY_TYPES = (
    "environmental_variable",
    "composite_variable",
    "environmental_process",
    "management_intervention",
    "taxon",
)

DIRECTION_STATUSES = ("asserted", "uncertain", "bidirectional", "not_addressed")

# Enums the details stage fills (CAMO 0.10.0). The model picks from these lists; the
# builder only writes a value that is in them.
EVIDENCE_TYPES = (
    "randomized_experiment", "natural_experiment", "quasi_experiment", "observational_longitudinal",
    "observational_cross_sectional", "mechanistic_study", "structural_equation_model", "meta_analysis",
    "systematic_review", "modeling_simulation", "expert_judgment", "case_study", "theoretical",
    "indigenous_knowledge", "practitioner_experience",
)
PHILOSOPHICAL_ACCOUNTS = ("counterfactual", "probabilistic", "interventionist", "transmission", "mechanistic",
                          "regularity", "inus_component", "agency")
COMPARATOR_TYPES = ("untreated_control", "reference_undisturbed", "pre_treatment_baseline", "alternative_treatment",
                    "passive_management_arm", "spatial_or_temporal_control", "alternative_dose_level",
                    "not_reported", "not_applicable")
DOSE_LEVELS = ("absent", "low", "intermediate", "high", "very_high", "higher_than_comparator",
               "lower_than_comparator", "not_specified")
SIGNIFICANCE = ("significant", "not_significant", "marginal", "not_tested", "not_reported")
ANALYSIS_METHODS = ("anova", "manova", "mixed_model", "regression", "ordination", "multivariate_other",
                    "nonparametric", "bayesian", "descriptive_only", "not_reported")
SCOPES = ("assertional", "contingent", "prototypical", "universal", "unclear")

# EvidenceTypeEnum -> DirectionEvidenceEnum, for direction.evidence_for_direction
DIRECTION_EVIDENCE = {
    "randomized_experiment": "experimental", "quasi_experiment": "experimental",
    "mechanistic_study": "experimental", "natural_experiment": "natural_experiment",
    "structural_equation_model": "structural_model", "observational_longitudinal": "temporal_precedence",
    "theoretical": "theoretical", "modeling_simulation": "theoretical", "expert_judgment": "theoretical",
}

Graph = dict[str, Any]


def empty_graph(paper: Paper) -> Graph:
    """A CAMO CausalGraph for `paper` with metadata but no nodes or edges."""
    source_document: dict[str, Any] = {"document_id": paper.slug}
    meta = paper.metadata
    for key in ("doi", "title", "journal"):
        if meta.get(key):
            source_document[key] = meta[key]
    if meta.get("authors"):  # multivalued in CAMO; index.csv separates with ';'
        source_document["authors"] = [a.strip() for a in meta["authors"].split(";") if a.strip()]
    if (meta.get("year") or "").isdigit():
        source_document["year"] = int(meta["year"])

    return {
        "graph_id": f"ecolink:{paper.slug}",
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "ontology_framework": "ELMO + CAMO",
            "causal_mosaic_version": SCHEMA_VERSION,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_corpus": str(paper.path),
            "exporter_version": f"ecolink-{__version__}",
        },
        "source_document": source_document,
        "source_documents": [dict(source_document)],  # copy: avoids YAML anchors
        "nodes": [],
        "edges": [],
    }


# --- claims -> CAMO ----------------------------------------------------------

# Fallback for the required `philosophical_accounts` when a claim has no details (the details
# stage was off or its batch failed): a plain association or a null result rests on regularity;
# a causal claim on counterfactual dependence. Every edge that uses it says so in `annotation_notes`.
PLACEHOLDER_ACCOUNTS = {"associational": ["regularity"], "no_relationship": ["regularity"]}
DEFAULT_ACCOUNTS = ["counterfactual"]
PLACEHOLDER_NOTE = "philosophical_accounts is a placeholder (ecolink, no details for this claim)"

# Dose words in an extracted `amount` -> DoseLevelEnum, used when the details stage gave none.
_DOSE_WORDS = (("very high", "very_high"), ("intermediate", "intermediate"), ("moderate", "intermediate"),
               ("medium", "intermediate"), ("higher", "high"), ("high", "high"), ("heavy", "high"),
               ("lower", "low"), ("low", "low"), ("light", "low"))


def dose_level_from_words(amount: str | None) -> str | None:
    """'intermediate' -> intermediate, 'heavy grazing' -> high; None when no level word is used."""
    text = (amount or "").lower()
    for word, level in _DOSE_WORDS:
        if re.search(rf"\b{word}\b", text):
            return level
    return None


def _hash(*parts: Any, n: int = 4) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:n]


def _slug(text: str, n: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n] or "node"


def resolve(var: dict[str, Any], entities: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    """The variable with the ontology step's name and term (``entity``, ``term``).

    A variable whose entity was grounded to a species is a taxon.
    """
    info = (entities or {}).get(var["entity"]) or {}
    out = {**var, "entity": info.get("name") or var["entity"], "term": info.get("term")}
    if out["term"]:
        out["entity_type"] = "taxon"
    return out


def node_key(var: dict[str, Any]) -> tuple[str, str, str, str]:
    """Variables with the same entity (or term), attribute, change and type are one node."""
    return ((var.get("term") or var["entity"]).lower(), (var.get("attribute") or "").lower(),
            var.get("change") or "", var.get("entity_type") or "")


def make_node(var: dict[str, Any], doc_id: str) -> dict[str, Any]:
    """A CausalNode from a resolved variable. entity_term is the CURIE when the ontology
    step found one, else the entity text (a placeholder)."""
    name = " ".join(x for x in (var["entity"], var.get("attribute")) if x)
    change = var.get("change")
    node: dict[str, Any] = {
        "id": f"causal_mosaic:{_slug(' '.join(x for x in (name, change) if x))}_{_hash(doc_id, *node_key(var))}",
        "name": name,
    }
    if var.get("entity_type"):
        node["entity_type"] = var["entity_type"]
    node["entity_term"] = var.get("term") or var["entity"]
    if var.get("attribute"):
        node["measured_attribute"] = var["attribute"]
    if change:
        node["state_or_change_qualifier"] = change
    return node


NON_CAUSAL_PREDICATES = ("associated_with", "correlated_with", "precedes")


def consistent_strength(predicate: str, language: str) -> tuple[str, str, str | None]:
    """Apply the CausalEdge rules on predicate vs causal_language; conflicts go to the weaker claim.

    - associated_with / correlated_with / precedes only carry associational or no_relationship
    - causes never carries associational
    Returns (predicate, causal_language, note about the change or None).
    """
    if predicate in NON_CAUSAL_PREDICATES and language not in ("associational", "no_relationship"):
        return predicate, "associational", f"causal_language {language} -> associational ({predicate})"
    if predicate == "causes" and language == "associational":
        return "associated_with", language, "predicate causes -> associated_with (associational language)"
    return predicate, language, None


def _pick(value: Any, allowed: tuple[str, ...]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def detail_slots(claim: dict[str, Any], card: dict[str, Any] | None, mediator_id: str | None,
                 predicate: str, language: str) -> dict[str, Any]:
    """CAMO edge slots from a claim's details (details stage) and its extracted context fields.

    - direction: uncertain for hedged claims, else asserted; evidence_for_direction from the
      evidence type. Not written for plain associations or null results.
    - strength: significance and analysis method, when the sentence reports a test.
    - comparator: compared_to (extract) with its comparator_type (details).
    - dose_level: from details, else from level words in the claim's amount ("intermediate").
    - mediation: the mediator node and pathway (details).
    - scope (details); context_dependence: the claim's condition (extract).
    - evidential_basis: the claim's evidence type (details), else the study card's design;
      evidence_objects is mechanism when a mediator is named, else correlation.
    """
    d = claim.get("details") or {}
    slots: dict[str, Any] = {}
    evidence = _pick(d.get("evidence_type"), EVIDENCE_TYPES) or _pick((card or {}).get("study_design"),
                                                                      EVIDENCE_TYPES)
    if predicate not in ("associated_with", "correlated_with") and language != "no_relationship":
        direction = {"status": "uncertain" if language == "uncertain_causal" else "asserted"}
        if evidence in DIRECTION_EVIDENCE:
            direction["evidence_for_direction"] = DIRECTION_EVIDENCE[evidence]
        slots["direction"] = direction
    significance = _pick(d.get("significance"), SIGNIFICANCE)
    method = _pick(d.get("analysis_method"), ANALYSIS_METHODS)
    if significance or method:
        slots["strength"] = {"status": "explicitly_asserted",
                             **({"significance": significance} if significance else {}),
                             **({"analysis_method": method} if method else {})}
    ctype = _pick(d.get("comparator_type"), COMPARATOR_TYPES)
    compared_to = claim.get("compared_to")
    if compared_to or ctype not in (None, "not_reported", "not_applicable"):
        comparator = {"status": "explicitly_asserted" if compared_to else "implicitly_assumed",
                      "comparator_type": ctype or "not_reported"}
        if compared_to:
            comparator["comparator_description"] = compared_to
        slots["comparator"] = [comparator]
    level = _pick(d.get("dose_level"), DOSE_LEVELS)
    if level in (None, "not_specified"):
        level = dose_level_from_words(claim.get("amount"))
    if level:
        slots["dose_level"] = level
    if mediator_id:
        slots["mediation"] = {"status": "explicitly_asserted", "mediator_node_ids": [mediator_id]}
        if d.get("pathway"):
            slots["mediation"]["pathway_description"] = d["pathway"]
    scope = _pick(d.get("scope"), SCOPES)
    if scope:
        slots["scope"] = scope
    if claim.get("condition"):
        slots["context_dependence"] = {"status": "explicitly_asserted", "scope_conditions": [claim["condition"]]}
    if evidence:
        slots["evidential_basis"] = {"evidence_types": [evidence],
                                     "evidence_objects": ["mechanism" if mediator_id else "correlation"]}
    return slots


def build_graph(graph: Graph, claims: list[dict[str, Any]], annotator: str | None = None,
                entities: dict[str, dict[str, Any]] | None = None,
                card: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add nodes and edges for the this_study claims to `graph`; returns counts.

    Claims attributed to cited work or background (or without a source) stay in the
    claims file but not in the graph. Nodes are shared across claims within the paper;
    an edge is one claim, carrying its sentence. Repeats of the same arrow from the same
    sentence become one edge; claims that differ only in amount (one per dose level) stay
    separate edges. `entities` (from the ontology step) maps raw entity text
    to {name, term}; without it the raw text is used. A claim's ``details`` (details
    stage) and the paper's study `card` fill mechanism, evidence and the other slots
    (see `detail_slots`); a mediator becomes its own node.
    """
    doc_id = (graph.get("source_document") or {}).get("document_id", "")
    nodes: dict[tuple, dict[str, Any]] = {}
    edges: dict[tuple, dict[str, Any]] = {}
    skipped: dict[str, int] = {}
    for claim in claims:
        source = claim.get("source") or "unlabelled"
        if source != "this_study":
            skipped[source] = skipped.get(source, 0) + 1
            continue
        ends = []
        for var in (claim["cause"], claim["effect"]):
            var = resolve(var, entities)
            key = node_key(var)
            if key not in nodes:
                nodes[key] = make_node(var, doc_id)
            ends.append(nodes[key]["id"])
        subject, obj = ends
        key = (subject, claim["predicate"], obj, claim.get("negated", False), claim.get("sentence_id"))
        if claim.get("amount"):  # one edge per dose level; ids of amount-less edges stay as before
            key += (claim["amount"],)
        if key in edges:
            continue
        predicate, language, adjusted = consistent_strength(
            claim["predicate"], claim.get("causal_language") or "direct_causal")
        edge: dict[str, Any] = {
            "id": f"causal_mosaic:edge_{_hash(doc_id, *key, n=8)}",
            "subject": subject,
            "predicate": predicate,
            "object": obj,
        }
        if claim.get("negated"):
            edge["negated"] = True
        edge["causal_language"] = language
        edge["original_sentence"] = claim.get("sentence", "")
        details = claim.get("details") or {}
        accounts = [a for a in dict.fromkeys(details.get("accounts") or []) if a in PHILOSOPHICAL_ACCOUNTS]
        edge["philosophical_accounts"] = accounts or list(PLACEHOLDER_ACCOUNTS.get(language, DEFAULT_ACCOUNTS))
        mediator_id = None
        if isinstance(details.get("mediator"), str) and details["mediator"].strip():
            var = resolve({"entity": details["mediator"].strip(), "entity_type": "environmental_process",
                           "attribute": None, "change": details.get("mediator_change")}, entities)
            mkey = node_key(var)
            if mkey not in nodes:
                nodes[mkey] = make_node(var, doc_id)
            if nodes[mkey]["id"] not in (subject, obj):
                mediator_id = nodes[mkey]["id"]
        edge.update(detail_slots(claim, card, mediator_id, predicate, language))
        if annotator:
            edge["annotator"] = f"ecolink/{annotator}"
        notes = [] if accounts else [PLACEHOLDER_NOTE]
        if claim.get("hedge"):
            notes.append(f"hedge: {claim['hedge']}")
        for field_, label in (("amount", "amount"), ("condition", "condition"), ("compared_to", "compared to")):
            if claim.get(field_):  # verbatim; also mapped to dose_level, context_dependence, comparator
                notes.append(f"{label}: {claim[field_]}")
        if adjusted:
            notes.append(f"adjusted to fit the schema: {adjusted}")
        if claim.get("id"):
            notes.append(f"claim: {claim['id']}")
        if notes:
            edge["annotation_notes"] = "; ".join(notes)
        edges[key] = edge
    graph["nodes"].extend(nodes.values())
    graph["edges"].extend(edges.values())
    used = sum(1 for c in claims if c.get("source") == "this_study")
    return {"claims": len(claims), "this_study": used, "skipped": skipped,
            "nodes": len(nodes), "edges": len(edges),
            "nodes_with_ids": sum(1 for n in nodes.values() if ":" in n["entity_term"] and " " not in n["entity_term"])}


# --- reading helpers used by renderers ---------------------------------------


def ref_id(ref: Any) -> str | None:
    """Edge subject/object may be a node id or an inlined node dict."""
    if isinstance(ref, dict):
        return ref.get("id")
    return ref


def term_label(term: Any) -> str:
    """entity_term / measured_attribute may be a CURIE string or a dict."""
    if term is None:
        return ""
    if isinstance(term, dict):
        for key in ("label", "display_label", "name", "text", "id"):
            if term.get(key):
                return str(term[key])
        return ""
    return str(term)


def node_label(node: dict[str, Any]) -> str:
    """Rosetta node label: '<qualifier prefix> <attribute> <entity>' (guide §1 step 1)."""
    entity = term_label(node.get("entity_term"))
    looks_like_curie = ":" in entity and " " not in entity
    if not entity or (looks_like_curie and node.get("name")):
        entity = node.get("name") or entity or str(node.get("id", "?"))
    prefix = ROSETTA_PREFIX.get(node.get("state_or_change_qualifier") or "", "")
    attribute = term_label(node.get("measured_attribute"))
    words = [prefix, attribute, "of" if attribute else "", entity]
    return " ".join(w for w in words if w)


def edge_sign(edge: dict[str, Any]) -> str:
    return PREDICATE_SIGN.get(edge.get("predicate", ""), "unspecified")


def direction_status(edge: dict[str, Any]) -> str:
    d = edge.get("direction") or {}
    return d.get("status", "not_addressed") if isinstance(d, dict) else "not_addressed"
