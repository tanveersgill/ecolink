"""CAMO (Causal Mosaic schema) helpers.

Graphs are plain dicts keyed by CAMO slot names, so they serialise straight to
YAML that validates against ../causalmosaic/causalmosaic.yaml with
``linkml-validate -s causalmosaic.yaml <graph>.camo.yaml``.

The lookup tables below mirror enum annotations in the schema (version
``SCHEMA_VERSION``). tests/test_camo.py checks them against the schema file
when ../causalmosaic is present, so drift is caught rather than silent.
"""

from __future__ import annotations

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
