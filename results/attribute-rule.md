Design: attribute-rule
======================

Qwen3.8-27B. Baseline (v2) + attribute rule in the extract prompt (attribute only if the
sentence names it, never generic words like abundance/level). Current src/ecolink/llm.py
(uncommitted); copy in scratch/llm_at_4CB9X9XE_run.py. 4CB9X9XE is a full fresh run
(stage 1 too); the other two reuse the baseline stage 1. Keep/drop undecided.

Runs: results/runs/attribute-rule/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    39/72 = 0.54
    precision 39/43 = 0.91   (run edges on reference sentences only)
    change agrees 29/38, negation agrees 38/39
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 57/72 = 0.79  P 57/91 = 0.63  F1 0.70   partial-credit F1 0.33
    same-sentence            R 43/72 = 0.60  P 43/46 = 0.94  F1 0.73   partial-credit F1 0.39
  ecoweaver scorer, words only:
    standard (any sentence)  R 54/72 = 0.75  P 54/91 = 0.59  F1 0.66   partial-credit F1 0.31
    same-sentence            R 42/72 = 0.58  P 42/46 = 0.91  F1 0.71   partial-credit F1 0.38

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    67/105 = 0.64
    precision 67/85 = 0.79   (run edges on reference sentences only)
    change agrees 34/44, negation agrees 67/67
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 59/105 = 0.56  P 59/96 = 0.61  F1 0.59   partial-credit F1 0.26
    same-sentence            R 51/105 = 0.49  P 51/81 = 0.63  F1 0.55   partial-credit F1 0.27
  ecoweaver scorer, words only:
    standard (any sentence)  R 22/105 = 0.21  P 22/96 = 0.23  F1 0.22   partial-credit F1 0.10
    same-sentence            R 20/105 = 0.19  P 20/81 = 0.25  F1 0.21   partial-credit F1 0.10

4CB9X9XE  (ecoweaver silver (machine-made, claim-reviewed); reference annotations/silver/4CB9X9XE.yaml)
  stage 1: 27 of 34 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    21/48 = 0.44
    precision 21/35 = 0.60   (run edges on reference sentences only)
    change agrees 12/19, negation agrees 20/21
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 33/48 = 0.69  P 33/51 = 0.65  F1 0.67   partial-credit F1 0.32
    same-sentence            R 20/48 = 0.42  P 20/32 = 0.62  F1 0.50   partial-credit F1 0.27
  ecoweaver scorer, words only:
    standard (any sentence)  R 4/48 = 0.08  P 4/51 = 0.08  F1 0.08   partial-credit F1 0.03
    same-sentence            R 2/48 = 0.04  P 2/32 = 0.06  F1 0.05   partial-credit F1 0.02
