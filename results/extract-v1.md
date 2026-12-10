Design: extract-v1
==================

Qwen3.8-27B. Extract prompt v1 (before the amount/condition/compared_to fields).
Snapshot taken before the v2 change (2026-12-09); prompt in scratch/llm_extract_v1.py.

Runs: results/runs/extract-v1/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    43/72 = 0.60
    precision 43/47 = 0.92   (run edges on reference sentences only)
    change agrees 36/42, negation agrees 42/43
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 59/72 = 0.82  P 59/91 = 0.65  F1 0.72   partial-credit F1 0.33
    same-sentence            R 46/72 = 0.64  P 46/50 = 0.92  F1 0.75   partial-credit F1 0.39
  ecoweaver scorer, words only:
    standard (any sentence)  R 42/72 = 0.58  P 42/91 = 0.46  F1 0.52   partial-credit F1 0.22
    same-sentence            R 31/72 = 0.43  P 31/50 = 0.62  F1 0.51   partial-credit F1 0.27

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    71/105 = 0.68
    precision 71/87 = 0.82   (run edges on reference sentences only)
    change agrees 37/51, negation agrees 71/71
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 59/105 = 0.56  P 59/99 = 0.60  F1 0.58   partial-credit F1 0.27
    same-sentence            R 47/105 = 0.45  P 47/83 = 0.57  F1 0.50   partial-credit F1 0.25
  ecoweaver scorer, words only:
    standard (any sentence)  R 21/105 = 0.20  P 21/99 = 0.21  F1 0.21   partial-credit F1 0.10
    same-sentence            R 19/105 = 0.18  P 19/83 = 0.23  F1 0.20   partial-credit F1 0.10
