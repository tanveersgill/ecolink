Design: baseline
================

Qwen3.8-27B. Extract prompt v2 (amount/condition/compared_to, bare entity rule).
Built on the scratch/end-to-end branch (has the details stage); the reference point
for every later extract change. Stored in out/ (2026-12-10 00:06).

Runs: results/runs/baseline/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: yes
  ecolink edge scorer (same sentence, word matching):
    recall    43/72 = 0.60
    precision 43/45 = 0.96   (run edges on reference sentences only)
    change agrees 36/42, negation agrees 43/43
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 59/72 = 0.82  P 59/88 = 0.67  F1 0.74   partial-credit F1 0.47
    same-sentence            R 45/72 = 0.62  P 45/48 = 0.94  F1 0.75   partial-credit F1 0.56
  ecoweaver scorer, words only:
    standard (any sentence)  R 54/72 = 0.75  P 54/88 = 0.61  F1 0.68   partial-credit F1 0.45
    same-sentence            R 44/72 = 0.61  P 44/48 = 0.92  F1 0.73   partial-credit F1 0.55

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: yes
  ecolink edge scorer (same sentence, word matching):
    recall    62/105 = 0.59
    precision 62/83 = 0.75   (run edges on reference sentences only)
    change agrees 28/37, negation agrees 62/62
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 50/105 = 0.48  P 50/94 = 0.53  F1 0.50   partial-credit F1 0.35
    same-sentence            R 38/105 = 0.36  P 38/79 = 0.48  F1 0.41   partial-credit F1 0.32
  ecoweaver scorer, words only:
    standard (any sentence)  R 19/105 = 0.18  P 19/94 = 0.20  F1 0.19   partial-credit F1 0.14
    same-sentence            R 18/105 = 0.17  P 18/79 = 0.23  F1 0.20   partial-credit F1 0.15
