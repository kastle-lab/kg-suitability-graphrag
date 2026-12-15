# Model-Specific Representation Sensitivity and Response Validity

## Output Definitions

| Measure | Definition |
| --- | --- |
| Explicit invalid | Normalized `got` value is `invalid_prediction`. |
| Single-task cardinality violation | A single-KG output contains more than one recognized KG identifier. |
| Task-invalid output | Explicit invalid prediction, unrecognized label, or single-task cardinality violation. |
| Abstention | Normalized `got` value is `no_kg`; not treated as task-invalid. |
| Exact-match accuracy | Fraction of all evaluations with an exact-match output. |

## Overall Output Categories

| Task | Evaluations | Explicit invalid | Single-task cardinality violations | Task-invalid | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 10,080 | 152 (1.51%) | 360 (3.57%) | 512 (5.08%) | 1,886 (18.71%) |
| Multi | 11,712 | 126 (1.08%) | n/a | 126 (1.08%) | 1,197 (10.22%) |

## Single-KG Exact-Match Accuracy % (Task-Invalid Count), N = 420 per Model–Representation Condition

| Model | NEN | Axiom | NEN+Axiom | Turtle |
| --- | ---: | ---: | ---: | ---: |
| Gemini 2.5 Pro | 72.38% (1) | 72.14% (1) | 70.48% (0) | 73.10% (0) |
| GPT-6 Luna | 85.71% (0) | 84.29% (0) | 82.38% (0) | 80.00% (0) |
| GPT-6 Sol | 88.57% (0) | 90.48% (0) | 87.38% (0) | 91.43% (0) |
| GPT-OSS 120B | 82.38% (0) | 82.62% (0) | 83.81% (0) | 1.19% (386) |
| Mistral Small 4 | 55.71% (53) | 35.48% (17) | 47.86% (18) | 56.19% (32) |
| Qwen 3.8 27B | 84.76% (0) | 85.24% (0) | 84.29% (2) | 85.71% (2) |

## Multi-KG Exact-Match Accuracy % (Task-Invalid Count), N = 488 per Model–Representation Condition

| Model | NEN | Axiom | NEN+Axiom | Turtle |
| --- | ---: | ---: | ---: | ---: |
| Gemini 2.5 Pro | 80.33% (1) | 84.63% (0) | 81.35% (1) | 81.76% (1) |
| GPT-6 Luna | 68.65% (0) | 77.25% (0) | 74.80% (0) | 75.61% (0) |
| GPT-6 Sol | 77.87% (0) | 83.61% (0) | 82.17% (0) | 84.02% (0) |
| GPT-OSS 120B | 60.66% (0) | 72.13% (0) | 68.24% (0) | 6.15% (42) |
| Mistral Small 4 | 47.54% (22) | 28.69% (17) | 32.79% (13) | 39.75% (26) |
| Qwen 3.8 27B | 88.32% (0) | 89.34% (0) | 88.93% (1) | 86.48% (2) |

## Selected Response-Validity Diagnostics

| Task | Model and representation | Exact matches | Explicit invalid | Cardinality violations | Task-valid outputs | Exact matches among task-valid outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single | GPT-OSS 120B, Turtle | 5/420 (1.19%) | 39 | 347 | 34 | 5/34 (14.71%) |
| Multi | GPT-OSS 120B, Turtle | 30/488 (6.15%) | 42 | n/a | 446 | 30/446 (6.73%) |
| Single | Mistral Small 4, Axiom | 149/420 (35.48%) | 17 | 0 | 403 | 149/403 (36.97%) |

## Aggregate Exact-Match Sensitivity to Excluding GPT-OSS 120B

| Task | Representation | All models | Excluding GPT-OSS 120B |
| --- | --- | ---: | ---: |
| Single | NEN | 78.25% | 77.43% |
| Single | Axiom | 75.04% | 73.52% |
| Single | NEN+Axiom | 76.03% | 74.48% |
| Single | Turtle | 64.60% | 77.29% |
| Multi | NEN | 70.56% | 72.54% |
| Multi | Axiom | 72.61% | 72.70% |
| Multi | NEN+Axiom | 71.38% | 72.01% |
| Multi | Turtle | 62.30% | 73.52% |