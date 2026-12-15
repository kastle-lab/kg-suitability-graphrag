# LLM-Independent Baselines

| Method | Source method | Adaptation in this study |
| --- | --- | --- |
| TF-IDF cosine | Oliveira et al. (2019) | Scores normalized edge-list (NEN) schema documents against CQs. |
| OWL2Vec* cosine | Chen et al. (2021) | Embeds local schema artifacts, then aggregates CQ-to-IRI similarities into an ontology score. |

## Evaluation protocol

| Task | Prediction rule | Calibration objective | Tie-breaks |
| --- | --- | --- | --- |
| Single-KG | Select the highest-scoring KG, or `no_kg`. | Six-class macro-F1. | Accuracy, then higher threshold. |
| Multi-KG | Select every KG whose score passes the threshold. | Exact set match. | Mean per-CQ set F1, then higher threshold. |

The methods are calibrated baselines, not zero-shot baselines. Each record is
evaluated exactly once in its held-out fold.

## Algorithmic specification

### Algorithm 1: TF-IDF cosine KG selection
```text
Input: NEN schema documents C, CQ records R, task t
Output: one held-out predicted KG set P(r) for every r in R

1. Normalize every NEN document and CQ: lowercase; split camel case and IRI separators.
2. Fit a sublinear, L2-normalized unigram/bigram TF-IDF vectorizer on C.
3. U <- unique records in R by (question, gold target, task stratum).
4. S[u, c] <- cosine(TFIDF(question(u)), TFIDF(schema(c))) for u in U, c in C.
5. Partition U into five stratified, question-grouped folds.
6. For each fold f:
     a. Search theta in [0, 1] with step 0.005 using U \ f.
     b. For single-KG, maximize macro-F1 over five KGs plus no_kg.
        For multi-KG, maximize exact set match.
     c. For every held-out u in f:
          if t is single:
              c* <- argmax_c S[u, c]
              P(u) <- {c*} if S[u, c*] > 0 and S[u, c*] >= theta_f, else empty set
          if t is multi:
              P(u) <- {c in C : S[u, c] > 0 and S[u, c] >= theta_f}
7. Pool all held-out predictions and compute task metrics.
```

### Algorithm 2: OWL2Vec* cosine KG selection
```text
Input: Turtle schema files C, CQ records R, task t
Output: one held-out predicted KG set P(r) for every r in R

1. For each schema c in C:
     a. Remove external owl:imports assertions.
     b. Build OWL2Vec* structural projection, Manchester axioms, and lexical documents.
     c. Retain declared classes, object properties, and data properties with
        learned embeddings as candidates I_c.
2. Train one joint 100-dimensional skip-gram model over the merged URI, literal,
   and mixed documents (depth 4 walks; seed 42; one worker).
3. U <- unique records in R by (question, gold target, task stratum).
4. For each CQ u and candidate schema c:
     a. q_u <- mean embedding of in-vocabulary alphabetic non-stopword CQ tokens.
     b. S[u, c] <- mean of the three highest cosine(q_u, i) values for i in I_c.
5. Partition U into five stratified, question-grouped folds.
6. For each fold f:
     a. Search theta in [-1, 1] with step 0.005 using U \ f.
     b. For single-KG, maximize macro-F1; for multi-KG, maximize exact set match.
     c. For held-out u, select the highest finite score for single-KG or every
        finite score at least theta_f for multi-KG.
7. Pool all held-out predictions and compute task metrics.
```

## Final baseline results

| Method | Single exact | Answerable accuracy | No-match recall | No-match F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF cosine | 71.43% | 76.00% | 60.00% | 60.00% | 73.17% |
| OWL2Vec* cosine | 38.10% | 48.00% | 13.33% | 22.22% | 43.89% |

| Method | Multi exact | Partial match | Complete mismatch | Precision | Recall | Set F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF cosine | 29.51% | 69.67% | 0.82% | 83.88% | 77.60% | 77.22% |
| OWL2Vec* cosine | 1.64% | 84.43% | 13.93% | 50.46% | 59.43% | 50.58% |

## Selection thresholds

TF-IDF thresholds are searched on `[0, 1]`; OWL2Vec* thresholds on `[-1, 1]`. Additional detail [`here`](../analysis/independent_baselines/baseline_thresholds.csv).

| Fold | Single TF-IDF | Single OWL2Vec* | Multi TF-IDF | Multi OWL2Vec* |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.035 | 0.660 | 0.035 | 0.740 |
| 2 | 0.035 | 0.660 | 0.040 | 0.740 |
| 3 | 0.035 | 0.660 | 0.035 | 0.695 |
| 4 | 0.035 | 0.660 | 0.035 | 0.740 |
| 5 | 0.035 | 0.660 | 0.035 | 0.745 |

## References

1. Oliveira, D., Butt, A.S., Haller, A., Rebholz-Schuhmann, D., & Sahay, R. (2019). *Where to search top-K biomedical ontologies?* Briefings in Bioinformatics, 20(4), 1477–1491. https://doi.org/10.1093/bib/bby015
2. Chen, J., Hu, P., Jiménez-Ruiz, E., Holter, O.M., Antonyrajah, D., & Horrocks, I. (2021). OWL2Vec*: embedding of OWL ontologies. *Machine Learning*, 110, 1813–1845. https://doi.org/10.1007/s10994-021-05997-6
