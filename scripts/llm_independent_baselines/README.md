# Independent KG-selection baselines

- **TF-IDF cosine retrieval** treats each NEN schema as one candidate document. Adapted from ontology-retrieval work by Oliveira et al. (2019).
- **OWL2Vec* cosine retrieval** trains a joint schema embedding from the local TTL files, then scores each ontology using a CQ-vector / top-three-IRI cosine aggregation. Adapts OWL2Vec* (Chen et al., 2021) to KG selection.

They use five-fold stratified, question-grouped cross-validation to calibrate decision thresholds. 

## Run
From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/llm_independent_baselines/train_owl2vec.py \
  --schemas schemas \
  --upstream /path/outside/this/repository/OWL2Vec-Star \
  --out results/additional/owl2vec

python scripts/llm_independent_baselines/evaluate_baselines.py \
  --schemas schemas \
  --single analysis/model_evaluations/kg_sel_single_bridge_row_results.csv \
  --multi analysis/model_evaluations/kg_sel_multi_bridge_row_results.csv \
  --owl results/additional/owl2vec \
  --tfidf-artifact results/additional/tfidf \
  --out analysis/independent_baselines
```

## References

1. Oliveira, D., Butt, A.S., Haller, A., Rebholz-Schuhmann, D., & Sahay, R. (2019). *Where to search top-K biomedical ontologies?* Briefings in Bioinformatics, 20(4), 1477–1491. https://doi.org/10.1093/bib/bby015
2. Chen, J., Hu, P., Jiménez-Ruiz, E., Holter, O.M., Antonyrajah, D., & Horrocks, I. (2021). OWL2Vec*: embedding of OWL ontologies. *Machine Learning*, 110, 1813–1845. https://doi.org/10.1007/s10994-021-05997-6

OWL2Vec* is available from the [KRR-Oxford repository](https://github.com/KRR-Oxford/OWL2Vec-Star).
