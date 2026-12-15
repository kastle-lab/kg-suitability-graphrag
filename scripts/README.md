# Scripts

This directory contains helper scripts and notebooks for preprocessing schemas, running KG-selection experiments, and evaluating KG-selection outputs.

## Directory and File Overview

* `automate_latex_to_dl.py` — Batch runner that converts each `schemas/<schema>/schema.tex` file into `axiom.txt` using the matching `schema.ttl` prefixes.
* `cross-model-summaries-and-row-results.py` — Builds normalized row-level results and cross-model summaries from experiment JSONL outputs.
* `exp_pipeline.ipynb` — Notebook for loading schemas, competency questions, prompt templates, and prompt assets, then preparing experiment batches.
* `kgsel_evaluator.py` — Evaluates single- and multi-bridge KG-selection JSONL outputs and writes metrics and row-level result files.
* `latex_to_dl.py` — Converts LaTeX description logic axioms into plain text, optionally adding prefixes from a Turtle schema.
* `ollama_interface.py` — Provides an Ollama client wrapper and utilities for running and recording model experiments.
* `representation_failure_analysis.py` — Reproduces representation-level accuracy, response-validity, and rejection diagnostics from evaluated row-level results.
* `run_with_openai.ipynb` — Notebook for configuring and running KG-selection experiment batches with an OpenAI-compatible client.
* `test_run.py` — Script for assembling schema contexts, prompt assets, and KG-selection experiment configurations.
* `llm_independent_baselines/` — Reproducible runners for fresh TF-IDF and adapted OWL2Vec* KG-selection baselines.
* `README.md` — Readme file for this directory.

## Expected Input Structure

Some scripts and notebooks expect a local `schemas/` directory at the repository root. The expected layout is:

```text
schemas/
  <schema_name>/
    schema.ttl
    schema.tex
    axiom.txt
```

`schema.ttl` contains the ontology/schema in Turtle format, `schema.tex` contains exported LaTeX description logic axioms, and `axiom.txt` is produced by the conversion scripts.
