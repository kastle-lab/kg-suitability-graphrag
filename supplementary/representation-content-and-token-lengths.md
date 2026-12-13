# Representation Content and Token Lengths

| Representation | Content | Core Scholar Rich<br>`cl100k_base` tokens | Curriculum KG<br>`cl100k_base` tokens | Enslaved<br>`cl100k_base` tokens | GMO<br>`cl100k_base` tokens | KWG<br>`cl100k_base` tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `schema` | Turtle OWL ontology: classes, properties, axioms, and annotations | 12,000 | 13,768 | 14,850 | 31,879 | 73,657 |
| `axiom` | Plain-text description-logic axioms derived from the schema | 6,012 | 2,466 | 5,176 | 7,519 | 20,335 |
| `nen` | Normalized subject–predicate–object edge list | 954 | 1,231 | 850 | 1,897 | 13,095 |
| `nen` + `axiom` | Normalized edge list followed by plain-text description-logic axioms | 6,966 | 3,697 | 6,026 | 9,416 | 33,430 |
