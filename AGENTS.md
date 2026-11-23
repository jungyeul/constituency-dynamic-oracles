# Dynamic-oracle experiment policy

This paper uses one seed, **1111**, by explicit request.
The active dataset family is SPMRL. Use only the full-data condition, with each language's largest available training split.
Match the frozen active SPMRL 2027 BU configuration recorded in configs/spmrl2027-reference.json.
Use bare-word SHIFT, no input POS embeddings, no external POS tagger, locally learned word representations, ten full-data passes, and development checkpoint selection.
Supplied sentences and tokens are inputs. POS and phrase nodes are parser predictions.
Use the canonical TD and BU implementations in this repository.
The current task queues TD and reuses the existing full-condition BU reruns.
Keep the dynamic-oracle order R1 Reachability, R2 Rollout, R3 Repair.
Mark pending oracle implementations and scores explicitly.
The data directory contains licensed corpora for private work.
