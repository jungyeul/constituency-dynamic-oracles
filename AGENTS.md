# Reproduction policy

This paper uses seed **1111** and the full-data SPMRL condition for eight languages, with canonical TD and BU parsers. Supplied sentences and tokens are inputs; POS and phrase nodes are predicted with bare-word SHIFT and no input POS embeddings or external tagger. Preserve the shared architecture and optimization settings in `configs/experiment.json`.

The baseline budget is ten complete training-data passes. Only BU is extended beyond the ten-pass baseline. TD extensions are not requested. The explicitly requested BU extension resumes the latest optimizer and scheduler state, up to **200 total complete passes**, with early stopping after **20 consecutive complete passes without improved overall development labeled constituency F1**. Carry the saved development history and best epoch forward. Select models using development scores and report EVALB and JP-EVALB test scores.

Keep oracle identifiers in the order R1 Reachability, R2 Rollout, R3 Repair. Pending oracle implementations and scores must be marked explicitly.

Keep Git limited to reproduction code, configurations, data preparation, notebooks, commands, and results. Store machine-specific execution, scheduling, and monitoring files outside Git. The licensed data directory is for private work and must be removed before a public release.
