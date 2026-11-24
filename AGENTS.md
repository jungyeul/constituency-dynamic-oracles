# Reproduction policy

This paper uses seed **1111** and the full-data SPMRL condition for eight languages. Reuse the main SPMRL 2027 Stanza POS tagger for each language. Supplied sentences and tokens are retagged using that same frozen model during training, development, and testing. The custom TD and canonical arity-specific BU parsers receive `(word, predicted POS)` pairs and construct phrases only. SHIFT copies a supplied POS preterminal. Use the shared 20-dimensional POS embeddings and other model settings in `configs/experiment.json`. Train only the parsing component for each compared approach; upstream models are shared.

The baseline budget is ten complete training-data passes. All earlier 200-pass extensions are paused. Do not restart them without an explicit request. If requested, an extension resumes the latest optimizer and scheduler state, up to **200 total complete passes**, with early stopping after **20 consecutive complete passes without improved overall development labeled constituency F1**. Carry the saved development history and best epoch forward. Select models using development scores and report EVALB and JP-EVALB test scores.

Keep oracle identifiers in the order R1 Reachability, R2 Rollout, R3 Repair. Pending oracle implementations and scores must be marked explicitly.

Keep Git limited to reproduction code, configurations, data preparation, notebooks, commands, and results. Store machine-specific execution, scheduling, and monitoring files outside Git. The licensed data directory is for private work and must be removed before a public release.
